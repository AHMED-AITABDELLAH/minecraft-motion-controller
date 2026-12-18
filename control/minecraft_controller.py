import ctypes
import math
import os
import threading
import time
from ctypes import wintypes
from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Controller as MouseController


INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010

MOUSE_BUTTON_FLAGS = {
    ("left", True): MOUSEEVENTF_LEFTDOWN,
    ("left", False): MOUSEEVENTF_LEFTUP,
    ("right", True): MOUSEEVENTF_RIGHTDOWN,
    ("right", False): MOUSEEVENTF_RIGHTUP,
}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("union",)

    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", INPUT_UNION),
    ]


class MinecraftController:
    def __init__(
        self,
        gain_x=5000.0,
        gain_y=5000.0,
        output_fps=120,
        stale_timeout=0.12,
        inventory_slot_pitch=36,
    ):
        if os.name != "nt":
            raise OSError(
                "This mouse controller currently requires Windows."
            )

        if output_fps <= 0:
            raise ValueError("output_fps must be positive.")
        if inventory_slot_pitch <= 0:
            raise ValueError("inventory_slot_pitch must be positive.")

        self.gain_x = gain_x
        self.gain_y = gain_y
        self.interval = 1.0 / output_fps
        self.stale_timeout = stale_timeout
        self.inventory_slot_pitch = inventory_slot_pitch

        self._lock = threading.Lock()
        self._key_lock = threading.Lock()
        self._mouse_button_lock = threading.Lock()
        self._stop_event = threading.Event()

        self._enabled = False
        self._vx = 0.0
        self._vy = 0.0
        self._velocity_updated_at = time.monotonic()

        # Written only by the mouse-output thread.
        self._fractional_x = 0.0
        self._fractional_y = 0.0

        self.last_error = None
        self._mouse = MouseController()
        self._keyboard = KeyboardController()
        self._held_keys = set()
        self._tap_timers = {}
        self._combo_timers = {}
        self._held_mouse_buttons = set()

        self.user32 = ctypes.WinDLL(
            "user32",
            use_last_error=True,
        )

        self.user32.SendInput.argtypes = [
            wintypes.UINT,
            ctypes.POINTER(INPUT),
            ctypes.c_int,
        ]

        self.user32.SendInput.restype = wintypes.UINT

        self._thread = threading.Thread(
            target=self._output_loop,
            name="MinecraftMouseController",
            daemon=True,
        )

        self._thread.start()

    def click(self, button="left", *, shift=False):
        """Send a complete, tracked mouse click."""
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button!r}")
        if not shift:
            if not self.set_mouse_button(button, True):
                return
            self.set_mouse_button(button, False)
            return

        # Shift-click moves a stack quickly between player inventory and a
        # container. Always release the modifier even if the mouse call fails.
        with self._key_lock:
            shift_key = Key.shift
            already_held = shift_key in self._held_keys
            if not already_held:
                self._keyboard.press(shift_key)
            try:
                if self.set_mouse_button(button, True):
                    self.set_mouse_button(button, False)
            finally:
                if not already_held:
                    self._keyboard.release(shift_key)

    def set_mouse_button(self, button, pressed):
        """Set a mouse button state, emitting only state transitions."""
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button!r}")

        pressed = bool(pressed)
        with self._mouse_button_lock:
            if pressed:
                with self._lock:
                    if not self._enabled:
                        return False
            currently_pressed = button in self._held_mouse_buttons
            if pressed == currently_pressed:
                return False
            if not self._send_mouse_button_event(button, pressed):
                return False
            if pressed:
                self._held_mouse_buttons.add(button)
            else:
                self._held_mouse_buttons.discard(button)
            return True

    def _send_mouse_button_event(self, button, pressed):
        event = INPUT()
        event.type = INPUT_MOUSE
        event.mi = MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=0,
            dwFlags=MOUSE_BUTTON_FLAGS[(button, pressed)],
            time=0,
            dwExtraInfo=0,
        )
        sent = self.user32.SendInput(
            1,
            ctypes.byref(event),
            ctypes.sizeof(INPUT),
        )
        if sent == 1:
            return True
        self.last_error = ctypes.get_last_error()
        return False

    def release_all_buttons(self):
        """Release any mouse buttons this controller is holding."""
        with self._mouse_button_lock:
            for button in sorted(self._held_mouse_buttons):
                if self._send_mouse_button_event(button, False):
                    self._held_mouse_buttons.discard(button)

    @property
    def held_mouse_buttons(self):
        with self._mouse_button_lock:
            return frozenset(self._held_mouse_buttons)

    def move_inventory_cursor(self, direction=1):
        """Move the desktop cursor one horizontal inventory slot pitch."""
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        self._mouse.move(direction * self.inventory_slot_pitch, 0)

    def scroll_hotbar(self, direction=1):
        """Scroll one hotbar slot; positive selects next, negative previous."""
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        self._mouse.scroll(0, direction)

    def tap_key(self, key, hold_seconds=0.08):
        """Send a short, timed key press so games can sample the key-down event."""
        key = self._normalize_key(key)
        if hold_seconds <= 0:
            raise ValueError("hold_seconds must be positive.")

        with self._key_lock:
            previous_timer = self._tap_timers.pop(key, None)
            if previous_timer is not None:
                previous_timer.cancel()
                self._keyboard.release(key)

            self._keyboard.press(key)
            timer = threading.Timer(
                hold_seconds,
                self._release_tapped_key,
                args=(key,),
            )
            timer.daemon = True
            self._tap_timers[key] = timer
            timer.start()

    def _release_tapped_key(self, key):
        with self._key_lock:
            if self._tap_timers.pop(key, None) is not None:
                self._keyboard.release(key)

    @staticmethod
    def _normalize_key(key):
        if not isinstance(key, str):
            return key
        normalized = key.lower()
        special_keys = {
            "space": Key.space,
            "shift": Key.shift,
            "ctrl": Key.ctrl_l,
        }
        return special_keys.get(normalized, normalized)

    def tap_combo(self, keys, hold_seconds=0.08):
        """Press a key chord briefly and release every key in reverse order."""
        normalized = tuple(self._normalize_key(key) for key in keys)
        if len(normalized) < 2:
            raise ValueError("A key combo must contain at least two keys.")
        if hold_seconds <= 0:
            raise ValueError("hold_seconds must be positive.")

        combo_id = normalized
        with self._key_lock:
            previous_timer = self._combo_timers.pop(combo_id, None)
            if previous_timer is not None:
                previous_timer.cancel()
                for key in reversed(normalized):
                    self._keyboard.release(key)

            for key in normalized:
                self._keyboard.press(key)
            timer = threading.Timer(
                hold_seconds,
                self._release_combo,
                args=(combo_id,),
            )
            timer.daemon = True
            self._combo_timers[combo_id] = timer
            timer.start()

    def _release_combo(self, combo_id):
        with self._key_lock:
            if self._combo_timers.pop(combo_id, None) is not None:
                for key in reversed(combo_id):
                    self._keyboard.release(key)

    def set_key_held(self, key, held):
        """Hold or release a key, sending events only on state changes."""
        key = self._normalize_key(key)
        with self._key_lock:
            if held and key not in self._held_keys:
                self._keyboard.press(key)
                self._held_keys.add(key)
            elif not held and key in self._held_keys:
                self._keyboard.release(key)
                self._held_keys.remove(key)

    def release_all_keys(self):
        """Release every key held by the controller."""
        with self._key_lock:
            tapped_keys = tuple(self._tap_timers)
            for timer in self._tap_timers.values():
                timer.cancel()
            self._tap_timers.clear()

            for combo_id, timer in tuple(self._combo_timers.items()):
                timer.cancel()
                for key in reversed(combo_id):
                    self._keyboard.release(key)
            self._combo_timers.clear()

            for key in tapped_keys:
                self._keyboard.release(key)

            for key in tuple(self._held_keys):
                self._keyboard.release(key)
                self._held_keys.discard(key)

    def set_enabled(self, enabled):
        # Reset velocity whenever the control mode changes.
        enabled = bool(enabled)
        with self._lock:
            self._enabled = enabled
            self._vx = 0.0
            self._vy = 0.0
            self._velocity_updated_at = time.monotonic()
        if not enabled:
            self.release_all_buttons()

    def set_velocity(self, vx, vy):
        # Never publish invalid numerical values to the mouse thread.
        if not math.isfinite(vx) or not math.isfinite(vy):
            vx = 0.0
            vy = 0.0

        with self._lock:
            self._vx = vx
            self._vy = vy
            self._velocity_updated_at = time.monotonic()

    def _send_relative_movement(self, vx, vy, dt):
        # Normalized velocity -> mouse movement for this time interval.
        dx_float = (
            vx * self.gain_x * dt
            + self._fractional_x
        )

        dy_float = (
            vy * self.gain_y * dt
            + self._fractional_y
        )

        dx = int(dx_float)
        dy = int(dy_float)

        # Preserve movement fractions smaller than one mouse unit.
        self._fractional_x = dx_float - dx
        self._fractional_y = dy_float - dy

        if dx == 0 and dy == 0:
            return

        event = INPUT()
        event.type = INPUT_MOUSE

        event.mi = MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE,
            time=0,
            dwExtraInfo=0,
        )

        # ABSOLUTE is not set, so the displacement is relative.
        sent = self.user32.SendInput(
            1,
            ctypes.byref(event),
            ctypes.sizeof(INPUT),
        )

        if sent != 1:
            error_code = ctypes.get_last_error()
            self.last_error = error_code

            # Fail safe: disable mouse movement on an input error.
            with self._lock:
                self._enabled = False
                self._vx = 0.0
                self._vy = 0.0

    def _output_loop(self):
        previous_time = time.perf_counter()

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            dt = loop_start - previous_time
            previous_time = loop_start

            with self._lock:
                enabled = self._enabled
                vx = self._vx
                vy = self._vy
                updated_at = self._velocity_updated_at

            age = time.monotonic() - updated_at

            # If the camera/main loop stops refreshing input, do not leave a
            # drag button held indefinitely. The main loop also releases on
            # hand loss; this is a worker-thread failsafe for stalls.
            if age > self.stale_timeout:
                self.release_all_buttons()

            data_is_fresh = age <= self.stale_timeout
            valid_dt = 0 < dt <= 0.05

            if enabled and data_is_fresh and valid_dt:
                if vx != 0.0 or vy != 0.0:
                    self._send_relative_movement(
                        vx,
                        vy,
                        dt,
                    )
                else:
                    # Don't accumulate fractions while stationary.
                    self._fractional_x = 0.0
                    self._fractional_y = 0.0
            else:
                # Discard fractions across pauses and disable periods.
                self._fractional_x = 0.0
                self._fractional_y = 0.0

            elapsed = time.perf_counter() - loop_start

            sleep_time = max(
                0.0,
                self.interval - elapsed,
            )

            self._stop_event.wait(sleep_time)

    def close(self):
        self.release_all_buttons()
        self.release_all_keys()
        self.set_enabled(False)
        self._stop_event.set()
        self._thread.join(timeout=1.0)
