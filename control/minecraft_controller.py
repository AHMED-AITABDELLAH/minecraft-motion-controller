import ctypes
import math
import os
import threading
import time
from ctypes import wintypes
from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Button, Controller as MouseController


INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001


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
    ):
        if os.name != "nt":
            raise OSError(
                "This mouse controller currently requires Windows."
            )

        if output_fps <= 0:
            raise ValueError("output_fps must be positive.")

        self.gain_x = gain_x
        self.gain_y = gain_y
        self.interval = 1.0 / output_fps
        self.stale_timeout = stale_timeout

        self._lock = threading.Lock()
        self._key_lock = threading.Lock()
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

    def click(self, button="left"):
        """Send a complete mouse click from the OS input layer."""
        buttons = {"left": Button.left, "right": Button.right}
        if button not in buttons:
            raise ValueError(f"Unsupported mouse button: {button!r}")
        self._mouse.click(buttons[button])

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
        special_keys = {"space": Key.space, "shift": Key.shift}
        return special_keys.get(normalized, normalized)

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

            for key in tapped_keys:
                self._keyboard.release(key)

            for key in tuple(self._held_keys):
                self._keyboard.release(key)
                self._held_keys.discard(key)

    def set_enabled(self, enabled):
        # Reset velocity whenever the control mode changes.
        with self._lock:
            self._enabled = bool(enabled)
            self._vx = 0.0
            self._vy = 0.0
            self._velocity_updated_at = time.monotonic()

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
        self.release_all_keys()
        self.set_enabled(False)
        self._stop_event.set()
        self._thread.join(timeout=1.0)
