"""Unit tests for right-hand action poses and their interaction with old controls."""

import unittest
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from pynput.keyboard import Key
import ctypes

from control.minecraft_controller import (
    INPUT,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP,
    MinecraftController,
)
from main import apply_pinch_button_action, dispatch_right_action
from gestures.common.hand_utils import finger_extension_states, thumb_index_distance
from gestures.common.inventory_toggle import InventoryToggleGesture
from gestures.righthand.attack import AttackGesture
from gestures.righthand.block import BlockGesture
from gestures.righthand.drop_item import DropItemGesture
from gestures.righthand.interact import InteractGesture
from gestures.righthand.next_hotbar import NextHotbarGesture
from gestures.righthand.previous_hotbar import PreviousHotbarGesture


def make_hand(*, index=False, thumb="folded", x_offset=0.0):
    """Create a synthetic 21-point hand in normalized image coordinates."""
    points = [
        (0.50, 0.78),  # wrist
        (0.40, 0.72), (0.38, 0.68), (0.38, 0.65), (0.48, 0.65),
        (0.41, 0.56), (0.42, 0.45), (0.42, 0.51), (0.43, 0.59),
        (0.50, 0.52), (0.50, 0.40), (0.50, 0.48), (0.50, 0.55),
        (0.59, 0.55), (0.59, 0.44), (0.58, 0.51), (0.56, 0.60),
        (0.67, 0.59), (0.66, 0.50), (0.64, 0.57), (0.62, 0.64),
    ]
    if index:
        points[8] = (0.42, 0.20)
    if thumb == "sideways":
        points[4] = (0.24, 0.66)
    elif thumb == "down":
        points[4] = (0.39, 0.88)
    elif thumb == "up":
        points[4] = (0.40, 0.45)
    elif thumb == "pinch":
        points[4] = (points[8][0] + 0.02, points[8][1])

    return [
        SimpleNamespace(x=x + x_offset, y=y, z=0.0)
        for x, y in points
    ]


def make_open_hand(x_offset=0.0):
    points = [
        (0.50, 0.78), (0.40, 0.72), (0.37, 0.68), (0.34, 0.64), (0.30, 0.60),
        (0.41, 0.56), (0.40, 0.43), (0.40, 0.30), (0.40, 0.18),
        (0.50, 0.52), (0.50, 0.38), (0.50, 0.25), (0.50, 0.12),
        (0.59, 0.55), (0.60, 0.43), (0.60, 0.31), (0.60, 0.20),
        (0.67, 0.59), (0.68, 0.50), (0.69, 0.40), (0.70, 0.31),
    ]
    return [
        SimpleNamespace(x=x + x_offset, y=y, z=0.0)
        for x, y in points
    ]


class StableActionTests(unittest.TestCase):
    def assert_activates_once(self, gesture, hand, expected_action):
        results = [gesture.process(hand, timestamp=i / 30) for i in range(4)]
        self.assertEqual([r.action for r in results], [None, None, None, expected_action])
        held = [gesture.process(hand, timestamp=(i + 4) / 30) for i in range(8)]
        self.assertTrue(all(r.active for r in held))
        self.assertTrue(all(r.action is None for r in held))

    def test_each_new_pose_activates_after_four_frames_once(self):
        cases = (
            (InteractGesture(), make_hand(index=True), "interact"),
            (NextHotbarGesture(), make_hand(thumb="sideways"), "next_hotbar"),
            (PreviousHotbarGesture(), make_hand(index=True, thumb="sideways"), "previous_hotbar"),
        )
        for gesture, hand, action in cases:
            with self.subTest(gesture=gesture.identifier):
                self.assert_activates_once(gesture, hand, action)

    def test_thumbs_down_short_release_drops_one_item(self):
        gesture = DropItemGesture()
        down = make_hand(thumb="down")
        for i in range(4):
            result = gesture.process(down, timestamp=i / 30)
        self.assertTrue(result.active)
        self.assertIsNone(result.action)

        for i in range(4, 7):
            result = gesture.process(make_hand(), timestamp=i / 30)
        self.assertFalse(result.active)
        self.assertEqual(result.action, "drop_item")

    def test_holding_thumbs_down_long_drops_stack_once(self):
        gesture = DropItemGesture()
        down = make_hand(thumb="down")
        for i in range(4):
            result = gesture.process(down, timestamp=i / 30)
        self.assertIsNone(result.action)
        result = gesture.process(down, timestamp=0.76)
        self.assertEqual(result.action, "drop_stack")
        held = [gesture.process(down, timestamp=0.8 + i / 30) for i in range(5)]
        self.assertTrue(all(item.action is None for item in held))

    def test_wrong_or_overlapping_poses_are_rejected(self):
        index = make_hand(index=True)
        sideways = make_hand(thumb="sideways")
        down = make_hand(thumb="down")
        pinch = make_hand(index=True, thumb="pinch")

        self.assertFalse(InteractGesture().matches(sideways))
        self.assertFalse(InteractGesture().matches(pinch))
        self.assertFalse(NextHotbarGesture().matches(down))
        self.assertFalse(DropItemGesture().matches(sideways))
        self.assertFalse(PreviousHotbarGesture().matches(index))
        self.assertFalse(PreviousHotbarGesture().matches(pinch))
        self.assertLessEqual(thumb_index_distance(pinch), AttackGesture.pinch_start_threshold)
        self.assertTrue(InteractGesture().matches(index))
        self.assertFalse(DropItemGesture().matches(make_hand(thumb="up")))

        sideways_index = make_hand(index=True)
        sideways_index[6].x, sideways_index[6].y = (0.42, 0.52)
        sideways_index[8].x, sideways_index[8].y = (0.70, 0.52)
        self.assertTrue(finger_extension_states(sideways_index)[0])
        self.assertFalse(InteractGesture().matches(sideways_index))

        # Horizontal thumb classification accepts either mirrored screen side.
        mirrored = make_hand(thumb="sideways")
        for point in mirrored:
            point.x = 1.0 - point.x
        self.assertTrue(NextHotbarGesture().matches(mirrored))

    def test_release_is_required_and_cooldown_applies(self):
        gesture = NextHotbarGesture()
        side = make_hand(thumb="sideways")
        fist = make_hand()
        actions = [gesture.process(side, timestamp=i / 30).action for i in range(4)]
        self.assertEqual(actions[-1], "next_hotbar")

        # Three nonmatching frames release the active pose.
        for i in range(4, 7):
            result = gesture.process(fist, timestamp=i / 30)
        self.assertFalse(result.active)

        # A new pose can arm during cooldown, but cannot fire before it expires.
        results = [gesture.process(side, timestamp=i / 30) for i in range(7, 14)]
        self.assertTrue(all(result.action is None for result in results))
        result = gesture.process(side, timestamp=0.47)
        self.assertEqual(result.action, "next_hotbar")

    def test_hand_disappearance_resets_candidate_and_activation(self):
        gesture = DropItemGesture()
        down = make_hand(thumb="down")
        for i in range(3):
            gesture.process(down, timestamp=i / 30)
        self.assertEqual(gesture._candidate_frames, 3)
        missing = gesture.process(None, timestamp=0.1)
        self.assertFalse(missing.active)
        self.assertEqual(gesture._candidate_frames, 0)
        self.assertEqual(gesture.process(down, timestamp=0.2).action, None)

    def test_hand_disappearance_does_not_bypass_action_cooldown(self):
        gesture = NextHotbarGesture()
        side = make_hand(thumb="sideways")
        result = None
        for i in range(4):
            result = gesture.process(side, timestamp=i / 30)
        self.assertEqual(result.action, "next_hotbar")
        gesture.process(None, timestamp=0.11)

        result = None
        for i in range(7, 12):
            result = gesture.process(side, timestamp=i / 30)
        self.assertIsNone(result.action)
        result = gesture.process(side, timestamp=0.47)
        self.assertEqual(result.action, "next_hotbar")

    def test_transitions_between_distinct_gestures(self):
        interact = InteractGesture()
        previous = PreviousHotbarGesture()
        point = make_hand(index=True)
        previous_pose = make_hand(index=True, thumb="sideways")
        self.assertEqual(
            [interact.process(point, timestamp=i / 30).action for i in range(4)][-1],
            "interact",
        )
        for i in range(4, 7):
            interact.process(make_hand(), timestamp=i / 30)
        result = None
        for i in range(7, 11):
            result = previous.process(previous_pose, timestamp=i / 30)
        self.assertEqual(result.action, "previous_hotbar")


class ExistingGestureCompatibilityTests(unittest.TestCase):
    def test_plain_fist_still_right_clicks(self):
        gesture = BlockGesture()
        result = gesture.process(make_hand())
        self.assertTrue(result.active)
        self.assertEqual(result.action, "right_click")

    def test_existing_pinch_still_starts_and_selects(self):
        gesture = AttackGesture()
        hand = make_hand(index=True, thumb="pinch")
        first = gesture.process(hand, timestamp=0.0)
        second = gesture.process(hand, timestamp=1 / 30)
        held = gesture.process(hand, timestamp=2 / 30)
        released = gesture.process(
            make_hand(index=True, thumb="sideways"),
            timestamp=3 / 30,
        )
        self.assertFalse(first.active)
        self.assertTrue(second.active)
        self.assertEqual(second.action, "left_down")
        self.assertEqual(held.action, "move_cursor")
        self.assertTrue(held.active)
        self.assertEqual(released.action, "left_up")
        self.assertFalse(released.active)

    def test_pinch_edges_hold_and_release_left_button_once(self):
        gesture = AttackGesture()
        controller = Mock()
        hand = make_hand(index=True, thumb="pinch")
        results = [
            gesture.process(hand, timestamp=i / 30)
            for i in range(12)
        ]
        for result in results:
            apply_pinch_button_action(controller, result.action)
        released = gesture.process(
            make_hand(index=True, thumb="sideways"),
            timestamp=12 / 30,
        )
        apply_pinch_button_action(controller, released.action)
        self.assertEqual(
            controller.set_mouse_button.call_args_list,
            [
                unittest.mock.call("left", True),
                unittest.mock.call("left", False),
            ],
        )

    def test_missing_hand_releases_an_active_pinch(self):
        gesture = AttackGesture()
        controller = Mock()
        hand = make_hand(index=True, thumb="pinch")
        gesture.process(hand, timestamp=0.0)
        active = gesture.process(hand, timestamp=1 / 30)
        apply_pinch_button_action(controller, active.action)

        missing = gesture.process(None, timestamp=2 / 30)
        apply_pinch_button_action(controller, missing.action)
        self.assertEqual(missing.action, "left_up")
        self.assertEqual(
            controller.set_mouse_button.call_args_list,
            [
                unittest.mock.call("left", True),
                unittest.mock.call("left", False),
            ],
        )

    def test_prayer_pose_inventory_toggle_still_works(self):
        gesture = InventoryToggleGesture()
        hands = {"Left": make_open_hand(), "Right": make_open_hand(0.08)}
        results = [gesture.process(hands=hands) for _ in range(4)]
        self.assertTrue(results[-1].active)
        self.assertEqual(results[-1].action, "toggle_inventory")

    def test_hotbar_scroll_sends_one_step_in_requested_direction(self):
        controller = MinecraftController.__new__(MinecraftController)
        controller._mouse = Mock()
        controller.scroll_hotbar(1)
        controller.scroll_hotbar(-1)
        self.assertEqual(
            controller._mouse.scroll.call_args_list,
            [unittest.mock.call(0, 1), unittest.mock.call(0, -1)],
        )
        with self.assertRaises(ValueError):
            controller.scroll_hotbar(0)

    def test_inventory_cursor_step_uses_configured_slot_pitch(self):
        controller = MinecraftController.__new__(MinecraftController)
        controller._mouse = Mock()
        controller.inventory_slot_pitch = 38
        controller.move_inventory_cursor(1)
        controller.move_inventory_cursor(-1)
        self.assertEqual(
            controller._mouse.move.call_args_list,
            [unittest.mock.call(38, 0), unittest.mock.call(-38, 0)],
        )

    def test_shift_click_releases_modifier_even_on_mouse_error(self):
        controller = MinecraftController.__new__(MinecraftController)
        controller._key_lock = threading.Lock()
        controller._held_keys = set()
        controller._keyboard = Mock()
        controller.set_mouse_button = Mock(side_effect=RuntimeError("input error"))
        with self.assertRaises(RuntimeError):
            controller.click("left", shift=True)
        self.assertEqual(controller._keyboard.press.call_args.args[0], Key.shift)
        self.assertEqual(controller._keyboard.release.call_args.args[0], Key.shift)

    @staticmethod
    def make_button_controller(send_results=(1, 1, 1, 1)):
        controller = MinecraftController.__new__(MinecraftController)
        controller._lock = threading.Lock()
        controller._mouse_button_lock = threading.Lock()
        controller._held_mouse_buttons = set()
        controller._enabled = True
        controller.last_error = None
        controller.user32 = Mock()
        captured_flags = []
        result_iterator = iter(send_results)

        def capture_input(_count, event_pointer, _event_size):
            event = ctypes.cast(event_pointer, ctypes.POINTER(INPUT)).contents
            captured_flags.append(event.mi.dwFlags)
            return next(result_iterator)

        controller._captured_mouse_flags = captured_flags
        controller.user32.SendInput.side_effect = capture_input
        return controller

    @staticmethod
    def sent_flags(controller):
        return list(controller._captured_mouse_flags)

    def test_button_state_sends_one_down_and_one_up(self):
        controller = self.make_button_controller()
        self.assertTrue(controller.set_mouse_button("left", True))
        self.assertFalse(controller.set_mouse_button("left", True))
        self.assertEqual(controller.held_mouse_buttons, frozenset({"left"}))
        self.assertTrue(controller.set_mouse_button("left", False))
        self.assertFalse(controller.set_mouse_button("left", False))
        self.assertEqual(
            self.sent_flags(controller),
            [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP],
        )

    def test_cursor_movement_does_not_release_held_drag_button(self):
        controller = self.make_button_controller()
        controller._fractional_x = 0.0
        controller._fractional_y = 0.0
        controller.gain_x = 100.0
        controller.gain_y = 100.0
        self.assertTrue(controller.set_mouse_button("left", True))
        controller._send_relative_movement(0.5, 0.25, 0.1)
        self.assertEqual(controller.held_mouse_buttons, frozenset({"left"}))
        controller.set_mouse_button("left", False)
        self.assertEqual(
            self.sent_flags(controller),
            [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTUP],
        )

    def test_release_all_buttons_releases_left_and_right(self):
        controller = self.make_button_controller()
        controller.set_mouse_button("left", True)
        controller.set_mouse_button("right", True)
        controller.release_all_buttons()
        self.assertEqual(controller.held_mouse_buttons, frozenset())
        self.assertEqual(
            self.sent_flags(controller),
            [
                MOUSEEVENTF_LEFTDOWN,
                MOUSEEVENTF_RIGHTDOWN,
                MOUSEEVENTF_LEFTUP,
                MOUSEEVENTF_RIGHTUP,
            ],
        )

    def test_disabling_controller_releases_held_buttons(self):
        controller = self.make_button_controller()
        controller._lock = threading.Lock()
        controller._enabled = True
        controller._vx = 0.0
        controller._vy = 0.0
        controller.set_mouse_button("left", True)
        controller.set_enabled(False)
        self.assertEqual(controller.held_mouse_buttons, frozenset())
        self.assertEqual(
            self.sent_flags(controller),
            [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP],
        )

    def test_shutdown_releases_held_mouse_buttons(self):
        controller = self.make_button_controller()
        controller._key_lock = threading.Lock()
        controller._held_keys = set()
        controller._keyboard = Mock()
        controller._tap_timers = {}
        controller._combo_timers = {}
        controller._stop_event = Mock()
        controller._thread = Mock()
        controller.set_enabled = Mock()
        controller.set_mouse_button("left", True)

        controller.close()

        self.assertEqual(controller.held_mouse_buttons, frozenset())
        self.assertEqual(
            self.sent_flags(controller),
            [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP],
        )
        controller._stop_event.set.assert_called_once()
        controller._thread.join.assert_called_once_with(timeout=1.0)

    def test_right_click_still_sends_right_down_and_up(self):
        controller = self.make_button_controller()
        controller.click("right")
        self.assertEqual(
            self.sent_flags(controller),
            [MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP],
        )

    def test_combo_keys_are_released_by_cleanup(self):
        controller = MinecraftController.__new__(MinecraftController)
        controller._key_lock = threading.Lock()
        controller._held_keys = set()
        controller._tap_timers = {}
        controller._combo_timers = {}
        controller._keyboard = Mock()
        controller.tap_combo(("ctrl", "q"), hold_seconds=60)
        controller.release_all_keys()
        self.assertEqual(controller._keyboard.press.call_args_list, [
            unittest.mock.call(Key.ctrl_l), unittest.mock.call("q")
        ])
        self.assertEqual(controller._keyboard.release.call_args_list, [
            unittest.mock.call("q"), unittest.mock.call(Key.ctrl_l)
        ])

    def test_action_dispatch_depends_on_inventory_mode(self):
        controller = Mock()
        self.assertEqual(dispatch_right_action(controller, "interact", False), "RIGHT CLICK")
        controller.click.assert_called_once_with("right")

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "interact", True), "QUICK MOVE")
        controller.click.assert_called_once_with("left", shift=True)

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "next_hotbar", False), "NEXT HOTBAR SLOT")
        controller.scroll_hotbar.assert_called_once_with(1)

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "previous_hotbar", False), "PREVIOUS HOTBAR SLOT")
        controller.scroll_hotbar.assert_called_once_with(-1)

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "drop_item", False), "DROP ONE")
        controller.tap_key.assert_called_once_with("q")

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "next_hotbar", True), "NEXT GUI SLOT")
        controller.move_inventory_cursor.assert_called_once_with(1)

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "previous_hotbar", True), None)
        controller.assert_not_called()

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "drop_item", True), "DROP ONE")
        controller.tap_key.assert_called_once_with("q")

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "drop_stack", True), "DROP STACK")
        controller.tap_combo.assert_called_once_with(("ctrl", "q"))

        controller.reset_mock()
        self.assertEqual(dispatch_right_action(controller, "previous_hotbar", True), None)
        controller.assert_not_called()


if __name__ == "__main__":
    unittest.main()
