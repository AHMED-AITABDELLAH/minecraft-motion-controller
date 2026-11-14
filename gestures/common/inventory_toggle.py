"""Detect the two open, upright palms-together prayer gesture."""

from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import fingers_point_up, is_open_hand, palm_center


class InventoryToggleGesture(Gesture):
    name = "Prayer hands"
    identifier = "common.inventory_toggle"
    supported_hand = "Any"
    together_distance = 0.19
    activate_frames = 4
    release_frames = 5

    def __init__(self):
        super().__init__()
        self._pose_was_active = False
        self._candidate_frames = 0
        self._release_frames = 0

    def process(self, landmarks=None, *, hands=None, **context):
        hands = hands or {}
        left = hands.get("Left")
        right = hands.get("Right")
        pose_candidate = bool(
            left and right
            and is_open_hand(left)
            and is_open_hand(right)
            and fingers_point_up(left)
            and fingers_point_up(right)
            and self._hands_are_together(left, right)
        )

        toggled = False
        if not self._pose_was_active:
            self._candidate_frames = self._candidate_frames + 1 if pose_candidate else 0
            if self._candidate_frames >= self.activate_frames:
                self._pose_was_active = True
                self._release_frames = 0
                toggled = True
        elif pose_candidate:
            self._release_frames = 0
        else:
            self._release_frames += 1
            if self._release_frames >= self.release_frames:
                self._pose_was_active = False
                self._candidate_frames = 0

        self.activate() if self._pose_was_active else self.deactivate()
        return GestureResult(
            self.identifier,
            self._pose_was_active,
            "toggle_inventory" if toggled else None,
        )

    @classmethod
    def _hands_are_together(cls, left, right):
        left_x, left_y = palm_center(left)
        right_x, right_y = palm_center(right)
        return ((left_x - right_x) ** 2 + (left_y - right_y) ** 2) ** 0.5 <= cls.together_distance

    def reset(self):
        super().reset()
        self._pose_was_active = False
        self._candidate_frames = 0
        self._release_frames = 0
