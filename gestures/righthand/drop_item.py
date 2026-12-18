"""Thumb pointing down with the four fingers folded drops one item."""

from gestures.common.hand_utils import finger_extension_states, thumb_direction
from gestures.righthand.stable_action import StableActionGesture


class DropItemGesture(StableActionGesture):
    name = "Thumbs down: drop item"
    identifier = "right.drop_item"
    action_name = "drop_item"
    hold_action_name = "drop_stack"
    hold_action_seconds = 0.65

    def matches(self, landmarks):
        fingers = finger_extension_states(landmarks)
        thumb = thumb_direction(landmarks)
        return not any(fingers) and thumb["down"] and not thumb["sideways"]
