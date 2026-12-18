"""Thumb extended sideways with the four fingers folded selects next slot."""

from gestures.common.hand_utils import finger_extension_states, thumb_direction
from gestures.righthand.stable_action import StableActionGesture


class NextHotbarGesture(StableActionGesture):
    name = "Thumb sideways: next hotbar slot"
    identifier = "right.next_hotbar"
    action_name = "next_hotbar"

    def matches(self, landmarks):
        fingers = finger_extension_states(landmarks)
        thumb = thumb_direction(landmarks)
        return not any(fingers) and thumb["sideways"]
