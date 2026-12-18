"""Separated thumb plus index select the previous hotbar slot."""

from gestures.common.hand_utils import (
    finger_extension_states,
    index_points_up,
    palm_width,
    thumb_direction,
    thumb_index_distance,
)
from gestures.righthand.stable_action import StableActionGesture


class PreviousHotbarGesture(StableActionGesture):
    name = "Thumb and index: previous hotbar slot"
    identifier = "right.previous_hotbar"
    action_name = "previous_hotbar"
    min_separation = 0.10
    min_palm_width_ratio = 0.50

    def matches(self, landmarks):
        index, middle, ring, pinky = finger_extension_states(landmarks)
        thumb = thumb_direction(landmarks)
        separation = thumb_index_distance(landmarks)
        clearly_separated = separation >= max(
            self.min_separation,
            palm_width(landmarks) * self.min_palm_width_ratio,
        )
        return (
            index and index_points_up(landmarks)
            and not middle and not ring and not pinky
            and thumb["sideways"] and clearly_separated
        )
