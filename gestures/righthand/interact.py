from gestures.common.hand_utils import (
    finger_extension_states,
    index_points_up,
    thumb_direction,
    thumb_index_distance,
)
from gestures.righthand.stable_action import StableActionGesture


class InteractGesture(StableActionGesture):
    """Index point with remaining fingers folded: right-click interaction."""

    name = "Index-up interact"
    identifier = "right.interact"
    supported_hand = "Right"
    action_name = "interact"
    max_pinch_distance = 0.075

    def matches(self, landmarks):
        index, middle, ring, pinky = finger_extension_states(landmarks)
        thumb = thumb_direction(landmarks)
        # A clearly extended side thumb belongs to previous-slot selection.
        return (
            index and index_points_up(landmarks)
            and not middle and not ring and not pinky
            and not thumb["sideways"]
            and thumb_index_distance(landmarks) > self.max_pinch_distance
        )
