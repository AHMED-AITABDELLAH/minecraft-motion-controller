
from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import is_closed_fist


class FistGesture(Gesture):
    name = "Fist"
    identifier = "left.fist"
    supported_hand = "Left"

    def process(self, landmarks, **context):
        # A single extended finger is allowed for index jump and pinky sneak.
        active = bool(landmarks) and is_closed_fist(landmarks)

        self.activate() if active else self.deactivate()

        return GestureResult(
            self.identifier,
            active,
            "hold_forward" if active else None,
        )
