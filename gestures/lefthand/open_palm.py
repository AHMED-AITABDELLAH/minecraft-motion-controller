from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import is_open_hand


class OpenPalmGesture(Gesture):
    name = "Open palm"
    identifier = "left.open_palm"
    supported_hand = "Left"

    def process(self, landmarks, **context):
        active = bool(landmarks) and is_open_hand(landmarks)
        self.activate() if active else self.deactivate()
        return GestureResult(self.identifier, active, "enable_camera_movement" if active else None)
