from gestures.common.gesture_base import Gesture, GestureResult


class InteractGesture(Gesture):
    name = "Interact (placeholder)"
    identifier = "right.interact"
    supported_hand = "Right"

    def process(self, landmarks, **context):
        return GestureResult(self.identifier, False)
