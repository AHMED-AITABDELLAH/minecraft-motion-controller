from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import is_closed_fist


class BlockGesture(Gesture):
    """A newly closed right fist requests a right-click/place action."""

    name = "Right-click / place block"
    identifier = "right.block_place"
    supported_hand = "Right"

    def __init__(self):
        super().__init__()
        self._was_fist = False

    def process(self, landmarks, **context):
        fist = bool(landmarks) and is_closed_fist(landmarks)
        clicked = fist and not self._was_fist
        self._was_fist = fist
        self.activate() if fist else self.deactivate()
        return GestureResult(
            self.identifier,
            fist,
            "right_click" if clicked else None,
        )

    def reset(self):
        super().reset()
        self._was_fist = False
