"""Hold-to-sneak intent from a pinky-up fist."""

from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import finger_extension_states


class SneakGesture(Gesture):
    name = "Pinky-up sneak"
    identifier = "left.sneak"
    supported_hand = "Left"
    activate_frames = 2
    release_frames = 2

    def __init__(self):
        super().__init__()
        self._candidate_frames = 0
        self._release_frames = 0

    def process(self, landmarks, **context):
        extended = finger_extension_states(landmarks) if landmarks else ()
        pose = bool(extended) and extended[3] and not any(extended[:3])

        if self.is_active:
            self._release_frames = 0 if pose else self._release_frames + 1
            if self._release_frames >= self.release_frames:
                self.deactivate()
                self._release_frames = 0
        else:
            self._candidate_frames = self._candidate_frames + 1 if pose else 0
            if self._candidate_frames >= self.activate_frames:
                self.activate()
                self._candidate_frames = 0

        return GestureResult(
            self.identifier,
            self.is_active,
            "hold_sneak" if self.is_active else None,
        )

    def reset(self):
        super().reset()
        self._candidate_frames = 0
        self._release_frames = 0
