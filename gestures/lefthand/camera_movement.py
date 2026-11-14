import time

from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import palm_center
from tracking.palm_tracker import PalmTracker


class CameraMovementGesture(Gesture):
    name = "Camera movement"
    identifier = "left.camera_movement"
    supported_hand = "Left"

    def __init__(self, tracker=None):
        super().__init__()
        self.tracker = tracker or PalmTracker()

    def process(self, landmarks, *, timestamp=None, **context):
        if not landmarks:
            self.reset()
            return GestureResult(self.identifier, False, "stop_camera_movement", {"vx": 0.0, "vy": 0.0})
        self.activate()
        x, y = palm_center(landmarks)
        vx, vy = self.tracker.update(x, y, time.monotonic() if timestamp is None else timestamp)
        return GestureResult(self.identifier, True, "camera_velocity", {"vx": vx, "vy": vy})

    def reset(self):
        super().reset()
        self.tracker.reset()
