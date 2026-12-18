import time

from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import thumb_index_distance
from tracking.palm_tracker import PalmTracker


class AttackGesture(Gesture):
    """Inventory cursor motion and click intent from a stable pinch."""

    name = "Pinch cursor and select"
    identifier = "right.pinch_select"
    supported_hand = "Right"
    pinch_start_threshold = 0.045
    pinch_release_threshold = 0.075
    pinch_start_frames = 2

    def __init__(self):
        super().__init__()
        self._was_pinching = False
        self._pinch_candidate_frames = 0
        self.tracker = PalmTracker(dead_zone=0.025, max_velocity=1.5)

    def process(self, landmarks, **context):
        was_pinching = self._was_pinching
        distance = thumb_index_distance(landmarks) if landmarks else float("inf")
        if self._was_pinching:
            pinching = distance <= self.pinch_release_threshold
            self._pinch_candidate_frames = 0
        else:
            self._pinch_candidate_frames = (
                self._pinch_candidate_frames + 1
                if distance <= self.pinch_start_threshold else 0
            )
            pinching = self._pinch_candidate_frames >= self.pinch_start_frames
            if pinching:
                self._pinch_candidate_frames = 0

        action = None
        if pinching and not was_pinching:
            action = "left_down"
        elif was_pinching and not pinching:
            action = "left_up"

        self._was_pinching = pinching
        self.activate() if pinching else self.deactivate()
        if pinching:
            x = (landmarks[4].x + landmarks[8].x) / 2.0
            y = (landmarks[4].y + landmarks[8].y) / 2.0
            vx, vy = self.tracker.update(x, y, context.get("timestamp", time.monotonic()))
            return GestureResult(
                self.identifier,
                True,
                action or "move_cursor",
                {
                    "vx": vx,
                    "vy": vy,
                    "pinch_candidate": True,
                    "pinch_distance": distance,
                },
            )
        self.tracker.reset()
        return GestureResult(
            self.identifier,
            False,
            action,
            data={
                "pinch_candidate": distance <= self.pinch_start_threshold,
                "pinch_distance": distance,
            },
        )

    def reset(self):
        super().reset()
        self._was_pinching = False
        self._pinch_candidate_frames = 0
        self.tracker.reset()
