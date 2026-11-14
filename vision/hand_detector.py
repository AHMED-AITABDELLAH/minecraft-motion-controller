import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


BLACK = (20, 20, 25)
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)
YELLOW = (0, 255, 255)
ORANGE = (0, 140, 255)

HAND_CONNECTIONS = [
    (0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
]

FINGERTIPS = {4, 8, 12, 16, 20}


class HandDetector:
    def __init__(self, model_path):
        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand model not found: {model_path}"
            )

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.landmarker = (
            vision.HandLandmarker.create_from_options(options)
        )

        self.start_time = time.monotonic()
        self.last_timestamp_ms = -1

    def detect(self, frame_bgr):
        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb,
        )

        timestamp_ms = int(
            (time.monotonic() - self.start_time) * 1000
        )

        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1,
        )

        self.last_timestamp_ms = timestamp_ms

        return self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

    @staticmethod
    def get_handedness(result, hand_index=0):
        if hand_index >= len(result.handedness):
            return None

        categories = result.handedness[hand_index]

        if not categories:
            return None

        label = categories[0].category_name

        # Correct the left/right labels for our mirrored input.
        if label == "Left":
            return "Right"
        elif label == "Right":
            return "Left"

        return label
    def draw_landmarks(self, frame, result):
        height, width = frame.shape[:2]

        for hand_index, hand in enumerate(result.hand_landmarks):
            points = []

            for landmark in hand:
                x = max(
                    0,
                    min(width - 1, int(landmark.x * width)),
                )
                y = max(
                    0,
                    min(height - 1, int(landmark.y * height)),
                )

                points.append((x, y))

            for start, end in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    BLACK,
                    6,
                    cv2.LINE_AA,
                )

            for start, end in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    CYAN,
                    3,
                    cv2.LINE_AA,
                )

            for index, (x, y) in enumerate(points):
                cv2.circle(
                    frame,
                    (x, y),
                    8,
                    BLACK,
                    -1,
                    cv2.LINE_AA,
                )

                if index in FINGERTIPS:
                    color = YELLOW
                elif index == 0:
                    color = ORANGE
                else:
                    color = MAGENTA

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    color,
                    -1,
                    cv2.LINE_AA,
                )

            handedness = self.get_handedness(
                result,
                hand_index,
            )

            label = handedness or "Unknown"

            cv2.putText(
                frame,
                label,
                (points[0][0] + 12, points[0][1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                YELLOW,
                2,
                cv2.LINE_AA,
            )

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
