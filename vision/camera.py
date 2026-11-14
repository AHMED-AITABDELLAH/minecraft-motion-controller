
import cv2


class Camera:
    def __init__(
        self,
        camera_index=0,
        width=640,
        height=480,
        fps=30,
    ):
        # Use DirectShow on Windows for lower camera latency.
        self.capture = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW,
        )

        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                "Could not open the webcam."
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)

        # Request a minimal frame buffer.
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        success, frame = self.capture.read()

        if not success or frame is None:
            raise RuntimeError(
                "Failed to read from webcam."
            )

        return frame

    def release(self):
        if self.capture is not None:
            self.capture.release()
