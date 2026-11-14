
"""One-shot jump intent from a stable index-point pose."""

from gestures.common.gesture_base import Gesture, GestureResult
from gestures.common.hand_utils import finger_extension_states


class JumpGesture(Gesture):
    name = "Index-point jump"
    identifier = "left.jump"
    supported_hand = "Left"

    activate_frames = 3
    release_frames = 3

    def __init__(self):
        super().__init__()
        self._active_pose = False
        self._candidate_frames = 0
        self._release_frames = 0

    def process(self, landmarks, **context):
        # Get the four finger states.
        extended = (
            finger_extension_states(landmarks)
            if landmarks
            else ()
        )

        # Accept one extra finger classified as extended to tolerate curled-finger
        # landmark noise, while still excluding an open palm.
        index_extended = bool(extended) and extended[0]
        other_extended = sum(extended[1:]) if extended else 0
        pose = index_extended and other_extended <= 1

        jump_now = False

        if pose:
            self._candidate_frames = min(
                self._candidate_frames + 1,
                self.activate_frames,
            )
            self._release_frames = 0

            # Trigger jump only once when the pose becomes active.
            if (
                not self._active_pose
                and self._candidate_frames >= self.activate_frames
            ):
                self._active_pose = True
                jump_now = True

        else:
            self._candidate_frames = 0

            if self._active_pose:
                self._release_frames += 1

                if self._release_frames >= self.release_frames:
                    self._active_pose = False
                    self._release_frames = 0

        if self._active_pose:
            self.activate()
        else:
            self.deactivate()

        return GestureResult(
            self.identifier,
            self._active_pose,
            "jump" if jump_now else None,
            {
                "index_extended": index_extended,
                "other_extended": other_extended,
                "pose_candidate": pose,
                "candidate_frames": self._candidate_frames,
            },
        )

    def reset(self):
        super().reset()

        self._active_pose = False
        self._candidate_frames = 0
        self._release_frames = 0
