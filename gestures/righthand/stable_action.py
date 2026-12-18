"""Shared debounce, one-shot, cooldown, and release behavior for right actions."""

import time

from gestures.common.gesture_base import Gesture, GestureResult


class StableActionGesture(Gesture):
    """A pose that emits its action once after several consecutive frames."""

    supported_hand = "Right"
    action_name: str
    activate_frames = 4
    release_frames = 3
    cooldown_seconds = 0.35
    hold_action_name = None
    hold_action_seconds = None

    def __init__(self):
        super().__init__()
        self._candidate_frames = 0
        self._release_frames = 0
        self._cooldown_until = 0.0
        self._activated_at = None
        self._action_fired = False

    def matches(self, landmarks):
        raise NotImplementedError

    def process(self, landmarks, *, timestamp=None, **context):
        now = time.monotonic() if timestamp is None else timestamp
        if not landmarks:
            # Losing tracking clears pose history, but a brief occlusion must
            # not bypass the action cooldown.
            self.reset(preserve_cooldown=True)
            return GestureResult(self.identifier, False, data={"candidate": False})

        candidate = self.matches(landmarks)
        action = None
        released = False

        if self.is_active:
            if candidate:
                self._release_frames = 0
                if (
                    self.hold_action_name is not None
                    and self.hold_action_seconds is not None
                    and self._activated_at is not None
                    and not self._action_fired
                    and now - self._activated_at >= self.hold_action_seconds
                ):
                    action = self.hold_action_name
                    self._action_fired = True
                    self._cooldown_until = now + self.cooldown_seconds
            else:
                self._release_frames += 1
                if self._release_frames >= self.release_frames:
                    if self.hold_action_name is not None and not self._action_fired:
                        action = self.action_name
                        self._action_fired = True
                        self._cooldown_until = now + self.cooldown_seconds
                    self.deactivate()
                    self._release_frames = 0
                    self._candidate_frames = 0
                    self._activated_at = None
                    released = True
        elif candidate:
            self._candidate_frames = min(
                self._candidate_frames + 1,
                self.activate_frames,
            )
            if (
                self._candidate_frames >= self.activate_frames
                and now >= self._cooldown_until
            ):
                self.activate()
                self._release_frames = 0
                self._activated_at = now
                self._action_fired = False
                if self.hold_action_name is None:
                    self._cooldown_until = now + self.cooldown_seconds
                    action = self.action_name
                    self._action_fired = True
        else:
            self._candidate_frames = 0

        return GestureResult(
            self.identifier,
            self.is_active,
            action,
            {
                "candidate": candidate,
                "candidate_frames": self._candidate_frames,
                "activate_frames": self.activate_frames,
                "released": released,
            },
        )

    @property
    def has_candidate(self):
        return self._candidate_frames > 0

    def reset(self, *, preserve_cooldown=False):
        cooldown_until = self._cooldown_until
        super().reset()
        self._candidate_frames = 0
        self._release_frames = 0
        self._cooldown_until = cooldown_until if preserve_cooldown else 0.0
        self._activated_at = None
        self._action_fired = False
