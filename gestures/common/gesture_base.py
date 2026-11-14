"""Common contract for independently developed gestures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class GestureResult:
    """A detected gesture state and optional action intent."""

    gesture_id: str
    active: bool
    action: Optional[str] = None
    data: Mapping[str, Any] = field(default_factory=dict)


class Gesture(ABC):
    """Base interface for a gesture detector and its lifecycle."""

    name = "Unnamed gesture"
    identifier = "unnamed"
    supported_hand = "Any"

    def __init__(self):
        self.is_active = False

    def activate(self):
        self.is_active = True

    def deactivate(self):
        self.is_active = False

    @abstractmethod
    def process(self, landmarks, **context) -> GestureResult:
        """Process one hand's landmarks and return gesture intent."""

    def reset(self):
        """Clear temporal state when tracking is interrupted."""
        self.deactivate()
