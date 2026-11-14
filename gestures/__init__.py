"""Modular gesture detection and intent catalog."""

from .catalog import DEFAULT_CATALOG, GestureCatalog, create_default_catalog
from .common.gesture_base import Gesture, GestureResult

__all__ = ["DEFAULT_CATALOG", "GestureCatalog", "Gesture", "GestureResult", "create_default_catalog"]
