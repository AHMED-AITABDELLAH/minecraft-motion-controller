"""Central registration and lookup for available gestures."""

from gestures.lefthand import (
    CameraMovementGesture, FistGesture, JumpGesture, OpenPalmGesture, SneakGesture,
)
from gestures.righthand import (
    AttackGesture, BlockGesture, DropItemGesture, InteractGesture,
    NextHotbarGesture, PreviousHotbarGesture,
)
from gestures.common.inventory_toggle import InventoryToggleGesture


class GestureCatalog:
    def __init__(self, gestures=()):
        self._by_id = {}
        for gesture in gestures:
            self.register(gesture)

    def register(self, gesture):
        if not gesture.identifier or gesture.identifier in self._by_id:
            raise ValueError(f"Gesture identifier must be unique: {gesture.identifier!r}")
        self._by_id[gesture.identifier] = gesture
        return gesture

    def get(self, identifier, hand=None):
        gesture = self._by_id[identifier]
        if hand is not None and gesture.supported_hand not in (hand, "Any"):
            raise KeyError(f"Gesture {identifier!r} does not support hand {hand!r}")
        return gesture

    def for_hand(self, hand, include_shared=False):
        supported = (hand, "Any") if include_shared else (hand,)
        return tuple(g for g in self._by_id.values() if g.supported_hand in supported)

    def __iter__(self):
        return iter(self._by_id.values())


def create_default_catalog():
    return GestureCatalog((
        CameraMovementGesture(), OpenPalmGesture(), FistGesture(),
        JumpGesture(), SneakGesture(),
        AttackGesture(), InteractGesture(), BlockGesture(),
        NextHotbarGesture(), DropItemGesture(), PreviousHotbarGesture(),
        InventoryToggleGesture(),
    ))


DEFAULT_CATALOG = create_default_catalog()
