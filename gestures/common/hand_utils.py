
"""Small calculations shared by gesture implementations."""

import math


PALM_INDICES = (0, 5, 9, 13, 17)

FINGER_TIP_PIP_PAIRS = (
    (8, 6),    # Index
    (12, 10),  # Middle
    (16, 14),  # Ring
    (20, 18),  # Pinky
)


def palm_center(landmarks):
    """Return the normalized (x, y) center of the palm landmarks."""
    x = sum(landmarks[i].x for i in PALM_INDICES) / len(PALM_INDICES)
    y = sum(landmarks[i].y for i in PALM_INDICES) / len(PALM_INDICES)

    return x, y


def finger_extension_states(landmarks):
    """
    Return extension booleans ordered:
    index, middle, ring, pinky.
    """
    wrist = landmarks[0]
    states = []

    for tip_index, pip_index in FINGER_TIP_PIP_PAIRS:
        tip = landmarks[tip_index]
        pip = landmarks[pip_index]

        tip_distance = math.hypot(
            tip.x - wrist.x,
            tip.y - wrist.y,
        )

        pip_distance = math.hypot(
            pip.x - wrist.x,
            pip.y - wrist.y,
        )

        states.append(tip_distance > pip_distance * 1.12)

    return tuple(states)


def is_open_hand(landmarks):
    """Return True when at least three of four fingers are extended."""
    return sum(finger_extension_states(landmarks)) >= 3


def is_closed_fist(landmarks):
    """Return True when at most one of four fingers is extended."""
    return sum(finger_extension_states(landmarks)) <= 1


def fingers_point_up(landmarks):
    """Allow a little hand tilt while requiring extended fingers to point up."""
    tip_y = sum(
        landmarks[i].y for i in (8, 12, 16, 20)
    ) / 4

    pip_y = sum(
        landmarks[i].y for i in (6, 10, 14, 18)
    ) / 4

    return tip_y < pip_y - 0.015


def thumb_index_distance(landmarks):
    """Return the normalized distance between thumb and index fingertips."""
    thumb = landmarks[4]
    index = landmarks[8]

    return math.hypot(
        thumb.x - index.x,
        thumb.y - index.y,
    )
