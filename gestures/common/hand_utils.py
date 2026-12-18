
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


def index_points_up(landmarks):
    """Require the index fingertip to rise mostly vertically from its PIP joint."""
    pip = landmarks[6]
    tip = landmarks[8]
    dx = tip.x - pip.x
    dy = tip.y - pip.y
    return dy <= -0.035 and abs(dx) <= abs(dy) * 0.75


def palm_width(landmarks):
    """Return the distance between the index and pinky MCP landmarks."""
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]
    return math.hypot(
        index_mcp.x - pinky_mcp.x,
        index_mcp.y - pinky_mcp.y,
    )


def thumb_direction(landmarks):
    """Describe thumb extension in a palm-relative coordinate frame.

    ``sideways`` is independent of which side the mirrored hand appears on.
    ``down`` means the thumb points back toward the wrist, opposite the
    wrist-to-middle-MCP axis. Both directions require the tip to be clearly
    outside the palm so an ordinary tucked thumb is not classified.
    """
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    thumb_mcp = landmarks[2]
    thumb_tip = landmarks[4]

    forward_x = middle_mcp.x - wrist.x
    forward_y = middle_mcp.y - wrist.y
    forward_length = math.hypot(forward_x, forward_y)
    width = palm_width(landmarks)
    if forward_length <= 1e-6 or width <= 1e-6:
        return {"extended": False, "sideways": False, "down": False}

    forward_x /= forward_length
    forward_y /= forward_length
    side_x, side_y = -forward_y, forward_x

    thumb_x = thumb_tip.x - thumb_mcp.x
    thumb_y = thumb_tip.y - thumb_mcp.y
    thumb_length = math.hypot(thumb_x, thumb_y)
    center_x, center_y = palm_center(landmarks)
    radial_distance = math.hypot(thumb_tip.x - center_x, thumb_tip.y - center_y)

    # Relative to palm width so the rule behaves across image resolutions.
    extended = radial_distance >= 0.58 * width and thumb_length >= 0.28 * width
    if thumb_length <= 1e-6:
        return {"extended": extended, "sideways": False, "down": False}

    forward_projection = (thumb_x * forward_x) + (thumb_y * forward_y)
    side_projection = (thumb_x * side_x) + (thumb_y * side_y)
    sideways = (
        extended
        and abs(side_projection) >= max(0.75 * abs(forward_projection), 0.22 * width)
    )
    down = (
        extended
        and forward_projection <= -max(0.55 * thumb_length, 0.12 * width)
        and thumb_y >= 0.50 * abs(thumb_x)
    )

    return {"extended": extended, "sideways": sideways, "down": down}
