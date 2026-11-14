import math


class OneEuroFilter:
    """
    Adaptive position filter.

    Slow movement:
        More smoothing to reduce jitter.

    Fast movement:
        Less smoothing to reduce delay.
    """

    def __init__(
        self,
        min_cutoff=1.0,
        beta=2.0,
        derivative_cutoff=1.0,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff

        self.initialized = False
        self.previous_raw = None
        self.filtered_value = None
        self.filtered_derivative = 0.0

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)

        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.initialized = False
        self.previous_raw = None
        self.filtered_value = None
        self.filtered_derivative = 0.0

    def update(self, value, dt):
        if dt <= 0:
            return value

        # The first measurement initializes the filter.
        if not self.initialized:
            self.initialized = True
            self.previous_raw = value
            self.filtered_value = value
            self.filtered_derivative = 0.0

            return value

        # Estimate velocity from the raw position.
        derivative = (
            value - self.previous_raw
        ) / dt

        # Smooth the derivative.
        derivative_alpha = self.alpha(
            self.derivative_cutoff,
            dt,
        )

        self.filtered_derivative += (
            derivative_alpha
            * (
                derivative
                - self.filtered_derivative
            )
        )

        # Increase responsiveness when movement becomes faster.
        cutoff = (
            self.min_cutoff
            + self.beta * abs(self.filtered_derivative)
        )

        value_alpha = self.alpha(cutoff, dt)

        # Smooth the position.
        self.filtered_value += (
            value_alpha
            * (
                value
                - self.filtered_value
            )
        )

        self.previous_raw = value

        return self.filtered_value


class PalmTracker:
    def __init__(
        self,
        dead_zone=0.08,
        max_velocity=2.5,
        max_time_gap=0.25,
    ):
        self.x_filter = OneEuroFilter(
            min_cutoff=1.5,
            beta=3.0,
            derivative_cutoff=1.0,
        )

        self.y_filter = OneEuroFilter(
            min_cutoff=1.5,
            beta=3.0,
            derivative_cutoff=1.0,
        )

        self.dead_zone = dead_zone
        self.max_velocity = max_velocity
        self.max_time_gap = max_time_gap

        self.previous_time = None
        self.previous_x = None
        self.previous_y = None

    def update(self, x, y, timestamp):
        # Establish a baseline for the first detected position.
        if self.previous_time is None:
            self.x_filter.reset()
            self.y_filter.reset()

            filtered_x = self.x_filter.update(
                x,
                1.0 / 30.0,
            )

            filtered_y = self.y_filter.update(
                y,
                1.0 / 30.0,
            )

            self.previous_x = filtered_x
            self.previous_y = filtered_y
            self.previous_time = timestamp

            return 0.0, 0.0

        dt = timestamp - self.previous_time

        # Don't estimate movement across invalid timestamps
        # or long interruptions in detection.
        if dt <= 0 or dt > self.max_time_gap:
            self.reset()
            return 0.0, 0.0

        # Filter both palm coordinates.
        filtered_x = self.x_filter.update(x, dt)
        filtered_y = self.y_filter.update(y, dt)

        # Calculate velocity in normalized screen units per second.
        vx = (
            filtered_x - self.previous_x
        ) / dt

        vy = (
            filtered_y - self.previous_y
        ) / dt

        # Remember this filtered position for the next frame.
        self.previous_x = filtered_x
        self.previous_y = filtered_y
        self.previous_time = timestamp

        # Suppress tiny movements caused by tracking noise.
        if abs(vx) < self.dead_zone:
            vx = 0.0

        if abs(vy) < self.dead_zone:
            vy = 0.0

        # Protect against extreme tracking jumps.
        vx = max(
            -self.max_velocity,
            min(self.max_velocity, vx),
        )

        vy = max(
            -self.max_velocity,
            min(self.max_velocity, vy),
        )

        return vx, vy

    def reset(self):
        self.x_filter.reset()
        self.y_filter.reset()

        self.previous_time = None
        self.previous_x = None
        self.previous_y = None