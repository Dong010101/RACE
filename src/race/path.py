import numpy as np
from toppra import SplineInterpolator

from race.types import RobotState, finite_array


class JointPath(SplineInterpolator):
    """Cubic q(s), with s in demonstration seconds and q'(0) = measured qdot.

    With initial path speed sdot=1 this preserves the measured physical velocity.
    The right boundary is natural, as in the authors' supplemental interpolator.
    """

    def __init__(self, state: RobotState, waypoints, policy_hz: float):
        points = finite_array(waypoints, "waypoints", 2)
        if points.shape[1] != len(state.q):
            raise ValueError("Waypoint dimension must equal the measured joint dimension")
        if not np.isfinite(policy_hz) or policy_hz <= 0:
            raise ValueError("policy_hz must be finite and positive")
        self.policy_hz = policy_hz
        super().__init__(
            np.arange(len(points) + 1, dtype=float) / policy_hz,
            np.vstack((state.q, points)),
            bc_type=((1, state.qd), "natural"),
        )

    def mean_squared_curvature(self, horizon: int | None = None) -> float:
        """Exact integral of ||q''(s)||^2 / s_end (inverse of paper Eq. 2).

        q'' is linear on each cubic piece, so integrate its square analytically.
        Fit the full planning path first, then score only the requested prefix.
        """
        count = len(self.ss_waypoints) - 1 if horizon is None else horizon
        if type(count) is not int or not 1 <= count < len(self.ss_waypoints):
            raise ValueError("Score horizon is outside the path")
        width = np.diff(self.ss_waypoints[:count + 1])[:, None]
        a = 6.0 * self.cspl.c[0, :count]
        b = 2.0 * self.cspl.c[1, :count]
        integral = np.sum(a * a * width**3 / 3 + a * b * width**2 + b * b * width)
        return float(max(0, integral) / self.ss_waypoints[count])


def rank_paths(paths: list[JointPath], horizon: int) -> tuple[int, np.ndarray]:
    costs = np.array([path.mean_squared_curvature(min(horizon, len(path.ss_waypoints) - 1)) for path in paths])
    # Stable first-candidate tie break; a straight path has cost 0 (no division by 0).
    return int(np.argmin(costs)), costs
