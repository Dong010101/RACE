from dataclasses import dataclass

import numpy as np

from race.path import JointPath
from race.types import Command, finite_array


class TimedTrajectory:
    """Exact piecewise-constant path acceleration; never extrapolates in time."""

    def __init__(self, path: JointPath, gridpoints, speeds):
        self.path = path
        self.grid = finite_array(gridpoints, "gridpoints", 1)
        self.speeds = finite_array(speeds, "speeds", 1)
        if self.grid.shape != self.speeds.shape or len(self.grid) < 2:
            raise ValueError("Grid and speed shapes differ")
        ds = np.diff(self.grid)
        sums = self.speeds[:-1] + self.speeds[1:]
        if np.any(ds <= 0) or np.any(self.speeds < 0) or np.any(sums <= 0):
            raise ValueError("Path must make forward progress on each segment")
        self.accelerations = np.diff(self.speeds**2) / (2 * ds)
        self.times = np.r_[0.0, np.cumsum(2 * ds / sums)]

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    def path_state(self, time):
        values = np.asarray(time, dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Time must be finite and nonnegative")
        values = np.minimum(values, self.duration)
        indices = np.clip(np.searchsorted(self.times, values, side="right") - 1, 0, len(self.accelerations) - 1)
        dt = values - self.times[indices]
        u = self.accelerations[indices]
        speed = np.maximum(0, self.speeds[indices] + u * dt)
        s = self.grid[indices] + self.speeds[indices] * dt + 0.5 * u * dt**2
        return np.clip(s, self.grid[0], self.grid[-1]), speed, u

    def __call__(self, time, order=0):
        s, speed, acceleration = self.path_state(time)
        if order == 0:
            return self.path(s)
        if order == 1:
            return self.path(s, 1) * np.asarray(speed)[..., None]
        if order == 2:
            return self.path(s, 2) * np.asarray(speed)[..., None] ** 2 + self.path(s, 1) * np.asarray(acceleration)[..., None]
        raise ValueError("Only derivative orders 0, 1, 2 are supported")

    def time_at_s(self, positions):
        positions = np.asarray(positions, dtype=float)
        if not np.isfinite(positions).all() or np.any(positions < self.grid[0]) or np.any(positions > self.grid[-1]):
            raise ValueError("Path position outside trajectory")
        index = np.clip(np.searchsorted(self.grid, positions, side="right") - 1, 0, len(self.accelerations) - 1)
        ds = positions - self.grid[index]
        v0 = self.speeds[index]
        v1 = np.sqrt(np.maximum(0, v0**2 + 2 * self.accelerations[index] * ds))
        # Stable quadratic root, including acceleration from zero speed.
        dt = np.divide(2 * ds, v0 + v1, out=np.zeros_like(ds), where=(v0 + v1) > 0)
        return self.times[index] + dt


@dataclass
class Plan:
    waypoints: np.ndarray
    gripper: np.ndarray | None
    policy_hz: float
    selected_index: int
    curvature_costs: np.ndarray
    trajectory: TimedTrajectory | None
    controllable_sets: np.ndarray | None
    reason: str
    validation: dict

    @property
    def is_retimed(self) -> bool:
        return self.trajectory is not None

    @property
    def waypoint_times(self) -> np.ndarray:
        if self.trajectory is None:
            # Fallback only commits the next waypoint, then retries from measured state.
            return np.array([1 / self.policy_hz])
        return self.trajectory.time_at_s(self.trajectory.path.ss_waypoints[1:])

    @property
    def duration(self) -> float:
        return float(self.waypoint_times[-1])

    def sample(self, time: float) -> Command:
        if not np.isfinite(time) or time < 0:
            raise ValueError("Time must be finite and nonnegative")
        if self.trajectory is None:
            # PD position target, not a dynamically feasible trajectory certificate.
            q = self.waypoints[0].copy()
            qd = qdd = np.zeros_like(q)
            index = 0
        else:
            time = min(time, self.duration)
            q, qd, qdd = [self.trajectory(time, order) for order in (0, 1, 2)]
            index = min(np.searchsorted(self.waypoint_times, time, side="right"), len(self.waypoints) - 1)
        grip = None if self.gripper is None else self.gripper[index].copy()
        return Command(q, qd, qdd, grip)

    def sample_times(self, controller_hz: float) -> np.ndarray:
        if not np.isfinite(controller_hz) or controller_hz <= 0:
            raise ValueError("controller_hz must be finite and positive")
        times = np.arange(0.0, self.duration, 1 / controller_hz)
        return np.r_[times, self.duration]
