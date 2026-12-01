from dataclasses import dataclass
import math

import numpy as np

from race.types import finite_array


def bounds(value, name: str) -> np.ndarray:
    """Accept symmetric positive magnitudes (D,) or signed bounds (D, 2)."""
    array = finite_array(value, name)
    if array.ndim == 1:
        if np.any(array <= 0):
            raise ValueError(f"{name} magnitudes must be positive")
        array = np.column_stack((-array, array))
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (D,) or (D, 2)")
    if np.any(array[:, 0] >= 0) or np.any(array[:, 1] <= 0):
        raise ValueError(f"{name} must have negative lower and positive upper bounds")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class JointLimits:
    velocity: np.ndarray
    torque: np.ndarray | None = None
    acceleration: np.ndarray | None = None

    def __post_init__(self):
        for name in ("velocity", "torque", "acceleration"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, bounds(value, name))
        for name in ("torque", "acceleration"):
            value = getattr(self, name)
            if value is not None and value.shape != self.velocity.shape:
                raise ValueError(f"{name} and velocity limits have different joint counts")
        if self.torque is None and self.acceleration is None:
            raise ValueError("Supply torque limits with inverse dynamics, or explicit acceleration limits")

    @property
    def dof(self) -> int:
        return len(self.velocity)


@dataclass(frozen=True)
class RACEConfig:
    policy_hz: float = 20.0
    controller_hz: float = 500.0
    planning_horizon: int = 16
    num_candidates: int = 16
    score_horizon: int = 8
    gridpoints_per_waypoint: int = 20
    terminal_speed_min: float = 0.0
    terminal_speed_max: float = 1.0
    velocity_margin: float = 1.0
    torque_margin: float = 0.9
    validation_substeps: int = 4
    validation_tolerance: float = 0.005
    max_grid_refinements: int = 2
    enable_topp: bool = True
    enable_tts: bool = True

    def __post_init__(self):
        for name in ("policy_hz", "controller_hz"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("planning_horizon", "num_candidates", "score_horizon", "gridpoints_per_waypoint", "validation_substeps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.max_grid_refinements) is not int or self.max_grid_refinements < 0:
            raise ValueError("max_grid_refinements must be a nonnegative integer")
        for name in ("velocity_margin", "torque_margin"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in (0, 1]")
        if not (math.isfinite(self.terminal_speed_max) and 0 <= self.terminal_speed_min <= self.terminal_speed_max):
            raise ValueError("Invalid terminal path-speed interval")
        if not math.isfinite(self.validation_tolerance) or self.validation_tolerance < 0:
            raise ValueError("validation_tolerance must be finite and nonnegative")
