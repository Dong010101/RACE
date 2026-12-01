from dataclasses import dataclass

import numpy as np


def finite_array(value, name: str, ndim: int | None = None) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True)
    if (ndim is not None and result.ndim != ndim) or not result.size:
        raise ValueError(f"{name} must be a nonempty {ndim}-dimensional array")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


@dataclass(frozen=True)
class RobotState:
    """Measured arm positions (rad) and velocities (rad/s), excluding gripper."""

    q: np.ndarray
    qd: np.ndarray

    def __post_init__(self):
        q = finite_array(self.q, "q", 1)
        qd = finite_array(self.qd, "qd", 1)
        if q.shape != qd.shape:
            raise ValueError("q and qd must have the same shape")
        q.setflags(write=False)
        qd.setflags(write=False)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "qd", qd)


@dataclass(frozen=True)
class Command:
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    gripper: np.ndarray | None = None
