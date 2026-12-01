"""RACE execution components. See docs/REPRODUCTION.md for provenance."""

from race.config import JointLimits, RACEConfig
from race.types import RobotState

__all__ = ["JointLimits", "RACEConfig", "RACEPlanner", "RobotState"]


def __getattr__(name):
    # Model servers and scoring tools need no TOPPRA installation in their
    # existing OpenPI environment. Preserve the public planner import lazily.
    if name == "RACEPlanner":
        from race.planner import RACEPlanner
        return RACEPlanner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
