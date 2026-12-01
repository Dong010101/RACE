"""State-conditioned cubic paths, Eq. (2) search, and TOPP-RA retiming."""

from collections.abc import Callable

import numpy as np
from toppra.algorithm import TOPPRA
from toppra.constraint import DiscretizationType, JointAccelerationConstraint, JointTorqueConstraint, JointVelocityConstraint

from race.config import JointLimits, RACEConfig
from race.path import JointPath, rank_paths
from race.trajectory import Plan, TimedTrajectory
from race.types import RobotState, finite_array


class _IntervalTOPPRA(TOPPRA):
    """Use a terminal interval with upstream TOPPRA 0.6.3's forward pass.

    The supplemental code calls compute_trajectory(..., sd_end_min=0), an API
    absent from the published package. Upstream compute_parameterization invokes
    compute_controllable_sets(sd_end, sd_end). Only that boundary is replaced;
    the upstream backward/forward solvers and numerical handling remain intact.
    Instances are private to one planning call and never shared across threads.
    """

    def __init__(self, *args, terminal_interval, **kwargs):
        self.terminal_interval = terminal_interval
        super().__init__(*args, **kwargs)

    def compute_controllable_sets(self, sdmin, sdmax):
        return super().compute_controllable_sets(*self.terminal_interval)


class RACEPlanner:
    def __init__(self, limits: JointLimits, inverse_dynamics: Callable | None = None, config: RACEConfig | None = None):
        self.limits = limits
        self.inverse_dynamics = inverse_dynamics
        self.config = config or RACEConfig()
        if limits.torque is not None and inverse_dynamics is None:
            raise ValueError("Torque-constrained RACE requires inverse_dynamics(q, qd, qdd)")
        self.velocity_bounds = limits.velocity * self.config.velocity_margin
        self.torque_bounds = None if limits.torque is None else limits.torque * self.config.torque_margin

    def _constraints(self):
        constraints = [JointVelocityConstraint(self.velocity_bounds)]
        scheme = DiscretizationType.Interpolation
        if self.limits.acceleration is not None:
            constraints.append(JointAccelerationConstraint(self.limits.acceleration, discretization_scheme=scheme))
        if self.torque_bounds is not None:
            constraints.append(JointTorqueConstraint(
                self.inverse_dynamics, self.torque_bounds, np.zeros(self.limits.dof), discretization_scheme=scheme
            ))
        return constraints

    def _validate(self, trajectory: TimedTrajectory) -> dict:
        # Check both sides of each acceleration switch and intermediate points.
        n = self.config.validation_substeps
        ds = np.diff(trajectory.grid)
        positions = (trajectory.grid[:-1, None] + ds[:, None] * np.linspace(0, 1, n + 1)).ravel()
        times = trajectory.time_at_s(positions)
        epsilon = np.minimum(np.diff(trajectory.times) * 1e-7, 1e-9)
        times = np.unique(np.r_[times, trajectory.times[1:] - epsilon])
        q, qd, qdd = [trajectory(times, order) for order in (0, 1, 2)]
        result = {"samples": len(times)}
        checks = [("velocity", qd, self.velocity_bounds)]
        if self.limits.acceleration is not None:
            checks.append(("acceleration", qdd, self.limits.acceleration))
        if self.torque_bounds is not None:
            torque = np.array([self.inverse_dynamics(a, b, c) for a, b, c in zip(q, qd, qdd)])
            if torque.shape != q.shape:
                raise ValueError("inverse_dynamics returned an invalid shape")
            checks.append(("torque", torque, self.torque_bounds))
        for name, values, limit in checks:
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {name} during trajectory validation")
            ratios = np.where(values >= 0, values / limit[:, 1], values / limit[:, 0])
            result[name + "_ratio"] = float(np.max(ratios))
        result["passed"] = all(value <= 1 + self.config.validation_tolerance for key, value in result.items() if key.endswith("_ratio"))
        return result

    def plan(self, state: RobotState, candidates, gripper=None) -> Plan:
        """Plan unnormalized absolute desired joints [B,H,D] (or one [H,D]).

        The caller must discard elapsed waypoints BEFORE this call. Selection uses
        the latest measured state, excludes the gripper, and does not substitute
        a longer-duration candidate based on a different optimization objective.
        """
        points = finite_array(candidates, "candidates")
        if points.ndim == 2:
            points = points[None]
        if points.ndim != 3 or points.shape[2] != self.limits.dof or len(state.q) != self.limits.dof:
            raise ValueError("Expected desired joint candidates with shape (B, H, D)")
        grips = None
        if gripper is not None:
            grips = finite_array(gripper, "gripper")
            if grips.ndim == 2:
                grips = grips[..., None]
            if grips.ndim != 3 or grips.shape[:2] != points.shape[:2]:
                raise ValueError("Gripper must have shape (B, H, G) or (B, H)")
        points = points[:, :self.config.planning_horizon]
        if grips is not None:
            grips = grips[:, :self.config.planning_horizon]
        paths = [JointPath(state, item, self.config.policy_hz) for item in points]
        best, costs = rank_paths(paths, self.config.score_horizon)
        if not self.config.enable_tts:
            best = 0
        path = paths[best]
        selected_gripper = None if grips is None else grips[best].copy()
        plan = Plan(points[best].copy(), selected_gripper, self.config.policy_hz, best, costs, None, None, "", {})
        if not self.config.enable_topp:
            plan.reason = "topp_disabled"
            return plan
        if np.max(np.abs(points[best] - state.q)) < 1e-12 and np.max(np.abs(state.qd)) < 1e-12:
            # A constant arm path provides no bound on path speed. Preserve dwell
            # and gripper timing instead of consuming all stationary steps at once.
            plan.reason = "stationary_path_nominal_timing"
            return plan
        for refinement in range(self.config.max_grid_refinements + 1):
            intervals = len(points[best]) * self.config.gridpoints_per_waypoint * 2**refinement
            grid = np.linspace(0, path.duration, intervals + 1)
            instance = _IntervalTOPPRA(
                self._constraints(), path, gridpoints=grid, solver_wrapper="seidel",
                terminal_interval=(self.config.terminal_speed_min, self.config.terminal_speed_max),
                parametrizer="ParametrizeConstAccel",
            )
            _, speeds, _, controllable = instance.compute_parameterization(1.0, self.config.terminal_speed_max, return_data=True)
            plan.controllable_sets = controllable
            if speeds is None or not np.isfinite(speeds).all():
                plan.reason = "initial_state_uncontrollable_or_solver_failed"
                return plan
            if not np.isclose(speeds[0], 1.0, atol=1e-10, rtol=0):
                plan.reason = "solver_changed_initial_velocity"
                return plan
            if np.any(speeds[:-1] + speeds[1:] <= 0):
                plan.reason = "zero_path_progress"
                return plan
            trajectory = TimedTrajectory(path, grid, speeds)
            validation = self._validate(trajectory)
            validation["grid_refinements"] = refinement
            plan.validation = validation
            if validation["passed"]:
                plan.trajectory = trajectory
                plan.reason = "retimed"
                return plan
        plan.reason = "sampled_constraint_validation_failed"
        return plan
