"""Explicit Cartesian migration of RACE, separate from reached-joint reproduction.

Each replan builds a fresh world-frame SO(3) chart at the measured orientation.
Angular coordinates are scaled into metres for the curvature score. This is a
kinematic TCP objective, not the paper's joint-space/torque objective.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from .config import JointLimits, RACEConfig
from .planner import RACEPlanner
from .types import RobotState


def spatial_omega(r, rd):
    """SO(3) left Jacobian times chart velocity (world angular velocity)."""
    r, rd = np.asarray(r), np.asarray(rd)
    theta = np.linalg.norm(r, axis=-1)
    small = theta < 1e-4
    safe = np.where(small, 1, theta)
    a = np.where(small, 0.5 - theta**2 / 24, (1 - np.cos(theta)) / safe**2)
    b = np.where(small, 1 / 6 - theta**2 / 120, (theta - np.sin(theta)) / safe**3)
    cross = np.cross(r, rd)
    return rd + a[..., None] * cross + b[..., None] * np.cross(r, cross)


@dataclass
class TCPPlan:
    core: object
    origin: Rotation
    start_position: np.ndarray
    rotation_length_m: float
    fallback_duration: float

    @property
    def duration(self):
        return float(self.core.waypoint_times[0]) if self.core.is_retimed else self.fallback_duration

    def sample(self, elapsed):
        elapsed = np.clip(elapsed, 0, self.duration)
        if self.core.is_retimed:
            command = self.core.sample(float(elapsed))
            coords = command.q
        else:
            # Same single nominal target as the core fallback, ramped for a TCP
            # driver. Driver limits remain active; no acceleration certificate.
            start = np.r_[self.start_position, np.zeros(3)]
            coords = start + (self.core.waypoints[0] - start) * elapsed / self.duration
        rotation = Rotation.from_rotvec(coords[3:] / self.rotation_length_m) * self.origin
        # Issue the gripper paired with this waypoint, including its endpoint.
        grip = None if self.core.gripper is None else float(self.core.gripper[0, 0])
        return coords[:3].copy(), rotation.as_quat(), grip


def _physical_validation(plan, scale, profile, radius):
    trajectory = plan.trajectory
    times = trajectory.times
    interior = times[:-1, None] + np.diff(times)[:, None] * np.linspace(0, 1, 5)
    samples = np.unique(np.r_[interior.ravel(), times[1:] - np.minimum(np.diff(times) * 1e-7, 1e-9)])
    q, qd, qdd = (trajectory(samples, order) for order in (0, 1, 2))
    r, rd, rdd = q[:, 3:] / scale, qd[:, 3:] / scale, qdd[:, 3:] / scale
    omega = spatial_omega(r, rd)
    epsilon = 1e-5
    alpha = spatial_omega(r, rdd) + (spatial_omega(r + epsilon * rd, rd)
                                     - spatial_omega(r - epsilon * rd, rd)) / (2 * epsilon)
    ratios = {"tcp_velocity_ratio": np.max(np.linalg.norm(qd[:, :3], axis=1)) / profile.max_vel,
              "tcp_acceleration_ratio": np.max(np.linalg.norm(qdd[:, :3], axis=1)) / profile.max_acc,
              "angular_velocity_ratio": np.max(np.linalg.norm(omega, axis=1)) / profile.max_angular_vel,
              "angular_acceleration_ratio": np.max(np.linalg.norm(alpha, axis=1)) / profile.max_angular_acc,
              "chart_radius_ratio": np.max(np.linalg.norm(r, axis=1)) / radius}
    return {k: float(v) for k, v in ratios.items()}


def plan_tcp(state, candidates, settings, profile):
    candidates = np.asarray(candidates, dtype=np.float64)
    if candidates.ndim != 3 or candidates.shape[1] < 1 or candidates.shape[2] != 7 or not np.isfinite(candidates).all():
        raise ValueError("Expected finite absolute TCP candidates[B,H,7]")
    twist = np.asarray(state.extras.get("tcp_velocity"), dtype=float)
    if twist.shape != (6,) or not np.isfinite(twist).all() or not np.isfinite(state.position).all():
        raise ValueError("Measured finite world-frame tcp_velocity[6] and position are required")
    origin = Rotation.from_quat(state.quaternion)
    rotations = Rotation.from_rotvec(candidates[..., 3:6].reshape(-1, 3))
    relative = (rotations * origin.inv()).as_rotvec().reshape(candidates.shape[:2] + (3,))
    if np.any(np.linalg.norm(relative[:, :settings.planning_horizon], axis=-1) > settings.chart_radius_rad):
        raise ValueError("TCP horizon leaves the local SO(3) chart; shorten horizon or check actions")
    scale = settings.rotation_length_m
    points = np.concatenate((candidates[..., :3], relative * scale), axis=-1)
    velocity = np.r_[np.full(3, profile.max_vel), np.full(3, profile.max_angular_vel * scale)]
    acceleration = np.r_[np.full(3, profile.max_acc), np.full(3, profile.max_angular_acc * scale)]
    # Per-axis box inside the translational/rotation-chart norm ball.
    velocity *= settings.limit_margin / np.sqrt(3)
    acceleration *= settings.limit_margin / np.sqrt(3)
    config = RACEConfig(policy_hz=settings.action_hz, controller_hz=profile.control_hz,
                        num_candidates=settings.num_candidates, planning_horizon=settings.planning_horizon,
                        score_horizon=settings.score_horizon, gridpoints_per_waypoint=settings.gridpoints_per_waypoint,
                        enable_topp=settings.enable_topp, enable_tts=settings.enable_tts)
    planner = RACEPlanner(JointLimits(velocity, acceleration=acceleration), config=config)
    current = RobotState(np.r_[state.position, np.zeros(3)], np.r_[twist[:3], twist[3:] * scale])
    plan = planner.plan(current, points, candidates[..., 6:7])
    if plan.is_retimed:
        validation = _physical_validation(plan, scale, profile, settings.chart_radius_rad)
        plan.validation.update(validation)
        if any(v > 1 + config.validation_tolerance for v in validation.values()):
            plan.trajectory = None
            plan.reason = "tcp_physical_validation_failed"
    distance = np.linalg.norm(plan.waypoints[0, :3] - state.position)
    angle = np.linalg.norm(plan.waypoints[0, 3:] / scale)
    fallback = max(1 / settings.action_hz, distance / (profile.max_vel * settings.limit_margin),
                   angle / (profile.max_angular_vel * settings.limit_margin))
    return TCPPlan(plan, origin, state.position.copy(), scale, float(fallback))
