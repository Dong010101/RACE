"""Rigid-body inverse dynamics callbacks compatible with TOPPRA's quadratic form."""

from dataclasses import dataclass
from threading import Lock

import numpy as np

from race.types import finite_array


@dataclass
class DiagonalDynamics:
    """Synthetic independent joints for algorithm checks, not a robot model."""

    inertia: np.ndarray
    gravity: np.ndarray | None = None

    def __post_init__(self):
        self.inertia = finite_array(self.inertia, "inertia", 1)
        if np.any(self.inertia <= 0):
            raise ValueError("Inertia must be positive")
        self.gravity = np.zeros_like(self.inertia) if self.gravity is None else finite_array(self.gravity, "gravity", 1)
        if self.gravity.shape != self.inertia.shape:
            raise ValueError("Gravity and inertia dimensions differ")

    def __call__(self, q, qd, qdd):
        return self.inertia * np.asarray(qdd) + self.gravity * np.sin(q)


class MujocoDynamics:
    """M(q) qdd + C(q, qd) qd + g(q), evaluated in private MuJoCo data.

    Only named hinge/slide joints move; other coordinates use model.qpos0 (or
    reference_qpos). Ignores contact forces, passive damping, friction and actuator
    transmission. Supply limits in generalized joint torques, not actuator ctrl.
    Viscous damping is not quadratic in path speed and cannot be silently included
    in TOPPRA's standard JointTorqueConstraint.
    """

    def __init__(self, model, joint_names: list[str], reference_qpos=None):
        import mujoco

        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("Provide unique joint names")
        self.model = model
        self.data = mujoco.MjData(model)
        self._lock = Lock()
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        if any(index < 0 for index in ids):
            raise ValueError("Unknown MuJoCo joint name")
        scalar_types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        if any(int(model.jnt_type[index]) not in scalar_types for index in ids):
            raise ValueError("Only scalar hinge/slide joints are supported")
        self._q_indices = model.jnt_qposadr[ids]
        self._v_indices = model.jnt_dofadr[ids]
        self._reference = np.array(model.qpos0 if reference_qpos is None else reference_qpos, dtype=float)
        if self._reference.shape != (model.nq,) or not np.isfinite(self._reference).all():
            raise ValueError("reference_qpos must be a finite full-model configuration")
        self._mass = np.zeros((model.nv, model.nv))

    def __call__(self, q, qd, qdd):
        import mujoco

        vectors = [finite_array(value, name, 1) for value, name in zip((q, qd, qdd), ("q", "qd", "qdd"))]
        if any(len(value) != len(self._q_indices) for value in vectors):
            raise ValueError("Inverse dynamics joint dimension mismatch")
        with self._lock:
            self.data.qpos[:] = self._reference
            self.data.qpos[self._q_indices] = vectors[0]
            self.data.qvel[:] = 0
            self.data.qvel[self._v_indices] = vectors[1]
            mujoco.mj_fwdPosition(self.model, self.data)
            mujoco.mj_fwdVelocity(self.model, self.data)
            # Support both published mj_fullM Python signatures.
            try:
                mujoco.mj_fullM(self.model, self.data, self._mass)
            except TypeError:
                mujoco.mj_fullM(self.model, self._mass, self.data.qM)
            return self._mass[np.ix_(self._v_indices, self._v_indices)] @ vectors[2] + self.data.qfrc_bias[self._v_indices].copy()
