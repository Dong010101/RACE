"""Retime a saved batch of desired joint chunks, with explicit dynamics."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from race import JointLimits, RACEConfig, RACEPlanner, RobotState
from race.dynamics import DiagonalDynamics, MujocoDynamics


def save_plan(plan, output, controller_hz, inverse_dynamics=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    times = plan.sample_times(controller_hz)
    samples = [plan.sample(float(t)) for t in times]
    q, qd, qdd = [np.array([getattr(sample, name) for sample in samples]) for name in ("q", "qd", "qdd")]
    payload = {
        "time": times, "q": q, "qd": qd, "qdd": qdd,
        "waypoint_times": plan.waypoint_times, "waypoints": plan.waypoints,
        "selected_index": plan.selected_index, "curvature_costs": plan.curvature_costs,
        "status": "retimed" if plan.is_retimed else "nominal_fallback", "reason": plan.reason,
    }
    if plan.gripper is not None:
        payload["gripper"] = np.array([sample.gripper for sample in samples])
    if plan.trajectory is not None:
        payload["path_grid"] = plan.trajectory.grid
        payload["path_speeds"] = plan.trajectory.speeds
        payload["controllable_sets"] = plan.controllable_sets
        if inverse_dynamics is not None:
            payload["torque"] = np.array([inverse_dynamics(a, b, c) for a, b, c in zip(q, qd, qdd)])
    with output.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    return {
        "output": str(output), "reason": plan.reason, "retimed": plan.is_retimed,
        "selected_index": plan.selected_index, "duration_s": plan.duration,
        "nominal_full_chunk_duration_s": len(plan.waypoints) / plan.policy_hz,
        "planned_chunk_speedup": len(plan.waypoints) / plan.policy_hz / plan.duration if plan.is_retimed else None,
        "validation": plan.validation,
    }


def load_planner(config_path, *, mujoco_model=None, joint_names=None):
    with Path(config_path).open() as stream:
        data = json.load(stream)
    config = RACEConfig(**data["planner"])
    limits = JointLimits(**data["limits"])
    if mujoco_model:
        import mujoco

        if not joint_names:
            raise ValueError("--joint-names is required with --mujoco-model")
        dynamics = MujocoDynamics(mujoco.MjModel.from_xml_path(str(Path(mujoco_model).resolve())), joint_names.split(","))
    elif "synthetic_dynamics" in data:
        dynamics = DiagonalDynamics(**data["synthetic_dynamics"])
    else:
        dynamics = None
    return RACEPlanner(limits, dynamics, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="NPZ: candidates[B,H,D], q[D], qd[D], target_semantics, optional gripper[B,H,G]")
    parser.add_argument("output", help="New NPZ output file")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mujoco-model")
    parser.add_argument("--joint-names", help="Comma-separated scalar joints, in policy output order")
    args = parser.parse_args()
    planner = load_planner(args.config, mujoco_model=args.mujoco_model, joint_names=args.joint_names)
    with np.load(args.input, allow_pickle=False) as data:
        if str(data["target_semantics"].item()) != "reached_joint_state":
            raise ValueError("Input must explicitly declare reached_joint_state targets")
        plan = planner.plan(RobotState(data["q"], data["qd"]), data["candidates"], data.get("gripper"))
    report = save_plan(plan, args.output, planner.config.controller_hz, planner.inverse_dynamics)
    report["planner_config"] = asdict(planner.config)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
