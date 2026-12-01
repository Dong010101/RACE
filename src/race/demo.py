"""CPU-only synthetic retiming and delayed chunk handoff demonstration."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from race import JointLimits, RACEConfig, RACEPlanner, RobotState
from race.dynamics import DiagonalDynamics
from race.offline import save_plan
from race.runtime import ChunkRequest, RecedingExecutor, align_chunk


def synthetic_case(seed=7):
    rng = np.random.default_rng(seed)
    config = RACEConfig()
    state = RobotState([0, 0, 0], [0.12, 0.06, -0.03])
    times = np.arange(1, 17) / config.policy_hz
    base = times[:, None] * state.qd + np.sin(np.pi * times[:, None] / times[-1]) ** 2 * [0.03, -0.02, 0.01]
    noise = rng.normal(0, 0.025, (config.num_candidates, 1, 3))
    noise[1] = 0
    candidates = base[None] + noise * np.sin(np.pi * times / times[-1])[None, :, None]
    gripper = np.broadcast_to((times < 0.4)[None, :, None].astype(float), (config.num_candidates, len(times), 1)).copy()
    limits = JointLimits([1.3, 1.1, 0.8], torque=[4.0, 3.0, 2.0])
    dynamics = DiagonalDynamics([1.2, 0.8, 0.6])
    return RACEPlanner(limits, dynamics, config), state, candidates, gripper


def run_demo(output, seed=7):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    planner, state, candidates, gripper = synthetic_case(seed)
    started = perf_counter()
    plan = planner.plan(state, candidates, gripper)
    planning_ms = 1000 * (perf_counter() - started)
    np.savez_compressed(output / "input.npz", q=state.q, qd=state.qd, candidates=candidates, gripper=gripper, target_semantics="reached_joint_state")
    report = save_plan(plan, output / "trajectory.npz", planner.config.controller_hz, planner.inverse_dynamics)
    report.update({"seed": seed, "planning_ms": planning_ms, "kind": "synthetic_algorithm_check", "task_success": None, "planner_config": asdict(planner.config)})

    # Replay a delayed reply against an ideal path-tracking state. This validates
    # scheduling only: it is neither robot simulation nor a learned-policy rollout.
    executor = RecedingExecutor(planner)
    initial = align_chunk(ChunkRequest(0, 0.0, 0), candidates, gripper, 0.0, 0)
    executor.install(initial, 0.0, state)
    request = ChunkRequest(1, 0.0, 0)
    delay = 0.1
    measured = state
    for now in np.arange(0.002, delay + 0.001, 0.002):
        if executor.plan is not None:
            command = executor.plan.sample(float(now - executor.plan_started_at))
            measured = RobotState(command.q, command.qd)
        executor.advance(float(now), measured)
    received = align_chunk(request, candidates, gripper, delay, executor.completed)
    installed = executor.install(received, delay, measured)
    report["delay_replay"] = {
        "inference_delay_s": delay, "discarded_waypoints": received.discarded,
        "accepted": installed, "replans": executor.replans, "fallbacks": executor.fallbacks,
        "kind": "ideal_tracking_scheduler_replay",
    }

    if plan.is_retimed:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = plan.sample_times(planner.config.controller_hz)
        qd = plan.trajectory(t, 1)
        qdd = plan.trajectory(t, 2)
        q = plan.trajectory(t)
        torque = np.array([planner.inverse_dynamics(a, b, c) for a, b, c in zip(q, qd, qdd)])
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), constrained_layout=True)
        axes[0].plot(t, q)
        axes[0].set_ylabel("Joint position (rad)")
        axes[0].set_title("RACE synthetic algorithm check (not task evaluation)")
        axes[1].plot(t, plan.trajectory.path_state(t)[1])
        axes[1].axhline(1, color="gray", linestyle="--", label="Nominal path speed")
        axes[1].set_ylabel("Path speed ds/dt")
        axes[1].legend()
        axes[2].plot(t, np.abs(torque) / planner.torque_bounds[:, 1])
        axes[2].axhline(1, color="black", linestyle="--")
        axes[2].set_ylabel("Torque / planning limit")
        axes[2].set_xlabel("Time (s)")
        fig.savefig(output / "trajectory.png", dpi=150)
        plt.close(fig)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/demo")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run_demo(args.output, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
