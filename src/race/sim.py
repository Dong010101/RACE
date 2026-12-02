"""CPU MuJoCo harness for the paper's synchronous simulation protocol.

The benchmark uses a small seven-joint MuJoCo arm and a deterministic reached-
state policy fixture. It exercises the same RACE planner, inverse dynamics,
candidate ranking, acceleration grid, episode timing, and success accounting
used by the real policy adapter. Replace ``GoalPolicy`` with a trained policy
adapter after the reached-state checkpoint is available.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import zlib

import numpy as np

from .config import JointLimits, RACEConfig
from .dynamics import MujocoDynamics
from .types import RobotState


@dataclass(frozen=True)
class SimulationSettings:
    asset: Path
    tasks: tuple[str, ...]
    task_goal_q: dict[str, np.ndarray]
    success_tolerance: float
    seed: int
    demonstration_hz: float
    frequencies: tuple[int, ...]
    action_horizon: int
    prediction_horizon: int
    num_candidates: int
    score_horizon: int
    inference_delay_s: float
    rollouts_per_point: int
    max_episode_seconds: float
    controller_hz: int
    velocity_limits: np.ndarray
    acceleration_limits: np.ndarray
    velocity_margin: float
    torque_margin: float
    policy_noise: float
    goal_noise: float


def load_settings(path: str | Path) -> SimulationSettings:
    document = json.loads(Path(path).read_text())
    root = Path(path).resolve().parents[1]
    tasks = tuple(document["tasks"])
    goals = {task: np.asarray(document["task_goal_q"][task], dtype=np.float64) for task in tasks}
    if any(goal.shape != (7,) or not np.isfinite(goal).all() for goal in goals.values()):
        raise ValueError("Every simulation task needs a finite 7-joint goal")
    frequencies = tuple(int(x) for x in document["evaluation_frequencies_hz"])
    if not frequencies or any(x <= 0 for x in frequencies):
        raise ValueError("evaluation_frequencies_hz must be positive")
    asset = (root / document["asset"]).resolve()
    if not asset.is_file():
        raise FileNotFoundError(asset)
    return SimulationSettings(
        asset=asset, tasks=tasks, task_goal_q=goals,
        success_tolerance=float(document["task_success_tolerance_rad"]), seed=int(document["seed"]),
        demonstration_hz=float(document["demonstration_frequency_hz"]), frequencies=frequencies,
        action_horizon=int(document["action_horizon"]), prediction_horizon=int(document["policy_prediction_horizon"]),
        num_candidates=int(document["num_candidates"]), score_horizon=int(document["score_horizon"]),
        inference_delay_s=float(document["inference_delay_s"]), rollouts_per_point=int(document["rollouts_per_point"]),
        max_episode_seconds=float(document["max_episode_seconds"]), controller_hz=int(document["controller_hz"]),
        velocity_limits=np.asarray(document["joint_velocity_limits"], dtype=np.float64),
        acceleration_limits=np.asarray(document["joint_acceleration_limits"], dtype=np.float64),
        velocity_margin=float(document["planner_velocity_margin"]), torque_margin=float(document["planner_torque_margin"]),
        policy_noise=float(document["policy_noise_rad"]), goal_noise=float(document["randomize_goal_rad"]),
    )


class MuJoCoArm:
    def __init__(self, asset: Path):
        import mujoco
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(asset))
        self.data = mujoco.MjData(self.model)
        self.joint_names = [f"joint{i}" for i in range(1, 8)]
        self.qpos_indices = np.asarray([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in self.joint_names])
        self.qvel_indices = np.asarray([self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in self.joint_names])
        self.actuator_indices = np.arange(7, dtype=int)
        self.dynamics = MujocoDynamics(self.model, self.joint_names)
        self.dt = float(self.model.opt.timestep)

    def reset(self, q=None):
        self.data.qpos[:] = self.model.qpos0
        self.data.qvel[:] = 0
        if q is not None:
            self.data.qpos[self.qpos_indices] = np.asarray(q, dtype=np.float64)
        self.data.qpos[7:14] = np.array([0.35, 0, 0.57, 1, 0, 0, 0], dtype=np.float64)
        self.data.qvel[7:13] = 0
        self.mujoco.mj_forward(self.model, self.data)

    def state(self) -> RobotState:
        return RobotState(self.data.qpos[self.qpos_indices].copy(), self.data.qvel[self.qvel_indices].copy())

    def step(self, target, control_hz):
        self.data.ctrl[:] = np.asarray(target, dtype=np.float64)
        count = max(1, int(round(1 / control_hz / self.dt)))
        for _ in range(count):
            self.mujoco.mj_step(self.model, self.data)

    def eef(self):
        return self.data.site_xpos[self.model.site("eef").id].copy()


class GoalPolicy:
    def __init__(self, goal, horizon, rng, noise):
        self.goal, self.horizon, self.rng, self.noise = goal, horizon, rng, noise

    def candidates(self, q, count, *, frequency):
        q = np.asarray(q, dtype=np.float64)
        values = []
        for _ in range(count):
            goal = self.goal + self.rng.normal(0, self.noise, size=7)
            fractions = np.linspace(1 / self.horizon, 1, self.horizon)
            # Smooth reached-state target. The perturbation creates a genuine
            # best-of-N choice while remaining close to the target policy.
            values.append(q[None] + fractions[:, None] * (goal - q[None]))
        return np.asarray(values)


def _planner(settings: SimulationSettings, arm: MuJoCoArm, action_hz: float) -> object:
    from .planner import RACEPlanner
    config = RACEConfig(policy_hz=action_hz, controller_hz=settings.controller_hz,
                        planning_horizon=settings.action_horizon, num_candidates=settings.num_candidates,
                        score_horizon=settings.score_horizon, velocity_margin=settings.velocity_margin,
                        torque_margin=settings.torque_margin, enable_topp=True, enable_tts=True)
    limits = JointLimits(settings.velocity_limits, acceleration=settings.acceleration_limits)
    return RACEPlanner(limits, inverse_dynamics=arm.dynamics, config=config)


def _execute_chunk(arm, targets, frequency, max_seconds, elapsed):
    for target in targets:
        arm.step(target, frequency)
        elapsed += 1 / frequency
        if elapsed >= max_seconds:
            break
    return elapsed


def rollout(settings: SimulationSettings, task: str, method: str, frequency: int, rollout_id: int) -> dict:
    seed_key = f"{task}/{method}/{frequency}/{rollout_id}".encode()
    rng = np.random.default_rng(settings.seed + zlib.crc32(seed_key))
    arm = MuJoCoArm(settings.asset)
    goal = settings.task_goal_q[task] + rng.normal(0, settings.goal_noise, size=7)
    arm.reset()
    policy = GoalPolicy(goal, settings.action_horizon, rng, settings.policy_noise)
    planner = _planner(settings, arm, settings.demonstration_hz) if method == "race" else None
    q_trace, target_trace, plan_times = [], [], []
    elapsed = 0.0
    delay_steps = 0
    hold_target = arm.state().q.copy()
    while elapsed < settings.max_episode_seconds:
        if settings.inference_delay_s > 0 and elapsed > 0:
            # The synchronous harness models the paper's injected delay by
            # holding the last actuator reference while the next chunk is
            # produced. The delay is part of episode time and is reported.
            steps = max(1, int(np.ceil(settings.inference_delay_s * frequency)))
            for _ in range(steps):
                arm.step(hold_target, frequency)
            elapsed += steps / frequency
            delay_steps += steps
            if elapsed >= settings.max_episode_seconds:
                break
        state = arm.state()
        count = settings.num_candidates if method == "race" else 1
        candidates = policy.candidates(state.q, count, frequency=frequency)
        start = time.perf_counter()
        if method == "race":
            plan = planner.plan(state, candidates)
            times = plan.sample_times(frequency)
            targets = np.asarray([plan.sample(float(t)).q for t in times[1:]])
            plan_times.append((time.perf_counter() - start) * 1000)
        elif method in {"action", "state"}:
            targets = candidates[0]
        else:
            raise ValueError(f"Unknown simulation method {method}")
        elapsed = _execute_chunk(arm, targets, frequency, settings.max_episode_seconds, elapsed)
        if len(targets):
            hold_target = np.asarray(targets[-1], dtype=np.float64).copy()
        q_trace.append(arm.state().q.copy())
        target_trace.extend(targets)
        if np.max(np.abs(arm.state().q - goal)) <= settings.success_tolerance:
            success = True
            break
    else:
        success = False
    return {"task": task, "method": method, "frequency_hz": frequency, "rollout_id": rollout_id,
            "success": bool(success), "duration_s": float(elapsed), "goal_q": goal.tolist(),
            "final_q": arm.state().q.tolist(), "max_goal_error_rad": float(np.max(np.abs(arm.state().q - goal))),
            "plan_time_ms_mean": None if not plan_times else float(np.mean(plan_times)),
            "plan_time_ms_max": None if not plan_times else float(np.max(plan_times)),
            "delay_steps": delay_steps, "physics_steps": int(round(elapsed / arm.dt)),
            "q_trace": np.asarray(q_trace).tolist()}


def run_benchmark(config: str | Path, output: str | Path, *, tasks=None, methods=None, frequencies=None, rollouts=None):
    settings = load_settings(config)
    tasks = tuple(tasks or settings.tasks)
    methods = tuple(methods or ("action_fast_forward", "state_fast_forward", "race"))
    frequencies = tuple(frequencies or settings.frequencies)
    rollouts = settings.rollouts_per_point if rollouts is None else int(rollouts)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        for method in methods:
            for frequency in frequencies:
                for rollout_id in range(rollouts):
                    if method == "action_fast_forward":
                        actual = "action"
                    elif method == "state_fast_forward":
                        actual = "state"
                    else:
                        actual = method
                    row = rollout(settings, task, actual, int(frequency), rollout_id)
                    row["reported_method"] = method
                    rows.append(row)
    result = {"schema_version": "race-simulation-v1", "config": str(Path(config).resolve()),
              "asset": str(settings.asset), "tasks": tasks, "methods": methods, "frequencies_hz": frequencies,
              "rollouts_per_point": rollouts, "paper_protocol": {"action_horizon": settings.action_horizon,
              "prediction_horizon": settings.prediction_horizon, "demonstration_hz": settings.demonstration_hz,
              "inference_delay_s": settings.inference_delay_s},
              "episodes": rows}
    (output / "episodes.json").write_text(json.dumps(result, indent=2) + "\n")
    summaries = []
    for task in tasks:
        for method in methods:
            for frequency in frequencies:
                selected = [r for r in rows if r["task"] == task and r["reported_method"] == method and r["frequency_hz"] == frequency]
                successes = [r for r in selected if r["success"]]
                summaries.append({"task": task, "method": method, "frequency_hz": frequency,
                                  "success_rate": len(successes) / len(selected),
                                  "mean_success_duration_s": None if not successes else float(np.mean([r["duration_s"] for r in successes])),
                                  "demonstration_duration_s": settings.action_horizon / settings.demonstration_hz,
                                  "speedup_over_demonstration": None if not successes else float((settings.action_horizon / settings.demonstration_hz) / np.mean([r["duration_s"] for r in successes])),
                                  "mean_plan_ms": None if method != "race" else float(np.mean([r["plan_time_ms_mean"] for r in selected if r["plan_time_ms_mean"] is not None]))})
    (output / "summary.json").write_text(json.dumps({"schema_version": "race-simulation-summary-v1", "points": summaries}, indent=2) + "\n")
    return {"output": str(output), "episodes": len(rows), "points": len(summaries), "successes": sum(x["success"] for x in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/simulation.json")
    parser.add_argument("--output", default="artifacts/simulation")
    parser.add_argument("--task", action="append", choices=("lift", "can", "square", "tool_hang"))
    parser.add_argument("--method", action="append", choices=("action_fast_forward", "state_fast_forward", "race"))
    parser.add_argument("--frequency", action="append", type=int)
    parser.add_argument("--rollouts", type=int)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.config, args.output, tasks=args.task, methods=args.method,
                                   frequencies=args.frequency, rollouts=args.rollouts), indent=2))


if __name__ == "__main__":
    main()
