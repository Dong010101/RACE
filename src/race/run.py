"""Flip/polish RACE TCP trials on the existing ForceBench infrastructure."""

import argparse
import asyncio
from dataclasses import asdict, replace
import importlib.util
import json
import math
from pathlib import Path
import time
import numpy as np

from .deployment import ROOT, add_sources, source_root, task_spec
from .server import candidate_array, check_server
from .trial import (Trial, add_trial_arguments, atomic_json, install_interrupt,
                    remove_interrupt, session_name, supervise)


async def warmup(managed, settings, timeout):
    from forcebench.runner.adapters import ActionAdapter, ObservationAdapter
    from forcebench.runner.execution import RobotState
    capabilities = await managed.transport.connect()
    check_server(managed.transport.server_metadata, settings)
    accepted = await managed.transport.configure(managed.policy_config)
    frames = {str(camera["name"]): {"image": np.zeros((224, 224, 3), np.uint8)}
              for camera in managed.resolved.layers["platform"]["cameras"]}
    state = RobotState(np.zeros(3), np.array([0, 0, 0, 1]), extras={"gripper_state": 0.0})
    observation = ObservationAdapter(protocol=capabilities, runner=accepted).adapt(state.as_mapping(), frames)
    begin = time.monotonic()
    response = await asyncio.wait_for(managed.transport.infer(observation), timeout)
    values = candidate_array(response, settings.num_candidates)
    adapter = ActionAdapter(protocol=capabilities, runner=accepted)
    for value in values:
        if len(adapter.adapt({"actions": value})) != 50:
            raise ValueError("Expected 50 postprocessed TCP targets")
    if hasattr(managed.transport, "timeout"):
        managed.transport.timeout = settings.inference_timeout_s
    atomic_json(managed.artifact_dir / "race_warmup.json", {
        "duration_s": time.monotonic() - begin, "used_for_control": False,
        "input": "synthetic_black_images_zero_pose", "server": managed.transport.server_metadata})


def prepare_configuration(args):
    from forcebench.config import load_run_configuration
    spec, settings = task_spec(args.task, args.config)
    if args.candidates is not None:
        settings = replace(settings, num_candidates=args.candidates)
    if args.no_topp or args.no_tts:
        settings = replace(settings, enable_topp=not args.no_topp, enable_tts=not args.no_tts)
    if args.mode == "mock":
        settings = replace(settings, max_input_age_s=1.0, max_observation_age_s=3.0,
                           max_state_camera_skew_s=0.2, max_control_lateness_s=0.5)
    run_path = args.run_config or args.forcebench_root / "configs/runs" / spec["forcebench_run"]
    resolved = load_run_configuration(run_path)
    if resolved.layers["task"]["name"] != {"flip": "flipping", "polish": "polish_curve_v4"}[args.task]:
        raise ValueError("ForceBench task does not match --task")
    resolved = replace(resolved, setup_idx=int(args.setup_id))
    # Only this process's resolved layers change; shared YAML stays intact.
    resolved.layers["baseline"].setdefault("visualizer", {})["enabled"] = args.visualize
    resolved.layers["baseline"]["transport"]["endpoint"] = args.endpoint
    execution = resolved.layers["execution"]
    execution["dropout"].update(enabled=False, type="none")
    execution["interpolation"]["trajectory_time_scale"] = 1.0
    execution["pause_motion_during_inference"] = False
    execution["gripper_command_threshold"] = settings.gripper_command_threshold
    safety = execution.setdefault("safety", {})
    for key, value in {"max_policy_step_m": settings.max_policy_step_m,
                       "max_policy_step_rad": settings.max_policy_step_rad,
                       "max_command_step_m": settings.max_policy_step_m,
                       "max_command_step_rad": settings.max_policy_step_rad}.items():
        safety[key] = min(float(safety.get(key) or value), value)
    return spec, settings, resolved


async def run(args):
    from forcebench.orchestrator.runtime import build_standardized_runtime
    from forcebench.runner.transport import OpenPIWebSocketPolicyClient
    from .forcebench import RACERunner
    from .mock import FreshMockRobot, MockTransport
    spec, settings, resolved = prepare_configuration(args)
    effective = {"task_profile": spec, "settings": asdict(settings), "mode": args.mode,
                 "profile": asdict(resolved.runner_execution_profile()),
                 "forcebench_root": str(args.forcebench_root), "endpoint": args.endpoint,
                 "variant": "tcp_kinematic_migration", "paper_joint_reproduction": False}
    if args.mode == "inspect":
        print(json.dumps(effective, indent=2))
        return
    if args.mode == "real":
        missing = [name for name in ("easyrobot", "flexivrdk", "pyrealsense2") if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError(f"Use robot Python via RACE_PYTHON with race dependencies; missing SDKs: {missing}")
    if args.mode == "mock":
        transport = MockTransport(resolved.policy_protocol_config(), settings, args.mock_latency)
    else:
        transport = OpenPIWebSocketPolicyClient(args.endpoint, timeout=args.warmup_timeout,
                                               capabilities=resolved.policy_protocol_config())
    bundle = build_standardized_runtime(resolved, storage_dir=args.output, transport=transport,
                                        robot=FreshMockRobot() if args.mode != "real" else None,
                                        dry_run=args.mode != "real")
    managed = bundle.runner
    interrupt = install_interrupt()
    suffix = ("_no_topp" if not settings.enable_topp else "") + ("_no_tts" if not settings.enable_tts else "")
    method = f"race_tcp_n{settings.num_candidates}{suffix}"
    session = {"session_id": session_name(args.session, method), "method": method, "mode": args.mode,
               "task": args.task, "setup_id": int(args.setup_id), "repeat_id": args.repeat_id}
    trial = None
    try:
        await managed.prepare(session)
        trial = Trial(managed.artifact_dir, task=args.task, method=method, mode=args.mode,
                      duration_s=args.duration, action_hz=settings.action_hz, setup_id=args.setup_id,
                      repeat_id=args.repeat_id, criteria=args.criteria or f"manual_{args.task}_v1; docs/DEPLOYMENT.md")
        managed.runner = RACERunner.from_standard(managed.runner, settings=settings,
                                                 log=managed.artifact_dir / "race_events.jsonl")
        atomic_json(managed.artifact_dir / "race_config.json", effective)
        print(f"RACE {args.mode}: warming policy before ready", flush=True)
        await warmup(managed, settings, args.warmup_timeout)
        if interrupt.is_set():
            trial.finish("aborted", "operator_interrupt_before_ready")
            return
        print(f"RACE {args.mode}: ready; output {managed.artifact_dir}", flush=True)
        await managed.ready()
        if interrupt.is_set():
            trial.finish("aborted", "operator_interrupt_before_start")
            return
        result = await supervise(managed, trial, interrupt=interrupt)
        print(json.dumps({"artifact_dir": str(managed.artifact_dir), **result}, indent=2), flush=True)
    except BaseException as exc:
        if trial is not None and trial.document["outcome"] in {"prepared", "running"}:
            trial.finish("error", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            await managed.close()
        finally:
            await transport.close()
            remove_interrupt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("flip", "polish"), required=True)
    parser.add_argument("--mode", choices=("inspect", "mock", "dry-run", "real"), default="inspect")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--forcebench-root", type=Path)
    parser.add_argument("--run-config", type=Path)
    parser.add_argument("--endpoint", default="ws://127.0.0.1:8027")
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--no-topp", action="store_true")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--mock-latency", type=float, default=0.12)
    parser.add_argument("--warmup-timeout", type=float, default=300)
    parser.add_argument("--visualize", action="store_true")
    add_trial_arguments(parser)
    args = parser.parse_args()
    if not args.setup_id.isdecimal():
        parser.error("setup-id must be a nonnegative integer")
    if (not math.isfinite(args.duration) or args.duration <= 0 or not math.isfinite(args.warmup_timeout)
            or args.warmup_timeout <= 0 or not math.isfinite(args.mock_latency) or args.mock_latency < 0):
        parser.error("duration/timeout must be positive; latency must be nonnegative")
    args.forcebench_root = source_root("ForceBenchWeb", args.forcebench_root)
    add_sources(forcebench=args.forcebench_root)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
