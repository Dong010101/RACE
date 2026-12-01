"""ForceBench lifecycle/hooks reused from PTS and FreeSpeed; RACE TCP scheduling.

Inference overlaps execution. TOPPRA runs off the event loop at waypoint
boundaries while the driver retains its last target. Planning time is counted
and logged; this Python adapter does not claim hard-real-time 500 Hz operation.
"""

import asyncio
from collections import deque
from dataclasses import asdict, replace
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
from forcebench.runner.adapters import ActionAdapter, ObservationAdapter
from forcebench.runner.execution import MotionExecutor, ScheduledPose
from forcebench.runner.lifecycle import (RunnerResult, StandardRunner, _HookDispatcher,
                                        _reject_stale_observation, _validate_policy_waypoints,
                                        _validate_scheduled_poses)

from .server import candidate_array, check_server
from .tcp import plan_tcp


async def call_io(function, *args, **kwargs):
    """PTS cancellation discipline: drain blocking SDK calls before stopping it."""
    if inspect.iscoroutinefunction(function):
        return await function(*args, **kwargs)
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        result = await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise
    return await result if inspect.isawaitable(result) else result


def validate_state(state):
    for name, value, shape in (("position", state.position, (3,)), ("quaternion", state.quaternion, (4,)),
                                ("tcp_velocity", state.extras.get("tcp_velocity"), (6,))):
        value = np.asarray(value, dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid measured {name}")
    if np.linalg.norm(state.quaternion) < 1e-12:
        raise ValueError("Invalid measured quaternion")
    if not math.isfinite(state.timestamp) or state.timestamp > time.monotonic() + .01:
        raise ValueError("Invalid robot monotonic timestamp")


class ProgressHistory:
    """Completed commanded waypoint count at the image capture timestamp."""
    def __init__(self):
        self.samples = deque(maxlen=20000)

    def append(self, timestamp, count):
        if self.samples and (timestamp < self.samples[-1][0] or count < self.samples[-1][1]):
            raise ValueError("Progress clock/count must be monotonic")
        self.samples.append((timestamp, count))

    def at(self, timestamp):
        for when, count in reversed(self.samples):
            if when <= timestamp:
                return count
        if self.samples and self.samples[0][1] != 0:
            raise ValueError("Observation predates retained progress history")
        return 0


class RACERunner(StandardRunner):
    def __init__(self, *, settings, log, **kwargs):
        super().__init__(**kwargs)
        self.settings, self.race_log = settings, Path(log)
        if not math.isclose(self.profile.action_waypoint_hz, settings.action_hz):
            raise ValueError("Policy and ForceBench waypoint frequency differ")
        if self.profile.trajectory_time_scale != 1 or self.profile.dropout_enabled:
            raise ValueError("RACE owns timing and prefix alignment; disable ForceBench dropout/time scaling")
        if self.profile.action_control_mode != "position":
            raise ValueError("RACE TCP deployment requires position actions")

    @classmethod
    def from_standard(cls, runner, *, settings, log):
        names = ("transport", "robot", "camera_hub", "profile", "config", "observation_adapter",
                 "action_adapter", "recorder_hook", "state_recorder_hook", "policy_action_recorder_hook",
                 "lifecycle_hook", "visualizer")
        return cls(settings=settings, log=log, **{name: getattr(runner, name) for name in names})

    async def run(self, *, max_planner_steps=None):
        started_at = time.time()
        settings = self.settings
        camera_started, robot_started = self._camera_prestarted, self._robot_prestarted
        inference = sampler = None
        hooks = _HookDispatcher()
        log = None
        completed = commands = ticks = sequence = replans = fallbacks = 0
        io_lock = asyncio.Lock()
        states = deque(maxlen=max(100, int(self.profile.state_sample_hz * 10)))
        progress = ProgressHistory()
        first_state = asyncio.Event()

        async def robot_call(name, *args):
            async with io_lock:
                return await call_io(getattr(self.robot, name), *args)

        class DriverProxy:
            async def command_pose(_self, *args):
                return await robot_call("command_pose", *args)

        def emit(event, **values):
            log.write(json.dumps({"event": event, "monotonic_s": time.monotonic(),
                                  "wall_s": time.time(), **values}, allow_nan=False) + "\n")
            log.flush()

        def record_control(pose, measured):
            if self.recorder_hook:
                pose = replace(pose, extras={**pose.extras, "_recorded_monotonic_s": time.monotonic(),
                                             "_recorded_wall_s": time.time()})
                hooks.submit(self.recorder_hook, pose, measured)

        try:
            self.race_log.parent.mkdir(parents=True, exist_ok=True)
            log = self.race_log.open("w")
            hooks.start()
            capabilities = self._preflight_capabilities
            if capabilities is None:
                capabilities = await self.transport.connect()
                accepted = await self.transport.configure(self.config)
            else:
                accepted = self._preflight_config or self.config
            check_server(self.transport.server_metadata, settings)
            self.observation_adapter = self.observation_adapter or ObservationAdapter(protocol=capabilities, runner=accepted)
            self.action_adapter = self.action_adapter or ActionAdapter(protocol=capabilities, runner=accepted)
            emit("metadata", method="race_tcp", settings=asdict(settings), profile=asdict(self.profile),
                 server=self.transport.server_metadata, constraints="tcp_kinematic_no_joint_torque",
                 planning_schedule="hold_last_target_during_planning",
                 progress_semantics="commanded_waypoint_endpoints_not_measured_arrival")
            if not camera_started:
                camera_started = True
                await call_io(self.camera_hub.start)
            if not robot_started:
                robot_started = True
                await robot_call("configure", self.profile)
                await robot_call("start")
            if self.visualizer:
                self.visualizer.start()

            async def sample_states():
                while True:
                    state = await robot_call("get_state")
                    validate_state(state)
                    states.append(state)
                    if self.state_recorder_hook:
                        hooks.submit(self.state_recorder_hook, state)
                    first_state.set()
                    await asyncio.sleep(1 / self.profile.state_sample_hz)

            sampler = asyncio.create_task(sample_states())
            waiter = asyncio.create_task(first_state.wait())
            try:
                done, _ = await asyncio.wait((sampler, waiter), timeout=settings.inference_timeout_s,
                                            return_when=asyncio.FIRST_COMPLETED)
                if sampler in done:
                    sampler.result()
                if not first_state.is_set():
                    raise TimeoutError("Robot provided no initial state")
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
            last_pose = ScheduledPose(states[-1].position, states[-1].quaternion, 0, {})
            executor = MotionExecutor(DriverProxy(), self.profile, recorder_hook=record_control)
            progress.append(time.monotonic(), 0)
            if getattr(self, "trial", None) is not None:
                self.trial.start()

            async def infer_chunk(request_id):
                frames = await call_io(self.camera_hub.read)
                observed_at = float(frames["global"]["monotonic_timestamp"])
                state = min(states, key=lambda s: abs(s.timestamp - observed_at))
                if abs(state.timestamp - observed_at) > settings.max_state_camera_skew_s:
                    raise ValueError("Robot state and camera are not synchronized")
                timestamps = [state.timestamp] + [float(f["monotonic_timestamp"]) for f in frames.values()]
                if any(not math.isfinite(t) or t > time.monotonic() + .01 for t in timestamps):
                    raise ValueError("Invalid observation timestamp")
                oldest = min(timestamps)
                _reject_stale_observation(oldest, limit_s=settings.max_input_age_s, context="RACE input")
                observed_count = progress.at(observed_at)
                observation = self.observation_adapter.adapt(state.as_mapping(), frames)
                begin = time.monotonic()
                emit("request", request_id=request_id, observed_at=observed_at, completed_at_observation=observed_count)
                raw = await asyncio.wait_for(self.transport.infer(observation), settings.inference_timeout_s)
                values = candidate_array(raw, settings.num_candidates)
                for candidate in values:
                    points = self.action_adapter.adapt({"actions": candidate})
                    _validate_policy_waypoints(self.profile, state.position, state.quaternion, points)
                    if any(set(p.extras) - {"gripper"} for p in points):
                        raise ValueError("Unsupported action extras")
                latency_ms = (time.monotonic() - begin) * 1000
                await call_io(np.savez_compressed, self.race_log.parent / f"candidates_{request_id:06d}.npz",
                              candidates=values, observed_at=observed_at, completed_at_observation=observed_count,
                              observation_state=observation["observation/state"], infer_latency_ms=latency_ms)
                return {"id": request_id, "values": values, "count": observed_count, "oldest": oldest,
                        "observed_at": observed_at, "latency_ms": latency_ms, "frames": frames, "state": state}

            active = segment = pending_record = None
            segment_start = 0.0
            period = 1 / self.profile.control_hz
            next_tick = time.monotonic()
            await self._emit("START", {"started_at": started_at, "executor": "RACE_TCP"})
            while max_planner_steps is None or ticks < max_planner_steps:
                if sampler.done():
                    sampler.result()
                now = time.monotonic()
                if segment is not None:
                    lag = now - next_tick
                    if lag > settings.max_control_lateness_s:
                        raise TimeoutError(f"RACE control tick late by {lag:.3f}s")
                    elapsed = min(max(0, now - segment_start), segment.duration)
                    position, quaternion, grip = segment.sample(elapsed)
                    pose = ScheduledPose(position, quaternion, 0, {} if grip is None else {"gripper": grip})
                    _validate_scheduled_poses(self.profile, last_pose.position, last_pose.quaternion, [pose])
                    command_begin = time.monotonic()
                    await executor.execute_pose(pose)
                    if time.monotonic() - command_begin > settings.max_control_lateness_s:
                        raise TimeoutError("Robot command exceeded control lateness bound")
                    commands += 1
                    last_pose = pose
                    if elapsed >= segment.duration:
                        completed += 1
                        progress.append(time.monotonic(), completed)
                        active = active[:, 1:]
                        if not active.shape[1]:
                            active = None
                        emit("waypoint_complete", completed=completed)
                        segment = None
                if segment is None:
                    if inference is not None and inference.done():
                        reply = inference.result()
                        inference = None
                        _reject_stale_observation(reply["oldest"], limit_s=settings.max_observation_age_s,
                                                  context="RACE response")
                        discarded = completed - reply["count"]
                        if discarded < 0:
                            raise ValueError("Response progress is ahead of executor")
                        fresh = reply["values"][:, discarded:]
                        emit("response", request_id=reply["id"], discarded=discarded, accepted=bool(fresh.shape[1]),
                             infer_latency_ms=reply["latency_ms"], observation_age_s=time.monotonic() - reply["observed_at"])
                        if fresh.shape[1]:
                            active, pending_record = fresh, reply
                    if inference is None:
                        sequence += 1
                        inference = asyncio.create_task(infer_chunk(sequence))
                        await asyncio.sleep(0)
                    if active is not None:
                        state = await robot_call("get_state")
                        validate_state(state)
                        _reject_stale_observation(state.timestamp, limit_s=settings.max_input_age_s, context="planning state")
                        for candidate in active:
                            points = self.action_adapter.adapt({"actions": candidate})
                            _validate_policy_waypoints(self.profile, state.position, state.quaternion, points)
                        begin = time.monotonic()
                        segment = await call_io(plan_tcp, state, active, settings, self.profile)
                        planning_s = time.monotonic() - begin
                        if planning_s > settings.max_planning_s:
                            raise TimeoutError(f"Planning took {planning_s:.3f}s")
                        latest = await robot_call("get_state")
                        validate_state(latest)
                        drift_m = float(np.linalg.norm(latest.position - state.position))
                        drift_rad = float((Rotation.from_quat(latest.quaternion) * Rotation.from_quat(state.quaternion).inv()).magnitude())
                        if drift_m > settings.max_start_drift_m or drift_rad > settings.max_start_drift_rad:
                            raise ValueError("Measured pose moved too far during planning")
                        core = segment.core
                        active = active[core.selected_index:core.selected_index + 1]
                        replans += 1
                        fallbacks += int(not core.is_retimed)
                        emit("plan", selected_index=core.selected_index, curvature_costs=core.curvature_costs.tolist(),
                             planning_s=planning_s, first_waypoint_duration_s=segment.duration, reason=core.reason,
                             validation=core.validation, completed=completed, start_drift_m=drift_m, start_drift_rad=drift_rad,
                             measured_position=state.position.tolist(), measured_quaternion=state.quaternion.tolist(),
                             measured_twist=np.asarray(state.extras["tcp_velocity"]).tolist(),
                             first_target=active[0, 0].tolist(),
                             request_id=pending_record["id"] if pending_record is not None else None)
                        if pending_record is not None:
                            raw = {"actions": pending_record["values"][core.selected_index]}
                            points = self.action_adapter.adapt(raw)
                            if self.policy_action_recorder_hook:
                                hooks.submit(self.policy_action_recorder_hook, raw, points,
                                             {"infer_latency_ms": pending_record["latency_ms"],
                                              "recorded_monotonic_s": time.monotonic(), "recorded_wall_s": time.time()})
                            if self.visualizer:
                                self._submit_visualization(pending_record["frames"], pending_record["state"], points)
                            pending_record = None
                        segment_start = time.monotonic()
                        next_tick = segment_start
                ticks += 1
                now = time.monotonic()
                next_tick = max(next_tick + period, now)
                deadline = min(next_tick, segment_start + segment.duration) if segment is not None else next_tick
                await asyncio.sleep(max(0, deadline - time.monotonic()))
        except BaseException as exc:
            if log:
                emit("cancelled" if isinstance(exc, asyncio.CancelledError) else "error",
                     kind=type(exc).__name__, message=str(exc))
            raise
        finally:
            for task in (inference, sampler):
                if task is not None:
                    task.cancel()
            await asyncio.gather(*(t for t in (inference, sampler) if t is not None), return_exceptions=True)
            errors = []
            for function in ([self.robot.safe_stop] if robot_started else []) + ([self.camera_hub.stop] if camera_started else []):
                try:
                    await call_io(function)
                except BaseException as exc:
                    errors.append(exc)
            for function in (hooks.close, self.transport.close):
                try:
                    await function()
                except BaseException as exc:
                    errors.append(exc)
            if self.visualizer:
                try:
                    self.visualizer.close()
                except BaseException as exc:
                    errors.append(exc)
            if log:
                emit("stop", commands_sent=commands, completed=completed, replans=replans, fallbacks=fallbacks,
                     cleanup_errors=[str(e) for e in errors])
                log.close()
            self._preflight_capabilities = self._preflight_config = None
            self._camera_prestarted = self._robot_prestarted = False
            if errors:
                raise errors[0]
        return RunnerResult(ticks, commands, started_at, time.time())
