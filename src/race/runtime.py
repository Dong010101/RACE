"""Single-flight sampling and waypoint-based receding-horizon execution.

This module does not drive hardware. Call advance() with measured state on the
planning thread; send its commands through the robot's existing low-level loop.
Planning is synchronous here and must not run inside a hard real-time servo.
"""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from race.planner import RACEPlanner
from race.types import Command, RobotState, finite_array


@dataclass(frozen=True)
class ChunkRequest:
    request_id: int
    observed_at: float
    completed_at_observation: int


@dataclass(frozen=True)
class ReceivedChunk:
    request: ChunkRequest
    q: np.ndarray
    gripper: np.ndarray | None
    discarded: int
    age_seconds: float

    @property
    def expired(self) -> bool:
        return self.q.shape[1] == 0


def align_chunk(request: ChunkRequest, q, gripper, now: float, completed: int) -> ReceivedChunk:
    """Trim by actual completed waypoints since observation, not nominal Hz.

    This follows the supplemental execution-progress logic and works when TOPP
    varies execution speed. Observation and progress must be captured together.
    """
    if not math.isfinite(now) or not math.isfinite(request.observed_at) or now < request.observed_at:
        raise ValueError("Chunk timestamps must be finite and ordered")
    if type(completed) is not int or type(request.completed_at_observation) is not int or request.completed_at_observation < 0 or completed < request.completed_at_observation:
        raise ValueError("Completed waypoint count must be a monotonic nonnegative integer")
    values = finite_array(q, "sampled joints", 3)
    grip = None
    if gripper is not None:
        grip = finite_array(gripper, "sampled gripper")
        if grip.ndim == 2:
            grip = grip[..., None]
        if grip.ndim != 3 or grip.shape[:2] != values.shape[:2]:
            raise ValueError("Sampled gripper and joint horizons differ")
    discard = completed - request.completed_at_observation
    return ReceivedChunk(request, values[:, discard:], None if grip is None else grip[:, discard:], discard, now - request.observed_at)


class AsyncSampler:
    """Run sample_fn(observation, num_candidates) off the execution thread.

    sample_fn must return {'q': [B,H,D], 'gripper': optional [B,H,G]} after
    denormalization. Sampling independence/batching belongs to the policy adapter.
    Explicit target semantics prevent accidentally treating commanded actions or
    Cartesian poses as measured reached joint states.
    """

    def __init__(self, sample_fn, num_candidates: int = 16, *, target_semantics: str):
        if target_semantics != "reached_joint_state":
            raise ValueError("RACE requires a policy trained on reached_joint_state targets")
        if type(num_candidates) is not int or num_candidates < 1:
            raise ValueError("num_candidates must be a positive integer")
        self.sample_fn = sample_fn
        self.num_candidates = num_candidates
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="race-sampler")
        self._future = None
        self._request = None
        self._next_id = 0
        self._closed = False

    @property
    def busy(self):
        return self._future is not None

    def start(self, observation, observed_at: float, completed: int) -> ChunkRequest:
        if self._closed or self.busy:
            raise RuntimeError("Sampler is closed or already has an outstanding request")
        if not math.isfinite(observed_at) or type(completed) is not int or completed < 0:
            raise ValueError("Invalid observation timestamp or waypoint progress")
        snapshot = deepcopy(observation)
        request = ChunkRequest(self._next_id, observed_at, completed)
        self._next_id += 1
        self._request = request
        self._future = self._pool.submit(self.sample_fn, snapshot, self.num_candidates)
        return request

    def poll(self, now: float, completed: int) -> ReceivedChunk | None:
        if self._future is None or not self._future.done():
            return None
        future, request = self._future, self._request
        self._future = self._request = None
        result = future.result()  # Worker errors must reach the caller.
        q = finite_array(result["q"], "sampled joints", 3)
        if len(q) != self.num_candidates:
            raise ValueError("Policy returned a different number of candidates than requested")
        return align_chunk(request, q, result.get("gripper"), now, completed)

    def close(self):
        self._closed = True
        if self._future is not None:
            self._future.cancel()
        # Running Python threads cannot be killed; adapters must implement their
        # own network timeout. Waiting here avoids abandoned model/network work.
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._future = self._request = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RecedingExecutor:
    """Replan after each reached waypoint; fallback also lasts one nominal step.

    Call advance(now, measured_state) BEFORE polling/inserting a newly sampled
    chunk. completed counts scheduled path waypoints, as in the supplement; it is
    not a task-success signal or a claim of perfect physical tracking.
    """

    def __init__(self, planner: RACEPlanner):
        self.planner = planner
        self.plan = None
        self.plan_started_at = 0.0
        self.completed = 0
        self._last_time = -math.inf
        self._last_request_id = -1
        self._last_observed_at = -math.inf
        self._last_gripper = None
        self.replans = 0
        self.fallbacks = 0

    def _check_time(self, now):
        if not math.isfinite(now) or now < self._last_time:
            raise ValueError("Execution clock must be finite and monotonic")
        self._last_time = now

    def _set_plan(self, now, state, q, gripper):
        self.plan = self.planner.plan(state, q, gripper)
        self.plan_started_at = now
        self.replans += 1
        self.fallbacks += int(not self.plan.is_retimed)

    def install(self, chunk: ReceivedChunk, now: float, state: RobotState) -> bool:
        self._check_time(now)
        request = chunk.request
        if request.observed_at > now:
            raise ValueError("Cannot install a chunk from a future observation")
        if request.request_id <= self._last_request_id or request.observed_at < self._last_observed_at:
            return False
        # If planning was queued after poll(), account for any additional progress.
        extra = self.completed - request.completed_at_observation - chunk.discarded
        if extra < 0:
            raise ValueError("Chunk progress is ahead of the executor")
        self._last_request_id = request.request_id
        self._last_observed_at = request.observed_at
        q = chunk.q[:, extra:]
        grip = None if chunk.gripper is None else chunk.gripper[:, extra:]
        if q.shape[1] == 0:
            return False  # Keep running the existing plan.
        self._set_plan(now, state, q, grip)
        return True

    def advance(self, now: float, state: RobotState) -> Command:
        self._check_time(now)
        if self.plan is not None:
            elapsed = now - self.plan_started_at
            reached = int(np.searchsorted(self.plan.waypoint_times, elapsed + 1e-12, side="right"))
            if reached:
                self.completed += reached
                remaining = self.plan.waypoints[reached:]
                grip = None if self.plan.gripper is None else self.plan.gripper[reached:]
                if len(remaining):
                    self._set_plan(now, state, remaining, None if grip is None else grip[None])
                else:
                    self._last_gripper = self.plan.sample(self.plan.duration).gripper
                    self.plan = None
            if self.plan is not None:
                command = self.plan.sample(now - self.plan_started_at)
                self._last_gripper = command.gripper
                return command
        # A hardware adapter must implement its normal hold/braking behavior.
        return Command(state.q.copy(), np.zeros_like(state.q), np.zeros_like(state.q), self._last_gripper)


class PolicyRunner:
    """Connect a reached-state policy to the receding executor.

    `continuous` starts the next inference immediately after consuming a reply
    (paper simulation setting). `lookahead` starts when the predicted progress
    during recent maximum latency reaches the open-loop horizon, or the plan is
    about to run out (supplemental hardware scheduling idea). Neither mode sleeps
    waiting for inference. The caller supplies a fresh observation/state snapshot
    and monotonic timestamp to each step().
    """

    def __init__(self, planner, sample_fn, *, target_semantics, schedule="continuous", open_loop_horizon=8, initial_latency=0.1):
        if schedule not in ("continuous", "lookahead"):
            raise ValueError("Unknown inference schedule")
        if type(open_loop_horizon) is not int or open_loop_horizon < 1:
            raise ValueError("open_loop_horizon must be a positive integer")
        if not math.isfinite(initial_latency) or initial_latency < 0:
            raise ValueError("initial_latency must be finite and nonnegative")
        self.executor = RecedingExecutor(planner)
        self.sampler = AsyncSampler(sample_fn, planner.config.num_candidates, target_semantics=target_semantics)
        self.schedule = schedule
        self.open_loop_horizon = open_loop_horizon
        self.latencies = deque([initial_latency], maxlen=10)
        self.last_request = None
        self.events = []

    def _should_infer(self, now):
        if self.sampler.busy:
            return False
        if self.schedule == "continuous" or self.executor.plan is None or self.last_request is None:
            return True
        plan = self.executor.plan
        elapsed = now - self.executor.plan_started_at
        latency = max(self.latencies)
        expected = int(np.searchsorted(plan.waypoint_times, elapsed + latency, side="right"))
        progress = self.executor.completed - self.last_request.completed_at_observation
        return plan.duration - elapsed <= latency or progress + expected >= self.open_loop_horizon

    def step(self, now: float, state: RobotState, observation) -> Command:
        command = self.executor.advance(now, state)
        received = self.sampler.poll(now, self.executor.completed)
        if received is not None:
            self.latencies.append(received.age_seconds)
            accepted = self.executor.install(received, now, state)
            self.events.append({"event": "received", "request_id": received.request.request_id,
                                "time": now, "age_seconds": received.age_seconds,
                                "discarded": received.discarded, "accepted": accepted})
            if accepted:
                command = self.executor.advance(now, state)
        if self._should_infer(now):
            self.last_request = self.sampler.start(observation, now, self.executor.completed)
            self.events.append({"event": "requested", "request_id": self.last_request.request_id,
                                "time": now, "completed": self.executor.completed})
        return command

    def close(self):
        self.sampler.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
