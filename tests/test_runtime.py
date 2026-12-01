from threading import Event

import numpy as np
import pytest

from race import JointLimits, RACEConfig, RACEPlanner, RobotState
from race.dynamics import DiagonalDynamics
from race.runtime import AsyncSampler, ChunkRequest, PolicyRunner, RecedingExecutor, align_chunk


def test_delay_discards_actual_progress_and_gripper_together():
    values = np.arange(12).reshape(1, 6, 2)
    gripper = np.arange(6).reshape(1, 6, 1)
    received = align_chunk(ChunkRequest(0, 1.0, 20), values, gripper, 1.1, 24)
    assert received.discarded == 4  # 0.1 sec at nominal 20 Hz would incorrectly drop 2.
    np.testing.assert_array_equal(received.q, values[:, 4:])
    np.testing.assert_array_equal(received.gripper, gripper[:, 4:])
    assert received.age_seconds == pytest.approx(0.1)
    assert align_chunk(ChunkRequest(0, 1, 20), values, gripper, 2, 26).expired


def test_async_worker_does_not_block_execution_and_freezes_observation():
    entered, release = Event(), Event()
    observed = []

    def sample(obs, count):
        entered.set()
        assert release.wait(3)
        observed.append(obs["q"].copy())
        return {"q": np.zeros((count, 4, 1))}

    obs = {"q": np.array([1.0])}
    with AsyncSampler(sample, 2, target_semantics="reached_joint_state") as sampler:
        try:
            sampler.start(obs, 0, 0)
            assert entered.wait(3)
            obs["q"][:] = 10
            assert sampler.poll(0.1, 1) is None
            with pytest.raises(RuntimeError):
                sampler.start(obs, 0.1, 1)
        finally:
            release.set()
        sampler._future.result(timeout=3)
        result = sampler.poll(0.2, 2)
        assert result.q.shape == (2, 2, 1)
        assert result.discarded == 2
    np.testing.assert_array_equal(observed[0], [1])


def test_worker_exception_surfaces_and_sampler_can_recover():
    def fail(*args):
        raise RuntimeError("policy failed")

    with AsyncSampler(fail, target_semantics="reached_joint_state") as sampler:
        sampler.start({}, 0, 0)
        with pytest.raises(RuntimeError, match="policy failed"):
            sampler._future.result(timeout=3)
        with pytest.raises(RuntimeError, match="policy failed"):
            sampler.poll(1, 0)
        assert not sampler.busy


def test_command_policy_rejected():
    with pytest.raises(ValueError, match="reached_joint_state"):
        AsyncSampler(lambda *a: None, target_semantics="commanded_action")


def executor_fixture(config=None):
    planner = RACEPlanner(JointLimits([1], torque=[2]), DiagonalDynamics([1]), config)
    executor = RecedingExecutor(planner)
    values = (np.arange(1, 17) * 0.01)[None, :, None]
    state = RobotState([0], [0.2])
    received = align_chunk(ChunkRequest(0, 0, 0), values, None, 0, 0)
    assert executor.install(received, 0, state)
    return executor, state, values


def test_replanning_uses_measured_state_and_progress():
    executor, _, _ = executor_fixture()
    boundary = executor.plan.waypoint_times[0]
    measured = RobotState([0.0102], [0.22])
    command = executor.advance(float(boundary), measured)
    assert executor.completed == 1
    assert executor.replans == 2
    assert executor.plan.is_retimed
    np.testing.assert_allclose(command.q, measured.q)
    np.testing.assert_allclose(command.qd, measured.qd)


def test_expired_and_out_of_order_replies_preserve_current_plan():
    executor, state, values = executor_fixture()
    original = executor.plan
    stale = align_chunk(ChunkRequest(0, 0, 0), values, None, 0.01, 0)
    assert not executor.install(stale, 0.01, state)
    assert executor.plan is original
    executor.completed = 16
    expired = align_chunk(ChunkRequest(1, 0, 0), values, None, 0.02, 16)
    assert not executor.install(expired, 0.02, state)
    assert executor.plan is original
    with pytest.raises(ValueError):
        executor.advance(0.01, state)


def test_fallback_retries_after_one_nominal_waypoint_and_keeps_gripper():
    planner = RACEPlanner(JointLimits([1], torque=[2]), DiagonalDynamics([1]), RACEConfig(enable_topp=False))
    executor = RecedingExecutor(planner)
    values = np.array([[[0.01], [0.02]]])
    grips = np.array([[[0.0], [1.0]]])
    chunk = align_chunk(ChunkRequest(0, 0, 0), values, grips, 0, 0)
    state = RobotState([0], [0])
    executor.install(chunk, 0, state)
    np.testing.assert_allclose(executor.advance(0, state).gripper, [0])
    command = executor.advance(0.05, RobotState([0.01], [0]))
    assert executor.completed == 1
    assert executor.fallbacks == 2
    np.testing.assert_allclose(command.q, [0.02])
    np.testing.assert_allclose(command.gripper, [1])
    held = executor.advance(0.1, RobotState([0.02], [0]))
    assert executor.plan is None
    assert executor.completed == 2
    np.testing.assert_allclose(held.gripper, [1])


def test_policy_runner_continues_old_plan_while_next_inference_waits():
    release = Event()
    calls = []

    def sample(obs, count):
        calls.append(obs)
        if len(calls) > 1:
            assert release.wait(3)
        return {"q": np.broadcast_to((np.arange(1, 17) * 0.01)[None, :, None], (count, 16, 1))}

    planner = RACEPlanner(JointLimits([1], torque=[2]), DiagonalDynamics([1]))
    state = RobotState([0], [0.2])
    with PolicyRunner(planner, sample, target_semantics="reached_joint_state") as runner:
        try:
            runner.step(0, state, {"frame": 0})
            runner.sampler._future.result(timeout=3)
            first = runner.step(0.001, state, {"frame": 1})
            later = runner.step(0.005, state, {"frame": 2})
            assert runner.sampler.busy
            assert later.q[0] > first.q[0]
            assert runner.events[1]["accepted"]
        finally:
            release.set()


def test_lookahead_schedule_waits_until_horizon_or_latency_threshold():
    def sample(obs, count):
        return {"q": np.broadcast_to((np.arange(1, 17) * 0.01)[None, :, None], (count, 16, 1))}

    planner = RACEPlanner(JointLimits([1], torque=[2]), DiagonalDynamics([1]))
    state = RobotState([0], [0.2])
    with PolicyRunner(planner, sample, target_semantics="reached_joint_state", schedule="lookahead", initial_latency=0.01) as runner:
        runner.step(0, state, {})
        runner.sampler._future.result(timeout=3)
        runner.step(0.001, state, {})
        assert not runner.sampler.busy
        assert not runner._should_infer(0.005)
        assert runner._should_infer(runner.executor.plan.duration - 0.005)
