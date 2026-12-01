from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from race import JointLimits, RACEConfig, RACEPlanner, RobotState
from race.dynamics import DiagonalDynamics, MujocoDynamics
from race.path import JointPath


def straight_planner(**kwargs):
    config = replace(RACEConfig(), **kwargs)
    return RACEPlanner(JointLimits([1], torque=[2]), DiagonalDynamics([1]), config)


def straight_points():
    return np.arange(1, 17)[:, None] * 0.01


def test_terminal_interval_matches_analytic_minimum_time_and_does_not_stop():
    planner = straight_planner()
    plan = planner.plan(RobotState([0], [0.2]), straight_points())
    assert plan.is_retimed, plan.reason
    # Independent bang-bang solution: distance .16, v0=vf=.2, a=1.8.
    expected = 2 * (np.sqrt(0.2**2 + 1.8 * 0.16) - 0.2) / 1.8
    assert plan.duration == pytest.approx(expected, rel=0.005)
    assert plan.trajectory.speeds[0] == 1
    assert plan.trajectory.speeds[-1] == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(plan.sample(0).qd, [0.2], atol=1e-12)
    np.testing.assert_allclose(plan.sample(plan.duration).q, [0.16], atol=1e-10)
    stop_plan = straight_planner(terminal_speed_max=0).plan(RobotState([0], [0.2]), straight_points())
    assert stop_plan.is_retimed
    assert stop_plan.duration > plan.duration
    np.testing.assert_allclose(stop_plan.sample(stop_plan.duration).qd, [0], atol=1e-7)


def test_asymmetric_torque_gravity_and_dense_velocity_constraints():
    def dynamics(q, qd, qdd):
        return np.asarray(qdd) + 0.4

    planner = RACEPlanner(JointLimits([0.5], torque=[[-1, 2]]), dynamics)
    plan = planner.plan(RobotState([0], [0.2]), straight_points())
    assert plan.is_retimed
    times = np.linspace(0, plan.duration, 4001)
    velocity = plan.trajectory(times, 1)
    torque = plan.trajectory(times, 2) + 0.4
    assert np.max(np.abs(velocity)) <= 0.5 * 1.006
    assert torque.min() >= -0.9 - 0.006
    assert torque.max() <= 1.8 + 0.006
    assert plan.validation["passed"]


def test_smoothness_exact_integral_and_initial_physical_velocity():
    state = RobotState([0, 0], [0.3, -0.2])
    points = np.array([[0.05, -0.02], [0.09, 0.04], [0.2, 0.01]])
    path = JointPath(state, points, 10)
    integral = sum(quad(lambda s: np.sum(path(s, 2)**2), a, b)[0] for a, b in zip(path.ss_waypoints[:2], path.ss_waypoints[1:3]))
    assert path.mean_squared_curvature(2) == pytest.approx(integral / 0.2, rel=1e-10)
    np.testing.assert_allclose(path(0, 1), state.qd)
    np.testing.assert_allclose(path(path.duration, 2), [0, 0], atol=1e-10)


def test_search_uses_current_state_excludes_gripper_and_has_stable_ties():
    state = RobotState([0], [0.2])
    smooth = straight_points()
    rough = smooth + 0.02 * (-1.0) ** np.arange(16)[:, None]
    candidates = np.stack([rough, smooth, smooth])
    grips = np.stack([np.zeros((16, 1)), np.ones((16, 1)), np.full((16, 1), 100)])
    plan = straight_planner().plan(state, candidates, grips)
    assert plan.selected_index == 1
    assert plan.curvature_costs[1] < plan.curvature_costs[0]
    np.testing.assert_allclose(plan.gripper, 1)
    without_tts = straight_planner(enable_tts=False).plan(state, candidates)
    assert without_tts.selected_index == 0


def test_infeasible_initial_state_has_explicit_one_waypoint_fallback():
    plan = straight_planner().plan(RobotState([0], [3]), straight_points())
    assert not plan.is_retimed
    assert plan.reason == "initial_state_uncontrollable_or_solver_failed"
    assert plan.duration == 0.05
    assert len(plan.waypoint_times) == 1
    np.testing.assert_allclose(plan.sample(0).q, [0.01])


def test_rest_initial_condition_is_not_silently_changed_to_make_path_feasible():
    # q'(0)=0 and x0=1 fixes the curvature acceleration; u cannot cancel it.
    plan = straight_planner().plan(RobotState([0], [0]), straight_points())
    assert not plan.is_retimed


def test_stationary_gripper_chunk_retains_dwell():
    points = np.zeros((1, 4, 1))
    grips = np.array([[[0], [0], [1], [1]]])
    plan = straight_planner().plan(RobotState([0], [0]), points, grips)
    assert plan.reason == "stationary_path_nominal_timing"
    assert plan.duration == 0.05
    np.testing.assert_equal(plan.sample(0).gripper, [0])


def test_exact_waypoint_time_mapping_sampling_and_gripper_boundaries():
    gripper = np.arange(16)[None, :, None]
    plan = straight_planner().plan(RobotState([0], [0.2]), straight_points(), gripper)
    for point, t in zip(straight_points(), plan.waypoint_times):
        np.testing.assert_allclose(plan.trajectory(float(t)), point, atol=1e-10)
    assert plan.sample(plan.waypoint_times[0] - 1e-8).gripper[0] == 0
    assert plan.sample(plan.waypoint_times[0] + 1e-8).gripper[0] == 1
    samples = plan.sample_times(333)
    assert samples[-1] == plan.duration
    assert np.all(np.diff(samples) > 0)
    assert np.all(samples <= plan.duration)
    np.testing.assert_allclose(plan.trajectory(plan.duration + 1), [0.16])
    with pytest.raises(ValueError):
        plan.sample(-0.01)


def test_torque_limits_cannot_be_silently_ignored():
    with pytest.raises(ValueError, match="inverse_dynamics"):
        RACEPlanner(JointLimits([1], torque=[2]))


@pytest.mark.parametrize("value", [np.nan, np.inf, 0, -1])
def test_invalid_frequency_rejected(value):
    with pytest.raises(ValueError):
        RACEConfig(policy_hz=value)


def test_malformed_candidates_and_limits_rejected():
    with pytest.raises(ValueError):
        JointLimits([1, 2], torque=[3])
    with pytest.raises(ValueError):
        straight_planner().plan(RobotState([0], [0]), np.array([[np.nan]]))
    with pytest.raises(ValueError):
        straight_planner().plan(RobotState([0], [0]), np.zeros((2, 4, 2)))


def test_mujoco_callback_matches_contact_free_inverse_dynamics():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string('''
      <mujoco><option gravity="0 0 -9.81"/><worldbody>
        <body><joint name="joint" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 1" size="0.05" mass="1"/>
        </body></worldbody></mujoco>''')
    callback = MujocoDynamics(model, ["joint"])
    data = mujoco.MjData(model)
    data.qpos[:] = 0.4
    data.qvel[:] = 0.3
    data.qacc[:] = 0.2
    mujoco.mj_inverse(model, data)
    np.testing.assert_allclose(callback([0.4], [0.3], [0.2]), data.qfrc_inverse, atol=1e-9)
    # Private state must not mutate another user's live simulation data.
    np.testing.assert_allclose(data.qpos, [0.4])
