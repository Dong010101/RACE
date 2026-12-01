from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from race.deployment import task_spec
from race.server import CandidatePolicy, candidate_array, check_server, server_metadata
from race.tcp import plan_tcp, spatial_omega


def test_model_service_import_does_not_require_toppra():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-c", "import sys; sys.modules['toppra'] = None; import race.server; import race.trial"],
                   check=True, capture_output=True, text=True)


def settings(**kwargs):
    return replace(task_spec("flip")[1], **kwargs)


def profile():
    return SimpleNamespace(max_vel=.5, max_acc=.5, max_angular_vel=1., max_angular_acc=1., control_hz=100.)


def state(rotation=None, twist=None):
    return SimpleNamespace(position=np.zeros(3), quaternion=(rotation or Rotation.identity()).as_quat(),
                           extras={"tcp_velocity": np.zeros(6) if twist is None else twist})


def test_candidates_use_independent_calls_and_original_postprocessing():
    class Model:
        def __init__(self):
            self.calls = 0

        def infer(self, obs):
            assert obs["observation/state"][0] == 3
            obs["observation/state"][0] = 99
            self.calls += 1
            return {"actions": np.full((50, 7), self.calls, dtype=np.float32)}

    spec = settings()
    model = Model()
    policy = CandidatePolicy(model, server_metadata("flip", spec.train_config, 4))
    obs = {"observation/state": np.full(7, 3.)}
    result = policy.infer(obs)
    values = candidate_array(result, 4)
    assert model.calls == 4 and obs["observation/state"][0] == 3
    np.testing.assert_array_equal(values[:, 0, 0], [1, 2, 3, 4])
    assert result["race_timing"]["all_candidates_ms"] > 0


@pytest.mark.parametrize("field,value", [("num_steps", 1), ("num_candidates", 16),
                                         ("action_space", "joints"), ("config", "wrong"),
                                         ("target_semantics", "reached_joint_state")])
def test_wrong_model_contract_is_rejected(field, value):
    spec = settings()
    meta = server_metadata("flip", spec.train_config, spec.num_candidates)
    check_server(meta, spec)
    meta["race"][field] = value
    with pytest.raises(ValueError, match="mismatch"):
        check_server(meta, spec)


def test_candidate_corruption_and_compatibility_mismatch_are_rejected():
    values = np.zeros((4, 50, 7))
    with pytest.raises(ValueError, match="first candidate"):
        candidate_array({"actions": np.ones((50, 7)), "race_candidates": values}, 4)
    values[2, 3, 1] = np.nan
    with pytest.raises(ValueError, match="finite candidates"):
        candidate_array({"actions": values[0], "race_candidates": values}, 4)


def test_so3_branch_crossing_uses_short_rotation_and_keeps_gripper():
    initial = Rotation.from_rotvec([0, 0, np.pi - .01])
    targets = np.zeros((1, 3, 7))
    targets[0, :, 5] = -np.pi + np.array([.01, .02, .03])
    targets[0, :, 6] = [.02, .03, .04]
    plan = plan_tcp(state(initial), targets, settings(enable_topp=False), profile())
    p, quat, grip = plan.sample(plan.duration / 2)
    increment = (Rotation.from_quat(quat) * initial.inv()).as_rotvec()
    np.testing.assert_allclose(increment, [0, 0, .01], atol=1e-10)
    assert grip == .02
    error = Rotation.from_quat(plan.sample(plan.duration)[1]) * Rotation.from_rotvec(targets[0, 0, 3:6]).inv()
    assert error.magnitude() < 1e-10  # q and -q represent the same rotation


def test_world_angular_velocity_matches_finite_difference_rotation():
    r = np.array([.8, -.5, .3])
    rd = np.array([.4, .2, -.1])
    epsilon = 1e-6
    left = Rotation.from_rotvec(r - epsilon * rd)
    right = Rotation.from_rotvec(r + epsilon * rd)
    numerical = (right * left.inv()).as_rotvec() / (2 * epsilon)
    np.testing.assert_allclose(spatial_omega(r, rd), numerical, atol=1e-9)


def test_tcp_retime_preserves_measured_initial_velocity_and_endpoint():
    targets = np.zeros((2, 16, 7))
    targets[:, :, 0] = .005 * np.arange(1, 17)
    targets[:, :, 6] = .04
    # Candidate 1 contains bends and must not displace the smooth one.
    targets[1, :, 1] = .004 * np.sin(np.arange(1, 17))
    twist = np.array([.075, 0, 0, 0, 0, 0])
    plan = plan_tcp(state(twist=twist), targets, settings(num_candidates=2), profile())
    assert plan.core.is_retimed
    assert plan.core.selected_index == 0
    np.testing.assert_allclose(plan.core.trajectory(0, 1), twist, atol=1e-10)
    np.testing.assert_allclose(plan.sample(plan.duration)[0], targets[0, 0, :3], atol=1e-10)
    assert all(v <= 1.005 for k, v in plan.core.validation.items() if k.endswith("ratio"))


def test_tcp_rejects_missing_twist_and_chart_escape():
    targets = np.zeros((1, 16, 7))
    missing = state()
    missing.extras = {}
    with pytest.raises(ValueError, match="tcp_velocity"):
        plan_tcp(missing, targets, settings(), profile())
    targets[:, :, 3] = 2
    with pytest.raises(ValueError, match=r"SO\(3\)"):
        plan_tcp(state(), targets, settings(), profile())


def test_integer_negative_limits_and_task_model_mismatch_rejected(tmp_path):
    import json
    with pytest.raises(ValueError, match="max_planning"):
        settings(max_planning_s=-1)
    spec, _ = task_spec("flip")
    spec["model"]["train_config"] = task_spec("polish")[0]["model"]["train_config"]
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="training config"):
        task_spec("flip", path)
