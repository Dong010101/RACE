import numpy as np
import pytest

from race.data import chunk_targets, reached_targets, relabel_hdf5
from race.metrics import episode_metrics


def test_next_state_alignment_and_missing_terminal_transition():
    q = np.array([[0], [1], [2]])
    index, target = reached_targets(q)
    np.testing.assert_array_equal(index, [0, 1])
    np.testing.assert_array_equal(target, [[1], [2]])
    index, target = reached_targets(q, [[1], [2], [3]])
    np.testing.assert_array_equal(index, [0, 1, 2])
    np.testing.assert_array_equal(target, [[1], [2], [3]])
    chunks, mask = chunk_targets(target, 2)
    np.testing.assert_array_equal(chunks[-1], [[3], [3]])
    np.testing.assert_array_equal(mask[-1], [True, False])


def make_dataset(path, include_next=True):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as file:
        file.attrs["example"] = "retained"
        file.create_dataset("mask/train", data=np.array([b"demo_0"]))
        for number in range(2):
            demo = file.create_group(f"data/demo_{number}")
            demo.create_dataset("obs/robot0_joint_pos", data=np.array([[0], [1], [2]]) + number * 10)
            if include_next:
                demo.create_dataset("next_obs/robot0_joint_pos", data=np.array([[1], [2], [3]]) + number * 10)
            demo.create_dataset("actions", data=np.array([[10, 0], [20, 1], [30, 0]]))


def test_hdf5_conversion_preserves_input_masks_commands_and_episode_boundaries(tmp_path):
    h5py = pytest.importorskip("h5py")
    source, output = tmp_path / "original.h5", tmp_path / "states.h5"
    make_dataset(source)
    original = source.read_bytes()
    report = relabel_hdf5(source, output, command_gripper_index=-1)
    assert report["transitions"] == 6
    assert source.read_bytes() == original
    with h5py.File(output) as file:
        np.testing.assert_array_equal(file["data/demo_0/actions"], [[1, 0], [2, 1], [3, 0]])
        np.testing.assert_array_equal(file["data/demo_1/actions"], [[11, 0], [12, 1], [13, 0]])
        np.testing.assert_array_equal(file["data/demo_0/actions_command"][:, 0], [10, 20, 30])
        assert file["mask/train"][0] == b"demo_0"
        assert file.attrs["race_target_semantics"] == "reached_joint_state"
    with pytest.raises(FileExistsError):
        relabel_hdf5(source, output)


def test_missing_next_obs_fails_without_leaving_partial_dataset(tmp_path):
    source, output = tmp_path / "original.h5", tmp_path / "states.h5"
    make_dataset(source, include_next=False)
    with pytest.raises(ValueError, match="missing next_obs"):
        relabel_hdf5(source, output)
    assert not output.exists()
    assert source.exists()


def test_metrics_exclude_failed_durations_from_speedup_and_expose_both_ratios():
    report = episode_metrics([1, 0, 1], [2, 50, 4], [6, 12])
    assert report["success_rate"] == pytest.approx(2 / 3)
    assert report["speedup_demo_over_successful"] == 3
    assert report["duration_ratio_successful_over_demo"] == pytest.approx(1 / 3)
    assert episode_metrics([0], [50], [10])["speedup_demo_over_successful"] is None
