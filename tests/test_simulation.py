import json
from pathlib import Path

import numpy as np

from race.sim import load_settings, rollout, run_benchmark


ROOT = Path(__file__).resolve().parents[1]


def test_simulation_asset_and_paper_protocol_load():
    settings = load_settings(ROOT / "configs/simulation.json")
    assert settings.asset.is_file()
    assert settings.tasks == ("lift", "can", "square", "tool_hang")
    assert settings.action_horizon == 16
    assert settings.prediction_horizon == 32
    assert settings.frequencies == (20, 40, 80)


def test_race_rollout_is_deterministic_and_records_planning():
    settings = load_settings(ROOT / "configs/simulation.json")
    first = rollout(settings, "lift", "race", 20, 0)
    second = rollout(settings, "lift", "race", 20, 0)
    assert first["success"] and first["physics_steps"] > 0
    assert first["plan_time_ms_mean"] is not None
    np.testing.assert_allclose(first["final_q"], second["final_q"])
    assert first["duration_s"] == second["duration_s"]


def test_simulation_benchmark_writes_speedup_and_episode_records(tmp_path):
    report = run_benchmark(ROOT / "configs/simulation.json", tmp_path,
                           tasks=("lift",), methods=("race",), frequencies=(20,), rollouts=1)
    assert report == {"output": str(tmp_path), "episodes": 1, "points": 1, "successes": 1}
    episodes = json.loads((tmp_path / "episodes.json").read_text())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert episodes["episodes"][0]["reported_method"] == "race"
    assert summary["points"][0]["speedup_over_demonstration"] > 1
