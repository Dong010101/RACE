"""Task profiles and local source discovery; no hardware or OpenPI imports."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def source_root(name, override=None):
    env_key = "FORCEBENCH" if name == "ForceBenchWeb" else name.upper()
    env = os.environ.get(f"RACE_{env_key}_ROOT")
    candidates = [Path(override or env)] if override or env else [ROOT.parent / name, ROOT.parent.parent / name]
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    raise FileNotFoundError(f"Cannot find {name}; specify its root. Checked: {candidates}")


def add_sources(*, forcebench=None, openpi=False):
    if forcebench is not None:
        sys.path.insert(0, str(forcebench))
    if openpi:
        root = source_root("openpi")
        for path in (root / "src", root / "packages/openpi-client/src"):
            sys.path.insert(0, str(path))


@dataclass(frozen=True)
class TCPSettings:
    task: str
    train_config: str
    action_hz: float = 15.0
    num_candidates: int = 4
    planning_horizon: int = 16
    score_horizon: int = 8
    gridpoints_per_waypoint: int = 20
    enable_topp: bool = True
    enable_tts: bool = True
    rotation_length_m: float = 0.1
    chart_radius_rad: float = 1.5
    limit_margin: float = 0.9
    inference_timeout_s: float = 30.0
    max_input_age_s: float = 0.25
    max_observation_age_s: float = 2.0
    max_state_camera_skew_s: float = 0.05
    max_planning_s: float = 0.5
    max_control_lateness_s: float = 0.1
    max_start_drift_m: float = 0.01
    max_start_drift_rad: float = 0.05
    max_policy_step_m: float = 0.035
    max_policy_step_rad: float = 0.06
    gripper_command_threshold: float = 0.02

    def __post_init__(self):
        if self.task not in ("flip", "polish"):
            raise ValueError("Unknown task")
        for name in ("num_candidates", "planning_horizon", "score_horizon", "gridpoints_per_waypoint"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in vars(self).items():
            if name in ("task", "train_config"):
                continue
            if name in ("enable_topp", "enable_tts"):
                if type(value) is not bool:
                    raise ValueError(f"{name} must be boolean")
                continue
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.chart_radius_rad >= math.pi or self.limit_margin > 1:
            raise ValueError("chart radius must be < pi; limit margin must be <= 1")
        if not math.isclose(self.action_hz, 15):
            raise ValueError("These checkpoints were trained at 15 Hz")
        if not self.train_config:
            raise ValueError("train_config is required")


def task_spec(task, path=None):
    from .model_contract import TASKS
    document = json.loads(Path(path or ROOT / "configs" / f"{task}.json").read_text())
    if document["task"] != task:
        raise ValueError("task and profile do not match")
    if (document["model"]["train_config"] != TASKS[task][0]
            or document["model"]["decoder"] != "stochastic_10_step"):
        raise ValueError("task requires its checked training config and original 10-step decoder")
    settings = TCPSettings(task=task, train_config=document["model"]["train_config"], **document["execution"])
    return document, settings
