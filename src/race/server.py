"""Independent stochastic OpenPI candidates, original transforms and 10-step decoder."""

import argparse
import copy
import json
import time
import numpy as np

from .deployment import add_sources, task_spec
from .model_contract import ACTION


def server_metadata(task, config, count, checkpoint=None):
    return {"task": task, "action": ACTION, "control_frequency_hz": 15,
            "race": {"protocol": "race-candidates-v1", "action_space": "absolute_tcp",
                     "action_horizon": 50, "output_action_dim": 7, "num_candidates": count,
                     "num_steps": 10, "decoder": "stochastic_10_step", "config": config,
                     "checkpoint": str(checkpoint) if checkpoint is not None else None,
                     "sampling": "sequential_independent", "target_semantics": ACTION}}


def check_server(metadata, settings):
    expected = server_metadata(settings.task, settings.train_config, settings.num_candidates)
    for key in ("task", "action", "control_frequency_hz"):
        if metadata.get(key) != expected[key]:
            raise ValueError(f"Server {key} mismatch")
    actual = metadata.get("race", {})
    for key, value in expected["race"].items():
        if key != "checkpoint" and actual.get(key) != value:
            raise ValueError(f"Server race.{key} mismatch; use race.server with matching task/candidates")


def candidate_array(response, count, horizon=50):
    values = np.asarray(response.get("race_candidates"), dtype=np.float64)
    if values.shape != (count, horizon, 7) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite candidates[{count},{horizon},7]")
    first = np.asarray(response.get("actions"), dtype=np.float64)
    if first.shape != (horizon, 7) or not np.array_equal(first, values[0]):
        raise ValueError("actions must equal the first candidate for transport compatibility")
    return values.copy()


class CandidatePolicy:
    def __init__(self, policy, metadata):
        self.policy, self.metadata = policy, metadata

    def infer(self, observation):
        started = time.monotonic()
        candidates = []
        for _ in range(self.metadata["race"]["num_candidates"]):
            result = self.policy.infer(copy.deepcopy(observation))
            action = np.asarray(result["actions"])
            if action.shape != (50, 7) or not np.isfinite(action).all():
                raise ValueError("OpenPI must return finite, postprocessed absolute actions[50,7]")
            candidates.append(action.copy())
        values = np.stack(candidates)
        return {"actions": values[0], "race_candidates": values,
                "race_timing": {"all_candidates_ms": (time.monotonic() - started) * 1000}}

    def reset(self):
        if hasattr(self.policy, "reset"):
            self.policy.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("flip", "polish"))
    parser.add_argument("--config", help="RACE task JSON")
    parser.add_argument("--checkpoint")
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8027)
    parser.add_argument("--inspect", action="store_true", help="Check assets/transforms without loading weights")
    args = parser.parse_args()
    spec, settings = task_spec(args.task, args.config)
    count = args.candidates if args.candidates is not None else settings.num_candidates
    if count < 1:
        parser.error("candidates must be positive")
    checkpoint = args.checkpoint or spec["model"]["checkpoint"]
    add_sources(openpi=True)
    from .model_contract import load_config
    config = load_config(settings.train_config, checkpoint)
    metadata = {**config.policy_metadata, **server_metadata(args.task, config.name, count, checkpoint)}
    if args.inspect:
        print(json.dumps(metadata, indent=2))
        return
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    policy = create_trained_policy(config, checkpoint, sample_kwargs={"num_steps": 10})
    WebsocketPolicyServer(CandidatePolicy(policy, metadata), host=args.host, port=args.port,
                          metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
