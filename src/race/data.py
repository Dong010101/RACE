"""Relabel RoboMimic demonstrations with reached joint states without time shifts."""

import argparse
import json
from pathlib import Path

import numpy as np

from race.types import finite_array


def reached_targets(q, next_q=None):
    """Return observation indices and reached q[t+1] labels within ONE episode.

    next_obs supplies an actual final transition. Without it the final current
    observation is dropped; repeating it would fabricate a terminal reached state.
    """
    current = finite_array(q, "q", 2)
    if next_q is not None:
        following = finite_array(next_q, "next_q", 2)
        if following.shape != current.shape:
            raise ValueError("obs and next_obs shapes differ")
        return np.arange(len(current)), following
    if len(current) < 2:
        raise ValueError("Need at least two observations without next_obs")
    return np.arange(len(current) - 1), current[1:].copy()


def chunk_targets(targets, horizon: int):
    """Build per-start targets and a validity mask; never cross episode boundaries."""
    values = finite_array(targets, "targets", 2)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    index = np.arange(len(values))[:, None] + np.arange(horizon)[None]
    valid = index < len(values)
    return values[np.minimum(index, len(values) - 1)], valid


def relabel_hdf5(source, destination, *, joint_key="robot0_joint_pos", gripper_key=None, command_gripper_index=None):
    """Produce a standalone RoboMimic-format training file with new actions.

    Require next_obs/<joint_key>, avoiding silent image/action misalignment and
    final-step fabrication. Use reached gripper observations OR explicitly retain
    a command column; the latter is documented as a gripper-specific deviation.
    Original actions, train/valid masks, attributes and observations are retained.
    """
    import h5py

    source, destination = Path(source), Path(destination)
    if gripper_key is not None and command_gripper_index is not None:
        raise ValueError("Choose reached gripper states or commanded gripper, not both")
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError("Output must be a new file distinct from the input")
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    created = False
    try:
        with h5py.File(source, "r") as src:
            if "data" not in src or not len(src["data"]):
                raise ValueError("Expected nonempty RoboMimic data/demo_* groups")
            with h5py.File(destination, "x") as dst:
                created = True
                for key, value in src.attrs.items():
                    dst.attrs[key] = value
                for name in src:
                    src.copy(name, dst)
                for name in dst["data"]:
                    demo = dst["data"][name]
                    if f"next_obs/{joint_key}" not in demo:
                        raise ValueError(f"{name}: missing next_obs/{joint_key}; replay/extract true next observations first")
                    _, labels = reached_targets(demo[f"obs/{joint_key}"][()], demo[f"next_obs/{joint_key}"][()])
                    commands = finite_array(demo["actions"][()], "actions", 2)
                    if len(commands) != len(labels):
                        raise ValueError(f"{name}: action/observation lengths differ")
                    if gripper_key is not None:
                        grip = finite_array(demo[f"next_obs/{gripper_key}"][()], "reached gripper")
                        if grip.ndim == 1:
                            grip = grip[:, None]
                        if grip.ndim != 2 or len(grip) != len(labels):
                            raise ValueError("Gripper and joint lengths differ")
                        labels = np.concatenate((labels, grip), axis=1)
                    elif command_gripper_index is not None:
                        index = command_gripper_index
                        if not -commands.shape[1] <= index < commands.shape[1]:
                            raise ValueError("Gripper action index out of bounds")
                        labels = np.column_stack((labels, commands[:, index]))
                    if "actions_command" in demo:
                        raise ValueError("Input already contains actions_command; refusing repeated relabeling")
                    demo.move("actions", "actions_command")
                    demo.create_dataset("actions", data=labels, compression="gzip")
                    demo.attrs["race_arm_dof"] = demo[f"obs/{joint_key}"].shape[1]
                    count += len(labels)
                dst.attrs["race_target_semantics"] = "reached_joint_state"
                dst.attrs["race_relabel"] = json.dumps({
                    "source": str(source.resolve()), "joint_key": joint_key,
                    "gripper_key": gripper_key, "command_gripper_index": command_gripper_index,
                    "temporal_alignment": "obs[t] -> next_obs[t]", "transitions": count,
                })
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
    return {"output": str(destination), "transitions": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--joint-key", default="robot0_joint_pos")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gripper-key", help="next_obs field containing reached gripper state")
    group.add_argument("--command-gripper-index", type=int, help="Explicitly retain this original command column")
    group.add_argument("--arm-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(relabel_hdf5(args.source, args.destination, joint_key=args.joint_key, gripper_key=args.gripper_key, command_gripper_index=args.command_gripper_index), indent=2))


if __name__ == "__main__":
    main()
