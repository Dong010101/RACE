"""Prepare optional Robomimic assets and validate the local RACE simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request
import urllib.error


ROOT = Path(__file__).resolve().parents[1]


def validate_asset(path):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(path))
    return {"path": str(path), "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
            "timestep_s": float(model.opt.timestep), "sites": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]}


DATASET_URL = "https://huggingface.co/datasets/amandlek/robomimic/resolve/main/v1.5/{task}/ph/low_dim_v15.hdf5?download=true"


def validate_robomimic_file(path):
    """Check the RoboMimic low-dimensional structure without loading arrays."""
    import h5py

    with h5py.File(path, "r") as handle:
        if "data" not in handle:
            raise ValueError(f"RoboMimic file has no data group: {path}")
        demos = sorted(handle["data"].keys())
        if not demos:
            raise ValueError(f"RoboMimic file has no demonstrations: {path}")
        sample_counts = []
        obs_keys = None
        action_shape = None
        for name in demos:
            demo = handle["data"][name]
            if "actions" not in demo or "obs" not in demo:
                raise ValueError(f"Missing actions or obs in {path}:{name}")
            count = int(demo["actions"].shape[0])
            sample_counts.append(count)
            current_obs_keys = sorted(demo["obs"].keys())
            obs_keys = current_obs_keys if obs_keys is None else obs_keys
            if current_obs_keys != obs_keys:
                raise ValueError(f"Observation keys differ in {path}:{name}")
            action_shape = list(demo["actions"].shape) if action_shape is None else action_shape
            if list(demo["actions"].shape[1:]) != action_shape[1:]:
                raise ValueError(f"Action dimensions differ in {path}:{name}")
    return {"file": str(path), "demos": len(demos), "min_samples": min(sample_counts),
            "max_samples": max(sample_counts), "total_samples": sum(sample_counts),
            "obs_keys": obs_keys, "action_shape": action_shape}


def prepare_robomimic(output, tasks):
    """Download the official v1.5 PH low-dimensional files with a manifest."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": "race-robomimic-assets-v1", "source": "amandlek/robomimic v1.5",
                "dataset_type": "proficient-human", "observation_type": "low_dim", "files": []}
    for task in tasks:
        url = DATASET_URL.format(task=task)
        destination = output / task / "ph" / "low_dim_v15.hdf5"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file():
            temporary = destination.with_suffix(".download")
            try:
                urllib.request.urlretrieve(url, temporary)
                temporary.replace(destination)
            except (urllib.error.URLError, OSError):
                temporary.unlink(missing_ok=True)
                raise
        import hashlib
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        manifest["files"].append({"task": task, "path": str(destination.relative_to(output)),
                                  "url": url, "bytes": destination.stat().st_size, "sha256": digest,
                                  **{key: value for key, value in validate_robomimic_file(destination).items()
                                     if key != "file"}})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"root": str(output), "tasks": list(tasks), "manifest": str(output / "manifest.json"),
            "files": manifest["files"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=ROOT / "assets/sim/race7.xml")
    parser.add_argument("--robomimic-dir", type=Path, default=ROOT / "assets/robomimic")
    parser.add_argument("--download-robomimic", action="store_true")
    parser.add_argument("--validate-robomimic", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=["lift", "can", "square", "tool_hang"])
    args = parser.parse_args()
    report = {"schema_version": "race-simulation-setup-v1", "asset": validate_asset(args.asset)}
    if args.download_robomimic:
        report["robomimic"] = prepare_robomimic(args.robomimic_dir, args.tasks)
    elif args.validate_robomimic:
        validations = []
        for task in args.tasks:
            path = args.robomimic_dir / task / "ph" / "low_dim_v15.hdf5"
            if not path.is_file():
                raise FileNotFoundError(path)
            validations.append(validate_robomimic_file(path))
        report["robomimic"] = {"root": str(args.robomimic_dir), "ready": True,
                                "files": validations}
    else:
        report["robomimic"] = {"root": str(args.robomimic_dir), "ready": args.robomimic_dir.is_dir(),
                                "message": "Use --download-robomimic to fetch the official files"}
    output = ROOT / "artifacts/simulation_setup.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
