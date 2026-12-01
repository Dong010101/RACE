"""Keep the paper's inconsistent SOD conventions explicit."""

import numpy as np

from race.types import finite_array


def episode_metrics(success, duration_seconds, demonstration_seconds):
    success = np.asarray(success)
    durations = finite_array(duration_seconds, "episode durations", 1)
    demos = finite_array(demonstration_seconds, "demonstration durations", 1)
    if success.shape != durations.shape or not np.isin(success, [0, 1]).all():
        raise ValueError("Success must contain one boolean/0/1 per episode")
    if np.any(durations <= 0) or np.any(demos <= 0):
        raise ValueError("Durations must be positive")
    successful = durations[success.astype(bool)]
    mean_success = float(np.mean(successful)) if len(successful) else None
    mean_demo = float(np.mean(demos))
    return {
        "episodes": len(durations), "success_rate": float(np.mean(success)),
        "mean_successful_duration_s": mean_success, "mean_demonstration_duration_s": mean_demo,
        # Main-text figures use >1 to mean faster; Appendix E.5 writes the inverse.
        "speedup_demo_over_successful": None if mean_success is None else mean_demo / mean_success,
        "duration_ratio_successful_over_demo": None if mean_success is None else mean_success / mean_demo,
    }
