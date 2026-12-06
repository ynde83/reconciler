# psi math for drift detection, pure numpy
from dataclasses import dataclass

import numpy as np

# replaces zero shares so log() and division stay finite
EPS = 1e-6


# result of one window check
@dataclass
class DriftReport:
    psi_by_feature: dict[str, float]
    drifted_features: list[str]
    drift_score: float  # mean psi over drifted features, 0.0 if none
    is_drift: bool


# splits values into bins by baseline edges and returns the share of each bin
def bin_shares(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    # drop nan and inf
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError("no any values to split")

    # same binning rule as the trainer
    idx = np.searchsorted(inner_edges, values, side="right")
    counts = np.bincount(idx, minlength=len(inner_edges) + 1)

    return counts / counts.sum()


# psi of one feature: baseline shares vs shares in the window
def psi(expected_probs, actual_values, inner_edges):
    actual_probs = bin_shares(actual_values, inner_edges)

    a = np.maximum(actual_probs, EPS)
    e = np.maximum(np.asarray(expected_probs, dtype=float), EPS)

    if len(a) != len(e):
        raise ValueError(
            f"baskets in the window {len(a)}, in baseline {len(e)}: please check edges"
        )

    value = np.sum((a - e) * np.log(a / e))

    return float(value)


# psi for every baseline feature, drift if at least min_drifted features exceed the threshold
def check_drift(
    window: dict[str, np.ndarray],
    baseline: dict,
    psi_threshold: float = 0.2,
    min_drifted: int = 3,
) -> DriftReport:
    psi_by_feature = {}
    for name, stats in baseline["features"].items():
        psi_by_feature[name] = psi(stats["props"], window[name], stats["edges"])

    drifted_features = [
        name for name, value in psi_by_feature.items() if value > psi_threshold
    ]

    drift_score = (
        float(np.mean([psi_by_feature[n] for n in drifted_features]))
        if drifted_features
        else 0.0
    )

    return DriftReport(
        psi_by_feature=psi_by_feature,
        drifted_features=drifted_features,
        drift_score=drift_score,
        is_drift=len(drifted_features) >= min_drifted,
    )
