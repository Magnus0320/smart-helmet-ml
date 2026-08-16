"""
metrics.py -- Evaluation metrics for the E2 harness.

Per PROJECT_NOTES.md's working agreements: never report accuracy alone. This module
provides macro-F1, per-class recall with bootstrap CIs, the confusion matrix,
a false-alarm-rate proxy, and calibration (ECE) -- the minimum set the project
requires for any reported number.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import f1_score, recall_score

SAFE_CLASS_INDEX = 0


def macro_f1(y_true, y_pred, n_classes: int) -> float:
    labels = list(range(n_classes))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_recall(y_true, y_pred, n_classes: int) -> np.ndarray:
    labels = list(range(n_classes))
    return recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)


def bootstrap_recall_ci(y_true, y_pred, n_classes: int, n_boot: int = 1000,
                         seed: int = 0, alpha: float = 0.05):
    """Per-class recall with bootstrap CIs, resampled within each true class
    so classes with few examples still get a CI reflecting that scarcity."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    point = per_class_recall(y_true, y_pred, n_classes)
    lo = np.full(n_classes, np.nan)
    hi = np.full(n_classes, np.nan)

    for c in range(n_classes):
        idx = np.where(y_true == c)[0]
        if len(idx) == 0:
            continue
        boots = np.empty(n_boot)
        correct = (y_pred[idx] == c).astype(np.float64)
        for b in range(n_boot):
            sample = rng.choice(correct, size=len(correct), replace=True)
            boots[b] = sample.mean()
        lo[c] = np.percentile(boots, 100 * alpha / 2)
        hi[c] = np.percentile(boots, 100 * (1 - alpha / 2))

    return point, lo, hi


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    labels = list(range(n_classes))
    return sk_confusion_matrix(y_true, y_pred, labels=labels)


def false_alarm_rate(y_true, y_pred, safe_class: int = SAFE_CLASS_INDEX) -> float:
    """Fraction of true-Safe windows the model classifies as any hazard class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    safe_idx = np.where(y_true == safe_class)[0]
    if len(safe_idx) == 0:
        return float("nan")
    return float(np.mean(y_pred[safe_idx] != safe_class))


def false_alarms_per_hour(fpr: float, windows_per_hour: float) -> float:
    """Converts a per-window false-positive rate to an approximate hourly rate.

    ASSUMPTION, stated because it matters: this assumes independent,
    non-overlapping windows sampled continuously at `windows_per_hour`. v0.1's
    generator has no session/cadence concept (PROJECT_NOTES.md: "Real cadence is not
    1 Hz"), so this is a labelled proxy for E2, not the real E3 measurement
    which requires actual continuous recordings.
    """
    if np.isnan(fpr):
        return float("nan")
    return fpr * windows_per_hour


def expected_calibration_error(y_true, probs: np.ndarray, n_bins: int = 15) -> float:
    """Standard ECE: bins predictions by max softmax confidence, compares
    bin-average confidence to bin-average accuracy."""
    y_true = np.asarray(y_true)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


def quantization_gap(y_true, y_pred_float, y_pred_int8, n_classes: int) -> dict:
    f1_float = macro_f1(y_true, y_pred_float, n_classes)
    f1_int8 = macro_f1(y_true, y_pred_int8, n_classes)
    agreement = float(np.mean(np.asarray(y_pred_float) == np.asarray(y_pred_int8)))
    return {
        "macro_f1_float": f1_float,
        "macro_f1_int8": f1_int8,
        "gap_pp": (f1_float - f1_int8) * 100.0,
        "float_int8_agreement": agreement,
    }


@dataclass
class SeedResult:
    macro_f1: float
    per_class_recall: np.ndarray
    false_alarm_rate: float
    ece: float
    confusion: np.ndarray


@dataclass
class AggregateResult:
    macro_f1_mean: float
    macro_f1_std: float
    per_class_recall_mean: np.ndarray
    per_class_recall_std: np.ndarray
    false_alarm_rate_mean: float
    false_alarm_rate_std: float
    ece_mean: float
    ece_std: float
    n_seeds: int
    seed_results: list = field(default_factory=list)


def aggregate_over_seeds(seed_results: list) -> AggregateResult:
    """PROJECT_NOTES.md: 'Report mean +/- std over >=5 seeds. A single run ... is
    noise.' This aggregates a list of SeedResult into that mean +/- std form."""
    f1s = np.array([r.macro_f1 for r in seed_results])
    recalls = np.stack([r.per_class_recall for r in seed_results], axis=0)
    fars = np.array([r.false_alarm_rate for r in seed_results])
    eces = np.array([r.ece for r in seed_results])
    return AggregateResult(
        macro_f1_mean=float(f1s.mean()),
        macro_f1_std=float(f1s.std()),
        per_class_recall_mean=recalls.mean(axis=0),
        per_class_recall_std=recalls.std(axis=0),
        false_alarm_rate_mean=float(np.nanmean(fars)),
        false_alarm_rate_std=float(np.nanstd(fars)),
        ece_mean=float(eces.mean()),
        ece_std=float(eces.std()),
        n_seeds=len(seed_results),
        seed_results=seed_results,
    )
