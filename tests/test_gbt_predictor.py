"""
Verifies that the exported seed-1 GBT artefact, driven through
serving.gbt_predictor, reproduces the published v0.2 drift-augmented E1/E2
numbers (artifacts/v0.2/PUBLISHED.json, seed 1) -- to at least 12 dp, one
window at a time, since that is the path the live server will actually use.
No retraining happens here; this only proves the exported artefact matches
what eval/train_with_drift_augmentation.py already measured.
"""

import numpy as np
import pytest
from sklearn.metrics import f1_score

import synthetic_generator as sg
from eval.shift import ShiftConfig, build_dataset
from eval.train_and_evaluate_v02 import (
    MODEL_CLASSES, N_E1_EVAL, N_E2_EVAL, MIN_PER_HAZARD_EVAL, per_class_f1,
)
from serving.gbt_predictor import load_published, predict_window

SEED = 1
LABELS = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]

EXPECTED_E1 = {
    "Safe": 1.0,
    "Methane_Risk": 0.9966555183946488,
    "Combined_Hazard": 0.9966777408637874,
    "macro": 0.9977777530861455,
}
EXPECTED_E2 = {
    "Safe": 0.9400462551147483,
    "Methane_Risk": 0.5754716981132075,
    "Combined_Hazard": 0.5737373737373738,
    "macro": 0.6964184423217765,
}


@pytest.fixture(scope="module")
def handle():
    return load_published(SEED)


@pytest.fixture(scope="module")
def e1_data():
    X, y, _ = build_dataset(
        n_total=N_E1_EVAL, seed=SEED + 1000, shifted=False,
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    return sg.model_input(X), y


@pytest.fixture(scope="module")
def e2_data():
    X, y, _ = build_dataset(
        n_total=N_E2_EVAL, seed=SEED + 2000, shifted=True, cfg=ShiftConfig(),
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    return sg.model_input(X), y


def _predict_one_at_a_time(handle, Xm):
    """Pushes each window through predict_window individually -- a batched
    call would not exercise the per-request path the live server uses."""
    preds = np.empty(len(Xm), dtype=np.int64)
    for i in range(len(Xm)):
        preds[i] = predict_window(handle, Xm[i])["class_label"]
    return preds


def _scores_and_macro(y_true, y_pred):
    scores = per_class_f1(y_true, y_pred, LABELS, MODEL_CLASSES)
    macro = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
    return scores, macro


def test_e1_matches_published_seed1(handle, e1_data):
    Xm, y = e1_data
    preds = _predict_one_at_a_time(handle, Xm)
    scores, macro = _scores_and_macro(y, preds)

    assert scores["Safe"] == pytest.approx(EXPECTED_E1["Safe"], abs=1e-12)
    assert scores["Methane_Risk"] == pytest.approx(EXPECTED_E1["Methane_Risk"], abs=1e-12)
    assert scores["Combined_Hazard"] == pytest.approx(EXPECTED_E1["Combined_Hazard"], abs=1e-12)
    assert macro == pytest.approx(EXPECTED_E1["macro"], abs=1e-12)


def test_e2_matches_published_seed1(handle, e2_data):
    Xm, y = e2_data
    preds = _predict_one_at_a_time(handle, Xm)
    scores, macro = _scores_and_macro(y, preds)

    assert scores["Safe"] == pytest.approx(EXPECTED_E2["Safe"], abs=1e-12)
    assert scores["Methane_Risk"] == pytest.approx(EXPECTED_E2["Methane_Risk"], abs=1e-12)
    assert scores["Combined_Hazard"] == pytest.approx(EXPECTED_E2["Combined_Hazard"], abs=1e-12)
    assert macro == pytest.approx(EXPECTED_E2["macro"], abs=1e-12)


def test_column_swap_changes_prediction(handle, e2_data):
    """Nothing downstream of predict_window catches a silent column reorder --
    every resulting column is still a plausible float, so there is no shape
    mismatch to trip on. This is exactly why load() hard-asserts column order
    at load time instead of relying on a runtime check here."""
    Xm, _ = e2_data
    window = Xm[0].copy()
    swapped = window.copy()
    swapped[:, [0, 6]] = swapped[:, [6, 0]]  # CO <-> O2

    pred_original = predict_window(handle, window)
    pred_swapped = predict_window(handle, swapped)

    assert pred_original != pred_swapped
