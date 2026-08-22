"""
gbt_predictor.py -- loads a published GBT artefact (eval/train_with_drift_augmentation.py
output) and predicts on a single (WINDOW_SIZE, N_MODEL_INPUT_COLUMNS) window.

Deliberately does NOT import tensorflow or keras: the GBT is the offline-safe half of the
artefact pair (model.keras is the other half) and a serving path for it must not drag in a
multi-hundred-MB deep learning framework it never touches.

Two facts about how the GBT was trained that this module exists to respect, not rediscover:

  1. It is fitted on eval.baselines.window_stats_features(X) -- (N, WINDOW_SIZE, 7) mapped to
     (N, 35) engineered stats (mean/std/slope/min/max per column) -- never on the raw window.
     That function is imported here, not reimplemented, so training and serving share one
     definition by construction.
  2. It is fitted on UN-NORMALIZED model input (eval/train_with_drift_augmentation.py passes
     Xm_train, the direct output of synthetic_generator.model_input(), straight to
     baselines.train_gbt -- normalization.json is never applied to it). This module never
     applies mean/std to the GBT's input; normalization.json is loaded only so its column
     order can be checked against the contract at load time.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

import synthetic_generator as sg
from eval.baselines import window_stats_features

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class GbtHandle:
    model: object
    run_dir: Path
    seed: int
    metadata: dict
    normalization: dict


def load(run_dir, seed: int) -> GbtHandle:
    """Load gbt.joblib / metadata.json / normalization.json from
    <run_dir>/seed_<seed>/, hard-asserting the artefact matches the contract this
    process was built against before handing it back. Raises on any mismatch --
    no warn-and-continue, since a silently accepted mismatch is exactly the
    "runs without error, predicts nonsense" failure INFERENCE_CONTRACT.md warns
    against for a column reorder.
    """
    seed_dir = Path(run_dir) / f"seed_{seed}"

    with open(seed_dir / "metadata.json") as f:
        metadata = json.load(f)
    with open(seed_dir / "normalization.json") as f:
        normalization = json.load(f)
    model = joblib.load(seed_dir / "gbt.joblib")

    # normalization.json is consumed here ONLY for this column-order check.
    # It is never applied to the GBT's input -- see module docstring, fact 2.
    actual_columns = normalization["columns"]
    if actual_columns != sg.MODEL_INPUT_COLUMNS:
        raise ValueError(
            "normalization.json column order does not match "
            f"synthetic_generator.MODEL_INPUT_COLUMNS: expected {sg.MODEL_INPUT_COLUMNS!r}, "
            f"got {actual_columns!r} (seed_dir={seed_dir})"
        )

    expected_shape = [sg.WINDOW_SIZE, sg.N_MODEL_INPUT_COLUMNS]
    actual_shape = metadata["input_shape"]
    if actual_shape != expected_shape:
        raise ValueError(
            f"metadata.json input_shape does not match the contract: expected "
            f"{expected_shape!r}, got {actual_shape!r} (seed_dir={seed_dir})"
        )

    actual_classes = metadata["model_classes"]
    if actual_classes != sg.MODEL_CLASSES:
        raise ValueError(
            "metadata.json model_classes does not match "
            f"synthetic_generator.MODEL_CLASSES: expected {sg.MODEL_CLASSES!r}, "
            f"got {actual_classes!r} (seed_dir={seed_dir})"
        )

    return GbtHandle(
        model=model, run_dir=Path(run_dir), seed=seed,
        metadata=metadata, normalization=normalization,
    )


def load_published(seed: int) -> GbtHandle:
    """Resolve the run directory from artifacts/v0.2/PUBLISHED.json and delegate to
    load(). No run path is hardcoded anywhere except that file."""
    published_path = REPO_ROOT / "artifacts" / "v0.2" / "PUBLISHED.json"
    with open(published_path) as f:
        published = json.load(f)
    run_dir = REPO_ROOT / published["published_run_dir"]
    return load(run_dir, seed)


def predict_window(handle: GbtHandle, window: np.ndarray) -> dict:
    """window: (WINDOW_SIZE, N_MODEL_INPUT_COLUMNS) float array, columns already
    in MODEL_INPUT_COLUMNS order. Returns the GBT's prediction for that single
    window, mapped into the dashboard's 7-class vocabulary."""
    batch = np.asarray(window)[None, :, :]
    feats = window_stats_features(batch)
    model_label = int(handle.model.predict(feats)[0])
    class_label = sg.MODEL_LABEL_TO_CLASS_LABEL[model_label]
    class_name = sg.MODEL_CLASSES[model_label]
    return {
        "model_label": model_label,
        "class_label": class_label,
        "class_name": class_name,
    }
