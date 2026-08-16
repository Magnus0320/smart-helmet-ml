"""
train_and_evaluate_v02.py -- trains the v0.2 edge model on its (settled 16
Aug 2026) reduced label space and reports the comparison PC_MODEL_SPEC.md
Sec4.0c requires: per-class E1 and E2, model vs. deterministic threshold vs.
GBT, for Safe / Methane_Risk / Combined_Hazard -- the E2 gap per class, not
aggregate macro-F1.

Scope, stated rather than silently assumed:

- Architecture is TINY_MODEL_SPEC.md Sec3's edge CNN (Conv1D x2 -> GAP ->
  Dense), 3-class output, INFERENCE_CONTRACT.md Sec2.1a's 7-column model
  input. Post-pooling validity injection (Sec3.2) and channel-dropout
  augmentation (Sec4.1) are NOT built in this pass -- those are about
  missing-sensor robustness, a related but distinct concern from the
  drift-robustness question this script measures, and PROJECT_NOTES.md's own
  "don't add scope beyond what the task requires" applies. Flagged here so
  it reads as a decision, not an oversight.
- Trained once on E1 (i.i.d., balanced, unshifted), evaluated on held-out E1
  and on E2 (shifted) WITHOUT retraining -- the same pattern
  eval/e2_harness.py already uses for v0.1.
- Split is stratified-random, not by-session. PROJECT_NOTES.md requires session
  splits; the generator has no session concept at all
  (PC_MODEL_SPEC.md Sec4.0a.2 notes this same gap for epsilon). Not
  introduced by this script, not fixed here -- flagged, not silently done.
- 5 seeds, mean +/- std reported, per PROJECT_NOTES.md's determinism requirement.

Run from the repo root:
    .venv/bin/python3 -m eval.train_and_evaluate_v02
"""

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

import synthetic_generator as sg
from eval import baselines
from eval.shift import ShiftConfig, build_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent

SEEDS = [1, 2, 3, 4, 5]
N_TRAIN_TOTAL = 4500        # balanced across the 3 model classes for training
N_E1_EVAL = 3000            # realistic priors, held out
N_E2_EVAL = 3000            # realistic priors, shifted
MIN_PER_HAZARD_EVAL = 150   # guard against too few hazard examples per class

MODEL_CLASSES = sg.MODEL_CLASSES                       # ["Safe", "Methane_Risk", "Combined_Hazard"]
MODEL_CLASS_LABELS = sg.MODEL_CLASS_LABELS              # name -> 0..2
N_MODEL_CLASSES = len(MODEL_CLASSES)
N_COLUMNS = sg.N_MODEL_INPUT_COLUMNS                    # 7
ONEHOT_COL_IDX = [sg.MODEL_INPUT_IDX[f"H2S_state_{s}"] for s in (0, 1, 2)]


def _to_model_labels(y_full):
    """Full CLASS_LABELS integer array -> model-space labels (0..2). Windows
    whose true class is outside MODEL_CLASSES do not occur here because
    build_dataset(classes=MODEL_CLASSES) never generates them."""
    inv = {sg.CLASS_LABELS[name]: MODEL_CLASS_LABELS[name] for name in MODEL_CLASSES}
    return np.array([inv[v] for v in y_full], dtype=np.int64)


def build_model():
    inputs = keras.Input(shape=(sg.WINDOW_SIZE, N_COLUMNS))
    x = keras.layers.Conv1D(24, 5, padding="same")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.Conv1D(32, 3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(24, activation="relu")(x)
    outputs = keras.layers.Dense(N_MODEL_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def fit_normalization(Xm_train):
    """Per-column mean/std from the TRAINING split only. The 3 H2S one-hot
    columns are left at (mean=0, std=1) -- normalizing a binary indicator is
    not meaningful and would just rescale it for no benefit."""
    mean = Xm_train.mean(axis=(0, 1)).copy()
    std = Xm_train.std(axis=(0, 1)).copy()
    std[std < 1e-6] = 1.0
    for idx in ONEHOT_COL_IDX:
        mean[idx] = 0.0
        std[idx] = 1.0
    return mean, std


def normalize(Xm, mean, std):
    return (Xm - mean) / std


def per_class_f1(y_true, y_pred, labels, names):
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return dict(zip(names, (float(s) for s in scores)))


def run_seed(seed: int):
    tf.random.set_seed(seed)
    np.random.seed(seed)

    # ---- Training data: E1, balanced, unshifted, 3-class ----
    X_full, y_full, _ = build_dataset(
        n_total=N_TRAIN_TOTAL, seed=seed, shifted=False,
        realistic_priors=False, classes=MODEL_CLASSES,
    )
    Xm_full = sg.model_input(X_full)
    y_model_full = _to_model_labels(y_full)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        Xm_full, y_model_full, test_size=0.15, stratify=y_model_full, random_state=seed
    )
    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio, stratify=y_trainval, random_state=seed
    )

    mean, std = fit_normalization(X_train)
    X_train_n = normalize(X_train, mean, std)
    X_val_n = normalize(X_val, mean, std)

    model = build_model()
    model.fit(
        X_train_n, y_train,
        validation_data=(X_val_n, y_val),
        epochs=60, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
    )

    # ---- GBT baseline, same training distribution ----
    gbt_model = baselines.train_gbt(X_train, y_train, seed=seed)  # unnormalized, tree-based

    # ---- E1 held-out eval (realistic priors, still unshifted) ----
    X_e1, y_e1_full, _ = build_dataset(
        n_total=N_E1_EVAL, seed=seed + 1000, shifted=False,
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    results_e1 = evaluate_regime(model, gbt_model, X_e1, y_e1_full, mean, std)

    # ---- E2 shifted eval (realistic priors), same model, no retrain ----
    X_e2, y_e2_full, _ = build_dataset(
        n_total=N_E2_EVAL, seed=seed + 2000, shifted=True, cfg=ShiftConfig(),
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    results_e2 = evaluate_regime(model, gbt_model, X_e2, y_e2_full, mean, std)

    return results_e1, results_e2


def evaluate_regime(model, gbt_model, X_full, y_full, mean, std):
    Xm = sg.model_input(X_full)
    y_model = _to_model_labels(y_full)          # 0..2, for the NN
    y_class = y_full                             # full CLASS_LABELS values, for threshold/GBT

    nn_pred_model = model.predict(normalize(Xm, mean, std), verbose=0).argmax(axis=1)
    nn_pred_class = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in nn_pred_model])

    thr_pred_class = baselines.threshold_classify(Xm)
    # gbt_model was trained on model-space labels (0..2, via _to_model_labels
    # in run_seed) -- its predictions must be mapped back to full CLASS_LABELS
    # space before comparing against y_class, same as the NN's. Comparing
    # raw model-space predictions against full-space truth silently scores
    # every non-Safe prediction as wrong (Safe==0 in both spaces, masking the
    # bug for that one class).
    gbt_pred_model = baselines.gbt_predict(gbt_model, Xm)
    gbt_pred_class = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in gbt_pred_model])

    labels = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]
    out = {}
    for method, pred in [("nn", nn_pred_class), ("threshold", thr_pred_class), ("gbt", gbt_pred_class)]:
        out[method] = per_class_f1(y_class, pred, labels, MODEL_CLASSES)
        out[method]["macro_f1_over_model_classes"] = float(
            f1_score(y_class, pred, labels=labels, average="macro", zero_division=0)
        )
    return out


def main():
    all_e1, all_e2 = [], []
    for seed in SEEDS:
        print(f"=== seed {seed} ===")
        e1, e2 = run_seed(seed)
        print("  E1:", json.dumps(e1, indent=2))
        print("  E2:", json.dumps(e2, indent=2))
        all_e1.append(e1)
        all_e2.append(e2)

    def summarize(all_results, methods=("nn", "threshold", "gbt")):
        summary = {}
        for method in methods:
            summary[method] = {}
            keys = list(all_results[0][method].keys())
            for k in keys:
                vals = [r[method][k] for r in all_results]
                summary[method][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        return summary

    summary_e1 = summarize(all_e1)
    summary_e2 = summarize(all_e2)

    e2_gap = {}
    for cls in MODEL_CLASSES:
        e2_gap[cls] = summary_e2["nn"][cls]["mean"] - summary_e2["threshold"][cls]["mean"]

    print("\n" + "=" * 70)
    print("SUMMARY (mean +/- std over", len(SEEDS), "seeds)")
    print("=" * 70)
    for regime, summary in [("E1", summary_e1), ("E2", summary_e2)]:
        print(f"\n-- {regime} --")
        for method in ("nn", "threshold", "gbt"):
            print(f"  {method}:")
            for cls in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
                m = summary[method][cls]
                print(f"    {cls:32s} F1 = {m['mean']:.4f} +/- {m['std']:.4f}")

    print("\n-- E2 gap (NN - threshold), per class --")
    for cls, gap in e2_gap.items():
        verdict = "NN beats threshold" if gap > 0 else "threshold beats or ties NN"
        print(f"  {cls:20s} gap = {gap:+.4f}  ({verdict})")

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"v02_train_eval_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump({
            "seeds": SEEDS, "model_classes": MODEL_CLASSES,
            "n_train_total": N_TRAIN_TOTAL, "n_e1_eval": N_E1_EVAL, "n_e2_eval": N_E2_EVAL,
            "per_seed_e1": all_e1, "per_seed_e2": all_e2,
            "summary_e1": summary_e1, "summary_e2": summary_e2,
            "e2_gap_nn_minus_threshold": e2_gap,
        }, f, indent=2)
    print(f"\nWritten: {out_path}")
    return summary_e1, summary_e2, e2_gap, out_path


if __name__ == "__main__":
    main()
