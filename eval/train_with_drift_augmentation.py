"""
train_with_drift_augmentation.py -- the one approved run from PC_MODEL_SPEC.md
Sec4.0g: retrain with hardware-derived drift augmentation applied at TRAINING
time, testing the Sec4.0f mechanism (training presents `Safe` as a tight point
cloud because gain/baseline drift live in eval/shift.py and are applied at eval
time only; E2's per-window multiplicative gain then translates every window off
that manifold at once, destroying the one boundary defined by proximity to
baseline on every channel).

MAGNITUDES ARE HARDWARE-DERIVED, NOT DRAWN FROM ShiftConfig. Full per-channel
derivation, sourcing (datasheet vs. conservative) and the comparison table
against E2's values: PC_MODEL_SPEC.md Sec4.0g.2-4.0g.3. Drawing them from the
evaluation distribution would be training on the test distribution -- the same
error Sec4.0a.3 already caught in the baselines.py cutoffs. Every value below
is SMALLER than its E2 counterpart, which biases against the hypothesis rather
than for it (Sec4.0g.1 anti-gaming note).

Scope, per instruction: no dropout, no weight decay, no architecture edit, no
new variants beyond the augmented model itself. Training-time augmentation
only -- E1 and E2 evaluation sets are untouched, so every number stays
comparable to Sec4.0d-f.

Run from the repo root:
    .venv/bin/python3 -m eval.train_with_drift_augmentation
"""

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

import synthetic_generator as sg
from eval import baselines
from eval.shift import ShiftConfig, build_dataset
from eval.train_and_evaluate_v02 import (
    MODEL_CLASSES, N_MODEL_CLASSES, N_COLUMNS,
    N_TRAIN_TOTAL, N_E1_EVAL, N_E2_EVAL, MIN_PER_HAZARD_EVAL,
    _to_model_labels, fit_normalization, normalize, per_class_f1, build_model,
)
from eval.train_and_evaluate_v02_diagnostics_v2 import always_safe_baseline

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS = [1, 2, 3, 4, 5]

# ---------------------------------------------------------------------------
# HARDWARE-DERIVED AUGMENTATION MAGNITUDES -- PC_MODEL_SPEC.md Sec4.0g.2
# ---------------------------------------------------------------------------
# Applied to the TELEMETRY array (FEATURES indices), before model_input()'s
# one-hot expansion, so CH4/H2S are in their native stored domains here.
#
#   CO   gain +-5%,   offset sigma 1.0 ppm    -- conservative (not a cited ZE07 figure)
#   CO2  gain +-5%,   offset sigma 25 ppm     -- DATASHEET: SCD40 +-(50 ppm + 5% of reading)
#                                                 over 400-2000 ppm; 5% is the gain term,
#                                                 +-50 ppm taken as ~2sigma for the offset
#   O2   gain +-2%,   offset sigma 0.15 %vol  -- conservative + per-session field calibration
#                                                 to 20.9 bounds offset to ~1.5 resolution steps
#   CH4  eps sigma 0.04, RATIO form           -- Sec4.0a.2's declared placeholder, reused
#                                                 verbatim; single parameter produces both
#                                                 offset and gain (do NOT add a separate
#                                                 additive term -- that double-counts)
#   H2S  boundary jitter p=0.15               -- conservative, half E2's 0.30
#   Temp/Hum: none -- not model inputs, cannot reach the model
GAIN_FRACTION = {"CO": 0.05, "CO2": 0.05, "O2": 0.02}
OFFSET_SIGMA = {"CO": 1.0, "CO2": 25.0, "O2": 0.15}
CH4_EPS_SIGMA = 0.04
H2S_JITTER_PROB = 0.15


def augment_window(w, rng):
    """Apply one draw of session-calibration-state perturbation to a single
    (WINDOW_SIZE, N_FEATURES) telemetry window.

    Per-window draws, NOT per-sample: a per-sample draw would average out
    across the window and reproduce exactly the tight `Safe` point cloud this
    run exists to widen (Sec4.0g.4). Applied to all classes -- calibration
    state is a property of the session, not of the hazard present.
    """
    w = w.copy()

    # CO / CO2 / O2: physically independent span (gain) and zero (offset)
    # mechanisms, so two separate parameters each.
    for name in ("CO", "CO2", "O2"):
        idx = sg.FEATURES[name]
        gain = 1.0 + rng.uniform(-GAIN_FRACTION[name], GAIN_FRACTION[name])
        offset = rng.normal(0.0, OFFSET_SIGMA[name])
        w[:, idx] = w[:, idx] * gain + offset

    # CH4: ratio-normalised channel -> Sec4.0a.2's single-parameter eps form.
    #   x_hat = (1 + x) / (1 + eps) - 1
    # produces an offset AND a gain change from one draw. Clipped to the
    # contract range afterwards, as Sec4.0a.2 requires firmware to do.
    ch4_idx = sg.FEATURES["CH4"]
    eps = rng.normal(0.0, CH4_EPS_SIGMA)
    w[:, ch4_idx] = (1.0 + w[:, ch4_idx]) / (1.0 + eps) - 1.0
    w[:, ch4_idx] = np.clip(w[:, ch4_idx], -1.0, 1.0)

    # H2S: categorical -> calibration drift manifests as state-boundary jitter
    # (Sec4.0a.5). Shift one transition by +-1 tick.
    h2s_idx = sg.FEATURES["H2S"]
    states = w[:, h2s_idx].astype(np.int64)
    transitions = np.flatnonzero(np.diff(states) != 0) + 1
    if len(transitions) > 0 and rng.random() < H2S_JITTER_PROB:
        t = int(rng.choice(transitions))
        shift = int(rng.choice([-1, 1]))
        new_t = min(max(t + shift, 1), sg.WINDOW_SIZE - 1)
        if new_t < t:
            states[new_t:t] = states[t]
        elif new_t > t:
            states[t:new_t] = states[t - 1]
        w[:, h2s_idx] = states.astype(np.float32)

    return w


def augment_batch(X, rng):
    return np.stack([augment_window(X[i], rng) for i in range(len(X))], axis=0)


def train_augmented(seed: int):
    tf.random.set_seed(seed)
    np.random.seed(seed)
    aug_rng = np.random.default_rng(seed + 50_000)

    X_full, y_full, _ = build_dataset(
        n_total=N_TRAIN_TOTAL, seed=seed, shifted=False,
        realistic_priors=False, classes=MODEL_CLASSES,
    )
    y_model_full = _to_model_labels(y_full)

    # Split on TELEMETRY arrays, augment the training portion only, then
    # expand to model-input columns. Augmenting before model_input() keeps
    # CH4/H2S in the domains their perturbations are defined on.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_full, y_model_full, test_size=0.15, stratify=y_model_full, random_state=seed
    )
    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio, stratify=y_trainval, random_state=seed
    )

    X_train_aug = augment_batch(X_train, aug_rng)
    X_val_aug = augment_batch(X_val, aug_rng)   # val must match train conditions for early stopping

    Xm_train = sg.model_input(X_train_aug)
    Xm_val = sg.model_input(X_val_aug)

    # Normalisation statistics refit on the AUGMENTED training data -- that is
    # what the model actually sees (Sec4.0g.4).
    mean, std = fit_normalization(Xm_train)

    model = build_model()
    model.fit(
        normalize(Xm_train, mean, std), y_train,
        validation_data=(normalize(Xm_val, mean, std), y_val),
        epochs=60, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
    )

    gbt_model = baselines.train_gbt(Xm_train, y_train, seed=seed)
    return model, gbt_model, mean, std


def evaluate_regime(model, gbt_model, X_full, y_full, mean, std):
    """Unchanged eval path -- E1/E2 sets are NOT augmented."""
    Xm = sg.model_input(X_full)
    labels = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]

    nn_pred_model = model.predict(normalize(Xm, mean, std), verbose=0).argmax(axis=1)
    nn_pred_class = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in nn_pred_model])

    thr_pred_class = baselines.threshold_classify(Xm)

    gbt_pred_model = baselines.gbt_predict(gbt_model, Xm)
    gbt_pred_class = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in gbt_pred_model])

    out = {}
    for method, pred in [("nn", nn_pred_class), ("threshold", thr_pred_class), ("gbt", gbt_pred_class)]:
        out[method] = per_class_f1(y_full, pred, labels, MODEL_CLASSES)
        out[method]["macro_f1_over_model_classes"] = float(
            f1_score(y_full, pred, labels=labels, average="macro", zero_division=0)
        )
    out["always_safe"] = always_safe_baseline(y_full, labels)
    return out, nn_pred_class


def run_seed(seed: int):
    model, gbt_model, mean, std = train_augmented(seed)

    X_e1, y_e1, _ = build_dataset(
        n_total=N_E1_EVAL, seed=seed + 1000, shifted=False,
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    X_e2, y_e2, _ = build_dataset(
        n_total=N_E2_EVAL, seed=seed + 2000, shifted=True, cfg=ShiftConfig(),
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )

    res_e1, _ = evaluate_regime(model, gbt_model, X_e1, y_e1, mean, std)
    res_e2, nn_pred_e2 = evaluate_regime(model, gbt_model, X_e2, y_e2, mean, std)
    return res_e1, res_e2, y_e2, nn_pred_e2


def main():
    print("Drift augmentation (hardware-derived, PC_MODEL_SPEC Sec4.0g.2):")
    print(f"  gain fraction : {GAIN_FRACTION}")
    print(f"  offset sigma  : {OFFSET_SIGMA}")
    print(f"  CH4 eps sigma : {CH4_EPS_SIGMA} (ratio form)")
    print(f"  H2S jitter p  : {H2S_JITTER_PROB}")

    all_e1, all_e2, y_pool, pred_pool = [], [], [], []
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        e1, e2, y_e2, nn_pred_e2 = run_seed(seed)
        print("  E1:", json.dumps(e1["nn"]))
        print("  E2 nn:", json.dumps(e2["nn"]))
        print("  E2 thr:", json.dumps(e2["threshold"]))
        all_e1.append(e1)
        all_e2.append(e2)
        y_pool.append(y_e2)
        pred_pool.append(nn_pred_e2)

    methods = ["nn", "threshold", "gbt", "always_safe"]

    def summarize(all_results):
        summary = {}
        for method in methods:
            summary[method] = {}
            for k in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
                vals = [r[method][k] for r in all_results]
                summary[method][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        return summary

    summary_e1 = summarize(all_e1)
    summary_e2 = summarize(all_e2)

    print("\n" + "=" * 74)
    print(f"SUMMARY (mean +/- std over {len(SEEDS)} seeds) -- drift-augmented training")
    print("=" * 74)
    for regime, summary in [("E1", summary_e1), ("E2", summary_e2)]:
        print(f"\n-- {regime} --")
        for method in methods:
            print(f"  {method}:")
            for k in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
                m = summary[method][k]
                print(f"    {k:32s} F1 = {m['mean']:.4f} +/- {m['std']:.4f}")

    e2_gap = {cls: summary_e2["nn"][cls]["mean"] - summary_e2["threshold"][cls]["mean"]
              for cls in MODEL_CLASSES}
    print("\n-- E2 gap (NN - threshold), per class --")
    for cls, gap in e2_gap.items():
        print(f"  {cls:20s} gap = {gap:+.4f}")

    always_safe_macro = summary_e2["always_safe"]["macro_f1_over_model_classes"]["mean"]
    nn_macro = summary_e2["nn"]["macro_f1_over_model_classes"]["mean"]
    print(f"\n-- Pre-registered rule (Sec4.0g.5) --")
    print(f"  always-Safe constant : {always_safe_macro:.4f}")
    print(f"  NN E2 macro          : {nn_macro:.4f}")
    beats_constant = nn_macro > always_safe_macro
    beats_thr_any = any(g > 0 for g in e2_gap.values())
    print(f"  beats constant : {beats_constant}")
    print(f"  beats threshold on any class : {beats_thr_any}")
    if beats_constant and beats_thr_any:
        verdict = "RESULT -- beats constant AND beats threshold on >=1 class; set the gate."
    elif beats_constant:
        verdict = "HONEST NEGATIVE RESULT -- beats constant, loses to threshold."
    else:
        verdict = "STILL BELOW CONSTANT -- stop diagnosing; unresolved implementation issue."
    print(f"  VERDICT: {verdict}")

    labels = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]
    y_all = np.concatenate(y_pool)
    pred_all = np.concatenate(pred_pool)
    cm = confusion_matrix(y_all, pred_all, labels=labels)
    print("\n" + "=" * 74)
    print(f"POOLED E2 confusion matrix, drift-augmented NN, n={len(y_all)} (5 seeds)")
    print("=" * 74)
    print("rows = true, cols = pred, order =", MODEL_CLASSES)
    print(cm)
    true_counts = {n: int((y_all == sg.CLASS_LABELS[n]).sum()) for n in MODEL_CLASSES}
    pred_counts = {n: int((pred_all == sg.CLASS_LABELS[n]).sum()) for n in MODEL_CLASSES}
    print("true counts:", true_counts)
    print("predicted counts:", pred_counts)
    safe_recall = cm[0, 0] / cm[0].sum()
    print(f"Safe recall: {safe_recall:.4f}  (was 0.0181 pre-augmentation, Sec4.0f)")

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"v02_drift_augmented_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump({
            "seeds": SEEDS,
            "augmentation": {
                "gain_fraction": GAIN_FRACTION, "offset_sigma": OFFSET_SIGMA,
                "ch4_eps_sigma": CH4_EPS_SIGMA, "h2s_jitter_prob": H2S_JITTER_PROB,
                "sourcing": "PC_MODEL_SPEC.md Sec4.0g.2 -- hardware-derived, not from ShiftConfig",
            },
            "summary_e1": summary_e1, "summary_e2": summary_e2,
            "e2_gap_nn_minus_threshold": e2_gap,
            "verdict": verdict,
            "pooled_confusion_matrix_e2": {
                "labels": MODEL_CLASSES, "matrix": cm.tolist(),
                "true_counts": true_counts, "predicted_counts": pred_counts,
                "safe_recall": float(safe_recall), "n": int(len(y_all)),
            },
            "per_seed_e1": all_e1, "per_seed_e2": all_e2,
        }, f, indent=2)
    print(f"\nWritten: {out_path}")
    return summary_e1, summary_e2, e2_gap, verdict, out_path


if __name__ == "__main__":
    main()
