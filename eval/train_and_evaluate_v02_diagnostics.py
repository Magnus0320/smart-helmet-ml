"""
train_and_evaluate_v02_diagnostics.py -- separates the two candidate
mechanisms behind the v0.2 E2 collapse reported in
eval/train_and_evaluate_v02.py (0.0835 macro-F1, worse than trivially always
predicting Safe), per the 16 Aug 2026 review of that result.

Confirmed realized proportions (this file reports, does not re-derive):
    training  (balanced, realistic_priors=False): Safe/MR/CH = 33.3 / 33.3 / 33.3 %
    E2 eval   (realistic, safe_prior=0.99):        Safe/MR/CH = 90.8 /  4.6 /  4.6 %
A large, unaddressed train/eval prior mismatch, alongside the diagnosed
frozen-BatchNorm-under-covariate-shift mechanism
(eval/results/v02_train_eval_20260816T205557_diagnosis.md). Both are tested
here, one change at a time, so the E2 gap can be attributed rather than
merely re-measured:

  baseline        -- exact rerun of train_and_evaluate_v02.py's model (BN,
                      frozen stats, no prior correction). Reference point.
  groupnorm       -- ONLY the normalization layer changed, BatchNorm ->
                      GroupNormalization. Per-sample normalization has no
                      train/test running-statistic to mismatch, so this
                      isolates whether frozen BN statistics were the cause.
  bn_recalibrated -- the SAME baseline (frozen-BN) model and weights, with
                      BatchNorm's running mean/var adapted to the E2 batch
                      via unlabelled forward passes (training=True, no
                      gradient updates -- weights do not change) before
                      evaluating. Not a shippable fix (uses eval-batch
                      statistics); the gap between this and `baseline` is
                      itself the measurement of how much of the collapse was
                      BN.
  logit_adjusted  -- the SAME baseline model, raw logits corrected at
                      inference by the log train/test prior ratio (Menon et
                      al. logit adjustment), isolating the prior-mismatch
                      contribution alone.

No dropout, weight decay or channel-dropout augmentation added in this pass
-- generic regularisation would bundle a third, unattributable change.

Run from the repo root:
    .venv/bin/python3 -m eval.train_and_evaluate_v02_diagnostics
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
from eval.shift import ShiftConfig, build_dataset
from eval.train_and_evaluate_v02 import (
    MODEL_CLASSES, MODEL_CLASS_LABELS, N_MODEL_CLASSES, N_COLUMNS,
    N_TRAIN_TOTAL, N_E2_EVAL, MIN_PER_HAZARD_EVAL,
    _to_model_labels, fit_normalization, normalize, per_class_f1,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS = [1, 2, 3, 4, 5]

TRAIN_PRIOR = {"Safe": 1 / 3, "Methane_Risk": 1 / 3, "Combined_Hazard": 1 / 3}   # confirmed above
E2_PRIOR = {"Safe": 0.9083, "Methane_Risk": 0.0459, "Combined_Hazard": 0.0459}   # confirmed above
LOG_PRIOR_RATIO = np.array([
    np.log(E2_PRIOR[name]) - np.log(TRAIN_PRIOR[name]) for name in MODEL_CLASSES
])


def build_model(norm="batchnorm"):
    def norm_layer():
        if norm == "batchnorm":
            return keras.layers.BatchNormalization()
        elif norm == "groupnorm":
            return keras.layers.GroupNormalization(groups=4)
        raise ValueError(norm)

    inputs = keras.Input(shape=(sg.WINDOW_SIZE, N_COLUMNS))
    x = keras.layers.Conv1D(24, 5, padding="same")(inputs)
    x = norm_layer()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.Conv1D(32, 3, padding="same")(x)
    x = norm_layer()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(24, activation="relu")(x)
    logits = keras.layers.Dense(N_MODEL_CLASSES, activation=None, name="logits")(x)
    probs = keras.layers.Softmax()(logits)
    model = keras.Model(inputs, probs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # Expose a logits-output twin sharing the same weights, for logit_adjusted eval.
    logits_model = keras.Model(inputs, logits)
    return model, logits_model


def train_one(seed: int, norm: str):
    tf.random.set_seed(seed)
    np.random.seed(seed)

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

    model, logits_model = build_model(norm=norm)
    model.fit(
        X_train_n, y_train, validation_data=(X_val_n, y_val),
        epochs=60, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
    )
    return model, logits_model, mean, std


def get_e2_data(seed: int):
    X_e2, y_e2_full, _ = build_dataset(
        n_total=N_E2_EVAL, seed=seed + 2000, shifted=True, cfg=ShiftConfig(),
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    return X_e2, y_e2_full


def score_predictions(y_full, pred_model_space):
    pred_class = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in pred_model_space])
    labels = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]
    out = per_class_f1(y_full, pred_class, labels, MODEL_CLASSES)
    out["macro_f1_over_model_classes"] = float(
        f1_score(y_full, pred_class, labels=labels, average="macro", zero_division=0)
    )
    return out


def eval_baseline(model, Xm_n):
    return model.predict(Xm_n, verbose=0).argmax(axis=1)


def eval_bn_recalibrated(model, Xm_n, n_passes=20):
    """Adapt BatchNorm running stats to the E2 batch via unlabelled forward
    passes (training=True triggers the EMA update; no optimizer step runs,
    so Conv/Dense weights are unchanged). Diagnostic only."""
    for _ in range(n_passes):
        _ = model(Xm_n, training=True)
    return model.predict(Xm_n, verbose=0).argmax(axis=1)


def eval_logit_adjusted(logits_model, Xm_n):
    logits = logits_model.predict(Xm_n, verbose=0)
    adjusted = logits + LOG_PRIOR_RATIO[None, :]
    return adjusted.argmax(axis=1)


def run_seed(seed: int):
    results = {}

    # ---- baseline (BN, frozen) + bn_recalibrated + logit_adjusted share one trained model ----
    model_bn, logits_model_bn, mean, std = train_one(seed, norm="batchnorm")
    X_e2, y_e2_full = get_e2_data(seed)
    Xm_e2 = sg.model_input(X_e2)
    Xm_e2_n = normalize(Xm_e2, mean, std)

    pred_baseline = eval_baseline(model_bn, Xm_e2_n)
    results["baseline"] = score_predictions(y_e2_full, pred_baseline)

    pred_logit_adj = eval_logit_adjusted(logits_model_bn, Xm_e2_n)
    results["logit_adjusted"] = score_predictions(y_e2_full, pred_logit_adj)

    # BN recalibration mutates the model's running stats -- do it last for this model.
    pred_recal = eval_bn_recalibrated(model_bn, Xm_e2_n)
    results["bn_recalibrated"] = score_predictions(y_e2_full, pred_recal)

    # ---- groupnorm: separate model, separate training run ----
    model_gn, _, mean_gn, std_gn = train_one(seed, norm="groupnorm")
    Xm_e2_n_gn = normalize(Xm_e2, mean_gn, std_gn)
    pred_gn = eval_baseline(model_gn, Xm_e2_n_gn)
    results["groupnorm"] = score_predictions(y_e2_full, pred_gn)

    return results


def main():
    print(f"Confirmed realized proportions -- training: {TRAIN_PRIOR}, E2 eval: {E2_PRIOR}")
    print(f"log prior ratio (E2 - train), per class {MODEL_CLASSES}: {LOG_PRIOR_RATIO}")

    all_results = []
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        r = run_seed(seed)
        for variant, scores in r.items():
            print(f"  {variant}: {json.dumps(scores)}")
        all_results.append(r)

    variants = ["baseline", "groupnorm", "bn_recalibrated", "logit_adjusted"]
    summary = {}
    for variant in variants:
        summary[variant] = {}
        for k in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
            vals = [r[variant][k] for r in all_results]
            summary[variant][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    print("\n" + "=" * 70)
    print(f"SUMMARY (mean +/- std over {len(SEEDS)} seeds) -- E2 only")
    print("=" * 70)
    for variant in variants:
        print(f"\n-- {variant} --")
        for k in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
            m = summary[variant][k]
            print(f"    {k:32s} F1 = {m['mean']:.4f} +/- {m['std']:.4f}")

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"v02_diagnostics_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump({
            "seeds": SEEDS, "train_prior": TRAIN_PRIOR, "e2_prior": E2_PRIOR,
            "log_prior_ratio": LOG_PRIOR_RATIO.tolist(),
            "per_seed": all_results, "summary": summary,
        }, f, indent=2)
    print(f"\nWritten: {out_path}")
    return summary, out_path


if __name__ == "__main__":
    main()
