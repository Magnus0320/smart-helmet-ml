"""
e2_harness.py -- E2 (shifted-generator) evaluation of the existing v0.1 model.

Sanctioned starting point per PROJECT_NOTES.md / PC_MODEL_SPEC.md Sec8: run the
*existing* v0.1 model (no retraining, no generator rewrite, no hardware)
through a perturbed version of its own training generator, and measure how
far the reported 100% i.i.d. accuracy falls. This is the project's most
valuable currently-missing number and gates both the PC-model build and the
v0.2 edge retrain.

Regimes produced here (PC_MODEL_SPEC.md Sec4.2), every number labelled:
  E1                 -- synthetic, i.i.d. held-out. Pipeline sanity check only.
  E2                 -- synthetic, shifted generator. The honest number.
  E2_hardware_reality -- E2 plus today's actual deployment condition: CH4, H2S,
                          HR zero-filled because no driver exists yet. Reported
                          separately so its effect on classes 2/3/6 is legible.

Determinism: mean +/- std over >=5 seeds (PROJECT_NOTES.md). Split hygiene note: the
current generator has no session/continuity concept, so windows are drawn
i.i.d. per class rather than from continuous recordings -- true session-level
split hygiene is not yet possible and is deferred to when the generator gains
session structure (TINY_MODEL_SPEC.md Sec4.2) or real data (E3/E4) lands. This
is a known limitation of this harness, not swept under the rug.

Run from the repo root:
    .venv/bin/python3 -m eval.e2_harness
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from eval import baselines, metrics
from eval.shift import ShiftConfig, build_dataset
from synthetic_generator import CLASS_LABELS

REPO_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_LABELS)
SAFE_LABEL = CLASS_LABELS["Safe"]

# Non-overlapping windows sampled continuously at 1 window / WINDOW_SIZE
# seconds -- see metrics.false_alarms_per_hour for why this is a labelled
# proxy, not an E3-grade measurement.
WINDOWS_PER_HOUR = 3600.0 / 10.0

SEEDS = [11, 22, 33, 44, 55]
N_E1_TEST = 4000          # balanced across 8 classes (~500/class)
N_E2_TEST = 6000          # realistic priors, Safe-heavy
MIN_PER_HAZARD_E2 = 120   # floor so per-class recall CIs stay informative
GBT_TRAIN_SEED = 1000
N_GBT_TRAIN = 12000       # matches v0.1's own training set size


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_models():
    keras_model = keras.models.load_model(REPO_ROOT / "smart_helmet_model.keras")

    tflite_path = REPO_ROOT / "smart_helmet_model.tflite"
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    stats = np.load(REPO_ROOT / "normalization_stats.npz", allow_pickle=True)
    feat_mean = stats["feat_mean"]
    feat_std = stats["feat_std"]

    return keras_model, interpreter, in_details, out_details, feat_mean, feat_std


def normalize(X, feat_mean, feat_std):
    return ((X - feat_mean) / feat_std).astype(np.float32)


def predict_float(keras_model, X_norm):
    probs = keras_model.predict(X_norm, verbose=0)
    return probs, probs.argmax(axis=1)


def predict_tflite(interpreter, in_details, out_details, X_norm):
    in_scale, in_zp = in_details["quantization"]
    out_scale, out_zp = out_details["quantization"]
    n = len(X_norm)
    probs = np.zeros((n, N_CLASSES), dtype=np.float32)
    for i in range(n):
        raw = np.round(X_norm[i] / in_scale + in_zp)
        x_q = np.clip(raw, -128, 127).astype(np.int8).reshape(in_details["shape"])
        interpreter.set_tensor(in_details["index"], x_q)
        interpreter.invoke()
        out_q = interpreter.get_tensor(out_details["index"])[0]
        probs[i] = (out_q.astype(np.float32) - out_zp) * out_scale
    return probs, probs.argmax(axis=1)


def evaluate_condition(y_true, probs_float, y_pred_float, probs_int8, y_pred_int8,
                        y_pred_thresh, y_pred_gbt):
    result = {}

    for tag, y_pred, probs in (
        ("float", y_pred_float, probs_float),
        ("int8", y_pred_int8, probs_int8),
    ):
        far = metrics.false_alarm_rate(y_true, y_pred, SAFE_LABEL)
        result[tag] = {
            "macro_f1": metrics.macro_f1(y_true, y_pred, N_CLASSES),
            "per_class_recall": metrics.per_class_recall(y_true, y_pred, N_CLASSES).tolist(),
            "false_alarm_rate": far,
            "false_alarms_per_hour": metrics.false_alarms_per_hour(far, WINDOWS_PER_HOUR),
            "ece": metrics.expected_calibration_error(y_true, probs),
            "confusion_matrix": metrics.confusion_matrix(y_true, y_pred, N_CLASSES).tolist(),
        }

    result["quantization_gap"] = metrics.quantization_gap(
        y_true, y_pred_float, y_pred_int8, N_CLASSES
    )

    for tag, y_pred in (("threshold_baseline", y_pred_thresh), ("gbt_baseline", y_pred_gbt)):
        far = metrics.false_alarm_rate(y_true, y_pred, SAFE_LABEL)
        result[tag] = {
            "macro_f1": metrics.macro_f1(y_true, y_pred, N_CLASSES),
            "per_class_recall": metrics.per_class_recall(y_true, y_pred, N_CLASSES).tolist(),
            "false_alarm_rate": far,
            "false_alarms_per_hour": metrics.false_alarms_per_hour(far, WINDOWS_PER_HOUR),
        }

    return result


def run_condition(name, X, y, keras_model, interpreter, in_details, out_details,
                   feat_mean, feat_std, gbt_model):
    X_norm = normalize(X, feat_mean, feat_std)
    probs_f, y_pred_f = predict_float(keras_model, X_norm)
    probs_i, y_pred_i = predict_tflite(interpreter, in_details, out_details, X_norm)
    y_pred_thresh = baselines.threshold_classify(X)
    y_pred_gbt = baselines.gbt_predict(gbt_model, X)
    return evaluate_condition(y, probs_f, y_pred_f, probs_i, y_pred_i,
                               y_pred_thresh, y_pred_gbt)


def main():
    print("Loading v0.1 model artefacts...")
    keras_model, interpreter, in_details, out_details, feat_mean, feat_std = load_models()

    print(f"Training GBT baseline on {N_GBT_TRAIN} i.i.d. windows (seed={GBT_TRAIN_SEED}, "
          f"never retrained, mirrors v0.1's own train-once/eval-on-E1-E2 setup)...")
    X_gbt_train, y_gbt_train, _ = build_dataset(
        n_total=N_GBT_TRAIN, seed=GBT_TRAIN_SEED, shifted=False, realistic_priors=False,
    )
    gbt_model = baselines.train_gbt(X_gbt_train, y_gbt_train, seed=GBT_TRAIN_SEED)

    shift_cfg = ShiftConfig()
    hw_cfg = ShiftConfig(zero_fill_missing_channels=True)

    all_results = {"E1": [], "E2": [], "E2_hardware_reality": []}

    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        set_all_seeds(seed)

        X_e1, y_e1, _ = build_dataset(
            n_total=N_E1_TEST, seed=seed, shifted=False, realistic_priors=False,
        )
        X_e2, y_e2, _ = build_dataset(
            n_total=N_E2_TEST, seed=seed, shifted=True, cfg=shift_cfg,
            realistic_priors=True, min_per_hazard_class=MIN_PER_HAZARD_E2,
        )
        X_hw, y_hw, _ = build_dataset(
            n_total=N_E2_TEST, seed=seed, shifted=True, cfg=hw_cfg,
            realistic_priors=True, min_per_hazard_class=MIN_PER_HAZARD_E2,
        )

        print("  E1 (i.i.d.)...")
        r_e1 = run_condition("E1", X_e1, y_e1, keras_model, interpreter,
                              in_details, out_details, feat_mean, feat_std, gbt_model)
        print(f"    int8 macro-F1: {r_e1['int8']['macro_f1']:.4f}")

        print("  E2 (shifted)...")
        r_e2 = run_condition("E2", X_e2, y_e2, keras_model, interpreter,
                              in_details, out_details, feat_mean, feat_std, gbt_model)
        print(f"    int8 macro-F1: {r_e2['int8']['macro_f1']:.4f}  "
              f"FAR: {r_e2['int8']['false_alarm_rate']:.4f}")

        print("  E2_hardware_reality (CH4/H2S/HR zero-filled)...")
        r_hw = run_condition("E2_hw", X_hw, y_hw, keras_model, interpreter,
                              in_details, out_details, feat_mean, feat_std, gbt_model)
        print(f"    int8 macro-F1: {r_hw['int8']['macro_f1']:.4f}  "
              f"Health_Emergency recall: {r_hw['int8']['per_class_recall'][CLASS_LABELS['Health_Emergency']]:.4f}")

        all_results["E1"].append(r_e1)
        all_results["E2"].append(r_e2)
        all_results["E2_hardware_reality"].append(r_hw)

    def aggregate(cond_results, tag):
        f1s = np.array([r[tag]["macro_f1"] for r in cond_results])
        recalls = np.array([r[tag]["per_class_recall"] for r in cond_results])
        fars = np.array([r[tag]["false_alarm_rate"] for r in cond_results])
        fahs = np.array([r[tag]["false_alarms_per_hour"] for r in cond_results])
        out = {
            "macro_f1_mean": float(f1s.mean()), "macro_f1_std": float(f1s.std()),
            "per_class_recall_mean": recalls.mean(axis=0).tolist(),
            "per_class_recall_std": recalls.std(axis=0).tolist(),
            "false_alarm_rate_mean": float(np.nanmean(fars)),
            "false_alarm_rate_std": float(np.nanstd(fars)),
            "false_alarms_per_hour_mean": float(np.nanmean(fahs)),
            "false_alarms_per_hour_std": float(np.nanstd(fahs)),
        }
        if "ece" in cond_results[0][tag]:
            eces = np.array([r[tag]["ece"] for r in cond_results])
            out["ece_mean"] = float(eces.mean())
            out["ece_std"] = float(eces.std())
        return out

    summary = {}
    for cond in ("E1", "E2", "E2_hardware_reality"):
        summary[cond] = {}
        for tag in ("float", "int8", "threshold_baseline", "gbt_baseline"):
            summary[cond][tag] = aggregate(all_results[cond], tag)

    e1_f1 = summary["E1"]["int8"]["macro_f1_mean"]
    e2_f1 = summary["E2"]["int8"]["macro_f1_mean"]
    summary["headline_gap_E1_minus_E2_macro_f1_pp"] = (e1_f1 - e2_f1) * 100.0

    config = {
        "seeds": SEEDS,
        "n_e1_test": N_E1_TEST,
        "n_e2_test": N_E2_TEST,
        "min_per_hazard_e2": MIN_PER_HAZARD_E2,
        "gbt_train_seed": GBT_TRAIN_SEED,
        "n_gbt_train": N_GBT_TRAIN,
        "windows_per_hour_assumption": WINDOWS_PER_HOUR,
        "shift_config": shift_cfg.__dict__,
        "hardware_reality_shift_config": hw_cfg.__dict__,
        "model": "smart_helmet_model.keras / smart_helmet_model.tflite (v0.1, unmodified)",
    }

    results_dir = REPO_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%dT%H%M%S")
    out_path = results_dir / f"e2_v0.1_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump({
            "config": config,
            "per_seed_results": all_results,
            "summary": summary,
            "class_labels": CLASS_LABELS,
        }, f, indent=2)

    print(f"\nResults written to {out_path}")
    print_report(summary)
    return summary, out_path


def print_report(summary):
    class_names = list(CLASS_LABELS.keys())
    print("\n" + "=" * 72)
    print("E2 HARNESS REPORT -- v0.1, unmodified, no retraining")
    print("=" * 72)
    for cond in ("E1", "E2", "E2_hardware_reality"):
        print(f"\n--- {cond} ---")
        for tag in ("int8", "float", "threshold_baseline", "gbt_baseline"):
            s = summary[cond][tag]
            print(f"  [{tag:>18s}] macro-F1 = {s['macro_f1_mean']:.4f} +/- {s['macro_f1_std']:.4f}"
                  f"   FAR = {s['false_alarm_rate_mean']:.4f}"
                  f"   (~{s['false_alarms_per_hour_mean']:.1f} alarms/hr, "
                  f"proxy -- see metrics.false_alarms_per_hour)")
        print("  per-class recall (int8), mean +/- std:")
        s = summary[cond]["int8"]
        for i, name in enumerate(class_names):
            print(f"    {name:<18s} {s['per_class_recall_mean'][i]:.3f} +/- {s['per_class_recall_std'][i]:.3f}")

    print(f"\nHeadline: E1 - E2 macro-F1 gap (int8) = "
          f"{summary['headline_gap_E1_minus_E2_macro_f1_pp']:.2f} pp")
    print("=" * 72)


if __name__ == "__main__":
    main()
