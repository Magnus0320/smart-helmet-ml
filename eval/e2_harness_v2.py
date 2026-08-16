"""
e2_harness_v2.py -- E1/E2 baselines on the contract-v2.0 generator, re-run
after each individual TINY_MODEL_SPEC.md Sec4.2 generator step.

STEPS COMPLETED SO FAR (update this line as steps land):
    step 0 (12 Aug) -- 5 model channels, 7 classes, no heart rate
    step 1 (12 Aug) -- CH4/H2S sensor-response model (concentration -> normalized ADC)
Remaining: step 3 (true per-channel cadence), step 4 (realistic class priors
-- partially already default here via realistic_priors=True), step 5
(ML-repo-side already done alongside step 1 -- see eval/baselines.py).

There is no trained model at this shape yet -- v0.2 (edge) and the PC model
are both still gated behind steps 1-4 of Sec4.2 plus (for the PC model) the
multi-rate/age-annotated generator refactor in PC_MODEL_SPEC.md Sec2.1
(PC_MODEL_SPEC.md Sec8: "Do not start at step 5" / PROJECT_NOTES.md: "Do not build
the PC model or retrain the edge model until the generator changes land").
TINY_MODEL_SPEC.md Sec4.2's own text calls for an E2 re-run after steps 1-3
specifically (not step 0, a shape-only change with no model to score).

What *is* measurable at every step: the threshold baseline and the
GBT-on-window-stats baseline, neither of which needs a pretrained fixed-shape
network. Recomputed fresh here after each step, so there is a live reference
point once v0.2 or the PC model actually trains, instead of comparing a new
model to the old 8-class chance level (TINY_MODEL_SPEC.md Sec5: "chance level
moved from 12.5% to 14.3%").

These numbers are NOT directly comparable to v0.1's E2 0.244 / threshold 0.458
(eval/results/e2_v0.1_*.json) -- different label space, different channel
count, same generator perturbation *methodology* (eval/shift.py) but a
different distribution underneath it. They ARE comparable step-to-step against
earlier eval/results/e2_v2_*.json runs, which is the point: that's how you
attribute the remaining gap to a specific change instead of a bundled one.

Run from the repo root:
    .venv/bin/python3 -m eval.e2_harness_v2
"""

import json
import random
import time
from pathlib import Path

import numpy as np

from eval import baselines, metrics
from eval.shift import ShiftConfig, build_dataset
import synthetic_generator as sg
from synthetic_generator import CLASS_LABELS, model_input

REPO_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_LABELS)
SAFE_LABEL = CLASS_LABELS["Safe"]
CHANCE_LEVEL = 1.0 / N_CLASSES

SEEDS = [11, 22, 33, 44, 55]
N_E1_TEST = 3500          # balanced across 7 classes (=500/class)
N_E2_TEST = 6000          # realistic priors, Safe-heavy
MIN_PER_HAZARD_E2 = 120
GBT_TRAIN_SEED = 1000
N_GBT_TRAIN = 10500        # 1500/class x 7 classes, matches v0.1's per-class density

WINDOWS_PER_HOUR = 3600.0 / 10.0


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def run_condition(X_telemetry, y, gbt_model):
    """X_telemetry is the full (N, 10, 7) array; slice to model input before
    scoring, exactly as any real consumer (NN, thresholds, GBT) must."""
    X = model_input(X_telemetry)
    y_pred_thresh = baselines.threshold_classify(X)
    y_pred_gbt = baselines.gbt_predict(gbt_model, X)

    result = {}
    for tag, y_pred in (("threshold_baseline", y_pred_thresh), ("gbt_baseline", y_pred_gbt)):
        far = metrics.false_alarm_rate(y, y_pred, SAFE_LABEL)
        result[tag] = {
            "macro_f1": metrics.macro_f1(y, y_pred, N_CLASSES),
            "per_class_recall": metrics.per_class_recall(y, y_pred, N_CLASSES).tolist(),
            "false_alarm_rate": far,
            "false_alarms_per_hour": metrics.false_alarms_per_hour(far, WINDOWS_PER_HOUR),
            "confusion_matrix": metrics.confusion_matrix(y, y_pred, N_CLASSES).tolist(),
        }
    return result


def main():
    print(f"Contract v2.0 generator: {sg.N_FEATURES} telemetry channels, "
          f"{sg.N_MODEL_FEATURES} model channels, {N_CLASSES} classes, "
          f"chance level {CHANCE_LEVEL:.3f}")
    print("NN: N/A -- no v0.2 or PC model trained yet at this shape (gated, see module docstring)")

    print(f"\nTraining GBT baseline on {N_GBT_TRAIN} i.i.d. windows "
          f"(seed={GBT_TRAIN_SEED}, never retrained)...")
    X_gbt_train, y_gbt_train, _ = build_dataset(
        n_total=N_GBT_TRAIN, seed=GBT_TRAIN_SEED, shifted=False, realistic_priors=False,
    )
    gbt_model = baselines.train_gbt(model_input(X_gbt_train), y_gbt_train, seed=GBT_TRAIN_SEED)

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

        r_e1 = run_condition(X_e1, y_e1, gbt_model)
        r_e2 = run_condition(X_e2, y_e2, gbt_model)
        r_hw = run_condition(X_hw, y_hw, gbt_model)

        print(f"  E1 threshold macro-F1: {r_e1['threshold_baseline']['macro_f1']:.4f}   "
              f"GBT: {r_e1['gbt_baseline']['macro_f1']:.4f}")
        print(f"  E2 threshold macro-F1: {r_e2['threshold_baseline']['macro_f1']:.4f}   "
              f"GBT: {r_e2['gbt_baseline']['macro_f1']:.4f}")
        print(f"  E2_hardware_reality (CH4/H2S zero-filled) threshold: "
              f"{r_hw['threshold_baseline']['macro_f1']:.4f}   GBT: {r_hw['gbt_baseline']['macro_f1']:.4f}")

        all_results["E1"].append(r_e1)
        all_results["E2"].append(r_e2)
        all_results["E2_hardware_reality"].append(r_hw)

    def aggregate(cond_results, tag):
        f1s = np.array([r[tag]["macro_f1"] for r in cond_results])
        recalls = np.array([r[tag]["per_class_recall"] for r in cond_results])
        fars = np.array([r[tag]["false_alarm_rate"] for r in cond_results])
        return {
            "macro_f1_mean": float(f1s.mean()), "macro_f1_std": float(f1s.std()),
            "per_class_recall_mean": recalls.mean(axis=0).tolist(),
            "per_class_recall_std": recalls.std(axis=0).tolist(),
            "false_alarm_rate_mean": float(np.nanmean(fars)),
            "false_alarm_rate_std": float(np.nanstd(fars)),
        }

    summary = {}
    for cond in ("E1", "E2", "E2_hardware_reality"):
        summary[cond] = {tag: aggregate(all_results[cond], tag)
                          for tag in ("threshold_baseline", "gbt_baseline")}

    STEPS_COMPLETED = ["step0_5ch7cls", "step1_sensor_response"]

    config = {
        "steps_completed": STEPS_COMPLETED,
        "steps_remaining": ["step3_cadence", "step4_realistic_priors_in_training",
                             "step5_dashboard_side_thresholds_js (Srijan, other repo)"],
        "seeds": SEEDS,
        "n_e1_test": N_E1_TEST, "n_e2_test": N_E2_TEST,
        "min_per_hazard_e2": MIN_PER_HAZARD_E2,
        "gbt_train_seed": GBT_TRAIN_SEED, "n_gbt_train": N_GBT_TRAIN,
        "n_classes": N_CLASSES, "chance_level": CHANCE_LEVEL,
        "n_model_channels": sg.N_MODEL_FEATURES,
        "shift_config": shift_cfg.__dict__,
        "hardware_reality_shift_config": hw_cfg.__dict__,
        "nn": None,
        "nn_status": "no v0.2/PC model trained yet -- gated per PROJECT_NOTES.md / PC_MODEL_SPEC.md Sec8",
        "not_comparable_to": "eval/results/e2_v0.1_*.json -- different label space (7 vs 8 classes), "
                              "different channel count (5 vs 8), same shift methodology only",
        "comparable_to": "earlier eval/results/e2_v2_*.json runs -- same methodology, "
                          "step-to-step deltas are the point",
    }

    results_dir = REPO_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%dT%H%M%S")
    steps_tag = "_".join(STEPS_COMPLETED)
    out_path = results_dir / f"e2_v2_{steps_tag}_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump({"config": config, "per_seed_results": all_results,
                   "summary": summary, "class_labels": CLASS_LABELS}, f, indent=2)

    print(f"\nResults written to {out_path}")
    print_report(summary)
    return summary, out_path


def print_report(summary):
    class_names = list(CLASS_LABELS.keys())
    print("\n" + "=" * 72)
    print("E2 (v2.0 generator, step 0) -- baselines only, no NN trained yet")
    print("=" * 72)
    for cond in ("E1", "E2", "E2_hardware_reality"):
        print(f"\n--- {cond} ---")
        for tag in ("threshold_baseline", "gbt_baseline"):
            s = summary[cond][tag]
            print(f"  [{tag:>18s}] macro-F1 = {s['macro_f1_mean']:.4f} +/- {s['macro_f1_std']:.4f}"
                  f"   FAR = {s['false_alarm_rate_mean']:.4f}")
        print("  per-class recall (threshold), mean +/- std:")
        s = summary[cond]["threshold_baseline"]
        for i, name in enumerate(class_names):
            print(f"    {name:<18s} {s['per_class_recall_mean'][i]:.3f} +/- {s['per_class_recall_std'][i]:.3f}")
    print(f"\nChance level at 7 classes: {CHANCE_LEVEL:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
