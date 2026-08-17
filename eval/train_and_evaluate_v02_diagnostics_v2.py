"""
train_and_evaluate_v02_diagnostics_v2.py -- one diagnostic run, no fixes, no
new variants, per the 16 Aug 2026 review of eval/train_and_evaluate_v02_diagnostics.py:
that run's numbers (0.107-0.161 E2 macro-F1) are ALL below what a constant
always-Safe predictor scores on this prior (0.317) -- the same "below a
trivial baseline is corruption, not weak learning" bar this project already
applied to the HR defect, and the one flagged for 0.0835 but not re-applied
when 0.161 came back.

Four checks, no new fixes:

1. E1 macro-F1 (unshifted, SAME realistic prior as the E2 eval -- not the
   balanced training prior) alongside E2, for all four variants. Separates
   "shift sensitivity" (E1 strong, E2 collapses) from "something is broken
   in training or the input pipeline" (E1 also weak).
2. Constant always-Safe predictor added as an explicit row (analytically:
   F1_Safe = 2*precision*recall/(precision+recall) with precision = the
   realized Safe fraction, recall = 1; F1 on the other two classes = 0).
3. E2 confusion matrix and predicted-class distribution for logit_adjusted
   (the best-scoring variant from the prior run), pooled raw counts across
   all 5 seeds -- not a summary statistic.
4. model_input() column-layout consistency between the training path and
   the E2 eval path, checked directly rather than assumed -- this is
   exactly the "silent reorder produces a model that runs and predicts
   nonsense" failure mode INFERENCE_CONTRACT.md Sec2.1a's note exists for.

No regularization, dropout or channel-dropout augmentation added.

Run from the repo root:
    .venv/bin/python3 -m eval.train_and_evaluate_v02_diagnostics_v2
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

import synthetic_generator as sg
from eval.shift import ShiftConfig, build_dataset
from eval.train_and_evaluate_v02 import (
    MODEL_CLASSES, N_E1_EVAL, N_E2_EVAL, MIN_PER_HAZARD_EVAL,
    _to_model_labels, normalize,
)
from eval.train_and_evaluate_v02_diagnostics import (
    SEEDS, TRAIN_PRIOR, E2_PRIOR, LOG_PRIOR_RATIO,
    train_one, eval_baseline, eval_bn_recalibrated, eval_logit_adjusted,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_regime_data(seed: int, shifted: bool, offset: int):
    """Same realistic (E2-matching) prior for both regimes -- shifted only
    toggles E1 vs E2, so any E1-vs-E2 gap is attributable to shift, not to
    also changing the prior at the same time."""
    cfg = ShiftConfig() if shifted else None
    n_total = N_E2_EVAL if shifted else N_E1_EVAL
    X, y_full, _ = build_dataset(
        n_total=n_total, seed=seed + offset, shifted=shifted, cfg=cfg,
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    return X, y_full


def check_model_input_consistency(X_train_full, X_e2):
    """Directly verify (not assume) that model_input()'s column layout is
    identical for the training-path data and the E2 eval-path data --
    INFERENCE_CONTRACT.md Sec2.1a's reorder-danger note, checked."""
    Xm_train = sg.model_input(X_train_full)
    Xm_e2 = sg.model_input(X_e2)
    checks = {
        "same_column_count": int(Xm_train.shape[-1]) == int(Xm_e2.shape[-1]) == 7,
        "train_h2s_onehot_sums_to_1": bool(np.allclose(Xm_train[..., 3:6].sum(axis=-1), 1.0)),
        "e2_h2s_onehot_sums_to_1": bool(np.allclose(Xm_e2[..., 3:6].sum(axis=-1), 1.0)),
        "train_o2_col6_matches_telemetry_idx4": bool(np.array_equal(
            Xm_train[..., 6], X_train_full[..., sg.FEATURES["O2"]])),
        "e2_o2_col6_matches_telemetry_idx4": bool(np.array_equal(
            Xm_e2[..., 6], X_e2[..., sg.FEATURES["O2"]])),
        "train_ch4_col2_matches_telemetry_idx2": bool(np.array_equal(
            Xm_train[..., 2], X_train_full[..., sg.FEATURES["CH4"]])),
        "e2_ch4_col2_matches_telemetry_idx2": bool(np.array_equal(
            Xm_e2[..., 2], X_e2[..., sg.FEATURES["CH4"]])),
        "column_names_used_both_paths": sg.MODEL_INPUT_COLUMNS,
    }
    return checks


def always_safe_baseline(y_full, labels):
    """Analytic constant predictor: always predict Safe."""
    n = len(y_full)
    n_safe = int((y_full == sg.CLASS_LABELS["Safe"]).sum())
    precision_safe = n_safe / n
    recall_safe = 1.0
    f1_safe = 2 * precision_safe * recall_safe / (precision_safe + recall_safe) if n_safe > 0 else 0.0
    from sklearn.metrics import f1_score
    pred = np.full(n, sg.CLASS_LABELS["Safe"])
    macro = f1_score(y_full, pred, labels=labels, average="macro", zero_division=0)
    return {"Safe": float(f1_safe), "Methane_Risk": 0.0, "Combined_Hazard": 0.0,
            "macro_f1_over_model_classes": float(macro), "realized_safe_fraction": precision_safe}


def run_seed(seed: int):
    model_bn, logits_model_bn, mean, std = train_one(seed, norm="batchnorm")
    from eval.train_and_evaluate_v02_diagnostics import build_model
    model_gn, _ = build_model(norm="groupnorm")
    # retrain groupnorm fresh (train_one already builds+trains internally for the requested norm)
    model_gn, logits_model_gn, mean_gn, std_gn = train_one(seed, norm="groupnorm")

    X_train_full, y_train_full = get_regime_data(seed, shifted=False, offset=0)  # not used for scoring, only col-consistency
    X_e1, y_e1_full = get_regime_data(seed, shifted=False, offset=1000)
    X_e2, y_e2_full = get_regime_data(seed, shifted=True, offset=2000)

    consistency = check_model_input_consistency(X_train_full, X_e2)

    labels = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]

    def score_all(model, logits_model, mean_, std_, X_full, y_full, do_recalib):
        Xm = sg.model_input(X_full)
        Xm_n = normalize(Xm, mean_, std_)
        preds = {}
        preds["baseline"] = eval_baseline(model, Xm_n)
        preds["logit_adjusted"] = eval_logit_adjusted(logits_model, Xm_n)
        if do_recalib:
            preds["bn_recalibrated"] = eval_bn_recalibrated(model, Xm_n)
        return preds, y_full

    preds_e1_bn, y_e1 = score_all(model_bn, logits_model_bn, mean, std, X_e1, y_e1_full, do_recalib=True)
    preds_e2_bn, y_e2 = score_all(model_bn, logits_model_bn, mean, std, X_e2, y_e2_full, do_recalib=True)
    preds_e1_gn, _ = score_all(model_gn, logits_model_gn, mean_gn, std_gn, X_e1, y_e1_full, do_recalib=False)
    preds_e2_gn, _ = score_all(model_gn, logits_model_gn, mean_gn, std_gn, X_e2, y_e2_full, do_recalib=False)

    from eval.train_and_evaluate_v02 import per_class_f1
    from sklearn.metrics import f1_score

    def to_f1(preds_model_space, y_full):
        out = {}
        for variant, pm in preds_model_space.items():
            pc = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in pm])
            d = per_class_f1(y_full, pc, labels, MODEL_CLASSES)
            d["macro_f1_over_model_classes"] = float(
                f1_score(y_full, pc, labels=labels, average="macro", zero_division=0))
            out[variant] = d
        return out

    e1_scores = to_f1(preds_e1_bn, y_e1)
    e1_scores["groupnorm"] = to_f1(preds_e1_gn, y_e1)["baseline"]
    e2_scores = to_f1(preds_e2_bn, y_e2)
    e2_scores["groupnorm"] = to_f1(preds_e2_gn, y_e2)["baseline"]

    e1_scores["always_safe"] = always_safe_baseline(y_e1, labels)
    e2_scores["always_safe"] = always_safe_baseline(y_e2, labels)

    # raw predictions for the E2 confusion matrix / distribution (logit_adjusted, class-space)
    logit_adj_e2_class = np.array([sg.MODEL_LABEL_TO_CLASS_LABEL[p] for p in preds_e2_bn["logit_adjusted"]])

    return {
        "e1": e1_scores, "e2": e2_scores,
        "consistency": consistency,
        "y_e2": y_e2.tolist(), "logit_adjusted_e2_pred": logit_adj_e2_class.tolist(),
    }


def main():
    all_results = []
    for seed in SEEDS:
        print(f"=== seed {seed} ===")
        r = run_seed(seed)
        print("  consistency:", json.dumps(r["consistency"]))
        print("  E1:", json.dumps(r["e1"], indent=2))
        print("  E2:", json.dumps(r["e2"], indent=2))
        all_results.append(r)

    variants = ["baseline", "groupnorm", "bn_recalibrated", "logit_adjusted", "always_safe"]

    def summarize(regime_key):
        summary = {}
        for variant in variants:
            summary[variant] = {}
            for k in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
                vals = [r[regime_key][variant][k] for r in all_results]
                summary[variant][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        return summary

    summary_e1 = summarize("e1")
    summary_e2 = summarize("e2")

    print("\n" + "=" * 70)
    print("SUMMARY (mean +/- std, 5 seeds) -- E1 vs E2, all variants + always_safe")
    print("=" * 70)
    for regime, summary in [("E1", summary_e1), ("E2", summary_e2)]:
        print(f"\n-- {regime} --")
        for variant in variants:
            print(f"  {variant}:")
            for k in MODEL_CLASSES + ["macro_f1_over_model_classes"]:
                m = summary[variant][k]
                print(f"    {k:32s} F1 = {m['mean']:.4f} +/- {m['std']:.4f}")

    # Pooled confusion matrix for logit_adjusted on E2, across all 5 seeds
    labels = [sg.CLASS_LABELS[n] for n in MODEL_CLASSES]
    y_all = np.concatenate([np.array(r["y_e2"]) for r in all_results])
    pred_all = np.concatenate([np.array(r["logit_adjusted_e2_pred"]) for r in all_results])
    cm = confusion_matrix(y_all, pred_all, labels=labels)
    pred_counts = {name: int((pred_all == sg.CLASS_LABELS[name]).sum()) for name in MODEL_CLASSES}
    true_counts = {name: int((y_all == sg.CLASS_LABELS[name]).sum()) for name in MODEL_CLASSES}

    print("\n" + "=" * 70)
    print(f"POOLED E2 confusion matrix, logit_adjusted, n={len(y_all)} (5 seeds combined)")
    print("=" * 70)
    print("rows = true, cols = pred, order =", MODEL_CLASSES)
    print(cm)
    print("true counts:", true_counts)
    print("predicted counts:", pred_counts)

    print("\nmodel_input consistency checks (seed 1):", json.dumps(all_results[0]["consistency"], indent=2))

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"v02_diagnostics_v2_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump({
            "seeds": SEEDS,
            "summary_e1": summary_e1, "summary_e2": summary_e2,
            "pooled_confusion_matrix_logit_adjusted_e2": {
                "labels": MODEL_CLASSES, "matrix": cm.tolist(),
                "true_counts": true_counts, "predicted_counts": pred_counts, "n": int(len(y_all)),
            },
            "model_input_consistency_per_seed": [r["consistency"] for r in all_results],
            "per_seed_e1": [r["e1"] for r in all_results],
            "per_seed_e2": [r["e2"] for r in all_results],
        }, f, indent=2)
    print(f"\nWritten: {out_path}")
    return summary_e1, summary_e2, cm, out_path


if __name__ == "__main__":
    main()
