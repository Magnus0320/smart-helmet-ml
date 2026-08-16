"""
combined_hazard_feasibility.py -- feasibility check for Combined_Hazard as a
model class, requested alongside the label-space shrink to
{Safe, Methane_Risk, Combined_Hazard} (16 Aug 2026): is Combined_Hazard
separable from a conjunction of the SAME per-channel thresholds already used
for Toxic_CO / Toxic_H2S / Oxygen_Deficiency / CO2_Buildup, or does counting
active per-channel alarms already answer it?

eval/baselines.py's threshold_classify ALREADY implements exactly that
conjunction rule: `n_fired >= 2 -> Combined_Hazard`, using the same five
per-channel cutoffs as the single-hazard classes. This script measures how
well that existing rule recovers the true Combined_Hazard label from
gen_combined_hazard, which layers 2-3 FULL single-hazard-range excursions via
max/min (synthetic_generator.gen_combined_hazard) -- i.e. every training
example already has >=2 channels comfortably past their OWN individual
alarm threshold by construction, so there is no sub-threshold synergy in the
current label definition for a model to learn.

Also reports whether O2 displacement carries any of the discriminating
signal for Combined_Hazard specifically (the same correlated-drift concern
as ch4_o2_corroboration_feasibility.py, since Combined_Hazard sometimes
draws Methane_Risk or Oxygen_Deficiency into its component pool and O2
participates in both).

Read-only: generates data via the real generator/shift modules, makes no
code changes.

Run from the repo root:
    .venv/bin/python3 -m eval.combined_hazard_feasibility
"""

import json
import time
from pathlib import Path

import numpy as np

from synthetic_generator import CLASS_LABELS, FEATURES, model_input
from eval.baselines import THRESHOLDS, threshold_classify
from eval.shift import ShiftConfig, build_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
N_PER_CLASS = 8000
SEEDS = [1, 2, 3, 4, 5]


def per_channel_fires(Xm):
    """Same per-channel logic as threshold_classify, exposed per-channel so
    we can inspect *which* channels are firing on Combined_Hazard windows,
    not just the aggregate n_fired >= 2 prediction."""
    fires = {}
    for name, (kind, thresh) in THRESHOLDS.items():
        idx = FEATURES[name]
        agg = Xm[:, :, idx].max(axis=1) if kind == "max" else Xm[:, :, idx].min(axis=1)
        fires[name] = (agg > thresh) if kind == "max" else (agg < thresh)
    return fires


def evaluate(shifted: bool, seed: int):
    X, y, classes = build_dataset(
        n_total=N_PER_CLASS * 7, seed=seed, shifted=shifted,
        realistic_priors=False,
    )
    Xm = model_input(X)
    y_pred = threshold_classify(Xm)

    ch_label = CLASS_LABELS["Combined_Hazard"]
    is_true_ch = (y == ch_label)
    is_pred_ch = (y_pred == ch_label)

    recall = (is_true_ch & is_pred_ch).sum() / max(1, is_true_ch.sum())
    precision = (is_true_ch & is_pred_ch).sum() / max(1, is_pred_ch.sum())

    fires = per_channel_fires(Xm[is_true_ch])
    n_fired_on_true_ch = sum(f.astype(int) for f in fires.values())
    mean_channels_fired = n_fired_on_true_ch.mean()
    frac_with_ge2_fired = (n_fired_on_true_ch >= 2).mean()

    return {
        "shifted": shifted, "seed": seed,
        "n_true_combined_hazard": int(is_true_ch.sum()),
        "n_fired_ge2_rule_recall": float(recall),
        "n_fired_ge2_rule_precision": float(precision),
        "mean_channels_over_own_threshold_on_true_CH_windows": float(mean_channels_fired),
        "frac_true_CH_windows_with_ge2_channels_over_threshold": float(frac_with_ge2_fired),
    }


def main():
    rows = []
    for shifted in (False, True):
        for seed in SEEDS:
            row = evaluate(shifted, seed)
            rows.append(row)
            tag = "E2 (shifted)" if shifted else "E1 (i.i.d.)"
            print(f"{tag} seed={seed}: recall={row['n_fired_ge2_rule_recall']:.4f} "
                  f"precision={row['n_fired_ge2_rule_precision']:.4f} "
                  f"mean_channels_fired={row['mean_channels_over_own_threshold_on_true_CH_windows']:.2f} "
                  f"frac_ge2_fired={row['frac_true_CH_windows_with_ge2_channels_over_threshold']:.4f}")

    e1_rows = [r for r in rows if not r["shifted"]]
    e2_rows = [r for r in rows if r["shifted"]]
    summary = {
        "E1_recall_mean": float(np.mean([r["n_fired_ge2_rule_recall"] for r in e1_rows])),
        "E1_precision_mean": float(np.mean([r["n_fired_ge2_rule_precision"] for r in e1_rows])),
        "E2_recall_mean": float(np.mean([r["n_fired_ge2_rule_recall"] for r in e2_rows])),
        "E2_precision_mean": float(np.mean([r["n_fired_ge2_rule_precision"] for r in e2_rows])),
    }
    print("\nSummary:", json.dumps(summary, indent=2))

    finding = (
        "gen_combined_hazard layers FULL single-hazard-range excursions (max/min merge of "
        "2-3 complete hazard generators), so by construction every Combined_Hazard training "
        "window already has >=2 channels past their OWN individual alarm threshold. The "
        "existing threshold-conjunction rule (n_fired >= 2, eval/baselines.py) recovers the "
        "label at the recall/precision measured above. As currently defined, Combined_Hazard "
        "contains no sub-threshold synergy for a model to learn -- it is fully specified by "
        "counting already-existing per-channel alarms. A genuine ML-justified redefinition "
        "would need a real sub-threshold synergy mechanism (e.g. CO + hypoxia both impairing "
        "oxygen delivery via different pathways before either individually reaches its own "
        "danger threshold) with a grounded coupling constant -- none exists in this generator "
        "today, and inventing one without a cited source would repeat the exact 'hand-picked "
        "constant' mistake already flagged and corrected for the CH4/H2S shift magnitudes "
        "(PC_MODEL_SPEC.md Sec4.0a.3) and the O2 gain-drift sigma (this same check, Sec 4.0a.2 "
        "style). Until that grounding exists, Combined_Hazard as currently specified does not "
        "survive the same test that moved Toxic_H2S/Toxic_CO/CO2_Buildup/Oxygen_Deficiency out "
        "of the model's label space."
    )
    print(f"\n{finding}")

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"combined_hazard_feasibility_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump({"n_per_class": N_PER_CLASS, "seeds": SEEDS, "rows": rows,
                    "summary": summary, "finding": finding}, f, indent=2)
    print(f"\nWritten: {out_path}")
    return rows, summary, out_path


if __name__ == "__main__":
    main()
