"""
verify_ch4_h2s_shift_scale.py -- isolate the CH4/H2S shift-magnitude rescale
from the sensor-response domain change (12 Aug 2026, step 1 follow-up).

Step 1 bundled two changes into a single before/after comparison: (a) the
sensor-response transform itself (concentration -> normalized ADC), and (b) a
rescale of the CH4/H2S-specific shift-perturbation magnitudes in
eval/shift.py, chosen once, by hand, to look reasonable in the new domain.
The rescale constant is a free parameter and was never varied, so the E2
threshold drop (0.4829 -> 0.3422) cannot yet be attributed to the domain
change alone -- it could equally be an artefact of how hard that one pick of
constants happened to be.

This script holds the sensor-response model and everything else fixed and
sweeps ONLY the five constants that were rescaled for the new domain, via a
single multiplicative factor k (k=1.0 reproduces eval/shift.py's committed
defaults exactly):
    baseline_drift_sigma["CH4"], baseline_drift_sigma["H2S"]
    warmup_magnitude["CH4"], warmup_magnitude["H2S"]
    co_h2s_cross_coeff        (H2S -> CO cross-sensitivity)
    ch4_humidity_cross_coeff  (Hum -> CH4 cross-sensitivity)
    _ADC_DOMAIN_SPIKE_SIGMA["CH4"/"H2S"] (spike sizing reference)

Deliberately NOT swept: adc_graininess step sizes (a resolution parameter,
not an amplitude -- a different physical effect from "how hard does the
sensor drift"), and everything not CH4/H2S-specific (gain_drift, cadence,
packet_dropout probabilities, B/C_ref in the generator itself, the 0.4
threshold cutoff in eval/baselines.py). No file this script imports is
modified; the scaled configs are built in-process and the one non-dataclass
constant (_ADC_DOMAIN_SPIKE_SIGMA) is monkeypatched and restored per k.

Run from the repo root:
    .venv/bin/python3 -m eval.verify_ch4_h2s_shift_scale
"""

import json
import time
from pathlib import Path

import numpy as np

import eval.shift as shift_mod
from eval import baselines, metrics
from eval.shift import ShiftConfig, build_dataset
from synthetic_generator import CLASS_LABELS, model_input

REPO_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_LABELS)

SEEDS = [11, 22, 33, 44, 55]
N_E2_TEST = 6000
MIN_PER_HAZARD_E2 = 120
GBT_TRAIN_SEED = 1000
N_GBT_TRAIN = 10500

# k=1.0 == eval/shift.py's committed defaults, exactly.
SCALE_FACTORS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

BASE = {
    "baseline_drift_CH4": 0.15,
    "baseline_drift_H2S": 0.15,
    "warmup_CH4": 0.3,
    "warmup_H2S": 0.3,
    "co_h2s_cross_coeff": 15.0,
    "ch4_humidity_cross_coeff": 0.005,
    "adc_domain_spike_sigma": 0.08,
}


def make_scaled_cfg(k: float, hardware_reality: bool) -> ShiftConfig:
    cfg = ShiftConfig()
    cfg.baseline_drift_sigma = dict(cfg.baseline_drift_sigma)
    cfg.baseline_drift_sigma["CH4"] = BASE["baseline_drift_CH4"] * k
    cfg.baseline_drift_sigma["H2S"] = BASE["baseline_drift_H2S"] * k
    cfg.warmup_magnitude = dict(cfg.warmup_magnitude)
    cfg.warmup_magnitude["CH4"] = BASE["warmup_CH4"] * k
    cfg.warmup_magnitude["H2S"] = BASE["warmup_H2S"] * k
    cfg.co_h2s_cross_coeff = BASE["co_h2s_cross_coeff"] * k
    cfg.ch4_humidity_cross_coeff = BASE["ch4_humidity_cross_coeff"] * k
    cfg.zero_fill_missing_channels = hardware_reality
    return cfg


def score(cfg: ShiftConfig, seed: int, gbt_model):
    X, y, _ = build_dataset(
        n_total=N_E2_TEST, seed=seed, shifted=True, cfg=cfg,
        realistic_priors=True, min_per_hazard_class=MIN_PER_HAZARD_E2,
    )
    Xm = model_input(X)
    thr_f1 = metrics.macro_f1(y, baselines.threshold_classify(Xm), N_CLASSES)
    gbt_f1 = metrics.macro_f1(y, baselines.gbt_predict(gbt_model, Xm), N_CLASSES)
    return thr_f1, gbt_f1


def main():
    print(f"Training GBT baseline once (seed={GBT_TRAIN_SEED}), reused across every k...")
    X_gbt_train, y_gbt_train, _ = build_dataset(
        n_total=N_GBT_TRAIN, seed=GBT_TRAIN_SEED, shifted=False, realistic_priors=False,
    )
    gbt_model = baselines.train_gbt(model_input(X_gbt_train), y_gbt_train, seed=GBT_TRAIN_SEED)

    rows = []
    for k in SCALE_FACTORS:
        original_spike_sigma = dict(shift_mod._ADC_DOMAIN_SPIKE_SIGMA)
        shift_mod._ADC_DOMAIN_SPIKE_SIGMA = {
            "CH4": BASE["adc_domain_spike_sigma"] * k,
            "H2S": BASE["adc_domain_spike_sigma"] * k,
        }
        try:
            cfg_e2 = make_scaled_cfg(k, hardware_reality=False)
            cfg_hw = make_scaled_cfg(k, hardware_reality=True)

            e2_thr, e2_gbt, hw_thr, hw_gbt = [], [], [], []
            for seed in SEEDS:
                t, g = score(cfg_e2, seed, gbt_model)
                e2_thr.append(t); e2_gbt.append(g)
                t, g = score(cfg_hw, seed, gbt_model)
                hw_thr.append(t); hw_gbt.append(g)

            row = {
                "k": k,
                "E2_threshold_mean": float(np.mean(e2_thr)), "E2_threshold_std": float(np.std(e2_thr)),
                "E2_gbt_mean": float(np.mean(e2_gbt)), "E2_gbt_std": float(np.std(e2_gbt)),
                "E2hw_threshold_mean": float(np.mean(hw_thr)), "E2hw_threshold_std": float(np.std(hw_thr)),
                "E2hw_gbt_mean": float(np.mean(hw_gbt)), "E2hw_gbt_std": float(np.std(hw_gbt)),
            }
            rows.append(row)
            print(f"k={k:5.2f}  E2 thr={row['E2_threshold_mean']:.4f}+/-{row['E2_threshold_std']:.4f}"
                  f"  E2 gbt={row['E2_gbt_mean']:.4f}+/-{row['E2_gbt_std']:.4f}"
                  f"  E2hw thr={row['E2hw_threshold_mean']:.4f}+/-{row['E2hw_threshold_std']:.4f}"
                  f"  E2hw gbt={row['E2hw_gbt_mean']:.4f}+/-{row['E2hw_gbt_std']:.4f}")
        finally:
            shift_mod._ADC_DOMAIN_SPIKE_SIGMA = original_spike_sigma

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"verify_ch4_h2s_shift_scale_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump({"base_constants_at_k1": BASE, "scale_factors": SCALE_FACTORS,
                   "seeds": SEEDS, "rows": rows}, f, indent=2)
    print(f"\nWritten: {out_path}")
    return rows, out_path


if __name__ == "__main__":
    main()
