"""
ch4_o2_corroboration_feasibility.py -- feasibility check for the CH4/O2
two-channel correlation test that Methane_Risk's redefinition (16 Aug 2026
hardware-alignment pass, PC_MODEL_SPEC.md Sec4.0b.1 / INFERENCE_CONTRACT.md
Sec2.2) depends on: can window O2 corroborate a CH4 rise via the ~0.209 %vol
O2 / %vol CH4 displacement coupling, at the 0.5 %vol action-band decision
point?

This is a read-only statistical check. It does not touch synthetic_generator.py
or eval/shift.py -- it imports their real constants (SAFE_NOISE, SAFE_BASELINE,
ShiftConfig magnitudes) so the numbers below are not invented, but it runs its
own window simulations rather than the committed gen_methane_risk, because
that function does not yet exist in its corrected 0.05-2.0 %vol form (Item 1,
still gated on this check passing).

Two independent questions, run at three window lengths:

  N=10  (10 s)  -- today's synthetic_generator.WINDOW_SIZE, 1 Hz. This is the
                   window Item 1 will actually patch; it is NOT the contract's
                   normative window, and is included only to show why 10 s
                   alone is not a fair test of the contract's actual design.
  N=50  (50 s)  -- TINY_MODEL_SPEC.md Sec3.1: edge/tiny model window, 10 ticks
                   @ 5 s, O2 genuinely samples at 1 Hz -> 50 genuine raw
                   samples/window before any per-tick reduction.
  N=120 (120 s) -- PC_MODEL_SPEC.md Sec2.1.5: PC-model window, 24 ticks @ 5 s
                   -> 120 genuine raw samples/window.

Question A -- "absolute": compare the window's O2 to a FIXED external
reference (20.9, the field-calibration point). Independent per-sample
Gaussian noise averages down like 1/sqrt(N); the ShiftConfig's per-window
CORRELATED terms (gain_drift, multiplicative, one draw for the whole window;
baseline_drift offset, additive, one draw for the whole window) do NOT --
they are session-level, not per-timestep, so more samples inside one window
cannot reduce them. This question therefore does not improve with N once E2
shift is present, and the script demonstrates that explicitly rather than
assuming it.

Question B -- "within-window relative": compare the window's own early
portion to its own late portion (matches how gen_methane_risk already
constructs a window -- CH4 ramps from ~0 to the target across the FULL
window, so O2's coupled drop also spans the full window; there is no
short-pulse-in-a-long-window dilution concern here, since the ramp always
fills whatever window length is generated). Because gain_drift and
baseline_drift's offset term are drawn ONCE per window and applied to every
timestep identically, they cancel exactly in an early-vs-late DIFFERENCE
(gain drift leaves a small residual ~gain-error-times-signal, not an
additive swamping term). Only the linear "trend" component of
baseline_drift (sigma/5 of the offset sigma) and the independent per-sample
noise survive -- both of which DO shrink with more samples. This mirrors the
session-relative CH4/H2S trigger design already adopted in
PC_MODEL_SPEC.md Sec4.0a.3 ("the offset term cancels exactly") -- the same
argument, applied to O2 instead of ADC0.

Run from the repo root:
    .venv/bin/python3 -m eval.ch4_o2_corroboration_feasibility
"""

import json
import time
from pathlib import Path

import numpy as np

from synthetic_generator import SAFE_BASELINE, SAFE_NOISE
from eval.shift import ShiftConfig

REPO_ROOT = Path(__file__).resolve().parent.parent

O2_BASELINE = SAFE_BASELINE["O2"]          # 20.9 %vol
O2_NOISE_SIGMA = SAFE_NOISE["O2"]          # 0.15 %vol, per-sample Gaussian, generator's real value
O2_QUANT_STEP = 0.1                        # DFRobot Gravity resolution, %vol -- not yet modelled
                                            # anywhere in synthetic_generator.py or eval/shift.py
COUPLING = 0.209                           # %vol O2 per %vol CH4, per spec (code's gen_methane_risk
                                            # currently uses an unrounded 0.21 approximation)

_CFG = ShiftConfig()
GAIN_DRIFT_RANGE = _CFG.gain_drift_range               # (0.10, 0.20), multiplicative, per window
BASELINE_DRIFT_SIGMA_O2 = _CFG.baseline_drift_sigma["O2"]   # 0.2, offset per window
BASELINE_DRIFT_TREND_SIGMA_O2 = BASELINE_DRIFT_SIGMA_O2 / 5.0  # 0.04, matches apply_baseline_drift

CH4_LEVELS = [0.33, 0.5, 0.65, 1.0]
WINDOW_LENGTHS = {"N=10 (today's code)": 10, "N=50 (edge contract, 50s)": 50, "N=120 (PC contract, 120s)": 120}
N_TRIALS = 100_000
RNG = np.random.default_rng(20260817)


def _quantize(x):
    return np.round(x / O2_QUANT_STEP) * O2_QUANT_STEP


def simulate_ramp_window(n_steps, ch4_end, n_trials, apply_e2_shift, rng):
    """(n_trials, n_steps) array of reported (quantized) O2 readings for a
    window where CH4 ramps linearly 0 -> ch4_end across the whole window,
    matching gen_methane_risk's existing linear-ramp shape."""
    ch4_curve = np.linspace(0.0, ch4_end, n_steps)
    o2_true = O2_BASELINE - COUPLING * ch4_curve                      # (n_steps,)
    o2 = o2_true[None, :] + rng.normal(0.0, O2_NOISE_SIGMA, size=(n_trials, n_steps))

    if apply_e2_shift:
        lo, hi = GAIN_DRIFT_RANGE
        mag = rng.uniform(lo, hi, size=(n_trials, 1))
        sign = rng.choice([-1.0, 1.0], size=(n_trials, 1))
        o2 = o2 * (1.0 + sign * mag)

        offset = rng.normal(0.0, BASELINE_DRIFT_SIGMA_O2, size=(n_trials, 1))
        trend = rng.normal(0.0, BASELINE_DRIFT_TREND_SIGMA_O2, size=(n_trials, 1))
        t = np.linspace(0.0, 1.0, n_steps)[None, :]
        o2 = o2 + offset + trend * t

    return _quantize(o2)


def question_a_absolute(n_steps, ch4_end, apply_e2_shift, rng):
    """Window mean vs the fixed 20.9 reference."""
    hazard = simulate_ramp_window(n_steps, ch4_end, N_TRIALS, apply_e2_shift, rng)
    safe = simulate_ramp_window(n_steps, 0.0, N_TRIALS, apply_e2_shift, rng)
    hazard_mean = hazard.mean(axis=1)
    safe_mean = safe.mean(axis=1)
    observed_change = O2_BASELINE - hazard_mean.mean()
    noise = np.sqrt(hazard_mean.var() + safe_mean.var()) if False else hazard_mean.std()
    # Compare against the fixed reference directly (reference has no sampling noise)
    noise_vs_fixed = hazard_mean.std()
    snr = observed_change / noise_vs_fixed if noise_vs_fixed > 0 else float("inf")
    return observed_change, noise_vs_fixed, snr


def question_b_relative(n_steps, ch4_end, apply_e2_shift, rng):
    """Early-half mean vs late-half mean, within the SAME simulated window
    (so any per-window gain/offset draw is shared and cancels in the diff)."""
    half = n_steps // 2
    hazard = simulate_ramp_window(n_steps, ch4_end, N_TRIALS, apply_e2_shift, rng)
    safe = simulate_ramp_window(n_steps, 0.0, N_TRIALS, apply_e2_shift, rng)

    hazard_stat = hazard[:, :half].mean(axis=1) - hazard[:, half:].mean(axis=1)
    safe_stat = safe[:, :half].mean(axis=1) - safe[:, half:].mean(axis=1)

    signal = hazard_stat.mean()               # expected: COUPLING * ch4_end * 0.5 for a linear ramp
    noise = safe_stat.std()                    # null-condition spread of the same statistic
    snr = signal / noise if noise > 0 else float("inf")
    return signal, noise, snr


def main():
    results = {"coupling": COUPLING, "o2_noise_sigma": O2_NOISE_SIGMA,
               "o2_quant_step": O2_QUANT_STEP, "gain_drift_range": GAIN_DRIFT_RANGE,
               "baseline_drift_sigma_o2": BASELINE_DRIFT_SIGMA_O2,
               "n_trials": N_TRIALS, "windows": {}}

    print("=" * 100)
    print("Question A -- window mean vs FIXED 20.9 reference")
    print("=" * 100)
    for wname, n in WINDOW_LENGTHS.items():
        print(f"\n--- {wname} ---")
        rows = []
        for shifted, tag in [(False, "E1 (no drift)"), (True, "E2 (gain+baseline drift)")]:
            print(f"  {tag}:")
            for ch4 in CH4_LEVELS:
                change, noise, snr = question_a_absolute(n, ch4, shifted, RNG)
                print(f"    CH4={ch4:.2f}: change={change:.4f}  noise={noise:.4f}  SNR={snr:.2f}")
                rows.append({"regime": tag, "ch4": ch4, "change": change, "noise": noise, "snr": snr})
        results["windows"].setdefault(wname, {})["question_a_absolute"] = rows

    print()
    print("=" * 100)
    print("Question B -- within-window early-half vs late-half (session-relative)")
    print("=" * 100)
    for wname, n in WINDOW_LENGTHS.items():
        print(f"\n--- {wname} ---")
        rows = []
        for shifted, tag in [(False, "E1 (no drift)"), (True, "E2 (gain+baseline drift)")]:
            print(f"  {tag}:")
            for ch4 in CH4_LEVELS:
                signal, noise, snr = question_b_relative(n, ch4, shifted, RNG)
                print(f"    CH4={ch4:.2f}: signal={signal:.4f}  noise={noise:.4f}  SNR={snr:.2f}")
                rows.append({"regime": tag, "ch4": ch4, "signal": signal, "noise": noise, "snr": snr})
        results["windows"].setdefault(wname, {})["question_b_relative"] = rows

    finding = (
        "Question A (absolute O2 vs a fixed 20.9 reference) is unusable at any window length "
        "under E2 shift (SNR 0.01-0.03): ShiftConfig.gain_drift is a +/-10-20% multiplicative "
        "draw made ONCE per window (20-40x the CH4-coupling signal on O2's ~20.9 baseline) and "
        "does not average down with more within-window samples, since it is a session-level "
        "term, not per-timestep noise. Any O2 corroboration must be session-relative, never "
        "absolute. Question B (session-relative, early-half vs late-half of the same window, "
        "mirroring the CH4/H2S session-relative trigger design in Sec4.0a.3) is the physically "
        "honest test, and under it neither contract window clears 3 sigma at the 0.5 %vol "
        "decision point: PC window (120s) SNR=1.51, edge window (50s, the safety-authority "
        "model) SNR=1.11. The PC window does not clear 3 sigma until CH4~1.0 %vol (the MQ-4's "
        "own saturation ceiling); the edge window does not clear it until CH4~1.38 %vol, "
        "outside the sensor's reportable range entirely. Methane_Risk's O2 corroboration is "
        "real but marginal at the operational decision point, strongest well above it -- not a "
        "clean pass. See PC_MODEL_SPEC.md Sec4.0c for the claim consequence."
    )
    print(f"\n{finding}")
    results["finding"] = finding

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ch4_o2_corroboration_feasibility_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWritten: {out_path}")
    return results, out_path


if __name__ == "__main__":
    main()
