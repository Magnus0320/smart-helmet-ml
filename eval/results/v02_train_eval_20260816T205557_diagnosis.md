# Diagnosis addendum — v0.2 E2 collapse (0.0835 macro-F1)

**SUPERSEDED, same day — read `PC_MODEL_SPEC.md` §4.0e first.** This file's hypothesis (frozen
BatchNorm statistics as *the* mechanism) was one of two un-separated candidates and was tested
directly: BN recalibration to the actual E2 batch recovered essentially nothing (Δ = −0.002 macro-
F1), and GroupNorm (no train/test statistic to mismatch at all) scored no better. Frozen BN
statistics do not explain this collapse. A real but small slice (Δ = +0.019) is attributable to an
unaddressed train/eval class-prior mismatch (33.3/33.3/33.3 training vs. 90.8/4.6/4.6 at E2 eval),
corrected via logit adjustment. Most of the gap remains unattributed to either artifact and is
consistent with a genuine robustness limitation — see §4.0e for the full table and conclusion.
Kept below as the original reasoning that motivated the follow-up runs, not as the diagnosis.

Companion to `v02_train_eval_20260816T205557.json`. The NN's E2 macro-F1 (0.0835) is not just
below the threshold baseline (0.5132) — it is below what a trivial "always predict Safe" rule
would score on this ~99%-Safe distribution (~0.33 macro-F1). That is worth diagnosing before
reporting it as an unexamined number, same standard this project already applied to the HR defect.

## What the model actually does under E2 (seed 1, reproduced deterministically)

```
true class counts (E2 eval, n=3000): Safe=2970, Methane_Risk=150, Combined_Hazard=150
pred class counts:                    Safe=1,    Methane_Risk=1618, Combined_Hazard=1651
```

Mean predicted probability vector by TRUE class:

| True class | P(Safe) | P(Methane_Risk) | P(Combined_Hazard) |
|---|---|---|---|
| Safe | 0.0006 | 0.500 | 0.499 |
| Methane_Risk | ~0 | 0.507 | 0.493 |
| Combined_Hazard | 0.004 | 0.373 | 0.623 |

The model has not learned a wrong decision boundary — it has lost access to the Safe region of
its output space almost entirely, and split its remaining probability mass roughly 50/50 between
the two hazard classes regardless of input. This is a coin flip between two classes, gated off
from a third, not a weak signal.

## Likely mechanism

This is the same *class* of defect already diagnosed in this project for Temp/Hum
(`TINY_MODEL_SPEC.md` §1.7): **training-time variance far tighter than real/E2 variance turns
ordinary drift into a catastrophic out-of-distribution excursion.** Two things compound here that
did not apply to the Temp/Hum case:

1. **BatchNorm's running statistics are frozen from E1.** E1's Safe examples have very low
   variance (`SAFE_NOISE`: CO=0.5, CO2=15, O2=0.15) — training-time batch statistics are fit
   tightly around this. `ShiftConfig.gain_drift` alone (±10–20% multiplicative) plus additive
   `baseline_drift` can move E2 Safe windows several training-sigma away on CO/CO2/O2. BN then
   normalizes against a running mean/var that no longer describes the input, which is a
   well-documented failure mode for BN under covariate shift, and it compounds through both conv
   blocks before the classifier head ever sees the result.
2. **No regularization, no channel-dropout augmentation.** This build deliberately did not
   implement `TINY_MODEL_SPEC.md` §4.1's channel-dropout augmentation (documented as an explicit
   scope decision in `eval/train_and_evaluate_v02.py`'s module docstring) or any dropout/weight
   decay. The model had every incentive to fit E1 tightly and none to stay robust to shift.

Both are architectural choices, not a data or labeling bug — verified by checking `y_e2` and the
input tensors directly rather than only the aggregate score. This is a genuine measurement, not a
corrupted one, but it is a measurement of *this particular under-regularized architecture*, not
necessarily of the label-space redefinition being unable to work in principle.

## What this does and does not license

- It **does** license reporting the E2 gap plainly: on every one of the three retained classes,
  the threshold baseline beats this model under E2, and by a wide margin.
- It does **not** license concluding the {Safe, Methane_Risk, Combined_Hazard} label space is
  unworkable — the collapse mechanism above is specific to an under-regularized architecture with
  frozen BatchNorm statistics meeting E2 drift, not to the classes' inherent separability (which
  §4.0c already assessed on its own terms).
- Not chased further in this pass (would be new scope, not "train and report"): dropout, BN
  removal or replacement with a shift-robust normalization, channel-dropout augmentation, or
  weight decay, any of which is a standard next step for exactly this failure signature.
