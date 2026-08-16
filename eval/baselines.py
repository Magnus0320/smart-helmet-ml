"""
baselines.py -- Mandatory comparison baselines per PROJECT_NOTES.md / PC_MODEL_SPEC.md
Sec4.4: "Always run the baselines: the deterministic threshold rules, the edge
model, and gradient-boosted trees on window statistics. If the deep model does
not beat the thresholds, that is the finding."

The deterministic thresholds here are *not* a re-implementation of the
dashboard's real thresholds.js (that file lives in the separate
Capstone-Project repo and is not importable from here). They are built from
the trigger values already documented in this repo -- synthetic_generator.py's
per-class docstrings (NIOSH/OSHA reference values used to generate hazard
windows) and the CO danger threshold named explicitly in QUANT_BUGS_NOTE.md.
Treat this as a faithful proxy for the real rule set, not a substitute for
testing against the actual thresholds.js.

Operates on the **model input tensor** (synthetic_generator.model_input()),
which is 7 columns, not 5 (H2S is a one-hot triple, Sec2.1a) -- not the full
7-channel telemetry. Temp and Hum carry no trigger here for the same reason
they carry no trigger in either model: they are not hazard-coupled
(INFERENCE_CONTRACT.md Sec2.2). This keeps the baseline comparison fair: NN,
thresholds and GBT all see the same tensor a deployed model would.

**Column indexing uses `synthetic_generator.MODEL_INPUT_IDX`, not `FEATURES`.**
The two are different layouts (Sec2.1a) -- `FEATURES` indexes the 7-channel
telemetry array (O2 at 4), `MODEL_INPUT_IDX` indexes model_input()'s 7-column
output (O2 at 6, H2S expanded to 3 columns at 3-5). Using `FEATURES` here
would silently read the wrong column.

HR removed 12 August 2026 (contract v2.0): there is no `Health_Emergency`
class and no HR channel to threshold. Do not reintroduce either.

**H2S is a deterministic firmware-state rule, not a derived cutoff (16 August
2026, INFERENCE_CONTRACT.md Sec2.0 branch (b)).** The SEN0568 exposes no
continuous ratio, so there is nothing to push through `_mos_sensor_response`
for it any more -- the prior analytic H2S cutoff (0.6670, derived from a 20
ppm OSHA PEL that Sec2.0 correction 2 retired outright) is gone. The rule is
now exactly `state >= 1`, read off the one-hot columns.

CH4 threshold re-derived 12 August 2026, §4.0a.4 step 2, DISCARDING the prior
0.4 value. That was "chosen from the empirical gap between Safe and
hazard-class window-max values on the E2 shift distribution" -- fitting a
baseline's threshold on the same distribution the model is scored on, which
INFERENCE_CONTRACT.md Sec6.1 clause (b) / PC_MODEL_SPEC.md Sec4.0a.3 flag as
not a gate at all ("a gate fitted on the evaluation distribution is not a
gate"). The value below is analytic: published trigger concentration pushed
through synthetic_generator._mos_sensor_response, per Sec4.0a.3 rule 1. Full
derivation, sourcing and the absolute-vs-session-relative caveat:
INFERENCE_CONTRACT.md Sec6.1 clause (b), closed 12 August 2026. It happens to
now coincide with the MQ-4's saturation ceiling (CH4_SATURATION_CEILING,
16 Aug) -- both derive from the same "~1.0 %vol is where this sensor stops
discriminating" physical fact, not a coincidence.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from synthetic_generator import CLASS_LABELS, MODEL_INPUT_IDX

# Trigger values, with provenance:
#   CO   > 35 ppm    -- QUANT_BUGS_NOTE.md: "the dashboard's own danger threshold of 35 ppm"
#   CH4  > 0.5874     -- analytic: existing thresholds.js danger band 1.0 %vol through
#                        _mos_sensor_response (C_ref=0.05 %vol, B=0.45).
#                        INFERENCE_CONTRACT.md Sec6.1(b).
#   O2   < 19.5 %     -- synthetic_generator.gen_oxygen_deficiency: "OSHA-defined oxygen-deficient"
#   CO2  > 2000 ppm   -- synthetic_generator.gen_co2_buildup: "2000 ppm = headaches"
# H2S has no entry -- it is not a THRESHOLDS-style continuous cutoff, see
# H2S_STATE_TRIGGER below.
#
# CH4 caveat, stated every place this is used: T is derived for the ABSOLUTE
# rule x(t) > T, which is algebraically identical to the session-relative
# rule x(t) - x(baseline) > T only because x(baseline) = 0 exactly when ADC0
# is known exactly. Once ADC0 estimation error (eps, Sec 4.0a.2) is scored
# against this threshold, this stops being true -- see
# INFERENCE_CONTRACT.md Sec6.1(b) for why, and do not read a T-derived result
# under eps as having the session-relative form's reduced eps-sensitivity.
THRESHOLDS = {
    "CO": ("max", 35.0),
    "CH4": ("max", 0.5874),
    "O2": ("min", 19.5),
    "CO2": ("max", 2000.0),
}

# Toxic_H2S fires whenever the debounced firmware state is >=1 ("warning" or
# "danger") at any tick in the window -- a firmware-state rule, not a fitted
# or derived cutoff (INFERENCE_CONTRACT.md Sec2.0 branch (b)).
H2S_STATE_TRIGGER = 1


def threshold_classify(X: np.ndarray) -> np.ndarray:
    """Deterministic per-window rule classifier. X: (N, T, 7) model input
    (synthetic_generator.model_input() output). Mirrors
    INFERENCE_CONTRACT.md Sec4: thresholds are instantaneous / peak-triggered,
    so each channel is evaluated on its worst excursion (max or min, as
    appropriate) within the window, not its mean."""
    n = X.shape[0]
    fires = {}
    for name, (kind, thresh) in THRESHOLDS.items():
        idx = MODEL_INPUT_IDX[name]
        agg = X[:, :, idx].max(axis=1) if kind == "max" else X[:, :, idx].min(axis=1)
        fires[name] = (agg > thresh) if kind == "max" else (agg < thresh)

    # H2S: fires if state 1 or state 2's one-hot column is ever 1 in the window.
    h2s1_idx = MODEL_INPUT_IDX["H2S_state_1"]
    h2s2_idx = MODEL_INPUT_IDX["H2S_state_2"]
    fires["H2S"] = (X[:, :, h2s1_idx].max(axis=1) > 0) | (X[:, :, h2s2_idx].max(axis=1) > 0)

    y_pred = np.zeros(n, dtype=np.int64)
    n_fired = sum(f.astype(int) for f in fires.values())

    single_class_map = {
        "CO": CLASS_LABELS["Toxic_CO"],
        "H2S": CLASS_LABELS["Toxic_H2S"],
        "CH4": CLASS_LABELS["Methane_Risk"],
        "O2": CLASS_LABELS["Oxygen_Deficiency"],
        "CO2": CLASS_LABELS["CO2_Buildup"],
    }

    for name, label in single_class_map.items():
        y_pred = np.where(fires[name] & (n_fired == 1), label, y_pred)

    y_pred = np.where(n_fired >= 2, CLASS_LABELS["Combined_Hazard"], y_pred)
    return y_pred


def window_stats_features(X: np.ndarray) -> np.ndarray:
    """(N, T, C) -> (N, C*5) engineered features: mean, std, slope, min, max
    per channel, for the gradient-boosted-trees baseline. C is whatever was
    passed in -- pass the 7-column model input for a fair baseline comparison.
    The three H2S one-hot columns get the same five statistics as any other
    column; a one-hot's mean is just its within-window occupancy fraction,
    which is a perfectly reasonable engineered feature for a tree model."""
    n, t, c = X.shape
    t_idx = np.arange(t, dtype=np.float64)
    t_centered = t_idx - t_idx.mean()
    denom = (t_centered ** 2).sum()

    mean = X.mean(axis=1)
    std = X.std(axis=1)
    mn = X.min(axis=1)
    mx = X.max(axis=1)
    slope = np.einsum("ntc,t->nc", X, t_centered) / denom

    return np.concatenate([mean, std, slope, mn, mx], axis=1)


def train_gbt(X_train: np.ndarray, y_train: np.ndarray, seed: int = 0):
    feats = window_stats_features(X_train)
    model = HistGradientBoostingClassifier(random_state=seed, max_iter=150)
    model.fit(feats, y_train)
    return model


def gbt_predict(model, X: np.ndarray) -> np.ndarray:
    feats = window_stats_features(X)
    return model.predict(feats)
