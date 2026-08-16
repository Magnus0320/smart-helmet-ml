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

Operates on the 5-channel **model input** (synthetic_generator.model_input()),
not the full 7-channel telemetry -- Temp and Hum carry no trigger here for the
same reason they carry no trigger in either model: they are not hazard-coupled
(INFERENCE_CONTRACT.md Sec2.2). This keeps the baseline comparison fair: NN,
thresholds and GBT all see the same 5 channels a deployed model would.

HR removed 12 August 2026 (contract v2.0): there is no `Health_Emergency`
class and no HR channel to threshold. Do not reintroduce either.

CH4/H2S thresholds re-derived 12 August 2026, §4.0a.4 step 2, DISCARDING the
prior 0.4/0.4 values. Those were "chosen from the empirical gap between Safe
and hazard-class window-max values on the E2 shift distribution" -- fitting a
baseline's threshold on the same distribution the model is scored on, which
INFERENCE_CONTRACT.md Sec6.1 clause (b) / PC_MODEL_SPEC.md Sec4.0a.3 flag as
not a gate at all ("a gate fitted on the evaluation distribution is not a
gate"). The new values are analytic: published trigger concentration pushed
through synthetic_generator._mos_sensor_response, per Sec4.0a.3 rule 1. Full
derivation, sourcing and the absolute-vs-session-relative caveat:
INFERENCE_CONTRACT.md Sec6.1 clause (b), closed 12 August 2026.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from synthetic_generator import CLASS_LABELS, FEATURES

# Trigger values, with provenance:
#   CO   > 35 ppm    -- QUANT_BUGS_NOTE.md: "the dashboard's own danger threshold of 35 ppm"
#   H2S  > 0.6670     -- analytic: OSHA PEL ceiling 20 ppm through _mos_sensor_response
#                        (C_ref=0.2 ppm, B=0.35). No prior dashboard band existed for H2S.
#                        INFERENCE_CONTRACT.md Sec6.1(b).
#   CH4  > 0.5874     -- analytic: existing thresholds.js danger band 1.0 %vol through
#                        _mos_sensor_response (C_ref=0.05 %vol, B=0.45).
#                        INFERENCE_CONTRACT.md Sec6.1(b).
#   O2   < 19.5 %     -- synthetic_generator.gen_oxygen_deficiency: "OSHA-defined oxygen-deficient"
#   CO2  > 2000 ppm   -- synthetic_generator.gen_co2_buildup: "2000 ppm = headaches"
#
# CH4/H2S caveat, stated every place these are used: T is derived for the
# ABSOLUTE rule x(t) > T, which is algebraically identical to the
# session-relative rule x(t) - x(baseline) > T only because x(baseline) = 0
# exactly when ADC0 is known exactly. Once ADC0 estimation error (eps, Sec
# 4.0a.2) is scored against these thresholds, this stops being true -- see
# INFERENCE_CONTRACT.md Sec6.1(b) for why, and do not read a T-derived result
# under eps as having the session-relative form's reduced eps-sensitivity.
THRESHOLDS = {
    "CO": ("max", 35.0),
    "H2S": ("max", 0.6670),
    "CH4": ("max", 0.5874),
    "O2": ("min", 19.5),
    "CO2": ("max", 2000.0),
}


def threshold_classify(X: np.ndarray) -> np.ndarray:
    """Deterministic per-window rule classifier. X: (N, T, 5) model input.
    Mirrors INFERENCE_CONTRACT.md Sec4: thresholds are instantaneous /
    peak-triggered, so each channel is evaluated on its worst excursion
    (max or min, as appropriate) within the window, not its mean."""
    n = X.shape[0]
    fires = {}
    for name, (kind, thresh) in THRESHOLDS.items():
        idx = FEATURES[name]
        agg = X[:, :, idx].max(axis=1) if kind == "max" else X[:, :, idx].min(axis=1)
        fires[name] = (agg > thresh) if kind == "max" else (agg < thresh)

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
    passed in -- pass the 5-channel model input for a fair baseline comparison."""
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
