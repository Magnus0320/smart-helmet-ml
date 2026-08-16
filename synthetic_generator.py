"""
Synthetic Data Generator for Smart Mining Helmet
=================================================

Generates realistic sensor time-series windows for training the hazard
classifiers (on-helmet TFLite Micro and dashboard-host PC model).

Migrated to INFERENCE_CONTRACT.md v2.0 (TINY_MODEL_SPEC.md Sec4.2 step 0, 12 Aug
2026): heart rate is permanently out of scope, so it is gone from this module
entirely -- not masked, not zero-filled, removed. Temp and Hum re-index
(6->5, 7->6) as a direct consequence.

Telemetry vs. model input -- two different widths, per contract Sec2.1:
    7 telemetry channels : [CO, CO2, CH4, H2S, O2, Temp, Hum]  -- this module's output
    5 model channels     : [CO, CO2, CH4, H2S, O2]             -- MODEL_FEATURES / model_input()
Temp and Hum are still generated and still carry noise/drift like any other
channel -- they are collected, transmitted and stored (TINY_MODEL_SPEC.md
Sec1.9) -- but per the 11 August ablation they are actively harmful as model
inputs and every model-facing consumer must slice them out via model_input().

Input shape for ML model: (10 timesteps, 5 features) per example, after
slicing. This module still emits (10, 7); slice before feeding any model.
Sampling rate: 1 Hz -> each window represents 10 seconds of sensor data.
(Real per-channel cadence is not 1 Hz -- see TINY_MODEL_SPEC.md Sec4.2 step 3.
Unaddressed by this step; step 0 is shape-only.)

CH4 and H2S sensor-response model (TINY_MODEL_SPEC.md Sec4.2 step 1, 12 Aug
2026): both channels are generated internally as a "true" concentration
trajectory (same %vol/ppm ramps as before, same toxicological targets, same
noise) and then pushed once through a physically-grounded MOS sensor model --
power-law Rs/R0 = (C/C_ref)^(-B) through a voltage divider to ADC counts,
normalized against the per-session clean-air baseline ADC0 -- before being
written into the CH4/H2S columns. See _mos_sensor_response() /
_apply_sensor_response(). The concentration-domain intermediate never leaves
this module; every consumer (models, thresholds, telemetry) sees only the
final normalized-ADC value, which is dimensionless and already in the
ADC0-relative form INFERENCE_CONTRACT.md Sec6.1 specifies for class triggers.

Classes (7, contract Sec2.2):
    0 = Safe
    1 = Toxic_CO
    2 = Toxic_H2S
    3 = Methane_Risk
    4 = Oxygen_Deficiency
    5 = CO2_Buildup
    6 = Combined_Hazard

`Health_Emergency` is removed, not masked -- it was defined solely off HR
thresholds and there is no remaining channel to ground it in
(INFERENCE_CONTRACT.md Sec2.2). Do not reintroduce heart rate or
Health_Emergency in any form (PROJECT_NOTES.md).
"""

import numpy as np

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------

WINDOW_SIZE = 10   # timesteps per example (10 seconds @ 1 Hz)
N_FEATURES  = 7    # telemetry channels: CO, CO2, CH4, H2S, O2, Temp, Hum

# Feature index map -- keep this consistent everywhere. Matches
# INFERENCE_CONTRACT.md Sec2.1 exactly, including the re-index of Temp/Hum.
FEATURES = {
    "CO":   0,   # ppm   (ZE07-CO)
    "CO2":  1,   # ppm   (SCD40)
    "CH4":  2,   # normalized ADC (NGM2611-E13) -- never physical units
    "H2S":  3,   # normalized ADC (Fermion MEMS) -- never physical units
    "O2":   4,   # % vol (DFRobot Gravity)
    "Temp": 5,   # deg C  (SCD40) -- telemetry only, not a model input
    "Hum":  6,   # % RH   (SCD40) -- telemetry only, not a model input
}

# Model-consumed subset, per INFERENCE_CONTRACT.md Sec2.1: the first 5
# telemetry channels are the model's entire input. Temp and Hum are collected
# but never fed to a model (TINY_MODEL_SPEC.md Sec1.7 -- measured actively
# harmful, 11 Aug 2026). This is *why* contract ordering puts them last.
MODEL_FEATURES = ["CO", "CO2", "CH4", "H2S", "O2"]
MODEL_FEATURE_IDX = tuple(FEATURES[name] for name in MODEL_FEATURES)
N_MODEL_FEATURES = len(MODEL_FEATURES)


def model_input(X):
    """Slice full (..., 7) telemetry windows down to the 5 model channels.

    Contract ordering guarantees the model channels are exactly the first
    N_MODEL_FEATURES columns, so this is a plain slice, not a gather -- but
    go through this function anyway rather than hardcoding `[..., :5]` at
    every call site, so a future contract change only has one place to fix.
    """
    assert tuple(FEATURES[name] for name in MODEL_FEATURES) == tuple(range(N_MODEL_FEATURES)), \
        "MODEL_FEATURES must be a contiguous prefix of FEATURES for this slice to be valid"
    return X[..., :N_MODEL_FEATURES]


# Class name -> integer label. Health_Emergency removed, Combined_Hazard 7->6.
CLASS_LABELS = {
    "Safe":              0,
    "Toxic_CO":          1,
    "Toxic_H2S":         2,
    "Methane_Risk":      3,
    "Oxygen_Deficiency": 4,
    "CO2_Buildup":       5,
    "Combined_Hazard":   6,
}

# Normal baseline values in a healthy mine environment.
# These are the means; noise is added on top.
#
# CH4/H2S: these two values are the *concentration-domain generation target*
# only -- the internal "true gas concentration" fed into the sensor-response
# model below (_mos_sensor_response). Neither ever reaches a model, a
# threshold or telemetry in these units; both are converted to normalized ADC
# before _safe_baseline_window() and every gen_* function return. Kept in
# %vol/ppm here only because that's the natural unit to specify a
# toxicological target range in (matches the docstrings in gen_toxic_h2s /
# gen_methane_risk below) -- CH4/H2S never carry physical units downstream of
# this file (INFERENCE_CONTRACT.md Sec2.1, Sec6).
SAFE_BASELINE = {
    "CO":   1.0,    # ppm  (near-zero, some ambient)
    "CO2":  450.0,  # ppm  (slightly above outdoor ~420)
    "CH4":  0.05,   # % vol -- concentration-domain generation target, see note above
    "H2S":  0.2,    # ppm   -- concentration-domain generation target, see note above
    "O2":   20.9,   # % vol (normal atmospheric)
    "Temp": 24.0,   # deg C (underground is relatively stable)
    "Hum":  60.0,   # % RH  (mines tend to be humid)
}

# Sensor noise (standard deviation) -- realistic per-reading jitter.
# CH4/H2S: same concentration-domain caveat as SAFE_BASELINE above -- this is
# noise on the "true concentration" signal, applied before the sensor-response
# transform, not noise on the final normalized-ADC value.
SAFE_NOISE = {
    "CO":   0.5,
    "CO2":  15.0,
    "CH4":  0.02,
    "H2S":  0.1,
    "O2":   0.15,
    "Temp": 0.3,
    "Hum":  2.0,
}

# ----------------------------------------------------------------------------
# CH4 / H2S SENSOR-RESPONSE MODEL
# ----------------------------------------------------------------------------
#
# Both are MOS-style sensors (Figaro NGM2611-E13 for CH4, DFRobot Fermion MEMS
# for H2S) with no factory calibration to physical units (INFERENCE_CONTRACT.md
# Sec2.1). The standard datasheet characterisation for this sensor class is a
# log-log-linear power law between the sensor's resistance ratio and gas
# concentration: Rs/R0 = (C / C_ref)^(-B), where R0 is the resistance in
# reference (here: Safe-baseline) air and B is a sensor-specific sensitivity
# exponent. B values below are order-of-magnitude illustrative (typical
# published range for reducing-gas MOS sensors is roughly 0.3-0.6) -- Tier 1
# work per PC_MODEL_SPEC.md Sec5.2 replaces these with fitted values once real
# Safe-baseline recordings exist. Not device-calibrated; do not cite as such.
#
# Circuit: a voltage divider with RL = R0 (the standard application-note
# choice, centering the response at mid-supply in clean air) gives
#     Vout/Vcc = 1 / ((Rs/R0) + 1) = 1 / ((C/C_ref)^(-B) + 1)
# which is 0.5 exactly at C = C_ref by construction, and saturates toward 0
# (clean) or 1 (saturated) on a log-C axis -- the expected MOS S-curve shape.
#
# ADC: quantized to ADC_BITS (12, matching the ESP32-S3's native ADC
# resolution) against the same 3.3 V rail as the sensor circuit, then
# normalized against ADC0 -- the ADC reading at C = C_ref, i.e. at Vout =
# Vcc/2 by construction -- giving a dimensionless (ADC - ADC0) / ADC0 value.
# This *is* the "ΔADC/ADC0" quantity INFERENCE_CONTRACT.md Sec6.1 specifies
# for CH4/H2S class triggers; TINY_MODEL_SPEC.md Sec4.2 step 5's ML-repo-side
# requirement is satisfied by this normalization choice, not deferred to it.
ADC_BITS = 12
_ADC_FULL_SCALE = 2 ** ADC_BITS - 1   # 4095

SENSOR_RESPONSE_PARAMS = {
    "CH4": {"B": 0.45, "C_ref": SAFE_BASELINE["CH4"]},
    "H2S": {"B": 0.35, "C_ref": SAFE_BASELINE["H2S"]},
}


def _mos_sensor_response(C, C_ref: float, B: float):
    """Concentration array (native units, e.g. %vol or ppm) -> normalized ADC.

    C is clipped to a small positive floor before the power law -- purely for
    numerical safety against C=0 (which _clip_to_physical_ranges permits at
    its lower bound), not a physical claim about sensor floor behaviour.
    """
    C_floor = np.maximum(C, C_ref * 1e-3)
    rs_over_r0 = (C_floor / C_ref) ** (-B)
    vout_over_vcc = 1.0 / (rs_over_r0 + 1.0)
    adc_raw = np.round(vout_over_vcc * _ADC_FULL_SCALE)
    adc_raw = np.clip(adc_raw, 0, _ADC_FULL_SCALE)
    adc0 = round(0.5 * _ADC_FULL_SCALE)   # Vout = Vcc/2 exactly at C = C_ref
    return (adc_raw - adc0) / adc0


def _apply_sensor_response(X):
    """Convert the CH4/H2S columns of a (..., 7) batch from concentration
    domain to normalized ADC, in place. Called once, centrally, after all
    per-class generation (including gen_combined_hazard's max/min merge) so
    that merge logic operates in physically meaningful concentration space
    rather than in the transform's nonlinear output space."""
    for name, params in SENSOR_RESPONSE_PARAMS.items():
        idx = FEATURES[name]
        X[..., idx] = _mos_sensor_response(X[..., idx], params["C_ref"], params["B"])
    return X


def _clip_adc_domain(X):
    """After _apply_sensor_response, CH4/H2S are bounded in
    [-1, (ADC_FULL_SCALE - adc0) / adc0] ~= [-1, +1] by construction (adc_raw
    is itself clamped in _mos_sensor_response). Clip defensively so a future
    ADC_BITS or C_ref change can't silently produce an out-of-contract value."""
    for name in SENSOR_RESPONSE_PARAMS:
        idx = FEATURES[name]
        X[..., idx] = np.clip(X[..., idx], -1.0, 1.0)
    return X


# ----------------------------------------------------------------------------
# CORE HELPERS
# ----------------------------------------------------------------------------

def _safe_baseline_window(rng):
    """
    Build a (10, 7) window of normal-condition sensor readings.
    Every generator starts from this and then injects a hazard pattern.
    """
    window = np.zeros((WINDOW_SIZE, N_FEATURES), dtype=np.float32)
    for name, idx in FEATURES.items():
        mean  = SAFE_BASELINE[name]
        sigma = SAFE_NOISE[name]
        window[:, idx] = rng.normal(mean, sigma, size=WINDOW_SIZE)
    return window


def _ramp(start, end, n=WINDOW_SIZE, shape="linear", rng=None):
    """
    Build a 1D ramp from `start` to `end` over n points.
    `shape` controls how the rise/fall is distributed over time:
      - "linear"    : steady change
      - "late"      : slow then fast  (hazard builds up suddenly)
      - "early"     : fast then slow  (sharp onset, then plateau)
      - "sigmoid"   : S-curve         (smooth transition)
    """
    t = np.linspace(0, 1, n)
    if shape == "linear":
        curve = t
    elif shape == "late":
        curve = t ** 2
    elif shape == "early":
        curve = np.sqrt(t)
    elif shape == "sigmoid":
        # shift + scale standard sigmoid into [0, 1]
        s = 1 / (1 + np.exp(-10 * (t - 0.5)))
        curve = (s - s.min()) / (s.max() - s.min())
    else:
        curve = t
    return start + (end - start) * curve


# ----------------------------------------------------------------------------
# PER-CLASS GENERATORS
# Each returns a (10, 7) float32 array.
# ----------------------------------------------------------------------------

def gen_safe(rng):
    """Normal mine conditions. All sensors near baseline."""
    return _safe_baseline_window(rng)


def gen_toxic_co(rng):
    """
    CO leak: CO rises from near-zero to a dangerous level.
    NIOSH ceiling is 200 ppm; IDLH is 1200 ppm.
    We pick a final value in 50-400 ppm to cover 'serious but not instant death'.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 5.0)
    end   = rng.uniform(50.0, 400.0)
    shape = rng.choice(["linear", "late", "sigmoid"])
    w[:, FEATURES["CO"]] = _ramp(start, end, shape=shape) + \
                           rng.normal(0, SAFE_NOISE["CO"] * 2, WINDOW_SIZE)
    return w


def gen_toxic_h2s(rng):
    """
    H2S leak: extremely toxic, rapid onset.
    OSHA PEL 20 ppm ceiling; 100 ppm = IDLH; >300 ppm rapidly fatal.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 2.0)
    end   = rng.uniform(10.0, 50.0)
    shape = rng.choice(["early", "linear", "sigmoid"])
    w[:, FEATURES["H2S"]] = _ramp(start, end, shape=shape) + \
                            rng.normal(0, SAFE_NOISE["H2S"] * 2, WINDOW_SIZE)
    return w


def gen_methane_risk(rng):
    """
    Methane release: CH4 rises. Crucially, CH4 displaces air, so O2 falls
    proportionally. This is the physical coupling that makes synthetic
    data realistic.
    LEL is 5% vol. We target 1-5% range = serious hazard.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 0.1)
    end   = rng.uniform(1.0, 5.0)   # % vol
    shape = rng.choice(["linear", "late", "sigmoid"])
    ch4_curve = _ramp(start, end, shape=shape)
    w[:, FEATURES["CH4"]] = ch4_curve + \
                            rng.normal(0, SAFE_NOISE["CH4"] * 2, WINDOW_SIZE)

    # Physical coupling: every 1% CH4 displaces ~0.21% of the O2 content
    # (since air is ~21% O2; that fraction of the displaced volume was oxygen).
    o2_drop = ch4_curve * 0.21
    w[:, FEATURES["O2"]] -= o2_drop
    return w


def gen_oxygen_deficiency(rng):
    """
    O2 drop from 20.9% to somewhere in 16-19%.
    Below 19.5% is OSHA-defined oxygen-deficient.
    Below 16% causes impaired judgment; below 12% = unconscious in minutes.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(20.5, 20.9)
    end   = rng.uniform(16.0, 19.0)
    shape = rng.choice(["linear", "late", "sigmoid"])
    w[:, FEATURES["O2"]] = _ramp(start, end, shape=shape) + \
                           rng.normal(0, SAFE_NOISE["O2"], WINDOW_SIZE)
    return w


def gen_co2_buildup(rng):
    """
    Poor ventilation -> CO2 accumulates.
    1000 ppm = drowsy; 2000 ppm = headaches; 5000 ppm = OSHA 8-hr PEL ceiling.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(400.0, 600.0)
    end   = rng.uniform(2000.0, 5000.0)
    shape = rng.choice(["linear", "late"])
    w[:, FEATURES["CO2"]] = _ramp(start, end, shape=shape) + \
                            rng.normal(0, SAFE_NOISE["CO2"] * 2, WINDOW_SIZE)
    # Slight O2 reduction (CO2 displaces some air but less dramatically than CH4)
    w[:, FEATURES["O2"]] -= _ramp(0, rng.uniform(0.1, 0.4), shape="linear")
    return w


def gen_combined_hazard(rng):
    """
    Multiple hazards at once. This is the class that justifies using ML
    over thresholds -- a threshold system would just fire the 'first' alarm,
    but a combined hazard is more dangerous than either alone.

    Pick 2 or 3 hazard types at random and layer them.
    """
    # Start from Safe and layer hazards by calling the single-hazard generators
    # (and merging -- we take the max for rising signals, min for falling ones)
    w = _safe_baseline_window(rng)

    hazard_pool = [
        gen_toxic_co,
        gen_toxic_h2s,
        gen_methane_risk,
        gen_oxygen_deficiency,
        gen_co2_buildup,
    ]
    n_hazards = rng.choice([2, 3])
    chosen = rng.choice(len(hazard_pool), size=n_hazards, replace=False)

    for idx in chosen:
        layer = hazard_pool[idx](rng)
        # Rising features: take the max (worst-case combined exposure)
        for feat in ["CO", "CO2", "CH4", "H2S"]:
            w[:, FEATURES[feat]] = np.maximum(w[:, FEATURES[feat]],
                                              layer[:, FEATURES[feat]])
        # Falling features: take the min (worst-case oxygen drop)
        w[:, FEATURES["O2"]] = np.minimum(w[:, FEATURES["O2"]],
                                          layer[:, FEATURES["O2"]])
    return w


# Registry mapping class name -> generator function
GENERATORS = {
    "Safe":              gen_safe,
    "Toxic_CO":          gen_toxic_co,
    "Toxic_H2S":         gen_toxic_h2s,
    "Methane_Risk":      gen_methane_risk,
    "Oxygen_Deficiency": gen_oxygen_deficiency,
    "CO2_Buildup":       gen_co2_buildup,
    "Combined_Hazard":   gen_combined_hazard,
}


# ----------------------------------------------------------------------------
# DATASET ASSEMBLY
# ----------------------------------------------------------------------------

# Concentration-domain physical ranges. CH4/H2S entries describe the internal
# "true concentration" signal _mos_sensor_response consumes, not the final
# stored channel value -- see the module-level sensor-response note.
_CONCENTRATION_RANGES = {
    "CO":   (0.0, 1000.0),
    "CO2":  (380.0, 10000.0),
    "CH4":  (0.0, 10.0),       # NGM2611 reads 0-10% vol (concentration domain)
    "H2S":  (0.0, 100.0),      # Fermion MEMS reads 0-50, cap at 100 (concentration domain)
    "O2":   (0.0, 25.0),
    "Temp": (0.0, 50.0),
    "Hum":  (10.0, 100.0),
}


def _clip_to_physical_ranges(X):
    """
    Sensors cannot report impossible values. Clip every feature to the
    physical range the real hardware can actually read.
    This also prevents noise from pushing values into nonsense territory
    (e.g., negative CO concentration).

    CH4/H2S ranges here are still concentration-domain (%vol / ppm) -- this
    must run *before* _apply_sensor_response, bounding the internal "true
    concentration" signal the sensor-response model consumes. Never call this
    on a window whose CH4/H2S columns are already normalized ADC -- see
    _clip_post_transform_ranges for that case (e.g. after an eval/shift.py
    perturbation has been applied to the final-domain signal).
    """
    for name, (lo, hi) in _CONCENTRATION_RANGES.items():
        X[..., FEATURES[name]] = np.clip(X[..., FEATURES[name]], lo, hi)
    return X


def _clip_post_transform_ranges(X):
    """Re-clip after CH4/H2S are already normalized ADC (e.g. following an
    eval/shift.py perturbation applied post-sensor-response). Clips every
    channel except CH4/H2S to their physical range -- those two go through
    _clip_adc_domain instead, since _CONCENTRATION_RANGES no longer applies
    to them once transformed."""
    for name, (lo, hi) in _CONCENTRATION_RANGES.items():
        if name in SENSOR_RESPONSE_PARAMS:
            continue
        X[..., FEATURES[name]] = np.clip(X[..., FEATURES[name]], lo, hi)
    return X


def generate_dataset(
    n_per_class: int = 1500,
    classes: list | None = None,
    seed: int = 42,
):
    """
    Build the full training dataset.

    Parameters
    ----------
    n_per_class : int
        Number of examples to generate for each class.
    classes : list of str, optional
        Which classes to include. Defaults to all 7.
    seed : int
        RNG seed for reproducibility. Use the same seed -> same data.

    Returns
    -------
    X : ndarray, shape (n_total, 10, 7)
        Sensor windows -- full telemetry, including Temp/Hum. CH4/H2S are
        already normalized ADC (sensor-response applied below). Call
        model_input(X) before feeding this to any model.
    y : ndarray, shape (n_total,)
        Integer class labels.
    class_names : list of str
        Maps label index -> class name (order matches the label integers).
    """
    if classes is None:
        classes = list(GENERATORS.keys())

    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    for cls_name in classes:
        gen_fn = GENERATORS[cls_name]
        label  = CLASS_LABELS[cls_name]
        for _ in range(n_per_class):
            X_list.append(gen_fn(rng))
            y_list.append(label)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    X = _clip_to_physical_ranges(X)   # concentration-domain clip (CH4/H2S included)
    X = _apply_sensor_response(X)     # CH4/H2S: concentration -> normalized ADC
    X = _clip_adc_domain(X)           # defensive post-transform clip (CH4/H2S only)

    # Shuffle so the classes are interleaved (important for training)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    return X, y, classes


def save_dataset(X, y, class_names, path: str):
    """Save the dataset as a compressed .npz archive for quick reloading."""
    np.savez_compressed(
        path,
        X=X,
        y=y,
        class_names=np.array(class_names),
        feature_names=np.array(list(FEATURES.keys())),
    )


def load_dataset(path: str):
    """Load a previously saved .npz dataset."""
    data = np.load(path, allow_pickle=True)
    return (
        data["X"],
        data["y"],
        list(data["class_names"]),
        list(data["feature_names"]),
    )


# ----------------------------------------------------------------------------
# QUICK SELF-TEST (run `python synthetic_generator.py` to sanity check)
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    X, y, names = generate_dataset(n_per_class=50, seed=0)
    print(f"Generated X shape (telemetry, 7ch): {X.shape}")
    Xm = model_input(X)
    print(f"Generated X shape (model input, 5ch): {Xm.shape}")
    print(f"Generated y shape: {y.shape}")
    print(f"Classes: {names}")
    print(f"Class distribution: {np.bincount(y)}")
    print(f"Per-feature ranges across all examples:")
    for name, idx in FEATURES.items():
        lo, hi = X[:, :, idx].min(), X[:, :, idx].max()
        tag = "model" if name in MODEL_FEATURES else "telemetry-only"
        print(f"  {name:5s} [{tag:14s}]: min={lo:8.2f}  max={hi:8.2f}")
