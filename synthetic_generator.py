"""
Synthetic Data Generator for Smart Mining Helmet
=================================================

Generates realistic sensor time-series windows for training the hazard
classifiers (on-helmet TFLite Micro and dashboard-host PC model).

Migrated to INFERENCE_CONTRACT.md v2.0 (TINY_MODEL_SPEC.md Sec4.2 step 0, 12 Aug
2026): heart rate is permanently out of scope, so it is gone from this module
entirely -- not masked, not zero-filled, removed. Temp and Hum re-index
(6->5, 7->6) as a direct consequence.

Telemetry vs. model input -- three different widths now, per contract Sec2.1/2.1a:
    7 telemetry channels : [CO, CO2, CH4, H2S, O2, Temp, Hum]  -- this module's output, by sensor
    5 model channels     : [CO, CO2, CH4, H2S, O2]             -- by sensor (validity, dropout)
    7 model input columns: CO, CO2, CH4, H2S(x3 one-hot), O2   -- model_input()'s actual output
Temp and Hum are still generated and still carry noise/drift like any other
channel -- they are collected, transmitted and stored (TINY_MODEL_SPEC.md
Sec1.9) -- but per the 11 August ablation they are actively harmful as model
inputs and every model-facing consumer must slice them out via model_input().

Input shape for ML model: (10 timesteps, 7 columns) per example, after
model_input(). This module still emits (10, 7) telemetry; model_input() is a
slice-and-expand, not a plain slice, because H2S is 1 telemetry channel but 3
model columns (see below). Sampling rate: 1 Hz -> each window represents 10
seconds of sensor data. (Real per-channel cadence is not 1 Hz -- see
TINY_MODEL_SPEC.md Sec4.2 step 3. Unaddressed by this step; step 0 is
shape-only.)

Hardware-alignment correction (INFERENCE_CONTRACT.md Sec2.0, 16 Aug 2026): the
CH4 and H2S parts named in earlier drafts of this module were wrong, and the
two channels are not the same kind of "no physical units" problem:

CH4 is the **MQ-4**, an uncalibrated MOS sensor. It is generated internally as
a "true" concentration trajectory (%vol, same toxicological targets as
before) and pushed once through a physically-grounded sensor model -- power
law Rs/R0 = (C/C_ref)^(-B) through a voltage divider to ADC counts, clipped
at the MQ-4's real ~1.0 %vol saturation ceiling, normalized against the
per-session clean-air baseline ADC0 -- before being written into the CH4
column. See _mos_sensor_response() / _apply_sensor_response(). The
concentration-domain intermediate never leaves this module; every consumer
sees only the final normalized-ADC value.

H2S is the **DFRobot Fermion SEN0568**, which is not ADC-only, it is
categorical: firmware exposes only a debounced 3-state reading (0/1/2), never
a continuous ratio, and publishes no calibration curve at all -- there is no
concentration domain for H2S in this system, even internally. H2S is
generated directly as a state sequence -- dwell times, transition timing, and
the firmware's ~2 s hold counter -- via _h2s_state_sequence() /
_debounce_states(). Never introduce a ppm or %-vol axis for H2S, not even as
a generation intermediate (INFERENCE_CONTRACT.md Sec2.0 correction 2).

Classes (7, contract Sec2.2) -- alarm/dashboard vocabulary, unchanged:
    0 = Safe
    1 = Toxic_CO
    2 = Toxic_H2S
    3 = Methane_Risk
    4 = Oxygen_Deficiency
    5 = CO2_Buildup
    6 = Combined_Hazard

**Model label space is a strict subset: {Safe, Methane_Risk, Combined_Hazard}.**
The other four classes are each fully answered by their own single-channel
threshold (Toxic_H2S structurally, since its channel is now categorical;
Toxic_CO / Oxygen_Deficiency / CO2_Buildup by the same test, applied for
consistency -- PC_MODEL_SPEC.md Sec4.0c) and are never sampled into the
model's training or eval data; MODEL_CLASS_LABELS / MODEL_CLASSES below are
the reduced space actually used for training. The 7-class CLASS_LABELS below
remains the dashboard/contract vocabulary and this module's full generator
registry -- both are still needed to build data for the threshold-baseline
and GBT comparisons, which do see all 7.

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
    "CH4":  2,   # normalized ADC (MQ-4) -- never physical units
    "H2S":  3,   # firmware state 0/1/2 (DFRobot Fermion SEN0568) -- categorical, not ADC
    "O2":   4,   # % vol (DFRobot Gravity)
    "Temp": 5,   # deg C  (SCD40) -- telemetry only, not a model input
    "Hum":  6,   # % RH   (SCD40) -- telemetry only, not a model input
}

# Model-consumed subset, per INFERENCE_CONTRACT.md Sec2.1: the first 5
# telemetry *sensors* are the model's input. Temp and Hum are collected but
# never fed to a model (TINY_MODEL_SPEC.md Sec1.7 -- measured actively
# harmful, 11 Aug 2026). This is *why* contract ordering puts them last.
# Sensor-level count -- used wherever code reasons per CHANNEL, not per
# tensor column: validity bits (one per sensor) and channel-dropout
# augmentation (TINY_MODEL_SPEC.md Sec4.1) are both 5-wide, not 7-wide.
MODEL_FEATURES = ["CO", "CO2", "CH4", "H2S", "O2"]
MODEL_FEATURE_IDX = tuple(FEATURES[name] for name in MODEL_FEATURES)
N_MODEL_FEATURES = len(MODEL_FEATURES)

# Model input TENSOR layout, per INFERENCE_CONTRACT.md Sec2.1a -- 7 columns,
# not 5, because H2S (branch (b)) is 3 one-hot columns, never a 0/1/2 scalar
# ("that asserts 2 is twice 1 and that levels are evenly spaced, neither of
# which is true of a detection state" -- Sec2.0 branch (b)). This is the
# count that actually matters for a window-builder or a Conv1D input shape;
# N_MODEL_FEATURES above is a different, smaller count (by sensor).
MODEL_INPUT_COLUMNS = ["CO", "CO2", "CH4", "H2S_state_0", "H2S_state_1", "H2S_state_2", "O2"]
N_MODEL_INPUT_COLUMNS = len(MODEL_INPUT_COLUMNS)
# Index lookup for model_input()'s OUTPUT layout -- deliberately a different
# dict from FEATURES (which indexes the 7-channel TELEMETRY layout). Mixing
# the two up is exactly the "silent reorder" failure Sec2.1a warns about:
# FEATURES["O2"] == 4, but in model_input()'s output O2 is column 6.
MODEL_INPUT_IDX = {name: i for i, name in enumerate(MODEL_INPUT_COLUMNS)}


def model_input(X):
    """(..., 7) telemetry -> (..., 7) model input tensor, contract Sec2.1a.

    Not a plain slice: CO/CO2/CH4/O2 pass through unchanged, but H2S's single
    telemetry column (a firmware state in {0, 1, 2}) expands to a 3-column
    one-hot. Go through this function at every call site rather than
    hand-indexing -- a silent reorder here produces a model that runs and
    predicts nonsense (Sec2.1a), and there is no shape mismatch to catch it
    since every resulting column is still a valid float in [0, 1].
    """
    co  = X[..., FEATURES["CO"]]
    co2 = X[..., FEATURES["CO2"]]
    ch4 = X[..., FEATURES["CH4"]]
    o2  = X[..., FEATURES["O2"]]
    h2s_state = X[..., FEATURES["H2S"]]

    h2s_onehot = np.stack(
        [(h2s_state == s).astype(X.dtype) for s in (0, 1, 2)], axis=-1
    )
    return np.concatenate(
        [co[..., None], co2[..., None], ch4[..., None], h2s_onehot, o2[..., None]],
        axis=-1,
    )


# Class name -> integer label. Health_Emergency removed, Combined_Hazard 7->6.
# This is the full 7-class ALARM/DASHBOARD vocabulary (INFERENCE_CONTRACT.md
# Sec2.2) -- what the contract encodes and severities map to. It is NOT the
# model's label space; see MODEL_CLASSES below.
CLASS_LABELS = {
    "Safe":              0,
    "Toxic_CO":          1,
    "Toxic_H2S":         2,
    "Methane_Risk":      3,
    "Oxygen_Deficiency": 4,
    "CO2_Buildup":       5,
    "Combined_Hazard":   6,
}

# The model's actual label space -- a strict subset, settled 16 Aug 2026
# (PC_MODEL_SPEC.md Sec4.0c / INFERENCE_CONTRACT.md Sec2.2): Toxic_CO,
# Toxic_H2S, Oxygen_Deficiency and CO2_Buildup are each fully answered by
# their own single-channel threshold (no corroborating channel, same test
# applied consistently) and are never sampled into the model's training or
# eval data -- they are caught exclusively by the threshold layer. Safe and
# Methane_Risk and Combined_Hazard are retained on a different argument (not
# in-distribution discrimination, which both failed §4.0c's test) -- they
# are the two places a model could plausibly degrade more gracefully than a
# fixed threshold under sensor drift (E2), which is what training measures.
#
# Contiguous 0..2, NOT the same integers as CLASS_LABELS -- a model's Dense
# softmax needs a contiguous label space, and CLASS_LABELS' values for these
# three classes (0, 3, 6) are not contiguous. Use MODEL_LABEL_TO_CLASS_LABEL
# to compare a model's predictions against a threshold/GBT baseline, which
# predict in the full CLASS_LABELS space.
MODEL_CLASSES = ["Safe", "Methane_Risk", "Combined_Hazard"]
MODEL_CLASS_LABELS = {name: i for i, name in enumerate(MODEL_CLASSES)}
MODEL_LABEL_TO_CLASS_LABEL = {MODEL_CLASS_LABELS[n]: CLASS_LABELS[n] for n in MODEL_CLASSES}

# Normal baseline values in a healthy mine environment.
# These are the means; noise is added on top.
#
# CH4: this value is the *concentration-domain generation target* only -- the
# internal "true gas concentration" fed into the sensor-response model below
# (_mos_sensor_response). It never reaches a model, a threshold or telemetry
# in this unit; it is converted to normalized ADC before _safe_baseline_window
# and every gen_* function return. Kept in %vol here only because that's the
# natural unit to specify a toxicological target range in (matches
# gen_methane_risk's docstring below) -- CH4 never carries physical units
# downstream of this file (INFERENCE_CONTRACT.md Sec2.1, Sec6).
#
# H2S has no entry here: it is categorical (firmware state 0/1/2), generated
# directly by _h2s_state_sequence() / _debounce_states(), not from a baseline
# mean + Gaussian noise like the other channels (INFERENCE_CONTRACT.md Sec2.0
# correction 2 -- there is no concentration axis for this part, so there is
# no "baseline concentration" to state).
SAFE_BASELINE = {
    "CO":   1.0,    # ppm  (near-zero, some ambient)
    "CO2":  450.0,  # ppm  (slightly above outdoor ~420)
    "CH4":  0.05,   # % vol -- concentration-domain generation target, see note above
    "O2":   20.9,   # % vol (normal atmospheric)
    "Temp": 24.0,   # deg C (underground is relatively stable)
    "Hum":  60.0,   # % RH  (mines tend to be humid)
}

# Sensor noise (standard deviation) -- realistic per-reading jitter.
# CH4: same concentration-domain caveat as SAFE_BASELINE above -- this is
# noise on the "true concentration" signal, applied before the sensor-response
# transform, not noise on the final normalized-ADC value. No H2S entry, same
# reason as SAFE_BASELINE -- see _H2S_FLICKER_PROB for its noise analogue.
SAFE_NOISE = {
    "CO":   0.5,
    "CO2":  15.0,
    "CH4":  0.02,
    "O2":   0.15,
    "Temp": 0.3,
    "Hum":  2.0,
}

# ----------------------------------------------------------------------------
# CH4 SENSOR-RESPONSE MODEL
# ----------------------------------------------------------------------------
#
# MQ-4, an MOS sensor with no factory calibration to physical units
# (INFERENCE_CONTRACT.md Sec2.0/2.1). H2S (DFRobot Fermion SEN0568) does NOT
# go through this model -- it is not ADC-only, it is categorical, and has no
# resistance-ratio domain exposed to firmware at all (Sec2.0 correction 2).
# See _h2s_state_sequence() below instead.
#
# The standard datasheet characterisation for this sensor class is a
# log-log-linear power law between the sensor's resistance ratio and gas
# concentration: Rs/R0 = (C / C_ref)^(-B), where R0 is the resistance in
# reference (here: Safe-baseline) air and B is a sensor-specific sensitivity
# exponent. B is order-of-magnitude illustrative (typical published range for
# reducing-gas MOS sensors is roughly 0.3-0.6) -- Tier 1 work per
# PC_MODEL_SPEC.md Sec5.2 replaces it with a fitted value once real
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
# for the CH4 class trigger.
ADC_BITS = 12
_ADC_FULL_SCALE = 2 ** ADC_BITS - 1   # 4095

# MQ-4 saturation ceiling (INFERENCE_CONTRACT.md Sec2.0a): the real sensor
# stops discriminating above ~1.0 %vol. Applied HERE, in the sensor model, not
# in gen_methane_risk's sampler (TINY_MODEL_SPEC.md Sec4.2 step 1 follow-up,
# 16 Aug) -- a pinned reading means ">=1.0 %vol", which is itself the
# actionable statement for a device whose job is alarm-and-evacuate at the
# 20-25% LEL action band, not magnitude estimation past it.
CH4_SATURATION_CEILING = 1.0   # % vol

SENSOR_RESPONSE_PARAMS = {
    "CH4": {"B": 0.45, "C_ref": SAFE_BASELINE["CH4"], "ceiling": CH4_SATURATION_CEILING},
}


def _mos_sensor_response(C, C_ref: float, B: float, ceiling: float = None):
    """Concentration array (native units, e.g. %vol) -> normalized ADC.

    C is clipped to a small positive floor before the power law -- purely for
    numerical safety against C=0 (which _clip_to_physical_ranges permits at
    its lower bound), not a physical claim about sensor floor behaviour.

    If `ceiling` is given, C is also clipped from above at it before the
    power law, so the sensor genuinely pins for any true concentration at or
    beyond the ceiling -- the power law alone does not reach saturation until
    C is many multiples of C_ref (INFERENCE_CONTRACT.md Sec2.0a), which does
    not match a real MOS sensor's hard ceiling.
    """
    C_floor = np.maximum(C, C_ref * 1e-3)
    if ceiling is not None:
        C_floor = np.minimum(C_floor, ceiling)
    rs_over_r0 = (C_floor / C_ref) ** (-B)
    vout_over_vcc = 1.0 / (rs_over_r0 + 1.0)
    adc_raw = np.round(vout_over_vcc * _ADC_FULL_SCALE)
    adc_raw = np.clip(adc_raw, 0, _ADC_FULL_SCALE)
    adc0 = round(0.5 * _ADC_FULL_SCALE)   # Vout = Vcc/2 exactly at C = C_ref
    return (adc_raw - adc0) / adc0


def _apply_sensor_response(X):
    """Convert the CH4 column of a (..., 7) batch from concentration domain
    to normalized ADC, in place. Called once, centrally, after all per-class
    generation (including gen_combined_hazard's max merge) so that merge
    logic operates in physically meaningful concentration space rather than
    in the transform's nonlinear output space. H2S is untouched here -- it is
    already a firmware state by the time _safe_baseline_window/gen_* return
    it, never a concentration to transform."""
    for name, params in SENSOR_RESPONSE_PARAMS.items():
        idx = FEATURES[name]
        X[..., idx] = _mos_sensor_response(
            X[..., idx], params["C_ref"], params["B"], params.get("ceiling")
        )
    return X


def _clip_adc_domain(X):
    """After _apply_sensor_response, CH4 is bounded in
    [-1, (ADC_FULL_SCALE - adc0) / adc0] ~= [-1, +1] by construction (adc_raw
    is itself clamped in _mos_sensor_response). Clip defensively so a future
    ADC_BITS or C_ref change can't silently produce an out-of-contract value."""
    for name in SENSOR_RESPONSE_PARAMS:
        idx = FEATURES[name]
        X[..., idx] = np.clip(X[..., idx], -1.0, 1.0)
    return X


# ----------------------------------------------------------------------------
# H2S STATE-SEQUENCE MODEL (DFRobot Fermion SEN0568, branch (b))
# ----------------------------------------------------------------------------
#
# The SEN0568 exposes only a debounced 3-state reading -- 0 (baseline), 1
# (warning), 2 (danger) -- derived firmware-side from a resistance ratio
# against a clean-air baseline, with a ~2 s hold counter before a state
# change commits (INFERENCE_CONTRACT.md Sec2.0: *"the firmware derives the
# state from a resistance ratio against a clean-air baseline, with hold
# counters requiring ~2s of consistent readings"*). There is no concentration
# axis to generate from -- correction 2 retires the 10-50 ppm range and the
# 20 ppm OSHA PEL derivation entirely, since the part publishes no
# calibration curve even for internal use. H2S windows are built directly as
# state sequences: a raw, possibly-flickery CANDIDATE state per tick, passed
# through the same debounce logic the firmware applies, matching
# PC_MODEL_SPEC.md Sec4.0b.2 branch (b) -- "generate state sequences
# directly -- dwell times, transition timing, and the ~2s hold counter... The
# hold counter is a real temporal feature and should be modelled, not
# idealised away."

H2S_HOLD_TICKS = 2   # firmware's ~2s hold counter, at this module's 1 Hz/tick
_H2S_FLICKER_PROB = 0.03   # per-tick chance of a single-tick candidate glitch


def _debounce_states(candidate):
    """Firmware-realistic debounce: the reported state only moves to a new
    candidate value after H2S_HOLD_TICKS CONSECUTIVE ticks agree on it.
    `candidate`: 1D int array. Returns the debounced/reported sequence, same
    length -- this is the only thing a model or threshold rule ever sees;
    the candidate trace is a generation-internal detail, same status as the
    CH4 concentration-domain intermediate."""
    n = len(candidate)
    reported = np.empty(n, dtype=np.int64)
    current = candidate[0]
    run_val, run_len = candidate[0], 1
    reported[0] = current
    for t in range(1, n):
        if candidate[t] == run_val:
            run_len += 1
        else:
            run_val, run_len = candidate[t], 1
        if run_val != current and run_len >= H2S_HOLD_TICKS:
            current = run_val
        reported[t] = current
    return reported


def _h2s_safe_candidate(rng, n=WINDOW_SIZE):
    """Candidate sequence for a Safe window: baseline (state 0) throughout,
    with occasional single-tick flicker to state 1 -- exactly the sensor
    noise the hold counter exists to reject. Never reaches state 2."""
    candidate = np.zeros(n, dtype=np.int64)
    candidate[rng.random(n) < _H2S_FLICKER_PROB] = 1
    return candidate


def _h2s_hazard_candidate(rng, n=WINDOW_SIZE):
    """Candidate sequence for a Toxic_H2S window: a genuine leak. State rises
    0 -> 1 at a random onset tick; with probability 0.55 it further escalates
    1 -> 2 at a later random tick, modelling that not every leak reaches the
    danger state within one 10 s window. Dwell times and transition timing
    are drawn per-window, not fixed."""
    onset = int(rng.integers(0, max(1, n - 1)))
    candidate = np.zeros(n, dtype=np.int64)
    candidate[onset:] = 1
    if onset < n - 1 and rng.random() < 0.55:
        escalate = int(rng.integers(onset + 1, n))
        candidate[escalate:] = 2
    flicker = rng.random(n) < _H2S_FLICKER_PROB
    candidate[flicker & (candidate == 0)] = 1
    return candidate


def _h2s_state_sequence(rng, hazard: bool, n=WINDOW_SIZE):
    """Candidate generation + firmware debounce in one call. `hazard=True`
    draws a leak trajectory (gen_toxic_h2s); `hazard=False` draws the Safe
    baseline (every other generator's H2S column, via
    _safe_baseline_window)."""
    candidate = _h2s_hazard_candidate(rng, n) if hazard else _h2s_safe_candidate(rng, n)
    return _debounce_states(candidate).astype(np.float32)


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
        if name == "H2S":
            continue   # categorical -- filled below, never Gaussian
        mean  = SAFE_BASELINE[name]
        sigma = SAFE_NOISE[name]
        window[:, idx] = rng.normal(mean, sigma, size=WINDOW_SIZE)
    window[:, FEATURES["H2S"]] = _h2s_state_sequence(rng, hazard=False)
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
    H2S leak. Rewritten 16 Aug 2026 (INFERENCE_CONTRACT.md Sec2.0 correction
    2): the SEN0568 publishes no calibration curve, so there is no honest
    ppm axis to generate from, even internally -- the previous 10-50 ppm
    range and the 20 ppm OSHA PEL derivation are retired outright, not
    adjusted. Modelled directly as a firmware-realistic state sequence (see
    _h2s_state_sequence): a random onset tick where the reading first rises
    to state 1 ("warning"), optional escalation to state 2 ("danger"), and
    the ~2 s hold counter before either transition commits.
    """
    w = _safe_baseline_window(rng)
    w[:, FEATURES["H2S"]] = _h2s_state_sequence(rng, hazard=True)
    return w


CH4_ACTION_POINT = 0.5   # % vol, 20-25% of the 5% LEL action band (INFERENCE_CONTRACT.md Sec2.0a)


def gen_methane_risk(rng):
    """
    Methane release: CH4 rises. Crucially, CH4 displaces air, so O2 falls
    proportionally -- 0.209 %vol O2 per %vol CH4 (INFERENCE_CONTRACT.md
    Sec2.2), the physical coupling that makes synthetic data realistic.

    Corrected range (TINY_MODEL_SPEC.md Sec4.2 step 1 follow-up, 16 Aug
    2026): the previous end=uniform(1.0, 5.0) sat entirely at or past the
    MQ-4's ~1.0 %vol ceiling, so every window terminated in a region the
    sensor cannot report. True concentration is now drawn over
    ~0.05-2.0 %vol -- deliberately extending past the ceiling because mines
    do -- with density concentrated in 0.2-1.0 %vol via a triangular draw,
    where the sensor still discriminates and where the action band sits.
    **The ceiling is applied in the sensor model
    (_mos_sensor_response/CH4_SATURATION_CEILING), never here** -- a pinned
    ADC reading still means ">=1.0 %vol", the actionable statement for a
    device whose job is alarm-and-evacuate at the action point, not
    magnitude estimation past it.

    **Labelled off the true crossing, not the sensor reading.** Every window
    this generator returns has its true (pre-sensor-model) concentration
    cross CH4_ACTION_POINT at some tick, enforced by rejection-sampling
    `end` -- the class is approach-AND-crossing detection (PC_MODEL_SPEC.md
    Sec4.0b.1), not "any CH4 present," so a trajectory that never reaches
    the action point is not a Methane_Risk example. Above 1.0 %vol every
    sample looks identical to the sensor -- that is a stated hardware
    limitation, not something this generator can fix.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 0.05)
    while True:
        end = rng.triangular(0.05, 0.6, 2.0)   # concentrated 0.2-1.0, tail to 2.0
        if end >= CH4_ACTION_POINT:
            break
    shape = rng.choice(["linear", "late", "sigmoid"])
    ch4_curve = _ramp(start, end, shape=shape)
    w[:, FEATURES["CH4"]] = ch4_curve + \
                            rng.normal(0, SAFE_NOISE["CH4"] * 2, WINDOW_SIZE)

    # Physical coupling: every 1% CH4 displaces ~0.209% of the O2 content
    # (since air is ~20.9% O2; that fraction of the displaced volume was
    # oxygen). INFERENCE_CONTRACT.md Sec2.2 / the 16 Aug hardware brief.
    o2_drop = ch4_curve * 0.209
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
    1000 ppm = drowsy; 2000 ppm = headaches.

    Range corrected 16 Aug 2026 (INFERENCE_CONTRACT.md Sec2.0a): previously
    ended at 2000-5000 ppm, entirely above the SCD40's *specified* accuracy
    range of 400-2000 ppm -- the same "hazard band sits outside the
    reporting sensor's usable range" mistake as the old CH4 range, just
    softer (the SCD40 keeps responding past 2000 ppm; it only stops being
    specified-accurate there, it does not pin like the MQ-4). Brought fully
    into spec rather than modelled as unspecified-accuracy degradation: the
    class now spans drowsy (1000 ppm) to headaches (2000 ppm), both inside
    the sensor's accuracy range.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(400.0, 600.0)
    end   = rng.uniform(1000.0, 2000.0)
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
        # Rising features: take the max (worst-case combined exposure).
        # H2S is an int state {0,1,2}, not a continuous ADC value, but "max
        # severity wins" is exactly as valid a merge rule for an ordinal
        # state as it is for a continuous channel -- same approximation the
        # other three channels already make (pointwise merge of
        # independently-generated single-hazard layers, not a re-simulated
        # combined trajectory).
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

# Concentration-domain physical ranges. The CH4 entry describes the internal
# "true concentration" signal _mos_sensor_response consumes, not the final
# stored channel value -- see the module-level sensor-response note. No H2S
# entry: it is categorical, never concentration-domain -- see
# _clip_h2s_states below.
_CONCENTRATION_RANGES = {
    "CO":   (0.0, 1000.0),
    "CO2":  (380.0, 10000.0),
    "CH4":  (0.0, 10.0),       # MQ-4 read domain (concentration domain, pre-sensor-model)
    "O2":   (0.0, 25.0),
    "Temp": (0.0, 50.0),
    "Hum":  (10.0, 100.0),
}


def _clip_h2s_states(X):
    """Defensive clamp: H2S must be exactly one of {0, 1, 2}.
    _h2s_state_sequence already guarantees this by construction -- only a
    perturbation applied outside this module (e.g. a future eval/shift.py
    change) could produce anything else. Same "clip defensively so a future
    change can't silently produce an out-of-contract value" discipline as
    _clip_adc_domain for CH4."""
    idx = FEATURES["H2S"]
    X[..., idx] = np.clip(np.round(X[..., idx]), 0, 2)
    return X


def _clip_to_physical_ranges(X):
    """
    Sensors cannot report impossible values. Clip every feature to the
    physical range the real hardware can actually read.
    This also prevents noise from pushing values into nonsense territory
    (e.g., negative CO concentration).

    The CH4 range here is still concentration-domain (%vol) -- this must run
    *before* _apply_sensor_response, bounding the internal "true
    concentration" signal the sensor-response model consumes. Never call this
    on a window whose CH4 column is already normalized ADC -- see
    _clip_post_transform_ranges for that case (e.g. after an eval/shift.py
    perturbation has been applied to the final-domain signal). H2S is
    clamped separately (_clip_h2s_states), same in both functions.
    """
    for name, (lo, hi) in _CONCENTRATION_RANGES.items():
        X[..., FEATURES[name]] = np.clip(X[..., FEATURES[name]], lo, hi)
    return _clip_h2s_states(X)


def _clip_post_transform_ranges(X):
    """Re-clip after CH4 is already normalized ADC (e.g. following an
    eval/shift.py perturbation applied post-sensor-response). Clips every
    channel except CH4 to their physical range -- CH4 goes through
    _clip_adc_domain instead, and H2S through _clip_h2s_states, since neither
    is governed by _CONCENTRATION_RANGES."""
    for name, (lo, hi) in _CONCENTRATION_RANGES.items():
        if name in SENSOR_RESPONSE_PARAMS:
            continue
        X[..., FEATURES[name]] = np.clip(X[..., FEATURES[name]], lo, hi)
    return _clip_h2s_states(X)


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
        Sensor windows -- full telemetry, including Temp/Hum. CH4 is already
        normalized ADC (sensor-response applied below); H2S is already a
        firmware state in {0, 1, 2}. Call model_input(X) before feeding this
        to any model -- it slices AND one-hot-expands H2S, it is not a plain
        slice (Sec2.1a).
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
    X = _clip_to_physical_ranges(X)   # concentration-domain clip (CH4) + H2S state clamp
    X = _apply_sensor_response(X)     # CH4: concentration -> normalized ADC
    X = _clip_adc_domain(X)           # defensive post-transform clip (CH4 only)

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
    print(f"Generated X shape (model input, 7 columns): {Xm.shape}")
    print(f"Generated y shape: {y.shape}")
    print(f"Classes: {names}")
    print(f"Class distribution: {np.bincount(y)}")
    print(f"Per-feature ranges across all examples:")
    for name, idx in FEATURES.items():
        lo, hi = X[:, :, idx].min(), X[:, :, idx].max()
        tag = "model" if name in MODEL_FEATURES else "telemetry-only"
        print(f"  {name:5s} [{tag:14s}]: min={lo:8.2f}  max={hi:8.2f}")
