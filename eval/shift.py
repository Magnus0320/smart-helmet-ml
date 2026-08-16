"""
shift.py -- E2 (shifted-generator) perturbations.

Applies post-hoc distribution shift on top of the per-class window generators
in synthetic_generator.py. As of 12 August 2026 that generator is the
contract-v2.0 shape (TINY_MODEL_SPEC.md Sec4.2 step 0): 7 telemetry channels
`[CO, CO2, CH4, H2S, O2, Temp, Hum]`, 7 classes, no heart rate.

CH4/H2S sensor-response model landed (Sec4.2 step 1, same date): both are now
normalized ADC, produced by synthetic_generator._apply_sensor_response.
build_dataset() runs that transform on every window -- shifted or not --
*before* applying any perturbation below, so E1 exactly matches
generate_dataset()'s real output domain, and every shift here (gain drift,
baseline drift, cross-sensitivity, spikes, ...) perturbs the same final
ADC-domain signal a deployed sensor+circuit+ADC pipeline would actually
produce, not an intermediate concentration value no consumer ever sees. This
is also the physically correct place for sensor-level effects like
calibration drift or cross-sensitivity to live -- they are properties of the
sensor+circuit, not of the true gas concentration.

This module perturbs the *full 7-channel telemetry* array, Temp/Hum included
-- they are still measured, transmitted and stored even though no model
consumes them (INFERENCE_CONTRACT.md Sec2.1, TINY_MODEL_SPEC.md Sec1.9). Any
caller that scores a model must slice with `synthetic_generator.model_input()`
first; this module does not do that slicing itself, since baselines that are
allowed to see the full telemetry (e.g. a future drift-compensation head)
would otherwise be starved of Temp/Hum for no reason.

Each transform below implements one bullet from PC_MODEL_SPEC.md Sec4.2's E2
perturbation list. Coefficients are order-of-magnitude illustrative (chosen to
be physically plausible, not device-calibrated) -- calibrating them against
real hardware is Tier1 work per PC_MODEL_SPEC.md Sec5.2 and out of scope until
real Safe-baseline recordings exist. CH4/H2S magnitudes were rescaled for the
new ~[-1,+1] normalized-ADC domain (previously %vol/ppm) when step 1 landed --
any E2 result computed before 12 August 2026 used the old, now-wrong-domain
magnitudes and should not be compared directly to results from this version.
"""

from dataclasses import dataclass, field

import numpy as np

import synthetic_generator as sg

FEATURES = sg.FEATURES
WINDOW_SIZE = sg.WINDOW_SIZE
N_FEATURES = sg.N_FEATURES
SAFE_BASELINE = sg.SAFE_BASELINE
CLASS_LABELS = sg.CLASS_LABELS
GENERATORS = sg.GENERATORS

# H2S is categorical (firmware state 0/1/2, INFERENCE_CONTRACT.md Sec2.0
# branch (b)) -- every perturbation below that treats a channel as a
# continuous quantity (gain drift, additive baseline drift, warm-up
# transient, ADC graininess, generic spike selection) must skip it. H2S gets
# its own perturbation, apply_h2s_state_jitter, instead.
_CONTINUOUS_CHANNELS = [name for name in FEATURES if name != "H2S"]


@dataclass
class ShiftConfig:
    """Toggles and magnitudes for every E2 perturbation. All seeded/reproducible."""

    # 1. Multiplicative gain drift -- sensor calibration drift between sessions.
    gain_drift: bool = True
    gain_drift_range: tuple = (0.10, 0.20)  # +/- fraction, per PC_MODEL_SPEC Sec4.2

    # 2. Slow additive baseline drift -- electrochemical/MOS zero-point drift.
    # CH4 sigma is in normalized-ADC units (~[-1,+1] full range) since step 1
    # (12 Aug): 0.15 is a meaningful ~15% of full-scale zero-point drift.
    # No H2S entry -- categorical, see apply_h2s_state_jitter instead.
    baseline_drift: bool = True
    baseline_drift_sigma: dict = field(default_factory=lambda: {
        "CO": 1.5, "CO2": 40.0, "CH4": 0.15,
        "O2": 0.2, "Temp": 0.8, "Hum": 4.0,
    })

    # 3. Warm-up transients -- a fraction of windows represent power-on warm-up.
    # CH4 rescaled to normalized-ADC units, same reasoning as above. No H2S
    # entry, same reason as baseline_drift_sigma.
    warmup_transient: bool = True
    warmup_fraction: float = 0.15
    warmup_magnitude: dict = field(default_factory=lambda: {
        "CO": 8.0, "CH4": 0.3, "O2": 0.3,
    })

    # 4. Cross-sensitivity between channels (documented sensor behaviour).
    # Both effects are physically properties of the sensor element, so they
    # are applied post-sensor-response (see build_dataset) -- this is now the
    # *more* physically correct placement, not merely a rescale.
    # co_h2s_cross_coeff is re-parameterised (16 Aug) for H2S-as-state: it now
    # multiplies the state value (0/1/2) directly rather than a normalized-ADC
    # ratio -- same coefficient, same order-of-magnitude apparent-CO effect at
    # state 2 as the old coefficient gave at ADC~+1 (both represent "H2S
    # reading near its own top of range").
    cross_sensitivity: bool = True
    co_h2s_cross_coeff: float = 15.0      # ppm apparent CO per unit of H2S state (0/1/2)
    ch4_humidity_cross_coeff: float = 0.005  # additive normalized-ADC shift per %RH deviation

    # 4a. H2S state-boundary jitter -- the branch-(b) replacement for an ADC0
    # error model (PC_MODEL_SPEC.md Sec4.0a.5: "ADC0 error becomes
    # state-boundary jitter -- perturb transition thresholds and hold-counter
    # timing instead. Much smaller model"). Implemented directly on the
    # reported (debounced) state sequence -- shift.py perturbs already
    # generated windows and has no access to the internal candidate trace --
    # by shifting one randomly-chosen state transition's tick by +/-1, the
    # observable effect of a firmware threshold/hold-counter that fires
    # slightly earlier or later than the idealised training-time model.
    h2s_boundary_jitter: bool = True
    h2s_boundary_jitter_prob: float = 0.3   # probability, given >=1 transition exists

    # 5. Realistic cadence -- SCD40 (CO2/Temp/Hum) is 0.2 Hz, not 1 Hz.
    cadence_realism: bool = True
    scd40_update_every_n_steps: int = 5   # ~2 genuine updates per 10-step window

    # 6. Dropped packets / mid-window channel outage (forward-filled).
    packet_dropout: bool = True
    packet_dropout_prob_per_channel: float = 0.08
    packet_dropout_span: tuple = (3, 6)   # steps held frozen

    # 7. Spike artefacts -- single-timestep sensor glitches / EMI.
    spike_artifacts: bool = True
    spike_prob_per_window: float = 0.08
    spike_magnitude_sigma_mult: float = 8.0

    # 8. Coarser-than-training ADC resolution on CH4. Before step 1 (12 Aug)
    #    this modelled quantization the training distribution never saw; now
    #    that synthetic_generator._mos_sensor_response bakes in real 12-bit
    #    ADC quantization (step size ~0.0005 in normalized units --
    #    effectively continuous), that justification is gone. Repurposed to
    #    model a *coarser* field resolution than the 12-bit training
    #    assumption -- e.g. an 8-bit ADC mode or a lossy telemetry rounding
    #    step -- which remains a real, unseen-at-training-time shift. No H2S
    #    entry -- categorical, not an ADC value to round.
    adc_graininess: bool = True
    ch4_step: float = 0.008   # ~8-bit-equivalent resolution over the ~2.0-wide normalized range

    # 9. Realistic class priors for dataset assembly (Safe >> hazards).
    realistic_priors: bool = True
    safe_prior: float = 0.99

    # 10. Today's actual hardware reality: CH4 and H2S have no driver.
    #     (HR is no longer a channel at all as of contract v2.0 -- not
    #     "absent," gone -- so it cannot appear here.) Off by default -- run
    #     as an explicit, separately-reported condition, not blended into the
    #     general E2 shift, so its effect is legible on its own rather than
    #     averaged away. STILL SEMANTICALLY WRONG FOR H2S post-16-Aug: 0.0 is
    #     now a real, valid H2S state (baseline), not a sentinel -- zero-fill
    #     for H2S conflates "invalid" with "reads clean." This whole scenario
    #     is already documented as prohibited pending the E2_hw_today /
    #     E2_hw_deployed split (PC_MODEL_SPEC.md Sec4.0a.1); not fixed here,
    #     left off by default and flagged for whoever does that larger,
    #     separately-scoped replacement.
    zero_fill_missing_channels: bool = False
    zero_fill_channels: tuple = ("CH4", "H2S")


# SAFE_NOISE is concentration-domain (%vol) for CH4 -- wrong scale for sizing
# a spike on the post-sensor-response, normalized-ADC value the channel
# actually carries by the time spikes are applied (see build_dataset). This
# is a separate, ADC-domain reference used only for spike sizing. No H2S
# entry -- categorical, never spiked here (apply_spike_artifacts only picks
# from _CONTINUOUS_CHANNELS; H2S gets apply_h2s_state_jitter instead).
_ADC_DOMAIN_SPIKE_SIGMA = {"CH4": 0.08}


def _channel_sigma(name: str) -> float:
    if name in _ADC_DOMAIN_SPIKE_SIGMA:
        return _ADC_DOMAIN_SPIKE_SIGMA[name]
    return sg.SAFE_NOISE[name]


def apply_gain_drift(w, rng, cfg: ShiftConfig):
    lo, hi = cfg.gain_drift_range
    for name in _CONTINUOUS_CHANNELS:
        idx = FEATURES[name]
        mag = rng.uniform(lo, hi)
        sign = rng.choice([-1.0, 1.0])
        w[:, idx] *= (1.0 + sign * mag)
    return w


def apply_baseline_drift(w, rng, cfg: ShiftConfig):
    t = np.linspace(0.0, 1.0, WINDOW_SIZE)
    for name in _CONTINUOUS_CHANNELS:
        idx = FEATURES[name]
        sigma = cfg.baseline_drift_sigma[name]
        offset = rng.normal(0.0, sigma)
        trend = rng.normal(0.0, sigma / 5.0)
        w[:, idx] += offset + trend * t
    return w


def apply_warmup_transient(w, rng, cfg: ShiftConfig):
    t = np.linspace(0.0, 1.0, WINDOW_SIZE)
    envelope = np.exp(-t / 0.35)  # decays across the window
    for name, magnitude in cfg.warmup_magnitude.items():
        idx = FEATURES[name]
        sign = rng.choice([-1.0, 1.0])
        w[:, idx] += sign * magnitude * envelope
    return w


def apply_cross_sensitivity(w, rng, cfg: ShiftConfig):
    """CO stays in ppm (no sensor-response model); CH4 is normalized ADC;
    H2S is a firmware state in {0, 1, 2} (16 Aug re-parameterisation, see
    ShiftConfig.co_h2s_cross_coeff). Both cross-sensitivity terms are
    additive rather than multiplicative on the ADC-domain side -- CH4 sits
    near-zero at baseline in this domain, so a multiplicative term would be
    almost inert there (0.1 * 1.2 ~= 0.1) and only bite at hazard-level
    values, which is not the effect being modelled."""
    co_idx, h2s_idx = FEATURES["CO"], FEATURES["H2S"]
    ch4_idx, hum_idx = FEATURES["CH4"], FEATURES["Hum"]
    w[:, co_idx] += cfg.co_h2s_cross_coeff * w[:, h2s_idx]
    hum_dev = w[:, hum_idx] - SAFE_BASELINE["Hum"]
    w[:, ch4_idx] += cfg.ch4_humidity_cross_coeff * hum_dev
    return w


def apply_h2s_state_jitter(w, rng, cfg: ShiftConfig):
    """State-boundary jitter for H2S -- see ShiftConfig.h2s_boundary_jitter
    docstring for the physical justification (PC_MODEL_SPEC.md Sec4.0a.5).
    Picks at most one state transition in the window and shifts its tick by
    +/-1, clamped inside the window. A no-op on a window with no transition
    (e.g. most Safe windows)."""
    h2s_idx = FEATURES["H2S"]
    states = w[:, h2s_idx].astype(np.int64).copy()
    transitions = np.flatnonzero(np.diff(states) != 0) + 1
    if len(transitions) == 0 or rng.random() >= cfg.h2s_boundary_jitter_prob:
        return w
    t = int(rng.choice(transitions))
    shift = int(rng.choice([-1, 1]))
    new_t = min(max(t + shift, 1), WINDOW_SIZE - 1)
    if new_t < t:
        states[new_t:t] = states[t]
    elif new_t > t:
        states[t:new_t] = states[t - 1]
    w[:, h2s_idx] = states.astype(np.float32)
    return w


def apply_cadence_realism(w, rng, cfg: ShiftConfig):
    """SCD40 channels (CO2, Temp, Hum) update at 0.2 Hz: hold each reading flat
    for scd40_update_every_n_steps, instead of the fictitious independent
    per-second jitter the 1 Hz generator produces."""
    n = cfg.scd40_update_every_n_steps
    for name in ("CO2", "Temp", "Hum"):
        idx = FEATURES[name]
        held = w[:, idx].copy()
        for start in range(0, WINDOW_SIZE, n):
            end = min(start + n, WINDOW_SIZE)
            held[start:end] = w[start, idx]
        w[:, idx] = held
    return w


def apply_packet_dropout(w, rng, cfg: ShiftConfig):
    lo, hi = cfg.packet_dropout_span
    for name, idx in FEATURES.items():
        if rng.uniform() < cfg.packet_dropout_prob_per_channel:
            span = int(rng.integers(lo, hi + 1))
            start = int(rng.integers(0, max(1, WINDOW_SIZE - span)))
            frozen_value = w[start, idx]
            w[start:start + span, idx] = frozen_value
    return w


def apply_spike_artifacts(w, rng, cfg: ShiftConfig):
    """Single-timestep sensor glitch / EMI. Picks from _CONTINUOUS_CHANNELS
    only -- H2S is categorical, and a single-tick candidate glitch there is
    already what _H2S_FLICKER_PROB models inside the generator itself (seen
    identically at E1 and E2), not a shift-only perturbation; the E2-only
    H2S perturbation is apply_h2s_state_jitter."""
    if rng.uniform() < cfg.spike_prob_per_window:
        name = rng.choice(_CONTINUOUS_CHANNELS)
        idx = FEATURES[name]
        step = int(rng.integers(0, WINDOW_SIZE))
        sign = rng.choice([-1.0, 1.0])
        w[step, idx] += sign * cfg.spike_magnitude_sigma_mult * _channel_sigma(name)
    return w


def apply_adc_graininess(w, rng, cfg: ShiftConfig):
    """Coarser-than-training ADC resolution on CH4 only -- H2S is categorical,
    there is no ADC value to round (see ShiftConfig.adc_graininess)."""
    ch4_idx = FEATURES["CH4"]
    w[:, ch4_idx] = np.round(w[:, ch4_idx] / cfg.ch4_step) * cfg.ch4_step
    return w


def apply_zero_fill_missing_channels(w, rng, cfg: ShiftConfig):
    """The current, real firmware condition per QUANT_BUGS_NOTE.md: CH4 and
    H2S have no acquisition driver and -- absent the validity mask v0.2
    introduces -- the most plausible naive window-builder default is 0.0."""
    for name in cfg.zero_fill_channels:
        w[:, FEATURES[name]] = 0.0
    return w


SHIFT_PIPELINE = [
    ("gain_drift", apply_gain_drift),
    ("baseline_drift", apply_baseline_drift),
    ("cross_sensitivity", apply_cross_sensitivity),
    ("cadence_realism", apply_cadence_realism),
    ("packet_dropout", apply_packet_dropout),
    ("spike_artifacts", apply_spike_artifacts),
    ("adc_graininess", apply_adc_graininess),
    ("h2s_boundary_jitter", apply_h2s_state_jitter),
]


def shift_window(w, rng, cfg: ShiftConfig, is_warmup: bool = False):
    """Apply the enabled shift pipeline to a single (10, 7) telemetry window."""
    w = w.copy()
    if is_warmup and cfg.warmup_transient:
        w = apply_warmup_transient(w, rng, cfg)
    for name, fn in SHIFT_PIPELINE:
        if getattr(cfg, name):
            w = fn(w, rng, cfg)
    if cfg.zero_fill_missing_channels:
        w = apply_zero_fill_missing_channels(w, rng, cfg)
    return w


def realistic_class_counts(n_total: int, safe_prior: float, class_names: list) -> dict:
    """Distribute n_total windows at deployment-like priors: Safe at safe_prior,
    remaining mass split evenly across the hazard classes."""
    n_hazard_classes = len(class_names) - 1
    n_safe = int(round(n_total * safe_prior))
    n_per_hazard = max(1, (n_total - n_safe) // n_hazard_classes)
    counts = {name: n_per_hazard for name in class_names}
    counts["Safe"] = n_total - n_per_hazard * n_hazard_classes
    return counts


def build_dataset(
    n_total: int,
    seed: int,
    shifted: bool,
    cfg: ShiftConfig = None,
    realistic_priors: bool = True,
    classes: list = None,
    min_per_hazard_class: int = 0,
):
    """Build an (X, y) dataset from the existing per-class generators.

    shifted=False reproduces E1 conditions (i.i.d., unshifted) and matches
    generate_dataset()'s real output exactly, domain included.
    shifted=True applies the full ShiftConfig pipeline on top of that same
    domain -- E2.

    realistic_priors controls only class *counts*; per-class recall and the
    confusion matrix are unaffected by prior (each class is still scored on
    its own examples), but a false-alarm-rate style read on Safe requires
    enough Safe volume, and min_per_hazard_class guards against too few
    hazard examples for a stable per-class recall estimate when priors are
    heavily Safe-skewed.
    """
    if cfg is None:
        cfg = ShiftConfig()
    if classes is None:
        classes = list(GENERATORS.keys())

    rng = np.random.default_rng(seed)

    if realistic_priors:
        counts = realistic_class_counts(n_total, cfg.safe_prior, classes)
        for name in counts:
            if name != "Safe":
                counts[name] = max(counts[name], min_per_hazard_class)
    else:
        n_per = n_total // len(classes)
        counts = {name: n_per for name in classes}

    X_list, y_list, warmup_flags = [], [], []
    for name in classes:
        gen_fn = GENERATORS[name]
        label = CLASS_LABELS[name]
        n = counts[name]
        n_warmup = int(round(n * cfg.warmup_fraction)) if shifted else 0
        for i in range(n):
            X_list.append(gen_fn(rng))
            y_list.append(label)
            warmup_flags.append(i < n_warmup)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)

    # Bring every window to the same final domain generate_dataset() produces
    # -- CH4/H2S concentration -> normalized ADC -- *before* any shift. E1
    # must be pixel-for-pixel the real training distribution; E2 shifts must
    # perturb the signal a deployed sensor+ADC pipeline actually outputs.
    X = sg._clip_to_physical_ranges(X)
    X = sg._apply_sensor_response(X)
    X = sg._clip_adc_domain(X)

    if shifted:
        X = np.stack(
            [shift_window(X[i], rng, cfg, is_warmup=warmup_flags[i]) for i in range(len(X))],
            axis=0,
        )
        # Shifts can push channels back out of range (spikes, baseline
        # drift, ...). Re-clip in domain-appropriate pieces: CH4/H2S via the
        # ADC-domain bound, everything else via the physical-range bound --
        # _clip_to_physical_ranges must never touch CH4/H2S post-transform,
        # since its bounds are concentration-domain and would corrupt them.
        X = sg._clip_adc_domain(X)
        X = sg._clip_post_transform_ranges(X)

    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    return X, y, classes
