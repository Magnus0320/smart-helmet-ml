import numpy as np

import synthetic_generator as sg
from eval import baselines


def test_ch4_threshold_matches_analytic_derivation():
    """INFERENCE_CONTRACT.md Sec6.1(b): T is derived from a published trigger
    concentration through _mos_sensor_response, not hand-picked. This test is
    the single-source-of-truth guard the closure procedure asked for -- if
    B, C_ref or the trigger concentration ever change, this catches
    eval/baselines.py silently going stale relative to the derivation.

    H2S has no analytic threshold to guard here (16 Aug 2026,
    INFERENCE_CONTRACT.md Sec2.0 branch (b)): it is a firmware-state rule
    (baselines.H2S_STATE_TRIGGER), not a value derived through
    _mos_sensor_response -- see test_h2s_state_trigger_fires_on_warning_or_danger."""
    ch4_params = sg.SENSOR_RESPONSE_PARAMS["CH4"]
    t_ch4 = sg._mos_sensor_response(
        np.array([1.0]), ch4_params["C_ref"], ch4_params["B"]
    )[0]
    assert abs(t_ch4 - baselines.THRESHOLDS["CH4"][1]) < 1e-3


def test_h2s_state_trigger_fires_on_warning_or_danger():
    """Toxic_H2S is a deterministic firmware-state rule, not a derived
    cutoff: fires iff the debounced state is >=1 at any tick."""
    assert baselines.H2S_STATE_TRIGGER == 1


def test_baseline_reads_exactly_zero_at_c_ref():
    """x(baseline) = 0 exactly is the fact that makes the absolute threshold
    rule equal to the session-relative rule when ADC0 is known exactly
    (INFERENCE_CONTRACT.md Sec6.1(b)). If this ever stops holding, the
    absolute-vs-session-relative equivalence claim in that section is wrong."""
    for name, params in sg.SENSOR_RESPONSE_PARAMS.items():
        x_at_ref = sg._mos_sensor_response(
            np.array([params["C_ref"]]), params["C_ref"], params["B"]
        )[0]
        assert x_at_ref == 0.0


def test_methane_windows_cross_the_true_action_point():
    """Rewritten 16 Aug 2026 (TINY_MODEL_SPEC.md Sec4.2 step 1 follow-up):
    Methane_Risk is now labelled off the TRUE concentration crossing
    CH4_ACTION_POINT (0.5 %vol), enforced by rejection sampling in
    gen_methane_risk -- not off crossing the sensor's ADC threshold, which
    now coincides with the MQ-4's saturation ceiling (1.0 %vol) and is
    deliberately NOT crossed by every hazard window (some genuinely sit in
    the 0.5-1.0 %vol action band, which is the point of the redefinition).
    Checked pre-sensor-response, in the concentration domain, via
    gen_methane_risk directly (generate_dataset's output is already
    ADC-transformed)."""
    rng = np.random.default_rng(9)
    windows = [sg.gen_methane_risk(rng) for _ in range(300)]
    ch4_idx = sg.FEATURES["CH4"]
    true_max = np.array([w[:, ch4_idx].max() for w in windows])
    assert (true_max >= sg.CH4_ACTION_POINT).mean() > 0.9

    safe_windows = [sg.gen_safe(rng) for _ in range(300)]
    safe_max = np.array([w[:, ch4_idx].max() for w in safe_windows])
    assert (safe_max >= sg.CH4_ACTION_POINT).mean() < 0.01


def test_h2s_hazard_windows_mostly_reach_warning_state():
    """gen_toxic_h2s should report state>=1 at some tick in almost every
    window (the leak's onset, once debounced); gen_safe should almost never
    reach state>=1 (only via a flicker that happens to hold for
    H2S_HOLD_TICKS consecutive ticks, which is rare by construction)."""
    rng = np.random.default_rng(11)
    h2s_idx = sg.FEATURES["H2S"]

    hazard_windows = [sg.gen_toxic_h2s(rng) for _ in range(300)]
    hazard_max_state = np.array([w[:, h2s_idx].max() for w in hazard_windows])
    assert (hazard_max_state >= 1).mean() > 0.9

    safe_windows = [sg.gen_safe(rng) for _ in range(300)]
    safe_max_state = np.array([w[:, h2s_idx].max() for w in safe_windows])
    assert (safe_max_state >= 1).mean() < 0.05
