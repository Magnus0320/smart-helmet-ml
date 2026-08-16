import numpy as np

import synthetic_generator as sg
from eval import baselines


def test_ch4_h2s_thresholds_match_analytic_derivation():
    """INFERENCE_CONTRACT.md Sec6.1(b): T is derived from a published trigger
    concentration through _mos_sensor_response, not hand-picked. This test is
    the single-source-of-truth guard the closure procedure asked for -- if
    B, C_ref or the trigger concentration ever change, this catches
    eval/baselines.py silently going stale relative to the derivation."""
    ch4_params = sg.SENSOR_RESPONSE_PARAMS["CH4"]
    t_ch4 = sg._mos_sensor_response(
        np.array([1.0]), ch4_params["C_ref"], ch4_params["B"]
    )[0]
    assert abs(t_ch4 - baselines.THRESHOLDS["CH4"][1]) < 1e-3

    h2s_params = sg.SENSOR_RESPONSE_PARAMS["H2S"]
    t_h2s = sg._mos_sensor_response(
        np.array([20.0]), h2s_params["C_ref"], h2s_params["B"]
    )[0]
    assert abs(t_h2s - baselines.THRESHOLDS["H2S"][1]) < 1e-3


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


def test_hazard_windows_mostly_cross_published_threshold():
    """The published trigger concentration (1.0 %vol CH4, 20 ppm H2S) sits
    below both generators' hazard sampling ranges (1-5 %vol, 10-50 ppm), so
    most -- not all, since H2S's range starts below 20 ppm -- hazard windows
    should cross T. This is the "falls inside the published band" check the
    contract's closure procedure for Sec6.1(b) asked for."""
    X, y, _ = sg.generate_dataset(n_per_class=300, seed=9)
    ch4_idx, h2s_idx = sg.FEATURES["CH4"], sg.FEATURES["H2S"]

    ch4_hazard = X[y == sg.CLASS_LABELS["Methane_Risk"]][:, :, ch4_idx].max(axis=1)
    assert (ch4_hazard > baselines.THRESHOLDS["CH4"][1]).mean() > 0.9

    h2s_hazard = X[y == sg.CLASS_LABELS["Toxic_H2S"]][:, :, h2s_idx].max(axis=1)
    # H2S hazard range (10-50 ppm) straddles the 20 ppm trigger, so only the
    # upper portion of draws should fire -- not >0.9 like CH4.
    assert (h2s_hazard > baselines.THRESHOLDS["H2S"][1]).mean() > 0.3

    ch4_safe = X[y == sg.CLASS_LABELS["Safe"]][:, :, ch4_idx].max(axis=1)
    assert (ch4_safe > baselines.THRESHOLDS["CH4"][1]).mean() < 0.05
    h2s_safe = X[y == sg.CLASS_LABELS["Safe"]][:, :, h2s_idx].max(axis=1)
    assert (h2s_safe > baselines.THRESHOLDS["H2S"][1]).mean() < 0.05
