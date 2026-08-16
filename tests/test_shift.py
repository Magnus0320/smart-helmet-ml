import numpy as np
import pytest

import synthetic_generator as sg
from eval.shift import (
    ShiftConfig,
    build_dataset,
    realistic_class_counts,
    shift_window,
)


def test_shift_window_preserves_shape():
    rng = np.random.default_rng(0)
    w = sg.gen_safe(rng)
    out = shift_window(w, rng, ShiftConfig())
    assert out.shape == (sg.WINDOW_SIZE, sg.N_FEATURES)


def test_shift_window_does_not_mutate_input():
    rng = np.random.default_rng(0)
    w = sg.gen_safe(rng)
    w_before = w.copy()
    shift_window(w, rng, ShiftConfig())
    np.testing.assert_array_equal(w, w_before)


def test_shift_is_deterministic_given_seed():
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    w1 = sg.gen_toxic_co(rng1)
    w2 = sg.gen_toxic_co(rng2)
    out1 = shift_window(w1, rng1, ShiftConfig())
    out2 = shift_window(w2, rng2, ShiftConfig())
    np.testing.assert_array_equal(out1, out2)


def test_all_shifts_disabled_is_near_identity():
    cfg = ShiftConfig(
        gain_drift=False, baseline_drift=False, warmup_transient=False,
        cross_sensitivity=False, cadence_realism=False, packet_dropout=False,
        spike_artifacts=False, adc_graininess=False, zero_fill_missing_channels=False,
    )
    rng = np.random.default_rng(0)
    w = sg.gen_safe(rng)
    out = shift_window(w, rng, cfg)
    np.testing.assert_array_equal(out, w)


def test_zero_fill_channels_are_exactly_zero():
    cfg = ShiftConfig(
        gain_drift=False, baseline_drift=False, warmup_transient=False,
        cross_sensitivity=False, cadence_realism=False, packet_dropout=False,
        spike_artifacts=False, adc_graininess=False,
        zero_fill_missing_channels=True,
    )
    rng = np.random.default_rng(0)
    w = sg.gen_methane_risk(rng)  # drives CH4 (a zero-fill target) away from baseline
    out = shift_window(w, rng, cfg)
    for name in cfg.zero_fill_channels:
        idx = sg.FEATURES[name]
        assert np.all(out[:, idx] == 0.0)


def test_ch4_never_reinterpreted_in_physical_units():
    # This test calls gen_methane_risk directly (concentration domain,
    # pre-sensor-response) and shifts it before _apply_sensor_response ever
    # runs -- shift_window itself must not silently rescale that domain.
    # gen_methane_risk (16 Aug range fix) guarantees the true concentration
    # crosses CH4_ACTION_POINT (0.5 %vol); shift must not reinterpret this as
    # e.g. a 0-1 normalized ADC range.
    rng = np.random.default_rng(0)
    w = sg.gen_methane_risk(rng)
    out = shift_window(w, rng, ShiftConfig())
    ch4_idx = sg.FEATURES["CH4"]
    assert out[:, ch4_idx].max() > 0.4


def test_cadence_realism_reduces_distinct_values_for_scd40_channels():
    cfg = ShiftConfig(
        gain_drift=False, baseline_drift=False, warmup_transient=False,
        cross_sensitivity=False, cadence_realism=True, packet_dropout=False,
        spike_artifacts=False, adc_graininess=False,
    )
    rng = np.random.default_rng(0)
    w = sg.gen_co2_buildup(rng)
    out = shift_window(w, rng, cfg)
    co2_idx = sg.FEATURES["CO2"]
    n_distinct = len(np.unique(out[:, co2_idx]))
    assert n_distinct <= 2  # 10 steps / 5-step hold = 2 genuine updates


def test_realistic_class_counts_sum_to_total_and_favour_safe():
    classes = list(sg.GENERATORS.keys())
    counts = realistic_class_counts(10_000, safe_prior=0.99, class_names=classes)
    assert sum(counts.values()) == 10_000
    assert counts["Safe"] > sum(v for k, v in counts.items() if k != "Safe")


def test_build_dataset_shapes_and_labels():
    X, y, classes = build_dataset(
        n_total=400, seed=1, shifted=True, realistic_priors=False,
    )
    assert X.shape[1:] == (sg.WINDOW_SIZE, sg.N_FEATURES)
    assert len(X) == len(y)
    assert set(np.unique(y)) <= set(range(len(classes)))


def test_build_dataset_reproducible_with_same_seed():
    X1, y1, _ = build_dataset(n_total=200, seed=7, shifted=True, realistic_priors=False)
    X2, y2, _ = build_dataset(n_total=200, seed=7, shifted=True, realistic_priors=False)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_build_dataset_e1_vs_e2_differ():
    X_e1, y_e1, _ = build_dataset(n_total=200, seed=7, shifted=False, realistic_priors=False)
    X_e2, y_e2, _ = build_dataset(n_total=200, seed=7, shifted=True, realistic_priors=False)
    # shifting consumes extra rng draws, so window order differs -- but the
    # class composition (same seed, same counts) must match, and the shifted
    # features must genuinely differ from the unshifted ones.
    assert sorted(y_e1.tolist()) == sorted(y_e2.tolist())
    assert not np.allclose(X_e1, X_e2)


def test_generator_is_contract_v2_shape():
    assert sg.N_FEATURES == 7
    assert "HR" not in sg.FEATURES
    assert "Health_Emergency" not in sg.CLASS_LABELS
    assert len(sg.CLASS_LABELS) == 7
    assert sg.FEATURES["Temp"] == 5 and sg.FEATURES["Hum"] == 6


def test_model_input_expands_to_seven_contract_columns():
    """Rewritten 16 Aug 2026 (INFERENCE_CONTRACT.md Sec2.1a): model_input()
    is a slice-and-expand, not a plain slice -- H2S's single telemetry
    column becomes 3 one-hot columns, so the output is 7 wide, not 5, and
    O2 moves from telemetry index 4 to model-input column 6."""
    X, y, classes = build_dataset(n_total=70, seed=1, shifted=False, realistic_priors=False)
    Xm = sg.model_input(X)
    assert Xm.shape[-1] == 7 == sg.N_MODEL_INPUT_COLUMNS
    # CO, CO2, CH4 pass through unchanged at columns 0-2
    np.testing.assert_array_equal(Xm[..., 0], X[..., sg.FEATURES["CO"]])
    np.testing.assert_array_equal(Xm[..., 1], X[..., sg.FEATURES["CO2"]])
    np.testing.assert_array_equal(Xm[..., 2], X[..., sg.FEATURES["CH4"]])
    # O2 moves to column 6
    np.testing.assert_array_equal(Xm[..., 6], X[..., sg.FEATURES["O2"]])
    # H2S one-hot columns 3-5 sum to 1 and match the telemetry state
    onehot_sum = Xm[..., 3:6].sum(axis=-1)
    np.testing.assert_allclose(onehot_sum, 1.0)
    h2s_state = X[..., sg.FEATURES["H2S"]]
    for state in (0, 1, 2):
        np.testing.assert_array_equal(Xm[..., 3 + state], (h2s_state == state).astype(np.float32))


def test_clip_keeps_values_within_physical_ranges():
    X, y, classes = build_dataset(n_total=800, seed=3, shifted=True, realistic_priors=True)
    # CH4 is post-sensor-response normalized ADC (~[-1,+1]), not the
    # concentration-domain range the other physical channels use. H2S is a
    # firmware state in {0, 1, 2}, checked separately below.
    physical_ranges = {
        "CO": (0.0, 1000.0), "CO2": (380.0, 10000.0), "O2": (0.0, 25.0),
        "Temp": (0.0, 50.0), "Hum": (10.0, 100.0),
    }
    for name, (lo, hi) in physical_ranges.items():
        idx = sg.FEATURES[name]
        assert X[:, :, idx].min() >= lo - 1e-4
        assert X[:, :, idx].max() <= hi + 1e-4
    ch4_idx = sg.FEATURES["CH4"]
    assert X[:, :, ch4_idx].min() >= -1.0 - 1e-4
    assert X[:, :, ch4_idx].max() <= 1.0 + 1e-4
    h2s_idx = sg.FEATURES["H2S"]
    assert set(np.unique(X[:, :, h2s_idx])) <= {0.0, 1.0, 2.0}


def test_build_dataset_ch4_h2s_well_separated_by_class():
    X, y, classes = build_dataset(n_total=1200, seed=5, shifted=True, realistic_priors=False)
    ch4_idx = sg.FEATURES["CH4"]
    safe_ch4 = X[y == sg.CLASS_LABELS["Safe"]][:, :, ch4_idx].max(axis=1)
    hazard_ch4 = X[y == sg.CLASS_LABELS["Methane_Risk"]][:, :, ch4_idx].max(axis=1)
    assert hazard_ch4.mean() > safe_ch4.mean() + 0.3
