"""
Verifies serving/predict_service.py against serving/gbt_predictor.py directly
-- the HTTP layer must not change what the already-verified prediction layer
(tests/test_gbt_predictor.py) produces, only transport it.
"""

import json
import threading

import numpy as np
import pytest

import synthetic_generator as sg
from eval.shift import ShiftConfig, build_dataset
from eval.train_and_evaluate_v02 import MODEL_CLASSES, N_E2_EVAL, MIN_PER_HAZARD_EVAL
from serving import gbt_predictor
from serving.predict_service import build_server

SEED = 1


@pytest.fixture(scope="module")
def running_service():
    server = build_server(seed=SEED, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def handle():
    return gbt_predictor.load_published(SEED)


@pytest.fixture(scope="module")
def e2_windows():
    X, _, _ = build_dataset(
        n_total=N_E2_EVAL, seed=SEED + 2000, shifted=True, cfg=ShiftConfig(),
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    Xm = sg.model_input(X)
    return Xm[:20]


def _window_to_samples(window):
    idx = sg.MODEL_INPUT_IDX
    samples = []
    for t in range(window.shape[0]):
        row = window[t]
        h2s_state = 0
        for s in (0, 1, 2):
            if row[idx[f"H2S_state_{s}"]] > 0:
                h2s_state = s
        samples.append({
            "co": float(row[idx["CO"]]),
            "co2": float(row[idx["CO2"]]),
            "ch4": float(row[idx["CH4"]]),
            "h2s": h2s_state,
            "o2": float(row[idx["O2"]]),
        })
    return samples


def _post(base_url, path, payload):
    import urllib.request
    import urllib.error

    req = urllib.request.Request(
        base_url + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _get(base_url, path):
    import urllib.request

    with urllib.request.urlopen(base_url + path) as resp:
        return resp.status, json.loads(resp.read())


def test_health(running_service):
    status, body = _get(running_service, "/health")
    assert status == 200
    assert body["ok"] is True
    assert body["run_timestamp"] == "20260818T212932"
    assert body["seed"] == SEED
    assert body["columns"] == sg.MODEL_INPUT_COLUMNS


def test_predict_matches_direct_call(running_service, handle, e2_windows):
    """The H2S one-hot -> single {0,1,2} state -> one-hot round trip that the
    named-scalar request body requires is lossless, so the HTTP response for
    a window's reconstructed samples must equal predict_window() called on
    that same original window."""
    for i in range(len(e2_windows)):
        window = e2_windows[i]
        samples = _window_to_samples(window)

        direct = gbt_predictor.predict_window(handle, window)
        status, body = _post(running_service, "/predict", {"samples": samples})

        assert status == 200
        assert body == direct


def _good_sample():
    return {"co": 1.0, "co2": 500.0, "ch4": 0.1, "h2s": 0, "o2": 20.9}


def test_wrong_sample_count_9(running_service):
    status, body = _post(running_service, "/predict", {"samples": [_good_sample()] * 9})
    assert status == 400
    assert "error" in body


def test_wrong_sample_count_11(running_service):
    status, body = _post(running_service, "/predict", {"samples": [_good_sample()] * 11})
    assert status == 400
    assert "error" in body


def test_h2s_out_of_range_integer(running_service):
    samples = [_good_sample() for _ in range(10)]
    samples[0]["h2s"] = 3
    status, body = _post(running_service, "/predict", {"samples": samples})
    assert status == 400
    assert "error" in body


def test_h2s_non_integer(running_service):
    samples = [_good_sample() for _ in range(10)]
    samples[0]["h2s"] = 1.5
    status, body = _post(running_service, "/predict", {"samples": samples})
    assert status == 400
    assert "error" in body


def test_missing_o2_key(running_service):
    samples = [_good_sample() for _ in range(10)]
    del samples[0]["o2"]
    status, body = _post(running_service, "/predict", {"samples": samples})
    assert status == 400
    assert "error" in body
