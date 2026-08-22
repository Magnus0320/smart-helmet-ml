"""
predict_service.py -- minimal stdlib HTTP sidecar around the published GBT
serving layer (serving/gbt_predictor.py). One route pair, no framework: the
repo has no requirements.txt and this exists to serve exactly the prediction
endpoint the dashboard backend's ring buffer calls.

`ch4` in the /predict request body is DeltaADC/ADC0 (the MQ-4's normalized
reading), never %vol -- PROJECT_NOTES.md: "CH4 and H2S are normalized ADC, never
ppm or % vol." Any code that treats it as a physical unit is wrong.

Run from the ml/ directory:
    .venv/bin/python -m serving.predict_service
"""

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import synthetic_generator as sg
from serving import gbt_predictor

REQUIRED_SAMPLE_KEYS = ("co", "co2", "ch4", "h2s", "o2")
DEFAULT_HOST = "127.0.0.1"


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_and_build_window(body):
    """Returns (window, None) on success or (None, error_message) on the
    first validation failure found. Never raises -- the caller turns the
    message into a 400 naming the problem."""
    if not isinstance(body, dict):
        return None, "request body must be a JSON object"

    samples = body.get("samples")
    if not isinstance(samples, list):
        return None, "'samples' is required and must be a list"
    if len(samples) != sg.WINDOW_SIZE:
        return None, f"'samples' must contain exactly {sg.WINDOW_SIZE} entries, got {len(samples)}"

    telemetry = np.zeros((sg.WINDOW_SIZE, sg.N_FEATURES), dtype=np.float64)

    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            return None, f"samples[{i}] must be an object"

        missing = [k for k in REQUIRED_SAMPLE_KEYS if k not in sample]
        if missing:
            return None, f"samples[{i}] is missing key(s): {missing}"

        for key in ("co", "co2", "ch4", "o2"):
            value = sample[key]
            if not _is_finite_number(value):
                return None, f"samples[{i}].{key} must be a finite number, got {value!r}"

        h2s = sample["h2s"]
        if not _is_finite_number(h2s):
            return None, f"samples[{i}].h2s must be a finite number, got {h2s!r}"
        # model_input() one-hots H2S by equality against {0, 1, 2}. An
        # out-of-range value silently produces three zero columns -- a
        # valid-looking tensor with a wrong prediction -- so this is
        # rejected here rather than left for the model to absorb.
        if h2s not in (0, 1, 2):
            return None, f"samples[{i}].h2s must be exactly 0, 1 or 2, got {h2s!r}"

        telemetry[i, sg.FEATURES["CO"]] = sample["co"]
        telemetry[i, sg.FEATURES["CO2"]] = sample["co2"]
        telemetry[i, sg.FEATURES["CH4"]] = sample["ch4"]
        telemetry[i, sg.FEATURES["H2S"]] = h2s
        telemetry[i, sg.FEATURES["O2"]] = sample["o2"]
        telemetry[i, sg.FEATURES["Temp"]] = 0.0  # discarded by model_input(); never a model input
        telemetry[i, sg.FEATURES["Hum"]] = 0.0

    window = sg.model_input(telemetry)
    return window, None


def _make_handler_class(handle):
    """Binds one loaded GbtHandle into a fresh BaseHTTPRequestHandler class,
    so build_server() can host independent handles (different seeds, or
    several in one test process) without shared global state."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "GBTPredictService/1.0"

        def _send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # this is a sidecar, not a public service -- keep test/CI logs quiet

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "run_timestamp": handle.metadata["run_timestamp"],
                    "seed": handle.seed,
                    "columns": sg.MODEL_INPUT_COLUMNS,
                })
            else:
                self._send_json(404, {"error": f"no such route: GET {self.path}"})

        def do_POST(self):
            if self.path != "/predict":
                self._send_json(404, {"error": f"no such route: POST {self.path}"})
                return

            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                self._send_json(400, {"error": "request body is not valid JSON"})
                return

            window, err = _validate_and_build_window(body)
            if err is not None:
                self._send_json(400, {"error": err})
                return

            result = gbt_predictor.predict_window(handle, window)
            self._send_json(200, result)

    return Handler


def build_server(seed=None, port=None, host=DEFAULT_HOST):
    """Loads the published GBT for `seed` and returns a ready-to-serve
    ThreadingHTTPServer. `seed`/`port` fall back to GBT_SEED / GBT_SERVICE_PORT
    env vars (defaults 1 / 8000) when omitted; pass port=0 for an ephemeral
    port, as tests do."""
    if seed is None:
        seed = int(os.environ.get("GBT_SEED", "1"))
    if port is None:
        port = int(os.environ.get("GBT_SERVICE_PORT", "8000"))

    handle = gbt_predictor.load_published(seed)
    handler_cls = _make_handler_class(handle)
    return ThreadingHTTPServer((host, port), handler_cls)


def main():
    server = build_server()
    host, port = server.server_address
    print(f"GBT predict service listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
