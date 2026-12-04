"""
replay_session.py -- replays generator telemetry through the LIVE path
(HTTP -> server.js ring buffer -> sidecar -> model_input() -> GBT) and checks
it returns exactly what the offline predictor returns on the same windows.

THIS IS A PLUMBING TEST, NOT AN ACCURACY TEST. It answers "does the wire path
preserve the prediction?", never "is the model any good?". Agreement with the
true label is printed for information only and is not a pass criterion -- the
model has never seen real sensor data and this run says nothing about accuracy.

Two properties of this replay that are deliberate and must not be "fixed":

  1. `ch4Adc` is sent from FEATURES["CH4"] (DeltaADC/ADC0) and NO `ch4` field is
     sent at all. The generator has no %vol quantity, and %vol and DeltaADC/ADC0
     are different quantities that happen to overlap numerically -- there is no
     conversion between them in either direction. The consequence, which is
     correct behaviour rather than a bug: evaluateAlerts' CH4 rule reads the
     absent `ch4` field, so it NEVER FIRES during replay -- hazard.thresholdSeverity
     is computed from the CO / CO2 / O2 / H2S rules alone. Whether that
     understates any given row is unknowable, precisely because no ch4Adc ->
     %vol conversion exists; the summary prints the measured breakdown rather
     than asserting one.

  2. The trained window is 10 samples at 1 Hz; live telemetry arrives at 0.5 Hz,
     so a live window spans 20 s, not 10 s. Known and accepted. Nothing here
     resamples or interpolates to paper over it. The ring buffer is count-based
     with no staleness logic, so --interval-ms changes wall-clock duration and
     nothing else about any prediction.

Requires the sidecar and the backend to already be running:
    ml/.venv/bin/python -m serving.predict_service        (port 8000)
    node server.js   from Dashboard/.../backend/          (port 4000)

Run from the ml/ directory:
    .venv/bin/python -m serving.replay_session
    .venv/bin/python -m serving.replay_session --realtime
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import synthetic_generator as sg
from eval.shift import ShiftConfig, build_dataset
from eval.train_and_evaluate_v02 import MODEL_CLASSES, N_E2_EVAL, MIN_PER_HAZARD_EVAL
from serving import gbt_predictor

REPO_ROOT = Path(__file__).resolve().parent.parent
REPLAY_DIR = Path(__file__).resolve().parent / "replays"

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:4000")
GBT_SERVICE_URL = os.environ.get("GBT_SERVICE_URL", "http://127.0.0.1:8000")

SEED = 1
WINDOWS_PER_CLASS = 10
REPLAY_CLASSES = ["Safe", "Methane_Risk", "Combined_Hazard"]

# server.js: a POST arriving after SESSION_GAP_MS (60 s, from init.js) of
# silence starts a NEW recording session, which clears the ring buffer. (Since
# 5b25ad4 the 8 s HEARTBEAT_TIMEOUT_MS only governs the dashboard's online flag,
# not session rotation.) We deliberately provoke exactly one rotation BEFORE
# row 1 so the buffer is guaranteed empty at the start of the run -- otherwise a
# previous replay's leftover rows sit in the buffer and row 1 returns a
# prediction instead of "warming_up". Inside the run the interval stays far
# below this, so the whole replay lives in one session.
SESSION_GAP_MS = 60_000
PREFLIGHT_WAIT_S = (SESSION_GAP_MS / 1000.0) + 0.4

WINDOW_SIZE = sg.WINDOW_SIZE  # 10


def http_get_json(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read())


def http_post_json(url, payload, timeout=5.0):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def check_services():
    """Both services must be up before we start. A sidecar that is down would
    surface as `service_unavailable` mid-stream, which this script treats as a
    hard failure -- better to say so up front than to replay 300 rows first."""
    ok = True
    for label, url in (("backend", BACKEND_URL), ("GBT sidecar", GBT_SERVICE_URL)):
        try:
            status, body = http_get_json(f"{url}/health")
            if status != 200 or not body.get("ok"):
                print(f"ERROR: {label} /health returned status={status} body={body}")
                ok = False
            else:
                print(f"  {label:12s} up at {url}")
        except Exception as e:
            print(f"ERROR: {label} /health unreachable at {url}: {e}")
            ok = False
    return ok


def select_windows(X_e2, y_e2):
    """First WINDOWS_PER_CLASS windows of each replay class, interleaved
    S, M, C, S, M, C, ... so consecutive windows differ in class -- a
    stuck-prediction bug then shows on window 2 rather than window 30."""
    per_class = {}
    for name in REPLAY_CLASSES:
        label = sg.CLASS_LABELS[name]
        idxs = np.flatnonzero(y_e2 == label)
        if len(idxs) < WINDOWS_PER_CLASS:
            raise SystemExit(
                f"ABORT: only {len(idxs)} windows with true label {name} in the E2 set, "
                f"need {WINDOWS_PER_CLASS}"
            )
        per_class[name] = idxs[:WINDOWS_PER_CLASS]

    order = []
    for i in range(WINDOWS_PER_CLASS):
        for name in REPLAY_CLASSES:
            order.append((int(per_class[name][i]), name))
    return order


def assert_h2s_domain(X_e2, order):
    """model_input() one-hots H2S by equality against {0, 1, 2}. A stray value
    produces three zero columns -- a valid-looking tensor and a silently wrong
    prediction -- and the sidecar 400s on it. Fail loudly before POSTing."""
    h2s_idx = sg.FEATURES["H2S"]
    bad = []
    for src_idx, name in order:
        vals = X_e2[src_idx][:, h2s_idx]
        offending = [float(v) for v in np.unique(vals) if float(v) not in (0.0, 1.0, 2.0)]
        if offending:
            bad.append((src_idx, name, offending))

    if bad:
        print("ABORT: H2S values outside {0, 1, 2} found in the selected windows.")
        for src_idx, name, offending in bad:
            print(f"  window {src_idx} ({name}): {offending}")
        raise SystemExit(2)

    print(f"  H2S domain check passed on all {len(order)} selected windows")


def row_payload(telemetry_row):
    """One telemetry tick -> the sensors object POST /api/data expects.
    Indices come from synthetic_generator.FEATURES, never hand-counted.

    NOTE the deliberate absence of `ch4`: see the module docstring. Temp and Hum
    ARE sent -- they are telemetry the system records and displays, they are
    simply never model inputs, and the ring buffer does not read them."""
    return {
        "co": float(telemetry_row[sg.FEATURES["CO"]]),
        "co2": float(telemetry_row[sg.FEATURES["CO2"]]),
        "ch4Adc": float(telemetry_row[sg.FEATURES["CH4"]]),
        "h2s": int(telemetry_row[sg.FEATURES["H2S"]]),
        "oxygen": float(telemetry_row[sg.FEATURES["O2"]]),
        "temperature": float(telemetry_row[sg.FEATURES["Temp"]]),
        "humidity": float(telemetry_row[sg.FEATURES["Hum"]]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-ms", type=int, default=50,
                        help="delay between POSTs (default 50)")
    parser.add_argument("--realtime", action="store_true",
                        help="shorthand for --interval-ms 2000 (live telemetry cadence, for demos)")
    parser.add_argument("--miner-id", default="MINER-REPLAY")
    args = parser.parse_args()

    interval_ms = 2000 if args.realtime else args.interval_ms
    if interval_ms / 1000.0 >= SESSION_GAP_MS / 1000.0:
        raise SystemExit(
            f"ABORT: --interval-ms {interval_ms} is at or above SESSION_GAP_MS "
            f"({SESSION_GAP_MS}); the server would rotate the session mid-run and "
            "clear the ring buffer between rows."
        )

    print("Service health:")
    if not check_services():
        print("\nBoth the backend and the GBT sidecar must be running. Aborting.")
        return 1

    print("\nBuilding seed 1 E2 telemetry (same call as tests/test_gbt_predictor.py)...")
    X_e2, y_e2, _ = build_dataset(
        n_total=N_E2_EVAL, seed=SEED + 2000, shifted=True, cfg=ShiftConfig(),
        realistic_priors=True, classes=MODEL_CLASSES, min_per_hazard_class=MIN_PER_HAZARD_EVAL,
    )
    print(f"  X_e2 {X_e2.shape} telemetry, y_e2 {y_e2.shape}")

    order = select_windows(X_e2, y_e2)
    assert_h2s_domain(X_e2, order)

    print(f"\nLoading published GBT (seed {SEED}) for the offline reference...")
    handle = gbt_predictor.load_published(SEED)

    # Offline reference, exactly as the already-verified predictor computes it.
    references = {}
    for src_idx, name in order:
        window = X_e2[src_idx]
        references[src_idx] = gbt_predictor.predict_window(handle, sg.model_input(window))

    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = REPLAY_DIR / f"replay_{stamp}.jsonl"

    total_rows = len(order) * WINDOW_SIZE
    print(f"\nReplaying {len(order)} windows as {total_rows} individual POSTs "
          f"at {interval_ms} ms -> {out_path.relative_to(REPO_ROOT)}")
    print(f"Waiting {PREFLIGHT_WAIT_S:.1f}s first to force a fresh server-side session "
          "(guarantees an empty ring buffer at row 1)...")
    time.sleep(PREFLIGHT_WAIT_S)

    mismatches = []
    invariant_violations = []
    checkpoints = []
    row_idx = 0

    with open(out_path, "w") as fh:
        for window_pos, (src_idx, true_name) in enumerate(order):
            window = X_e2[src_idx]

            for t in range(WINDOW_SIZE):
                row_idx += 1
                sensors = row_payload(window[t])

                status, body = http_post_json(
                    f"{BACKEND_URL}/api/data",
                    {"minerId": args.miner_id, "sensors": sensors},
                )
                if status != 200:
                    invariant_violations.append(
                        {"row": row_idx, "kind": "http_status", "detail": f"status={status} body={body}"}
                    )
                    latest = {}
                else:
                    latest = body.get("latestData", {})

                prediction = latest.get("prediction")
                reason = latest.get("predictionReason")
                window_fill = latest.get("windowFill")
                hazard = latest.get("hazard")

                is_checkpoint = (row_idx % WINDOW_SIZE == 0)

                # Invariant: "warming_up" only on rows 1-9; null everywhere
                # after. An incomplete_sample or service_unavailable mid-stream
                # means a row was dropped or the sidecar flaked, and every
                # window after it is suspect -- that is a failure, not a warning.
                expected_reason = "warming_up" if row_idx < WINDOW_SIZE else None
                if reason != expected_reason:
                    invariant_violations.append({
                        "row": row_idx, "kind": "unexpected_reason",
                        "detail": f"expected {expected_reason!r}, got {reason!r}",
                    })

                record = {
                    "row": row_idx,
                    "window_pos": window_pos,
                    "source_window_index": src_idx,
                    "tick_in_window": t,
                    "true_label_name": true_name,
                    "true_label": int(sg.CLASS_LABELS[true_name]),
                    "is_checkpoint": is_checkpoint,
                    "telemetry_sent": sensors,
                    "prediction": prediction,
                    "prediction_reason": reason,
                    "window_fill": window_fill,
                    "hazard": hazard,
                }

                if is_checkpoint:
                    # At every 10th row the ring buffer holds exactly this
                    # source window and nothing else, so it is the only row
                    # that corresponds to a real window. Rows in between hold a
                    # rolling mixture of two windows and are recorded but never
                    # asserted on -- that rolling behaviour is what live does.
                    ref = references[src_idx]
                    live_name = prediction.get("className") if prediction else None
                    matched = (live_name == ref["class_name"])
                    record["reference_prediction"] = ref
                    record["checkpoint_matched"] = matched

                    checkpoints.append({
                        "row": row_idx, "source_window_index": src_idx,
                        "true_name": true_name, "live": live_name,
                        "reference": ref["class_name"], "matched": matched,
                        "threshold_severity": (hazard or {}).get("thresholdSeverity"),
                    })

                    if not matched:
                        mismatches.append(src_idx)
                        print(f"\n  MISMATCH at row {row_idx} (source window {src_idx}, "
                              f"true label {true_name})")
                        print(f"    live prediction : {prediction}")
                        print(f"    offline ref     : {ref}")
                        print(f"    window telemetry (FEATURES order "
                              f"{list(sg.FEATURES)}):")
                        for tt in range(WINDOW_SIZE):
                            print(f"      t={tt}: {[float(v) for v in window[tt]]}")

                fh.write(json.dumps(record) + "\n")

                if interval_ms > 0:
                    time.sleep(interval_ms / 1000.0)

            if (window_pos + 1) % 6 == 0:
                print(f"  ... {window_pos + 1}/{len(order)} windows replayed")

    # ---------------- summary ----------------
    per_class = {name: {"checkpoints": 0, "matched": 0, "agrees_with_true": 0}
                 for name in REPLAY_CLASSES}
    threshold_by_class = {name: {"none": 0, "warning": 0, "danger": 0}
                          for name in REPLAY_CLASSES}
    for cp in checkpoints:
        bucket = per_class[cp["true_name"]]
        bucket["checkpoints"] += 1
        if cp["matched"]:
            bucket["matched"] += 1
        if cp["live"] == cp["true_name"]:
            bucket["agrees_with_true"] += 1
        sev = cp.get("threshold_severity")
        if sev in threshold_by_class[cp["true_name"]]:
            threshold_by_class[cp["true_name"]][sev] += 1

    total_agree = sum(b["agrees_with_true"] for b in per_class.values())

    print("\n" + "=" * 70)
    print("REPLAY SUMMARY")
    print("=" * 70)
    print(f"  rows sent            : {row_idx}")
    print(f"  checkpoints compared : {len(checkpoints)}")
    print(f"  mismatches           : {len(mismatches)}")
    print(f"  invariant violations : {len(invariant_violations)}")
    for v in invariant_violations:
        print(f"      row {v['row']}: {v['kind']} -- {v['detail']}")

    print("\n  Per-class (checkpoint rows only):")
    print(f"    {'class':18s} {'n':>3s} {'match ref':>10s} {'== true':>9s}")
    for name in REPLAY_CLASSES:
        b = per_class[name]
        print(f"    {name:18s} {b['checkpoints']:3d} {b['matched']:10d} {b['agrees_with_true']:9d}")

    print(f"\n  Live-vs-offline agreement : {len(checkpoints) - len(mismatches)}/{len(checkpoints)}"
          "   <- THIS is the pass criterion (plumbing)")
    print(f"  Live-vs-TRUE-label agreement: {total_agree}/{len(checkpoints)}"
          "   <- information only, NOT a pass criterion")
    print("     (E2 regime, synthetic. The model has never seen real sensor data;")
    print("      this run says nothing about accuracy.)")
    print("\n  thresholdSeverity at checkpoints (CH4 rule CANNOT fire -- no `ch4`")
    print("  %vol field is sent; the generator has no such quantity and there is")
    print("  no ch4Adc -> %vol conversion. CO / CO2 / O2 / H2S rules still apply):")
    print(f"    {'class':18s} {'none':>6s} {'warning':>8s} {'danger':>7s}")
    for name in REPLAY_CLASSES:
        counts = threshold_by_class[name]
        print(f"    {name:18s} {counts['none']:6d} {counts['warning']:8d} {counts['danger']:7d}")
    print("  Not an understatement claim: with the CH4 rule absent by construction,")
    print("  what %vol would have contributed is unknowable, not merely unmeasured.")
    print(f"\n  JSONL: {out_path.relative_to(REPO_ROOT)}")

    failed = bool(mismatches) or bool(invariant_violations)
    print("\n  RESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
