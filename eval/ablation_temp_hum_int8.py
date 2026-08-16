"""
ablation_temp_hum_int8.py -- verification re-run of the Temp/Hum ablation on the
REAL int8 deployment path (LiteRT / TFLite kernels), not the NumPy float
reimplementation used in eval/ablation_temp_hum.py.

Verification only. No architecture change, no retraining. Same seeds, same
shift config, same pre-registered decision rule as the float run:
    |delta macro-F1| < 0.01 on E2 -> channel carries nothing
    delta <= -0.01                -> carries signal, keep
    delta >= +0.01                -> actively harmful, drop

Gate: this run must first reproduce the original TF harness int8 numbers
(E1 0.9999 +/- 0.0002, E2 0.2441 +/- 0.0052) before its ablation deltas mean
anything. If validation fails, stop.

Run: python3 -m eval.ablation_temp_hum_int8
"""
import json, random, time
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from eval import metrics
from eval.shift import ShiftConfig, build_dataset
from synthetic_generator import CLASS_LABELS, FEATURES, SAFE_BASELINE

REPO_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_LABELS)
SEEDS = [11, 22, 33, 44, 55]
N_E1, N_E2 = 4000, 6000
MIN_PER_HAZARD_E2 = 120
CONDITIONS = ["baseline", "temp_neutral", "hum_neutral", "both_neutral", "both_permute"]

# Reference values from eval/results/e2_v0.1_20260809T121820.json (tf.lite path)
REF = {"E1": (0.9999, 0.0002), "E2": (0.2441, 0.0052)}


class Int8Model:
    """Real LiteRT int8 interpreter. Batched only for speed -- kernels are
    per-sample identical to the batch-1 path the harness used."""

    def __init__(self, path):
        self.path = str(path)
        self._it = None
        self._n = None

    def _ensure(self, n):
        if self._n == n:
            return
        it = Interpreter(model_path=self.path)
        ind = it.get_input_details()[0]
        shape = list(ind["shape"]); shape[0] = n
        it.resize_tensor_input(ind["index"], shape)
        it.allocate_tensors()
        self._it, self._n = it, n
        self.ind = it.get_input_details()[0]
        self.outd = it.get_output_details()[0]

    def predict(self, X_norm, mode="wrap"):
        """mode='wrap'  reproduces eval/e2_harness.py exactly: .astype(int8)
                        happens BEFORE np.clip, so the clip is a no-op and
                        out-of-range values wrap. This is the current
                        (defective) deployment path.
           mode='clamp' is the corrected path QUANT_BUGS_NOTE.md specifies."""
        self._ensure(len(X_norm))
        s, z = self.ind["quantization"]
        os_, oz = self.outd["quantization"]
        raw = np.round(X_norm / s + z)
        if mode == "wrap":
            q = np.clip(raw.astype(np.int8), -128, 127)
        else:
            q = np.clip(raw, -128, 127).astype(np.int8)
        self._it.set_tensor(self.ind["index"], q)
        self._it.invoke()
        probs = (self._it.get_tensor(self.outd["index"]).astype(np.float32) - oz) * os_
        return probs.argmax(1)


def apply_condition(X, cond, rng):
    X = X.copy()
    ti, hi = FEATURES["Temp"], FEATURES["Hum"]
    if cond == "baseline":
        return X
    if "neutral" in cond:
        if "temp" in cond or "both" in cond: X[:, :, ti] = SAFE_BASELINE["Temp"]
        if "hum" in cond or "both" in cond:  X[:, :, hi] = SAFE_BASELINE["Hum"]
    if "permute" in cond:
        idx = rng.permutation(len(X))
        if "temp" in cond or "both" in cond: X[:, :, ti] = X[idx, :, ti]
        if "hum" in cond or "both" in cond:  X[:, :, hi] = X[idx, :, hi]
    return X


def main():
    model = Int8Model(REPO_ROOT / "smart_helmet_model.tflite")
    st = np.load(REPO_ROOT / "normalization_stats.npz", allow_pickle=True)
    fm, fs = st["feat_mean"], st["feat_std"]
    norm = lambda X: ((X - fm) / fs).astype(np.float32)

    results = {c: {k: [] for k in ("E1_wrap","E1_clamp","E2_wrap","E2_clamp")} for c in CONDITIONS}
    t0 = time.time()
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        X1, y1, _ = build_dataset(n_total=N_E1, seed=seed, shifted=False, realistic_priors=False)
        X2, y2, _ = build_dataset(n_total=N_E2, seed=seed, shifted=True, cfg=ShiftConfig(),
                                  realistic_priors=True, min_per_hazard_class=MIN_PER_HAZARD_E2)
        for cond in CONDITIONS:
            for tag, X, y in (("E1", X1, y1), ("E2", X2, y2)):
                Xn = norm(apply_condition(X, cond, rng))
                for mode in ("wrap", "clamp"):
                    f1 = metrics.macro_f1(y, model.predict(Xn, mode), N_CLASSES)
                    results[cond][tag + "_" + mode].append(f1)
        print(f"  seed {seed} done ({time.time()-t0:.1f}s)")

    # ---- validation gate ----
    print("\n" + "=" * 68)
    print("VALIDATION -- int8 baseline must reproduce the TF harness")
    print("=" * 68)
    ok = True
    for tag in ("E1", "E2"):
        got = np.array(results["baseline"][tag + "_wrap"]); ref_m, ref_s = REF[tag]
        within = abs(got.mean() - ref_m) <= max(3 * ref_s, 0.005)
        ok &= within
        print(f"  {tag}: measured {got.mean():.4f} +/- {got.std():.4f}   "
              f"reference {ref_m:.4f} +/- {ref_s:.4f}   {'MATCH' if within else 'MISMATCH'}")
    if not ok:
        print("\nVALIDATION FAILED -- ablation deltas not trustworthy. Stopping.")
        return
    print("  -> int8 path validated; ablation deltas below are on the real deployment path.")

    print("\n" + "=" * 68)
    print("TEMP/HUM ABLATION -- v0.1 REAL int8 (LiteRT), 5 seeds, no retraining")
    print("=" * 68)
    summary = {}
    for mode in ("wrap", "clamp"):
        base = np.mean(results["baseline"]["E2_" + mode])
        label = "WRAP (harness / current defective path)" if mode == "wrap" else "CLAMP (corrected path, v0.2)"
        print(f"\n--- {label} ---")
        print(f"{'condition':<16s}{'E1 macro-F1':>20s}{'E2 macro-F1':>20s}{'dE2':>10s}")
        print("-" * 68)
        for c in CONDITIONS:
            e1 = np.array(results[c]["E1_" + mode]); e2 = np.array(results[c]["E2_" + mode])
            d = e2.mean() - base
            summary[f"{mode}/{c}"] = {"E1_mean": float(e1.mean()), "E1_std": float(e1.std()),
                                      "E2_mean": float(e2.mean()), "E2_std": float(e2.std()),
                                      "delta_E2_vs_baseline": float(d)}
            print(f"{c:<16s}{e1.mean():>11.4f}+/-{e1.std():.4f}{e2.mean():>11.4f}+/-{e2.std():.4f}{d:>+10.4f}")

    out = REPO_ROOT / "eval" / "results" / f"ablation_temp_hum_int8_{time.strftime('%Y%m%dT%H%M%S')}.json"
    json.dump({"path": "real int8 LiteRT interpreter", "seeds": SEEDS,
               "validation_reference": REF, "summary": summary}, open(out, "w"), indent=2)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
