"""
ablation_temp_hum.py -- Are Temp and Hum carrying anything?

Pre-registered question (PC_MODEL_SPEC Sec7.6 / TINY_MODEL_SPEC Sec7.4): both
channels saturate in deployment and neither appears in any class trigger. Do
they contribute to the v0.1 model's decisions at all?

No retraining. Two independent probes on the *existing* v0.1 model:
  neutralise -- pin the channel to its Safe baseline (simulates "absent")
  permute    -- shuffle the channel across samples, preserving its marginal
                distribution but destroying any per-sample dependence

Pre-registered decision rule, fixed BEFORE seeing numbers:
  |delta macro-F1| < 0.01 on E2  -> channel carries nothing; decision falls to
                                    design argument, not measurement
  delta <= -0.01                 -> channel carries signal; keep and fix
  delta >= +0.01                 -> channel is actively harmful; drop

Run: .venv/bin/python3 -m eval.ablation_temp_hum
"""
import json, random, time
from pathlib import Path
import numpy as np

from eval import metrics
from eval._numpy_v01 import load_params, forward
from eval.shift import ShiftConfig, build_dataset
from synthetic_generator import CLASS_LABELS, FEATURES, SAFE_BASELINE

REPO_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_LABELS)
SEEDS = [11, 22, 33, 44, 55]
N_E1, N_E2 = 4000, 6000
MIN_PER_HAZARD_E2 = 120


def set_all_seeds(s):
    random.seed(s); np.random.seed(s)


def load():
    p = load_params(str(REPO_ROOT / "smart_helmet_model.keras"))
    st = np.load(REPO_ROOT / "normalization_stats.npz", allow_pickle=True)
    return p, st["feat_mean"], st["feat_std"]


def apply_condition(X, cond, rng):
    X = X.copy()
    ti, hi = FEATURES["Temp"], FEATURES["Hum"]
    if cond == "baseline":
        return X
    if "neutral" in cond:
        if "temp" in cond or "both" in cond: X[:, :, ti] = SAFE_BASELINE["Temp"]
        if "hum"  in cond or "both" in cond: X[:, :, hi] = SAFE_BASELINE["Hum"]
    if "permute" in cond:
        idx = rng.permutation(len(X))
        if "temp" in cond or "both" in cond: X[:, :, ti] = X[idx, :, ti]
        if "hum"  in cond or "both" in cond: X[:, :, hi] = X[idx, :, hi]
    return X


CONDITIONS = ["baseline", "temp_neutral", "hum_neutral", "both_neutral", "both_permute"]


def main():
    params, fmean, fstd = load()

    print("First-layer weight L2 norm per input channel (mechanistic check):")
    w = params["c1_w"]
    if w is not None:
        norms = np.linalg.norm(w, axis=(0, 2))
        order = np.argsort(-norms)
        inv = {v: k for k, v in FEATURES.items()}
        for i in order:
            print(f"   {inv[i]:<6s} {norms[i]:.4f}")
    print()

    results = {c: {"E1": [], "E2": []} for c in CONDITIONS}
    t0 = time.time()

    for seed in SEEDS:
        set_all_seeds(seed)
        rng = np.random.default_rng(seed)
        X1, y1, _ = build_dataset(n_total=N_E1, seed=seed, shifted=False, realistic_priors=False)
        X2, y2, _ = build_dataset(n_total=N_E2, seed=seed, shifted=True, cfg=ShiftConfig(),
                                  realistic_priors=True, min_per_hazard_class=MIN_PER_HAZARD_E2)
        for cond in CONDITIONS:
            for tag, X, y in (("E1", X1, y1), ("E2", X2, y2)):
                Xc = apply_condition(X, cond, rng)
                Xn = ((Xc - fmean) / fstd).astype(np.float32)
                f1 = metrics.macro_f1(y, forward(Xn, params).argmax(1), N_CLASSES)
                results[cond][tag].append(f1)
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)")

    print("\n" + "=" * 66)
    print("TEMP/HUM ABLATION -- v0.1 float, no retraining, 5 seeds")
    print("=" * 66)
    base = {t: np.mean(results["baseline"][t]) for t in ("E1", "E2")}
    print(f"{'condition':<16s} {'E1 macroF1':>18s} {'E2 macroF1':>18s} {'dE2':>9s}")
    summary = {}
    for c in CONDITIONS:
        e1 = np.array(results[c]["E1"]); e2 = np.array(results[c]["E2"])
        d = e2.mean() - base["E2"]
        summary[c] = {"E1_mean": float(e1.mean()), "E1_std": float(e1.std()),
                      "E2_mean": float(e2.mean()), "E2_std": float(e2.std()),
                      "delta_E2_vs_baseline": float(d)}
        print(f"{c:<16s} {e1.mean():>9.4f}+/-{e1.std():.4f} {e2.mean():>9.4f}+/-{e2.std():.4f} {d:>+9.4f}")

    out = REPO_ROOT / "eval" / "results" / f"ablation_temp_hum_{time.strftime('%Y%m%dT%H%M%S')}.json"
    json.dump({"seeds": SEEDS, "summary": summary,
               "weight_norms": {k: float(np.linalg.norm(w, axis=(0,2))[v]) for k, v in FEATURES.items()} if w is not None else None,
               "decision_rule": "|dE2| < 0.01 => channel carries nothing"},
              open(out, "w"), indent=2)
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
