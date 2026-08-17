# PROJECT_NOTES.md — Smart Mining Helmet, ML workstream

Project working context for this repo. Read the specs before writing anything.

---

## Project

Capstone CPG 320, Thapar Institute — AI/ML powered mining safety helmet. An ESP32-S3 helmet reads
gas and physiological sensors, runs an on-device TFLite Micro classifier, and posts telemetry to a
Node backend serving a React dashboard.

ML lead: Abhimanyu Arya. Embedded: Ruhaab Sehgal. Hardware: Ujjwal Singh.
Dashboard: Srijan Kanwal. Mentors: Dr. Seemu Sharma, Dr. Nidhi Kalra.

This repo holds the ML workstream only. The dashboard, literature review and project documents
live in the separate `Capstone-Project` repo and are referenced here by name, not by path.

---

## Documents — read in this order

| File | What it governs |
|---|---|
| **`INFERENCE_CONTRACT.md`** | **Binding interface.** Feature/class ordering, units, validity semantics, structural class masking, inference record schema, severity, handoff rules. Neither model spec may redefine anything in it. |
| `TINY_MODEL_SPEC.md` | On-helmet model v0.2 — arena-constrained, offline-only fallback |
| `PC_MODEL_SPEC.md` | Dashboard-host model — unconstrained, **primary** |
| `QUANT_BUGS_NOTE.md` | Active quantization defects; handed to Srijan and Ruhaab |

**Status: approved by Abhimanyu, 9 August 2026.** Build against them.

**E2 harness: done 9 Aug. Temp/Hum ablation: done 11 Aug.** Both reviewed; see "Current state"
below. Next is the generator work in `TINY_MODEL_SPEC.md` §4.2, starting at step 0.

**Do not build the PC model or retrain the edge model until the generator changes land.** The E2
gap is a training-distribution problem, so retraining first produces a number with no explanation.

---

## The two models

- **Edge (v0.1 exists, v0.2 specified)** — 1D-CNN, int8, ~54 KB arena, **7-class** output.
  **Offline-only fallback** (contract §1, revised 16 Aug on the mentor's direction). It still needs
  *more* validation than its demotion suggests — it is what remains when everything else has failed.
- **PC (specified, not built)** — multi-head TCN. Same 7 classes, plus imputation of absent
  channels with uncertainty. **Primary** — runs whenever the link is up. Never holds *exclusive*
  alarm authority: the on-device threshold layer runs independently in every link state.

---

## Hard constraints

Orderings, units and validity semantics are **defined in `INFERENCE_CONTRACT.md` §2 and are
normative there.** Summarised here only as a reminder — if this section and the contract ever
disagree, the contract wins and this file is the bug.

- **7 telemetry channels, 5 model inputs — two different lists:**
  `[CO, CO2, CH4, H2S, O2, Temp, Hum]` is what the system measures, records and displays.
  `[CO, CO2, CH4, H2S, O2]` is what the models consume. **Temp and Hum are collected but are not
  model inputs** (measured actively harmful, 11 Aug — `TINY_MODEL_SPEC.md` §1.7). Do not remove
  them from acquisition, telemetry or storage; do not feed them to a model.
- **Class order is fixed — 7 classes:** `[Safe, Toxic_CO, Toxic_H2S, Methane_Risk,
  Oxygen_Deficiency, CO2_Buildup, Combined_Hazard]`. Both models share it deliberately — the
  inter-model agreement metric depends on it.
- **Heart rate is permanently out of scope** (contract v2.0, 9 Aug 2026), and `Health_Emergency`
  is removed with it. Not deferred — there is no physiological sensing in this system. **`Temp`
  re-indexed 6→5 and `Hum` 7→6**; code written against v1.0 indices reads the wrong channel rather
  than failing loudly. Grep for numeric feature indices before assuming a file is migrated.
- **CH4 and H2S are normalized ADC, never ppm or % vol.** Permanent, by sensor design. Any code,
  label, column comment or figure that gives them physical units is wrong.
- **Edge budget:** 64 KB arena ceiling, int8 only. `model_data.h` and
  `normalization_constants.h` are a matched pair — regenerate together, never independently.
- **Real cadence is not 1 Hz:** SCD40 0.2 Hz, O2 1 Hz, telemetry 0.5 Hz, CH4/H2S no driver.
  Model this explicitly; never silently resample.
- **A missing channel is marked invalid, never zero-filled.** Sentinel values caused the HR defect
  in `QUANT_BUGS_NOTE.md`, measured at macro-F1 0.014 with `Safe` recall 0.000. CH4 and H2S are one
  convenient default away from repeating it.

---

## Current state, honestly

**E2 has been run (9 Aug 2026) and the results are the most important context here:**

| Regime | v0.1 | |
|---|---|---|
| E1 i.i.d. synthetic | 100 % | chance 12.5 % |
| E2 shifted generator | **24.4 %** | ~2× chance |
| E2_hardware_reality | **1.4 %** | below chance |
| Threshold baseline, E2 shift | **0.458** | vs model **0.244** |

- **The 1.4 % was corruption, not weak learning** — `HR = 0` wrapped to 161.6 bpm and pinned the
  model to a constant `Health_Emergency`: recall 0.788 there, 0.000 on `Safe`. Clamping would not
  have helped (a clamped `HR = 0` reads 13.8 bpm and trips `< 50`). Resolved: the channel is gone.
- **The model loses to deterministic threshold rules, and dropping HR does not fix that.** These
  are independent findings and the second is the one that matters. Any narrative of the form "we
  found the bug, fixed it, the model works now" is false until v0.2 clears **0.458**.
- **The gap is a generator problem, not an architecture problem.** Effort belongs in
  `TINY_MODEL_SPEC.md` §4.2, not in a bigger network.
- Chance level is now **14.3 %** with 7 classes. Re-baseline before comparing to the table above.
- **Temp/Hum ablation, 11 Aug — verified on the real int8 path.** Neutralising both lifts E2 to
  **0.317–0.324** across float, int8-wrap and int8-clamp. Permuting them changes nothing on any
  path, so they carry no signal — the harm is their out-of-distribution *values*, whose drift is
  2.3σ and 2.0σ of their degenerate training spread while every other channel drifts under 0.3σ.
  Both removed from model inputs; still short of 0.458.
- **The three inference paths disagree at baseline (0.1285 / 0.1949 / 0.2441) and converge to
  within 0.007 once Temp/Hum are removed.** So "float is worse than int8" was never regularisation
  — int8 was truncating channel corruption that float propagated. **Do not interpret any
  quantisation gap until Temp/Hum are out.**
- **GBT also collapses (0.1532).** Everything learned from this generator fails under shift; only
  the threshold rules survive. The fault is the training distribution, not the model class.
- **`eval/e2_harness.py` has a latent bug:** its `np.clip` runs *after* `.astype(np.int8)`, so it
  never clamps. Every harness number to date is from the wrapping path. Fix the order before using
  it to evaluate the clamp.

Other standing facts:

- v0.1 trained and tested **entirely on synthetic data**, at 8 channels and 8 classes — both now
  wrong.
- **The edge model has never run.** No TFLite code in the firmware — no `MicroInterpreter`, no
  `model_data` include, no window builder. The C++ in `README.md` is an unexercised skeleton.
- **CH4 and H2S have no acquisition firmware.** Sensors purchased, drivers absent.
- No real sensor recordings exist at all — not even a Safe baseline.
- One live int8 overflow defect (CO) — see `QUANT_BUGS_NOTE.md`. The HR defect is resolved by scope
  change and the Temp/Hum saturation by removing them from the model; both retained there as case
  studies.
- On-device inference latency and arena have never been measured, only estimated.

---

## Working agreements

**Next task: the generator changes (`TINY_MODEL_SPEC.md` §4.2), re-running E2 after each one
individually.** E2 and the Temp/Hum ablation are both done. Start with step 0 — the migration to
5 model channels and 7 classes — then work down the list.

The goal is to *attribute* the remaining gap to specific shifts, not merely to improve it. A single
combined re-run at the end cannot tell you which change mattered, so re-run E2 after each one.

**Do not retrain before that.** Retraining on the same broken distribution produces a number
without an explanation.

**Determinism.** Seed `numpy`, `tensorflow`, `random`. Report mean ± std over ≥5 seeds. A single
run on 12 k examples is noise.

**Split by session, never by window.** Overlapping windows from continuous recordings share drift
state; random splits leak, and that is how synthetic-data work reaches 100 %.

**Never report accuracy alone.** Macro-F1, per-class recall with CIs, confusion matrix, false
alarms per hour, detection latency distribution, calibration (ECE). Safe is >99 % of real windows,
which makes accuracy meaningless.

**Always run the baselines:** the deterministic threshold rules, the edge model, and
gradient-boosted trees on window statistics. **The threshold baseline is now a measured bar at
0.458, not a formality** — v0.2 must clear it to justify existing. The thresholds stay in the
system regardless; they catch fast single-channel excursions that a long model window cannot. If
v0.2 cannot clear it, that is a publishable negative result, not a failure — report it.

**Name the evaluation regime for every number** — E1 (i.i.d. synthetic), E2 (shifted generator),
E3 (real Safe), E4 (real excursions). An unlabelled number is a viva liability.

**Notebooks are for exploration; the library is the artefact.** Reusable logic goes in `.py`
modules with tests. Strip notebook outputs before committing — `generate_dataset.ipynb` is 1.1 MB
almost entirely from stored outputs.

---

## Conventions

- Python 3.11; `numpy` / `tensorflow` / `scikit-learn` / `matplotlib` / `seaborn`. `.venv` exists.
- Config-driven training: one YAML/JSON config per experiment, saved with its results. No
  hyperparameters hardcoded in training scripts.
- Generated artefacts keep their `// Auto-generated -- do not edit by hand.` header.

## Do not

- Do not reorder features or classes, and do not assume v1.0 indices — `Temp` is 5, `Hum` is 6.
- Do not feed Temp or Hum to a model, and do not delete them from acquisition or storage.
- Do not use a validity bit to suppress an unhelpful-but-working sensor. Validity means *absent*.
- Do not reintroduce heart rate or `Health_Emergency` in any form.
- Do not give CH4 or H2S physical units anywhere.
- Do not zero-fill an absent channel.
- Do not claim the model beats rule-based detection. Measured: 0.244 vs 0.458.
- Do not edit `model_data.h` or `normalization_constants.h` by hand.
- Do not commit large binaries or notebook outputs without asking.
- Do not use "physics-informed" for this project — the generator is physics-grounded, the network
  is not. `PC_MODEL_SPEC.md` §6.1.
- Do not put a headline accuracy figure in any README without its regime and caveat.

---

## Cross-team touchpoints

Changes below need coordination, not a unilateral commit:

| Change | Notify |
|---|---|
| Edge model / `.h` regeneration, inference loop, window builder | Ruhaab |
| Telemetry schema, `/api/backfill`, `HEARTBEAT_TIMEOUT_MS`, threshold units | Srijan |
| New sensor drivers (CH4, H2S), pin map, clean-air baseline capture | Ruhaab + Ujjwal |
| HR removal across firmware, payload, DB and dashboard (`INFERENCE_CONTRACT.md` §8) | Ruhaab + Srijan |
| Anything in `INFERENCE_CONTRACT.md` §2–§4 | All three — breaking, needs a `schema_version` bump |
