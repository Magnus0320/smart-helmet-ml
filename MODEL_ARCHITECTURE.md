# Machine Learning Layer — Hazard Classification Model

**Smart Mining Helmet · Capstone CPG 320 · Thapar Institute of Engineering and Technology**
ML workstream: Abhimanyu Arya · 16 August 2026

This is the detailed model architecture referenced in §8 of the System Architecture document. It covers the inference topology, input contract, network, class design, and the evidence behind each of those decisions.

---

## 1. Overview

The helmet's threshold layer answers a narrow question well: *has any single gas crossed its occupational exposure limit?* That question is deterministic, auditable, and regulatory. It is already implemented and it is not being replaced.

The machine learning layer exists for the question thresholds handle badly: **does the pattern across channels indicate a developing hazard that no single channel has yet declared?** Two situations motivate it:

- **Methane versus cross-sensitivity.** The MQ-4 responds to LPG, alcohol, smoke and CO as well as methane — all present around diesel plant. Genuine methane displaces oxygen; a cross-sensitivity response does not. That is a two-channel discrimination a single-channel rule cannot make.
- **Compounding drift.** A conjunction rule over several fixed thresholds inherits the drift of every channel it reads. Where a rigid rule degrades, a model trained across the drift distribution may not.

Everything in this document follows from taking those two claims seriously enough to test them rather than assume them. Section 5 reports what happened when they were tested.

### Position in the system

```
        ON THE HELMET                     ON THE DASHBOARD HOST

  ┌──────────────────────────────┐  ┌──────────────────────────────┐
  │  7 sensors  ·  1 Hz          │  │  PC MODEL         (primary)  │
  │           │                  │  │  3-class hazard output       │
  │           ├─ threshold layer │  │            │                 │
  │           │  4 classes       │  │            ▼                 │
  │           │  always on       │  │  severity =                  │
  │           │                  │  │  max(threshold, model)       │
  │           └─ EDGE MODEL      │  │            │                 │
  │              3 classes       │  │            ▼                 │
  │              runs when the   │  │  dashboard + operator        │
  │              link is lost    │  └──────────────────────────────┘
  │           │                  │  
  │           ▼                  │  
  │  spoken alert via speaker    │  
  └──────────────────────────────┘
```

Two models share one input contract and one label space. Four of the seven alarm classes never reach either model — they are detected by the deterministic threshold layer exclusively.

---

## 2. Inference topology

| | PC model | ESP32 tiny model |
|---|---|---|
| **Runs on** | Dashboard host | On-helmet, TFLite Micro |
| **Role** | Primary | Offline-only fallback |
| **Active when** | Helmet has network link | Link lost |
| **Compute budget** | Unconstrained | ≤64 KB tensor arena, int8 |
| **Telemetry cadence** | 0.5 Hz (firmware POSTs every 2 s) | 1 Hz (full sensor cadence) |

This follows the mentor's direct request that the PC-side model be primary. The rationale is compute headroom: the dashboard host can run a materially larger model, retain longer context, and be retrained or corrected without reflashing firmware, so the higher-quality inference should run whenever the link is available. The ESP32 model exists so that hazard classification does not stop when the link does.

**What each one sees.** Both consume the same 7-column input contract (§3) and emit the same 3-class output (§4). They differ only in window horizon and in what the transport does to the data: the PC model sits behind a 0.5 Hz lossy link and therefore sees staleness that varies, while the ESP32 owns its own read schedule and sees none. `PC_MODEL_SPEC.md` §2.1.4 specifies age-annotation channels for the PC model only, for exactly that reason.

**Why demoting the on-helmet model does not weaken the safety argument.** The obvious objection is that the warning which matters most — the spoken alert through the helmet speaker — must not depend on a Wi-Fi link that may already have failed. That objection is correct, and the answer does not rest on which network model is primary:

- The deterministic threshold layer runs **on-device in every link state**.
- **Four of the seven alarm classes** (`Toxic_CO`, `Toxic_H2S`, `CO2_Buildup`, `Oxygen_Deficiency`) are detected by that layer exclusively and are not in either model's label space (§4).
- Alarms **latch with severity that cannot decrease** across a link transition.
- The edge model continues to serve the remaining three classes when the link drops.

So the miner's local warning path is independent of the topology decision. Demotion also does not lower the validation bar for the edge model, since it is still what runs when nothing else does.

> **Open interface question.** Under PC-primary, a prediction made on the dashboard host must reach the helmet speaker to drive a spoken alert. The current transport is helmet→server only (HTTP POST every 2 s); no prediction downlink is specified. Either a downlink is added, or spoken alerts for the three model classes are driven by the edge model at all times while the PC model serves the dashboard. This needs a decision before integration and is listed in §9.

---

## 3. Input contract

### 3.1 Column layout

Normative in `INFERENCE_CONTRACT.md` §2.1a. Seven columns, in this exact order:

| Col | Name | Type | Unit | Range | Source sensor |
|---|---|---|---|---|---|
| 0 | CO | continuous | ppm | 0–1000 | Winsen ZE07-CO (UART) |
| 1 | CO2 | continuous | ppm | 380–2000 | Sensirion SCD40 (I2C) |
| 2 | CH4 | continuous | normalized ADC | ≈[−1, +1] | MQ-4 (analog) |
| 3 | H2S_state_0 | one-hot | — | {0.0, 1.0} | DFRobot Fermion SEN0568 |
| 4 | H2S_state_1 | one-hot | — | {0.0, 1.0} | DFRobot Fermion SEN0568 |
| 5 | H2S_state_2 | one-hot | — | {0.0, 1.0} | DFRobot Fermion SEN0568 |
| 6 | O2 | continuous | % vol | 0–25 | DFRobot Gravity SEN0322 (I2C) |

Confirmed against `synthetic_generator.MODEL_INPUT_COLUMNS`.

**Three counts are in play and conflating any two is a defect.** The system records **7 telemetry channels** by sensor (CO, CO2, CH4, H2S, O2, Temp, Hum). The models consume **5 of those sensors**. The input tensor is **7 columns** wide, because H2S — one sensor, one validity bit — expands to three one-hot columns. Temp and Hum are recorded and displayed but are not model inputs at either the sensor or the column level (§7.3).

**H2S is one-hot, not a 0/1/2 scalar.** A scalar encoding asserts that state 2 is twice state 1 and that the levels are evenly spaced. Neither is true of a firmware detection state. Two extra columns is a cheap price for not baking a false ordinal assumption into the input.

**Invalid H2S is all-three-zero, never a false claim of state 0.** An all-zero row across columns 3–5 is unambiguously an absence; a zero-filled scalar would be indistinguishable from a genuine reading of zero. This mirrors the firmware's own rule that missing values are omitted rather than transmitted as zero.

> **Reorder hazard.** A silent reorder of this table produces a model that runs without error and predicts nonsense — there is no shape mismatch to catch it, because every column remains a valid float in a plausible range. The risk is elevated in this revision because the column *count* changed as well as the meaning of indices: Temp moved from index 6 to 5 and Hum from 7 to 6 in the telemetry list, while the model input expanded from 5 to 7 columns. Any consumer must go through `synthetic_generator.model_input()`, which performs the slice and the one-hot expansion, rather than hand-indexing.

### 3.2 Window geometry

| Property | As built | Source |
|---|---|---|
| Timesteps T | 10 | `synthetic_generator.WINDOW_SIZE` |
| Columns | 7 | `synthetic_generator.N_MODEL_INPUT_COLUMNS` |
| Input tensor | (10, 7) | `eval/train_and_evaluate_v02.py::build_model` |
| Nominal sample rate | 1 Hz | generator native |
| Window span | 10 s | derived |

`PC_MODEL_SPEC.md` §2.1.5 specifies a 5 s tick with T=24 for the PC model and T=10 for the edge model, with median sub-tick reduction and age-annotation channels. That cadence refactor is deferred (§7.5); v0.2 trains on the generator's native 10-sample, 1 Hz window. Both geometries are stated so the gap is visible rather than implied.

### 3.3 Normalisation

Per `eval/train_and_evaluate_v02.py::fit_normalization`:

- Per-column mean and standard deviation, computed **from the training split only** — not from the full dataset, and not from any evaluation split.
- Standard deviations below 1e-6 are replaced by 1.0 to avoid division by a degenerate scale.
- The three H2S one-hot columns are left unnormalised (mean forced to 0.0, std to 1.0). Standardising a binary indicator rescales it without benefit.

This is standardisation against the training distribution, **not min-max scaling against datasheet ranges**, and the distinction matters for this sensor suite. O2's decision band (19.5–21.0 % vol) is under 6 % of its nominal 0–25 range, and CO's alert thresholds sit in the bottom fraction of its 0–500 range. Min-max scaling against the datasheet range would compress the entire hazard signal into a sliver.

---

## 4. Network architecture

### 4.1 Layer stack

Read directly from `eval/train_and_evaluate_v02.py::build_model`:

```
Input (10, 7)
  │
  ├─ Conv1D(filters=24, kernel=5, padding="same")
  ├─ BatchNormalization
  ├─ ReLU
  │
  ├─ Conv1D(filters=32, kernel=3, padding="same")
  ├─ BatchNormalization
  ├─ ReLU
  │
  ├─ GlobalAveragePooling1D
  ├─ Dense(24, activation="relu")
  └─ Dense(3, activation="softmax")
```

**There is no dilation schedule.** `PC_MODEL_SPEC.md` §2.2 specifies a dilated temporal convolutional network with dilations [1, 2, 4, 8] for the PC model; that architecture was not the one trained. v0.2 trains `TINY_MODEL_SPEC.md` §3's edge CNN — two plain Conv1D layers, both stride 1, both `padding="same"` — for both roles. The dilated backbone remains specified and unbuilt (§9).

### 4.2 Receptive field against window length

Two stacked convolutions, kernel 5 then kernel 3, stride 1, no dilation:

```
RF = 1 + (5 − 1) + (3 − 1) = 7 timesteps    against    T = 10
```

The receptive field covers 7 of 10 timesteps, so no single output unit sees the full window before pooling; `GlobalAveragePooling1D` supplies whole-window context by averaging across all positions. This is comfortably matched at the current geometry, and it will not remain so:

- If the deferred cadence refactor lands at T=24, an RF of 7 covers under a third of the window.
- If the specified dilated stack lands instead, [1, 2, 4, 8] at kernel 5 gives an RF near 121 against a 24-step window — five times too long.

Either direction requires re-sizing, which is why `PC_MODEL_SPEC.md` §2.1.5 flags it as an open §2.2 change rather than an implementation detail.

### 4.3 Parameter count

Derived from the layer definitions, shown per layer so the arithmetic is checkable:

| Layer | Parameters | Trainable |
|---|---|---|
| Conv1D(24, k=5) over 7 input columns | 5 × 7 × 24 + 24 = 864 | 864 |
| BatchNormalization (24 channels) | 4 × 24 = 96 | 48 |
| Conv1D(32, k=3) over 24 channels | 3 × 24 × 32 + 32 = 2,336 | 2,336 |
| BatchNormalization (32 channels) | 4 × 32 = 128 | 64 |
| GlobalAveragePooling1D | 0 | 0 |
| Dense(24) over 32 | 32 × 24 + 24 = 792 | 792 |
| Dense(3) over 24 | 24 × 3 + 3 = 75 | 75 |
| **Total** | **4,291** | **4,179** (112 non-trainable) |

### 4.4 Normalisation layer — BatchNorm, with GroupNorm tested

**As trained:** `BatchNormalization` after each convolution.
**Also built and evaluated:** `GroupNormalization(groups=4)` (`eval/train_and_evaluate_v02_diagnostics.py`, `norm="groupnorm"`).

The alternative was tested against a specific diagnosis rather than as a general preference. BatchNorm's running mean and variance are frozen after training, fitted to the tight variance of the unshifted training distribution — `synthetic_generator.SAFE_NOISE` gives CO σ=0.5, CO2 σ=15.0 and O2 σ=0.15. The evaluation shift applies ±10–20 % multiplicative gain drift (`ShiftConfig.gain_drift_range = (0.1, 0.2)`) plus additive baseline drift, which can move inputs several training-sigma away. BatchNorm normalising against statistics that no longer describe its input is a documented failure mode under covariate shift, and it compounds through both blocks.

GroupNorm normalises per sample and so has no train/test running statistic to mismatch, making it the controlled test of that hypothesis. A third variant re-estimated BatchNorm's running statistics on the evaluation batch via unlabelled forward passes without gradient updates, to measure the BatchNorm contribution directly on otherwise-identical weights. Results in §6.

### 4.5 Training configuration

All values from `eval/train_and_evaluate_v02.py`:

| Setting | Value |
|---|---|
| Optimiser | `adam` (Keras defaults) |
| Loss | `sparse_categorical_crossentropy` |
| Epochs | 60 (max) |
| Batch size | 64 |
| Early stopping | patience 8, `restore_best_weights=True` |
| Seeds | [1, 2, 3, 4, 5], mean ± std reported |
| Training windows | 4,500, balanced across the 3 model classes |
| Split | 15 % test, then 15/85 of remainder as validation, stratified |
| Evaluation windows | 3,000 for E1, 3,000 for E2, realistic priors, ≥150 per hazard class |
| Regularisation | None — no dropout, no weight decay |

Two capabilities specified elsewhere are deliberately not built in this pass, recorded as scope decisions in the training script's own module docstring rather than discovered later: post-pooling validity injection (`TINY_MODEL_SPEC.md` §3.2) and channel-dropout augmentation (`TINY_MODEL_SPEC.md` §4.1). Both address missing-sensor robustness, which is a different question from the drift robustness this build measures. Bundling them would make attribution of any result impossible.

---

## 5. Class design

The model predicts **3 classes**. The system's alarm vocabulary remains **7**.

| | Classes |
|---|---|
| **Model output** (`synthetic_generator.MODEL_CLASSES`) | `Safe`, `Methane_Risk`, `Combined_Hazard` |
| **Alarm vocabulary** (`INFERENCE_CONTRACT.md` §2.2) | `Safe`, `Toxic_CO`, `Toxic_H2S`, `Methane_Risk`, `Oxygen_Deficiency`, `CO2_Buildup`, `Combined_Hazard` |

This is the most consequential design decision in the project, so the rule and the evidence are given in full.

### 5.1 The rule

> **A class whose label is recoverable by a single-channel threshold does not need a model.**

A learned model on such a class adds risk — a second failure mode, an opaque decision path, a training-distribution dependency — without adding capability. The test came from the hardware brief's own warning about class design, and it was applied to all seven classes rather than only where it was convenient.

### 5.2 Evidence, class by class

**`Toxic_H2S` — removed.** The SEN0568 emits states 0/1/2 and no concentration. The class is exactly `h2s_state ≥ 1`. `eval/baselines.py` implements this as `H2S_STATE_TRIGGER = 1`, guarded by `tests/test_baselines.py::test_h2s_state_trigger_fires_on_warning_or_danger`. There is no continuous quantity for a model to find structure in.

**`Toxic_CO`, `CO2_Buildup`, `Oxygen_Deficiency` — removed.** Each is `channel > cutoff`. Each has a single required channel in `INFERENCE_CONTRACT.md` §2.2 and no corroborating channel. None of their sensors (ZE07-CO, SCD40, DFRobot Gravity) has a documented cross-sensitivity problem that would give a second channel anything to corroborate against. Their rules are already the threshold baseline's own, in `eval/baselines.THRESHOLDS`: `CO > 35.0 ppm`, `CO2 > 2000.0 ppm`, `O2 < 19.5 % vol`.

**`Methane_Risk` — retained, but it failed the in-distribution test too.** The CH4→O2 displacement coupling (0.209 % vol O2 per % vol CH4) was measured against the O2 sensor's real noise (σ = 0.15) and resolution (0.1 % vol) over 100,000 trials. At the 0.5 % vol action point, on the physically honest session-relative comparison, it does not clear 3σ on either contract window:

| Window | SNR at 0.5 % vol (E2, session-relative) | Clears 3σ at |
|---|---|---|
| PC, 120 s | 1.51 | CH4 ≈ 1.0 % vol — the MQ-4's saturation ceiling |
| Edge, 50 s | 1.11 | CH4 ≈ 1.38 % vol — outside the sensor's reportable range |

A second result from the same study is a standing constraint on the system: **absolute O2 comparison is unusable at any window length.** Gain drift is a per-window draw at 20–40× the displacement signal and therefore never averages down. Any O2 corroboration must be session-relative.

Source: `eval/results/ch4_o2_corroboration_feasibility_20260816T201710.json`.

**`Combined_Hazard` — retained, and it failed the in-distribution test too.** The existing threshold-conjunction rule (`n_fired ≥ 2`) already recovers the true label from `gen_combined_hazard` at recall 0.9508 ± 0.0020, precision 0.9990 ± 0.0002 under E1, over 8,000 windows per class across 5 seeds. `gen_combined_hazard` layers full single-hazard excursions, so every training window already carries a mean of 2.38 channels past their own individual thresholds — there is no sub-threshold synergy in the label definition for a model to learn.

Source: `eval/results/combined_hazard_feasibility_20260816T200809.json`.

### 5.3 Why two classes were retained despite failing that test

Not on in-distribution grounds. `Methane_Risk` and `Combined_Hazard` are the two places where a learned model could plausibly degrade *more gracefully than a fixed threshold under sensor drift* — `Methane_Risk` because it has a second channel at all, however marginal; `Combined_Hazard` because it is inherently multi-channel and therefore the most exposed to compounding single-channel drift under a rigid conjunction rule.

The `Combined_Hazard` numbers make the case concrete. The same threshold rule that scores 0.9508 / 0.9990 recall/precision under E1 falls to **recall 0.6803 ± 0.0017, precision 0.3354 ± 0.0013 under E2**. A rule at 0.335 precision raises two false alarms for every true one, on a device worn for a full shift. Whether a trained model degrades less than that is the open question v0.2 exists to answer.

### 5.4 No hazard coverage is lost

The reduction changes *which component answers a question*, not *whether it is answered*:

- The four removed classes are never sampled into model training or evaluation. `build_dataset(classes=MODEL_CLASSES)` generates only `Safe`, `Methane_Risk` and `Combined_Hazard` windows.
- Their windows remain correctly labelled in the generator's full 7-class label space (`synthetic_generator.CLASS_LABELS` retains all seven).
- They are caught by the deterministic threshold layer, which runs independently and continuously (`eval/baselines.threshold_classify`).
- Per `INFERENCE_CONTRACT.md` §4, displayed severity is `max(threshold_severity, model_severity)`. The threshold layer is a permanent component of the system, not a benchmark the model is trying to replace.
- Spoken alerts for the four removed classes are therefore driven by the on-device threshold layer, which is available in every link state.

Nothing is relabelled `Safe`, and no hazard becomes undetectable.

---

## 6. What the model is claimed to do

### 6.1 The claim that was tested and retired

> *ML discriminates hazard states that deterministic rules cannot, in-distribution.*

**Tested and false for all seven classes as currently generated** (§5.2). This was the implicit justification for keeping any class beyond `Safe` in a model's label space, and it did not survive being checked. It is recorded as retired rather than quietly dropped: four classes moved to deterministic alarms outright, and the two retained are not exceptions to the finding.

### 6.2 The claim under test

> **v0.2 claims that a learned model degrades more gracefully than a fixed threshold under sensor drift.**

Measured by a single pre-registered gate:

> **Beat the deterministic threshold baseline in the same harness run, under the same shift configuration, at the same operating point.**

The gate is stated as a principle rather than a frozen number, deliberately. Earlier absolute targets were measured on configurations that have since changed — different class counts, different channel units, different shift magnitudes — and a frozen number can also be satisfied by a shift-configuration change that happens to depress the baseline. Requiring both sides to be measured in the same run cannot be gamed that way.

**Reporting obligation:** per-class E1 and E2, model against threshold against gradient-boosted trees, for `Methane_Risk` and `Combined_Hazard` specifically. Aggregate macro-F1 would hide exactly the per-class result the gate exists to surface.

**Reference floor.** Under E2's realised priors (90.8 / 4.6 / 4.6), a constant always-`Safe` predictor scores macro-F1 **0.3173**. Any model result below that line is a degenerate output, not a weak one, and is treated as an implementation defect rather than a measurement.

---

## 7. Current status

### 7.1 Result — pending

> **PLACEHOLDER — final training run in progress**

| Class | E1 (NN / thr / GBT) | E2 (NN / thr / GBT) | E2 gap (NN − thr) |
|---|---|---|---|
| Safe | pending | pending | pending |
| Methane_Risk | pending | pending | pending |
| Combined_Hazard | pending | pending | pending |
| macro (3 classes) | pending | pending | pending |

**No conclusion about whether the model beats the baseline is drawn in this document.** It will be filled in from the completed runs, in either direction. A result showing the threshold baseline winning is a legitimate finding and will be reported as one.

### 7.2 What the diagnostic sequence established

The first completed training run produced a degenerate output under E2. Rather than report the number, it was attributed. Four checks, each ruling something out:

| Check | Result | Rules out |
|---|---|---|
| E1 across all variants | 0.998–0.999 | Pipeline or training bug |
| `model_input()` consistency, training vs eval, every seed | Identical — column count, one-hot validity, index alignment | Silent column reorder |
| GroupNorm substitution | No better than frozen BatchNorm | BatchNorm covariate shift as *dominant* cause |
| BatchNorm recalibration on E2 statistics | Recovered nothing | Same, by a second route |
| Logit adjustment for prior mismatch | Only consistent positive Δ, ~5 % of the gap | Prior mismatch as dominant cause (it is real but small) |

Pooled confusion matrix on the best variant showed a predicted-`Safe` fraction of 1.7 % against a true rate of 90.8 %, with within-hazard discrimination still intact. That is a specific signature — near-total loss of one boundary rather than general fragility — and it is more informative than the aggregate number that prompted the investigation.

The working diagnosis is that the model was trained only on unshifted data, so it learned a boundary tight around a tightly-clustered `Safe` manifold, while the threshold rule survives the same drift because its cutoffs sit far above the `Safe` range and absorb it as margin. The final run tests that directly by training with hardware-derived drift augmentation. Augmentation magnitudes are derived from datasheet and hardware behaviour and are explicitly **not** drawn from the evaluation shift configuration, for the same reason the threshold cutoffs were re-derived analytically after being found fitted on the evaluation distribution.

### 7.3 Working

- Generator, evaluation harness and both baselines operating on the corrected 7-column / 3-class contract, 20/20 tests passing.
- Analytic derivation of CH4 threshold cutoffs from the published trigger band, with a regression test (`tests/test_baselines.py`) that fails if `baselines.py` ever drifts from the derivation.
- Adversarial-shift evaluation harness (E1 / E2 / E2_hw) with threshold and gradient-boosted-tree baselines.
- Feasibility studies for both retained classes, with results persisted to `eval/results/`.

### 7.4 In progress

- Final v0.2 training run with drift augmentation.
- Population of §7.1.

### 7.5 Not built this pass

Deferred deliberately, each with a stated reason in §8.

---

## 8. Known limitations

Stated explicitly, as each affects how results should be interpreted.

| Limitation | Impact |
|---|---|
| **MQ-4 saturates at ≈1.0 % vol** | Coincides exactly with the danger threshold. Methane's LEL is 5 % vol and mining practice acts at 20–25 % of LEL, putting the action band at 1.0–1.25 % vol — the sensor reaches the bottom of the action band and reports nothing beyond it. The model cannot distinguish 1.0 % vol from 5 % vol. |
| **`Methane_Risk` is therefore approach-and-crossing detection, not magnitude estimation** | Windows are labelled off the true concentration crossing `CH4_ACTION_POINT = 0.5 % vol`, enforced by rejection sampling, with the ceiling applied in the sensor model rather than the sampler — so a pinned reading still carries the actionable statement "≥ 1.0 % vol". O2 displacement partially compensates, because O2 keeps falling after CH4 has pinned. |
| **H2S has no concentration axis at all** | Stronger than "uncalibrated": DFRobot publish no curve, so there is no continuous quantity in any unit for the ML side to work with. No ppm figure may be produced for H2S anywhere in the system. Hazard is defined by the firmware's own state boundaries, including its ~2 s hold counter (`H2S_HOLD_TICKS = 2`) and a per-tick candidate-glitch probability of 0.03, both modelled in the generator. |
| **Temp and Hum excluded from model inputs, on a superseded measurement** | Neutralising both improved E2 macro-F1 from 0.1285 to 0.3230. That measurement is *superseded pending re-run, not reversed*: its own diagnosed mechanism was that the generator never varied them, making it a measurement of the generator rather than of the channels. The hardware brief states both MOS sensors drift with temperature and humidity, which is accepted. Reinstating the columns without first modelling that coupling would reproduce precisely the configuration already measured as harmful, so the columns stay out until the coupling work lands. |
| **Synthetic training data makes any accuracy figure an upper bound** | No real sensor recordings exist, not even a clean-air baseline. An accuracy measured by evaluating a generator's output with a model trained on that same generator is a property of the generator. It is reported as a pipeline sanity check and never as a performance claim. |
| **ADC₀ estimation error not modelled** | Affects the CH4 channel's continuous feature. Directly measurable by a power-cycle repeatability test needing no calibration gas, so this defers a measurement rather than a guess. Its omission makes E2 numbers optimistic in a stated direction. |
| **Shift magnitudes are declared, not fitted** | `ShiftConfig.gain_drift_range = (0.1, 0.2)` is a declared placeholder with no measured provenance. Results are reported at one declared operating point rather than as a sensitivity curve; the k × σ sweep that would produce the curve is deferred. |
| **Cadence refactor deferred** | v0.2 trains on the generator's native 10-sample window rather than the specified 5 s tick with T=24. The refactor changes the input representation for both models and would invalidate every number measured before it, so it is better done as a clean break than mid-evaluation. |
| **Dilated TCN specified but unbuilt** | `PC_MODEL_SPEC.md` §2.2 specifies a dilated backbone for the PC model; v0.2 trains the edge CNN for both roles. |
| **On-device figures unmeasured** | Tensor arena and inference latency have never been measured on hardware. The 54 KB arena figure in older documents is an unverified estimate for v0.1, not this model. |

---

## 9. Open items before integration

| Item | Owner | Blocks |
|---|---|---|
| Prediction downlink, or decision that spoken alerts are edge-model-driven at all times (§2) | ML + firmware | Speaker integration under PC-primary |
| Per-session ADC₀ storage — without it, historical CH4 rows are uninterpretable | Dashboard | Historical analysis, ADC₀ error model |
| Per-channel measurement provenance (monotonic counter preferred over timestamp) | Firmware | `PC_MODEL_SPEC.md` §2.1.4 age channels |
| CH4 clean-air baseline repeatability measurement (≥20 power cycles) | Firmware | Final CH4 numbers; currently a declared 0.04 placeholder |
| Trigger form in `thresholds.js` / `server.js` — rise above session baseline, not absolute level | Dashboard | Dashboard/model agreement |
| Fitted normalisation constants not persisted per seed | ML | Firmware header pair generation |
| `PC_MODEL_SPEC.md` §2.1.5 specifies a 5-column input, predating the H2S expansion to 7 | ML | Spec accuracy — contract is authoritative |

**Resolved 16 August 2026.** `INFERENCE_CONTRACT.md` §1 previously stated the inverse of §2 of this document — that the on-helmet model was "the safety authority at all times, not a fallback." It has been rewritten to match, together with five downstream dependents (`TINY_MODEL_SPEC.md` §0, `PC_MODEL_SPEC.md` §0 and §3, `INFERENCE_CONTRACT.md` §5.2, `PROJECT_NOTES.md`, `README.md`). One substantive change came out of that reconciliation rather than being a wording fix: the contract's answer to "what protects the miner when the link drops" no longer rests on which model is primary, but on the argument given in §2 — which is independent of topology and stronger than the one it replaced.

---

## Appendix — Sourcing

Every figure in this document is taken from a named source file in the `ml/` repository. Where a value is not recorded anywhere, it is listed in §9 rather than estimated.

| Artefact | Path |
|---|---|
| Column contract | `INFERENCE_CONTRACT.md` §2.1a |
| Generator, class definitions, sensor models | `synthetic_generator.py` |
| Network, training configuration | `eval/train_and_evaluate_v02.py` |
| Diagnostic variants | `eval/train_and_evaluate_v02_diagnostics.py` |
| Baselines and thresholds | `eval/baselines.py`, guarded by `tests/test_baselines.py` |
| Shift model | `eval/shift.py` |
| CH4/O2 feasibility | `eval/results/ch4_o2_corroboration_feasibility_20260816T201710.json` |
| Combined_Hazard feasibility | `eval/results/combined_hazard_feasibility_20260816T200809.json` |
| Collapse attribution | `eval/results/v02_diagnostics_20260816T211306.json`, `PC_MODEL_SPEC.md` §4.0e–§4.0f |
| Hardware characteristics | `Sensor-Alignment-Brief.md` |
