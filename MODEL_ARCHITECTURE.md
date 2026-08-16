# Model Architecture — Smart Mining Helmet Hazard Classifier

**Capstone CPG 320 · Thapar Institute of Engineering and Technology**
ML workstream: Abhimanyu Arya · Document date: 16 August 2026

Standalone technical description of the v0.2 hazard-classification model: inference topology,
input contract, network, label space, and what the model is and is not claimed to do.

Every figure in this document is taken from a named source file in the `ml/` repository. Where a
value is not recorded anywhere, it is marked **TODO** and listed in §7 rather than estimated.

---

## 1. Inference topology

Two models share one label space and one input contract.

| | **PC model** | **ESP32 tiny model** |
|---|---|---|
| Runs on | Dashboard host | On-helmet, TFLite Micro |
| Role | **Primary** | **Offline-only fallback** |
| Active when | Helmet has network link | Link lost |
| Compute budget | Unconstrained | ≤64 KB tensor arena, int8 |
| Telemetry cadence available | 0.5 Hz (firmware POSTs every 2 s) | 1 Hz (full sensor cadence) |

**This topology follows the mentor's direct request** that the PC-side model be primary and the
on-device model serve as an offline fallback. The rationale is compute headroom: the dashboard host
can run a materially larger model, retain longer context, and be retrained or corrected without
reflashing firmware, so the higher-quality inference should be the one that runs whenever the link
is available. The ESP32 model exists so that hazard classification does not stop when the link
does.

**What each one sees.** Both consume the same 7-column input contract (§2) and emit the same
3-class output (§4). They differ only in window horizon and in what the transport does to the data:
the PC model sits behind a 0.5 Hz lossy link and therefore sees staleness that varies, while the
ESP32 owns its own read schedule and sees none. `PC_MODEL_SPEC.md` §2.1.4 specifies age-annotation
channels for the PC model only, for exactly that reason.

> **Documentation conflict to resolve before submission.** `INFERENCE_CONTRACT.md` §1 currently
> states the inverse — that the on-helmet model is "the safety authority at all times, not a
> fallback." That section was written before the mentor's direction and has not been reconciled.
> The two documents must not ship disagreeing. Listed in §8.

---

## 2. Input contract

### 2.1 Column layout

Normative in `INFERENCE_CONTRACT.md` §2.1a. Seven columns, in this exact order:

| Col | Name | Type | Unit | Range | Source sensor |
|---|---|---|---|---|---|
| 0 | `CO` | continuous | ppm | 0–1000 | Winsen ZE07-CO (UART) |
| 1 | `CO2` | continuous | ppm | 380–2000 | Sensirion SCD40 (I2C) |
| 2 | `CH4` | continuous | normalized ADC, dimensionless | ≈[−1, +1] | MQ-4 (analog) |
| 3 | `H2S_state_0` | one-hot | — | {0.0, 1.0} | DFRobot Fermion SEN0568 |
| 4 | `H2S_state_1` | one-hot | — | {0.0, 1.0} | DFRobot Fermion SEN0568 |
| 5 | `H2S_state_2` | one-hot | — | {0.0, 1.0} | DFRobot Fermion SEN0568 |
| 6 | `O2` | continuous | % vol | 0–25 | DFRobot Gravity SEN0322 (I2C) |

Four continuous columns, three one-hot. Confirmed against
`synthetic_generator.MODEL_INPUT_COLUMNS`, which reads
`['CO', 'CO2', 'CH4', 'H2S_state_0', 'H2S_state_1', 'H2S_state_2', 'O2']`.

**Three different counts are in play and conflating any two is a defect.** The system records
**7 telemetry channels** by sensor (`CO, CO2, CH4, H2S, O2, Temp, Hum`). The models consume **5 of
those sensors**. The input tensor is **7 columns** wide, because H2S — one sensor, one validity
bit — expands to three one-hot columns. Temp and Hum are recorded and displayed but are not model
inputs at either the sensor or column level (§6.3).

**H2S is one-hot rather than a 0/1/2 scalar** because a scalar encoding asserts that state 2 is
twice state 1 and that the levels are evenly spaced. Neither is true of a firmware detection state.
Two extra columns is a cheap price for not baking a false ordinal assumption into the input.

**Invalid H2S is all-three-zero**, never a false claim of state 0. An all-zero row across columns
3–5 is unambiguously an absence; a zero-filled scalar would be indistinguishable from a genuine
reading of zero.

> ### Reorder hazard
>
> A silent reorder of this table produces a model that **runs without error and predicts nonsense**.
> There is no shape mismatch to catch it: every column remains a valid float in a plausible range.
>
> This is more dangerous here than in the previous contract revision, because the column *count*
> changed as well as the meaning of indices — `Temp` moved from index 6 to 5 and `Hum` from 7 to 6
> in the 7-channel telemetry list, while the model input simultaneously expanded from 5 to 7
> columns. Any consumer must go through `synthetic_generator.model_input()`, which performs a slice
> **and** a one-hot expansion, rather than hand-indexing.

### 2.2 Window geometry — as built

| Property | As built | Source |
|---|---|---|
| Timesteps `T` | **10** | `synthetic_generator.WINDOW_SIZE` |
| Columns | 7 | `synthetic_generator.N_MODEL_INPUT_COLUMNS` |
| Input tensor | `(10, 7)` | `eval/train_and_evaluate_v02.py::build_model` |
| Nominal sample rate | 1 Hz | generator native |
| Window span | 10 s | derived from the two above |

**The specified target geometry is not what was built, and the difference is deliberate.**
`PC_MODEL_SPEC.md` §2.1.5 specifies a 5 s tick with `T=24` for the PC model and `T=10` for the
edge model, with median sub-tick reduction and age-annotation channels. That cadence refactor is
deferred (§6.4); v0.2 trains on the generator's native 10-sample, 1 Hz window. Both are stated so
the gap is visible rather than implied.

### 2.3 Normalisation

Per `eval/train_and_evaluate_v02.py::fit_normalization`:

- Per-column mean and standard deviation, computed **from the training split only** — not from the
  full dataset, and not from any evaluation split.
- Standard deviations below `1e-6` are replaced by `1.0` to avoid division by a degenerate scale.
- **The three H2S one-hot columns are left unnormalised** (mean forced to 0.0, std to 1.0).
  Standardising a binary indicator rescales it without benefit.

This is standardisation against the training distribution, not min-max scaling against datasheet
ranges. That choice matters for this sensor suite: O2's decision band (19.5–21.0 % vol) is under
6 % of its nominal 0–25 range, and CO's alert thresholds sit in the bottom fraction of its 0–500
range, so min-max scaling against the datasheet range would compress the entire hazard signal into
a sliver.

Fitted mean/std values are computed per seed at runtime and are not persisted to a results file —
**TODO**, §7.

---

## 3. Network architecture

### 3.1 Layer stack

Read directly from `eval/train_and_evaluate_v02.py::build_model`:

```
Input                          (10, 7)
Conv1D(filters=24, kernel=5, padding="same")
BatchNormalization
ReLU
Conv1D(filters=32, kernel=3, padding="same")
BatchNormalization
ReLU
GlobalAveragePooling1D
Dense(24, activation="relu")
Dense(3,  activation="softmax")
```

**There is no dilation schedule.** `PC_MODEL_SPEC.md` §2.2 specifies a dilated temporal
convolutional network with dilations `[1, 2, 4, 8]` for the PC model; that architecture was not the
one trained. v0.2 trains `TINY_MODEL_SPEC.md` §3's edge CNN — two plain `Conv1D` layers, both
stride 1, both `padding="same"` — for both roles. Stated rather than glossed: the dilated backbone
remains specified and unbuilt.

### 3.2 Receptive field against window length

Two stacked convolutions, kernel 5 then kernel 3, stride 1, no dilation:

```
RF = 1 + (5 − 1) + (3 − 1) = 7 timesteps
```

against a window of `T = 10`. The receptive field covers 7 of 10 timesteps, so no single output
unit sees the full window before pooling; `GlobalAveragePooling1D` supplies whole-window context by
averaging across all positions.

This is comfortably matched, and it is worth noting because it will not remain so. If the deferred
cadence refactor lands at `T = 24`, an RF of 7 covers under a third of the window; if the specified
dilated stack lands instead, `[1, 2, 4, 8]` at kernel 5 gives an RF near 121 against a 24-step
window — five times too long. Either direction requires re-sizing, which is why `PC_MODEL_SPEC.md`
§2.1.5 flags it as an open §2.2 change rather than an implementation detail.

### 3.3 Normalisation layer — BatchNorm, with GroupNorm tested

**As trained: `BatchNormalization`**, after each convolution
(`eval/train_and_evaluate_v02.py::build_model`).

**Also built and evaluated: `GroupNormalization(groups=4)`**
(`eval/train_and_evaluate_v02_diagnostics.py::build_model`, `norm="groupnorm"`).

The reason for testing the alternative is a specific diagnosis rather than a general preference.
BatchNorm's running mean and variance are frozen after training, fit to the tight variance of the
unshifted training distribution — `synthetic_generator.SAFE_NOISE` gives CO σ=0.5, CO2 σ=15.0 and
O2 σ=0.15. The evaluation shift applies a ±10–20 % multiplicative gain drift
(`ShiftConfig.gain_drift_range = (0.1, 0.2)`) plus additive baseline drift, which can move inputs
several training-sigma away. BatchNorm normalising against statistics that no longer describe its
input is a documented failure mode under covariate shift, and it compounds through both blocks.

GroupNorm normalises per sample and so has **no** train/test running statistic to mismatch, making
it the controlled test of that hypothesis. A third variant re-estimated BatchNorm's running
statistics on the evaluation batch via unlabelled forward passes, without gradient updates, to
measure the BatchNorm contribution directly on otherwise-identical weights.

The outcome of that comparison is part of the pending evaluation and is not stated here (§5.2).

### 3.4 Parameter count

Derived from the layer definitions in §3.1. Shown per layer so the arithmetic is checkable:

| Layer | Parameters | Trainable |
|---|---|---|
| `Conv1D(24, k=5)` over 7 input columns | 5 × 7 × 24 + 24 = **864** | 864 |
| `BatchNormalization` (24 channels) | 4 × 24 = **96** | 48 |
| `Conv1D(32, k=3)` over 24 channels | 3 × 24 × 32 + 32 = **2,336** | 2,336 |
| `BatchNormalization` (32 channels) | 4 × 32 = **128** | 64 |
| `GlobalAveragePooling1D` | 0 | 0 |
| `Dense(24)` over 32 | 32 × 24 + 24 = **792** | 792 |
| `Dense(3)` over 24 | 24 × 3 + 3 = **75** | 75 |
| **Total** | **4,291** | **4,179** (112 non-trainable) |

Not read from a Keras `model.summary()` — computed from the layer definitions, because no summary
is persisted to a results file (**TODO**, §7).

### 3.5 Output head and training configuration

`Dense(3, activation="softmax")` over the label space in §4. All values from
`eval/train_and_evaluate_v02.py`:

| Setting | Value |
|---|---|
| Optimiser | `adam` (Keras defaults) |
| Loss | `sparse_categorical_crossentropy` |
| Epochs | 60 (max) |
| Batch size | 64 |
| Early stopping | patience 8, `restore_best_weights=True` |
| Seeds | `[1, 2, 3, 4, 5]`, mean ± std reported |
| Training windows | 4,500, balanced across the 3 model classes |
| Split | 15 % test, then 15/85 of the remainder as validation, stratified |
| Evaluation windows | 3,000 for E1, 3,000 for E2, realistic priors, ≥150 per hazard class |
| Regularisation | **None** — no dropout, no weight decay |

Two capabilities specified elsewhere are **deliberately not built in this pass**, recorded as scope
decisions in the training script's own module docstring rather than discovered later: post-pooling
validity injection (`TINY_MODEL_SPEC.md` §3.2) and channel-dropout augmentation
(`TINY_MODEL_SPEC.md` §4.1). Both address missing-sensor robustness, which is a different question
from the drift robustness this build measures.

---

## 4. Label space

**The model predicts 3 classes. The system's alarm vocabulary remains 7.**

| | Classes |
|---|---|
| Model output (`synthetic_generator.MODEL_CLASSES`) | `Safe`, `Methane_Risk`, `Combined_Hazard` |
| Alarm vocabulary (`INFERENCE_CONTRACT.md` §2.2) | `Safe`, `Toxic_CO`, `Toxic_H2S`, `Methane_Risk`, `Oxygen_Deficiency`, `CO2_Buildup`, `Combined_Hazard` |

### 4.1 The test that produced the split

The reduction follows one rule, applied uniformly:

> **A class whose label is recoverable by a single-channel threshold does not need a model.**
> A learned model on such a class adds risk — a second failure mode, an opaque decision path, a
> training-distribution dependency — without adding capability.

This test came from the hardware brief's own warning about class design and was applied to all
seven classes rather than only where it was convenient.

### 4.2 Evidence, class by class

**`Toxic_H2S` — removed. One line of code.** The SEN0568 emits states 0/1/2 and no concentration.
The class is exactly `h2s_state ≥ 1`. `eval/baselines.py` implements this as
`H2S_STATE_TRIGGER = 1`, guarded by
`tests/test_baselines.py::test_h2s_state_trigger_fires_on_warning_or_danger`. There is no
continuous quantity for a model to find structure in.

**`Toxic_CO`, `CO2_Buildup`, `Oxygen_Deficiency` — removed. Each is `channel > cutoff`.** Each has
a single required channel in `INFERENCE_CONTRACT.md` §2.2 and **no corroborating channel**. None of
their sensors (ZE07-CO, SCD40, DFRobot Gravity) has a documented cross-sensitivity problem that
would give a second channel anything to corroborate against. Their rules are already the threshold
baseline's own, in `eval/baselines.THRESHOLDS`: `CO > 35.0 ppm`, `CO2 > 2000.0 ppm`,
`O2 < 19.5 % vol`.

**`Methane_Risk` — retained, but it failed the in-distribution test too.** The CH4→O2 displacement
coupling (0.209 % vol O2 per % vol CH4) was measured against the O2 sensor's real noise (σ = 0.15)
and resolution (0.1 % vol) over 100,000 trials. At the 0.5 % vol action point, on the physically
honest session-relative comparison, it does not clear 3σ on either contract window:

| Window | SNR at 0.5 % vol (E2, session-relative) | Clears 3σ at |
|---|---|---|
| PC, 120 s | 1.51 | CH4 ≈ 1.0 % vol — the MQ-4's saturation ceiling |
| Edge, 50 s | 1.11 | CH4 ≈ 1.38 % vol — outside the sensor's reportable range |

Source: `eval/results/ch4_o2_corroboration_feasibility_20260816T201710.json`,
`eval/ch4_o2_corroboration_feasibility.py`.

**`Combined_Hazard` — retained, and it failed the in-distribution test too.** The existing
threshold-conjunction rule (`n_fired ≥ 2`) already recovers the true label from
`gen_combined_hazard` at **recall 0.9508 ± 0.0020, precision 0.9990 ± 0.0002** under E1, over 8,000
windows per class across 5 seeds. `gen_combined_hazard` layers full single-hazard excursions, so
every training window already carries a mean of **2.38** channels past their own individual
thresholds — there is no sub-threshold synergy in the label definition for a model to learn.
Source: `eval/results/combined_hazard_feasibility_20260816T200809.json`,
`eval/combined_hazard_feasibility.py`.

### 4.3 Why two classes were retained despite failing that test

Not on in-distribution grounds. `Methane_Risk` and `Combined_Hazard` are the two places where a
learned model could plausibly degrade *more gracefully than a fixed threshold under sensor drift* —
`Methane_Risk` because it has a second channel at all, however marginal; `Combined_Hazard` because
it is inherently multi-channel and therefore the most exposed to compounding single-channel drift
under a rigid conjunction rule.

The `Combined_Hazard` numbers make the case concrete. The same threshold rule that scores
0.9508/0.9990 recall/precision under E1 falls to **recall 0.6803 ± 0.0017, precision 0.3354 ±
0.0013 under E2**. A rule at 0.335 precision raises two false alarms for every true one, on a
device worn for a full shift. Whether a trained model degrades less than that is the open question
v0.2 exists to answer (§5).

### 4.4 No hazard coverage is lost

This is the part most easily misread, so it is stated explicitly:

- The four removed classes are **never sampled into model training or evaluation**.
  `build_dataset(classes=MODEL_CLASSES)` generates only `Safe`, `Methane_Risk` and
  `Combined_Hazard` windows.
- Their windows are **still correctly labelled** in the generator's full 7-class label space
  (`synthetic_generator.CLASS_LABELS` retains all seven).
- They are caught by the **deterministic threshold layer**, which runs independently and
  continuously (`eval/baselines.threshold_classify`).
- Per `INFERENCE_CONTRACT.md` §4, displayed severity is `max(threshold_severity, model_severity)`.
  The threshold layer is a permanent component of the system, not a benchmark the model is trying
  to replace.
- **Nothing is relabelled `Safe`,** and no hazard becomes undetectable. The reduction changes which
  component answers a question, not whether it is answered.

---

## 5. What the model is claimed to do

### 5.1 The claim that was tested and retired

> ~~ML discriminates hazard states that deterministic rules cannot, in-distribution.~~

**Tested and false for all seven classes as currently generated** (§4.2). This was the implicit
justification for keeping any class beyond `Safe` in a model's label space, and it did not survive
being checked. Recording it as retired rather than quietly dropping it: the four classes moved to
deterministic alarms outright, and the two retained are not exceptions to the finding.

### 5.2 The claim that is being tested

> **v0.2 claims that a learned model degrades more gracefully than a fixed threshold under sensor
> drift.**

Measured by a single pre-registered gate:

> **Beat the deterministic threshold baseline in the same harness run, under the same shift
> configuration, at the same operating point.**

The gate is stated as a principle rather than a frozen number deliberately. Earlier absolute
targets were measured on configurations that have since changed — different class counts, different
channel units, different shift magnitudes — and a frozen number can also be satisfied by a shift
configuration change that happens to depress the baseline. Requiring both sides to be measured in
the same run cannot be gamed that way.

**Reporting obligation:** per-class E1 *and* E2, model against threshold against gradient-boosted
trees, for `Methane_Risk` and `Combined_Hazard` specifically. Aggregate macro-F1 would hide exactly
the per-class result the gate exists to surface.

### 5.3 Result — PENDING

> ### PLACEHOLDER — v0.2 training runs are still executing
>
> | Class | E1 (NN / thr / GBT) | E2 (NN / thr / GBT) | E2 gap (NN − thr) |
> |---|---|---|---|
> | `Safe` | *pending* | *pending* | *pending* |
> | `Methane_Risk` | *pending* | *pending* | *pending* |
> | `Combined_Hazard` | *pending* | *pending* | *pending* |
> | macro (3 classes) | *pending* | *pending* | *pending* |
>
> The most recent completed run produced a **degenerate output distribution under E2** — the model
> predicted `Safe` on approximately none of 3,000 evaluation windows and split its remaining
> probability mass roughly evenly between the two hazard classes independent of the true class.
> That is a diagnosable failure signature, not a performance measurement, and it is under
> attribution: candidate mechanisms are frozen BatchNorm statistics under covariate shift (§3.3)
> and an unaddressed train/evaluation class-prior mismatch — training used balanced 33.3/33.3/33.3
> priors while the E2 evaluation set realises 90.8/4.6/4.6.
>
> **No conclusion about whether the model beats the baseline is drawn in this document.** It will be
> filled in from the completed runs, in either direction. A result showing the threshold baseline
> winning is a legitimate finding and will be reported as one.
>
> Attribution runs exist in `eval/results/v02_diagnostics_20260816T211306.json` and are written up
> in `PC_MODEL_SPEC.md` §4.0e; whether that write-up is final is the open question in §7.

---

## 6. Known limitations

Stated here rather than left for a reader to discover.

### 6.1 The MQ-4 saturates exactly where the danger threshold sits

The fitted methane sensor is an **MQ-4**, which saturates at approximately **1.0 % vol**
(`synthetic_generator.CH4_SATURATION_CEILING = 1.0`). Methane's lower explosive limit is 5 % vol
and mining practice acts at 20–25 % of LEL, which puts the action band at 1.0–1.25 % vol. The
sensor therefore reaches the *bottom* of the action band and reports nothing beyond it.

Consequences, in order of importance:

- **The model cannot distinguish 1.0 % vol from 5 % vol** — action point from explosive limit.
  Above the ceiling every reading is identical.
- `Methane_Risk` is consequently defined as **approach-and-crossing detection**, not magnitude
  estimation. Windows are labelled off the true concentration crossing
  `CH4_ACTION_POINT = 0.5 % vol`, enforced by rejection sampling in
  `synthetic_generator.gen_methane_risk`, with the ceiling applied in the sensor model rather than
  in the sampler — so a pinned reading still carries the actionable statement "≥ 1.0 % vol".
- The O2 displacement coupling partially compensates, because O2 keeps falling after CH4 has
  pinned. §4.2 shows that corroboration is real but marginal at the decision point.

This is a hardware limitation to state, not a modelling problem to solve.

### 6.2 H2S has no concentration axis at all

The SEN0568 emits states 0/1/2 and DFRobot publish no calibration curve. This is stronger than
"uncalibrated": there is no continuous quantity, in any unit, that the ML side could work with.

- No ppm figure may be produced for H2S anywhere in the system — any such number would be invented.
- H2S hazard is defined by the firmware's own state boundaries and nothing else.
- The generator models the state sequence directly, including the firmware's ~2 s hold counter
  (`synthetic_generator.H2S_HOLD_TICKS = 2`) and a per-tick candidate-glitch probability of 0.03.

### 6.3 Temp and Hum are excluded from model inputs, on a superseded measurement

Both are recorded in telemetry and displayed, and neither is a model input. The measurement that
justified excluding them found that neutralising both improved E2 macro-F1 from 0.1285 to 0.3230.

**That measurement is superseded pending re-run, not reversed.** Its own diagnosed mechanism was
that the generator never varied them — `Hum` was touched by no class generator and `Temp` only by a
class that has since been deleted — which makes it a measurement of the generator, not of the
channels. The hardware brief states that both MOS sensors drift with temperature and humidity,
which is a hardware fact and is accepted. Reinstating the columns without first modelling that
coupling in the *training* generator would reproduce precisely the configuration already measured
as harmful, so the columns stay out until the coupling work lands.

### 6.4 Synthetic training data makes any accuracy figure an upper bound

**No real sensor recordings exist** — not even a clean-air baseline. Every number in this project
comes from a generator.

An accuracy measured by evaluating a generator's output with a model trained on that same generator
is a property of the generator. It is reported as a pipeline sanity check and never as a
performance claim. The step that fixes this is collecting real baseline recordings from the
assembled helmet and validating against them; nothing else substitutes.

### 6.5 Deferred items, and why deferring each is defensible

| Deferred | Why it is defensible to defer |
|---|---|
| **`ADC₀` estimation-error model** | Affects only the CH4 channel's continuous feature. Its magnitude is directly measurable by a power-cycle repeatability test that needs no calibration gas, so deferring it defers a *measurement*, not a guess. Omitting it makes E2 numbers optimistic in a stated direction. |
| **k × σ shift-magnitude sweep** | The shift magnitudes are declared placeholders, not fitted values. The sweep quantifies sensitivity to them; without it, results are reported at one declared operating point rather than as a curve. Stating the operating point preserves honesty at lower cost. |
| **Temp/Hum coupling model** | The substantive work is making `R₀` a function of temperature and humidity in the training generator. Until that exists, reinstating the columns is measurably harmful (§6.3), so deferring the coupling and the columns together is self-consistent. |
| **Cadence refactor (5 s tick, median reduction, age channels)** | v0.2 trains on the generator's native 10-sample window (§2.2). The refactor changes the input representation for both models and would invalidate every number measured before it, so it is better done as a clean break than mid-evaluation. |
| **Validity injection and channel-dropout augmentation** | Both address missing-sensor robustness, a different question from the drift robustness v0.2 measures. Bundling them would make attribution of any result impossible. |

---

## 7. TODO — values not recorded anywhere

Listed rather than estimated, per the sourcing rule at the head of this document.

1. **Fitted normalisation constants** (per-column mean/std). Computed per seed at runtime in
   `fit_normalization`; not persisted to any results file. Needed for the firmware header pair.
2. **Keras `model.summary()` output.** The parameter count in §3.4 is derived arithmetic from the
   layer definitions, not read from a summary. Worth persisting one for the report appendix.
3. **Measured tensor arena and on-device inference latency.** Never measured on hardware; the 54 KB
   arena figure that appears in older documents is an unverified estimate for the v0.1 model, not
   this one.
4. **Final E2 results table** (§5.3) — pending completion of the training runs.
5. **Status of `PC_MODEL_SPEC.md` §4.0e.** That section reports attribution runs concluding that
   neither BatchNorm statistics nor prior mismatch was the dominant cause. Whether it is final or
   itself superseded by the runs still executing needs confirmation before either is cited in the
   report.
6. **`gain_drift` magnitude provenance.** `ShiftConfig.gain_drift_range = (0.1, 0.2)` is a declared
   placeholder; no measured source is recorded for it.

---

## 8. Documentation conflicts to reconcile before submission

1. **`INFERENCE_CONTRACT.md` §1 states the inverse of §1 of this document** — that the on-helmet
   model is the safety authority at all times and explicitly "not a fallback." This document follows
   the mentor's requested topology. One of the two must be amended; they must not ship disagreeing.
2. **`PC_MODEL_SPEC.md` §2.1.5 specifies a 5-column model input**, predating the H2S one-hot
   expansion to 7 columns in `INFERENCE_CONTRACT.md` §2.1a. The contract is authoritative; the PC
   spec section is stale.
3. **`PC_MODEL_SPEC.md` §2.2 specifies a dilated TCN backbone** that was not built. v0.2 trains the
   edge CNN for both roles (§3.1).
