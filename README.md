# Smart Mining Helmet — ML Pipeline

**Capstone Project Group 320** · AI/ML Powered Mining Safety Helmet
Thapar Institute of Engineering and Technology

An **environmental** hazard classifier for the Smart Mining Helmet. Two models over one shared
label space: an int8 1D-CNN on the ESP32-S3 via TensorFlow Lite Micro, and an unconstrained model
on the dashboard host. The host model is **primary**; the on-helmet model is an **offline-only
fallback** that takes over when the link drops. A deterministic threshold layer runs on-device
continuously, independently of both, and its alarm is `max()`'d with the model's.

Seven gas and environmental channels recorded, **five fed to the models** (as 7 input-tensor
columns — H2S is 3 one-hot columns, not 1, per the 16 August hardware-alignment pass), **seven
hazard classes in the dashboard/alarm vocabulary, three in the model's own label space**
(`Safe`, `Methane_Risk`, `Combined_Hazard` — the other four are deterministic threshold alarms;
see `INFERENCE_CONTRACT.md` §2.2 and `PC_MODEL_SPEC.md` §4.0c for why).
No physiological sensing — heart rate was removed from scope on 9 August 2026
(`INFERENCE_CONTRACT.md` v2.0). Temp and Hum are measured and stored but excluded from the models
after the 11 August ablation measured them as actively harmful (`TINY_MODEL_SPEC.md` §1.7).

---

## Status

**v0.1 — synthetic baseline, superseded by an approved v0.2 design that is not yet built.**

The v0.1 end-to-end pipeline works: generation, training, TFLite conversion, C header emission.
It is trained entirely on synthetic data and **has never been deployed** — there is no TFLite
code in the firmware yet.

| | v0.1 (built) | v0.2 (specified) |
|---|---|---|
| Architecture | 1D-CNN (Conv1D × 2 → GAP → Dense) | + per-window validity bits injected post-pooling |
| Parameters | 9,352 | ~10–12 k (est.) |
| Input | `(10, 8)` at a nominal 1 Hz | `(10, 7)` columns (H2S one-hot ×3) on a 5 s tick, 50 s span, + 5 validity bits |
| Output | 8-class softmax | **3-class** softmax (`Safe`/`Methane_Risk`/`Combined_Hazard`) + structural class masking |
| Quantization | int8, **no clamp** | int8, saturating clamp |
| `.tflite` size | 18 KB | ~20 KB (est.) |
| Tensor arena | 54 KB *(estimated, never measured)* | ≤64 KB, **to be measured on hardware** |
| Inference latency | never measured | ≤500 ms, to be measured |

### Evaluation status — E2 run 9 August 2026

Read this before quoting any number from this repo.

> ### ⚠ Every E2 number below is a STRESS TEST, not a deployment estimate (finding, 16 Aug 2026)
>
> `ShiftConfig` applies a shared **±10–20 % multiplicative gain** to every continuous channel. On
> O2 (baseline 20.9 % vol) that is **±2.09–4.18 % vol** against a decision band (19.5–21.0) just
> **1.5 % vol wide** — the perturbation is **larger than the entire band**, on a cell the system
> field-calibrates to 20.9 every session. Hardware-plausible is ±2 %, so E2's O2 gain is **5–10×
> what the hardware can produce**.
>
> Consequence: **no E2 figure in this repo — 24.4 %, 0.458, 0.513, or any later one — may be
> presented as expected field performance.** They measure survival of a shift more severe than
> deployment, which is a legitimate and demanding test, but a different claim. Deployment
> performance is E3/E4, and neither has data. Full derivation: `PC_MODEL_SPEC.md` §4.2a, per-channel
> hardware comparison §4.0g.3. **E2 itself is deliberately unchanged** — this is a labelling
> correction, not a re-run.

| Regime | What it is | v0.1 result |
|---|---|---|
| **E1** — i.i.d. synthetic | Pipeline sanity check | 100% — **not a performance claim** |
| **E2** — shifted generator | Robustness to misspecification (**stress test — see above**) | **24.4%** (chance was 12.5%) |
| **E2_hardware_reality** | E2 + real hardware constraints | **1.4%** — below chance |
| **E3** — real Safe recordings | False alarms per hour | **no real data exists** |
| **E4** — real excursions | Per-class recall on real signals | **no real data exists** |
| **Threshold baseline**, E2 shift | Deterministic rules | **0.458** vs the model's **0.244** |

Three things to take from this, and conflating them is the main way to misread the table.

1. **The 100% was exactly as hollow as advertised.** It is what you get evaluating a generator's
   output with a model trained on that generator. It must never appear as a headline result.
2. **The 1.4% was corruption, not weak learning.** Below-chance means a model pinned to one
   rarely-correct class — `Health_Emergency` recall 0.788, `Safe` recall 0.000. Caused by `HR = 0`
   wrapping to 161.6 bpm. Clamping would not have helped: a clamped `HR = 0` reads 13.8 bpm and
   trips the bradycardia branch instead. Resolved: the HR channel is gone. See
   `QUANT_BUGS_NOTE.md`.
3. **The threshold baseline beat the model, and dropping HR does not change that.** 0.244 against
   0.458 is the finding that should drive v0.2. Removing HR recovers the 1.4% toward ~24%; it does
   nothing about the gap to 45.8%. **v0.2 must clear 0.458 to justify existing.**

The gap is a *generator* problem, not an architecture problem — see `TINY_MODEL_SPEC.md` §4.2 for
where the effort goes. Chance level is now **14.3%** with 7 classes; re-baseline before comparing.

---

## Documents

The specs supersede this README wherever they disagree.

| File | Governs |
|---|---|
| **`INFERENCE_CONTRACT.md`** | **Binding interface.** Feature/class ordering, units, validity, class masking, record schema, severity, handoff. Neither model spec may redefine it. |
| `TINY_MODEL_SPEC.md` | On-helmet model v0.2 |
| `PC_MODEL_SPEC.md` | Dashboard-host model |
| `QUANT_BUGS_NOTE.md` | Active quantization defects |
| `PROJECT_NOTES.md` | Working context and conventions |

---

## Sensor suite

**Channel order (fixed, normative in `INFERENCE_CONTRACT.md` §2.1).** Seven channels are measured
and recorded; the first five are model inputs.

| Idx | Channel | Model input? | Unit | Sensor | Cadence | Driver? |
|---|---|---|---|---|---|---|
| 0 | CO | **yes** | ppm | Winsen ZE07-CO (UART) | 1 Hz | yes |
| 1 | CO2 | **yes** | ppm | Sensirion SCD40 (I2C) | 0.2 Hz | yes |
| 2 | CH4 | **yes** | **normalized ADC** | MQ-4 (analog) | ADC-limited | **no** |
| 3 | H2S | **yes** | **3 one-hot columns** | DFRobot Fermion SEN0568 (digital state 0/1/2) | 2 Hz | **no** |
| 4 | O2 | **yes** | % vol | DFRobot Gravity I2C (0x73) | 1 Hz | yes |
| 5 | Temp | no | °C | SCD40 | 0.2 Hz | yes |
| 6 | Hum | no | % RH | SCD40 | 0.2 Hz | yes |

> **Temp and Hum are recorded but not model inputs (11 Aug 2026).** The ablation measured them as
> actively harmful — neutralising both lifts E2 macro-F1 to 0.317–0.324, verified on float and on
> both int8 quantisation orders (`TINY_MODEL_SPEC.md` §1.7a). Keep collecting
> them: the SCD40 returns them free alongside CO2, and they are the covariates a future
> drift-compensation model would need for the uncalibratable CH4 and H2S channels
> (`TINY_MODEL_SPEC.md` §1.7, §1.9).

> **Heart rate removed, 9 August 2026 — permanent, not deferred.** `Temp` moved from index 6 to 5
> and `Hum` from 7 to 6. Code written against the old indices will read the *wrong channel* rather
> than failing loudly, since both are small positive floats. Migration table:
> `INFERENCE_CONTRACT.md` §8.

**CH4 and H2S are ADC-only by sensor design.** Both give an analog voltage, and converting to
ppm or % vol needs per-device calibration against reference gas this project will not have. This
is permanent, not a calibration backlog. Any code, label, column comment or figure giving those
two channels physical units is wrong.

**Two channels have no acquisition firmware.** CH4 and H2S sensors are purchased; drivers do not
exist. Those channels are permanently invalid until they do, and the classes depending on them are
structurally masked (`INFERENCE_CONTRACT.md` §2.4).

**The nominal 1 Hz is not real.** SCD40 runs at 0.2 Hz, O2 at 1 Hz, telemetry at 0.5 Hz. v0.1
trained on windows that match no real channel; v0.2 models cadence explicitly. E2 now bounds the
combined cost of this and the other generator gaps at 100% → 24.4%.

---

## Hazard classes

Fixed order, shared by both models — the inter-model agreement metric depends on it.

| Label | Class | Trigger | Requires |
|---|---|---|---|
| 0 | Safe | No hazard **among valid channels** | — |
| 1 | Toxic_CO | CO rising into 50–400 ppm | CO |
| 2 | Toxic_H2S | H2S ADC rising vs. session baseline | H2S |
| 3 | Methane_Risk | CH4 ADC rising vs. baseline, with coupled O2 drop | CH4 (O2 corroborates) |
| 4 | Oxygen_Deficiency | O2 falling toward 16–19% | O2 |
| 5 | CO2_Buildup | CO2 rising 2000–5000 ppm | CO2 |
| 6 | Combined_Hazard | Two or more hazards simultaneously | ≥2 valid hazard channels |

> **`Health_Emergency` was dropped, not redefined.** It was defined solely off HR thresholds, and
> with no physiological channel nothing remaining measures the wearer's state. Redefining it
> against gas concentrations would assert a cardiac state from evidence that does not contain one.
> A class that cannot be grounded is worse than an absent one — it would sit permanently masked and
> produce an all-zero row in every confusion matrix. Reasoning in `INFERENCE_CONTRACT.md` §2.2.

> **`Safe` does not mean "no hazard."** It means no hazard was detected among channels valid for
> that window. With CH4 and H2S unavailable, a `Safe` output is silent about methane and hydrogen
> sulphide. Any display or claim omitting the accompanying `channels_valid` mask overstates what
> the system knows.

Classes 2 and 3 were previously defined against absolute concentrations (`10–50 ppm`,
`1–5 % vol`). Those thresholds referenced quantities the hardware cannot produce and are
restated as baseline-relative (`ΔADC/ADC₀`) — standard practice for uncalibrated MOS sensors.
This requires a clean-air baseline capture at power-on, which does not exist yet
(`INFERENCE_CONTRACT.md` §6.2).

---

## Known defects

See `QUANT_BUGS_NOTE.md` for full analysis and fixes. Summary:

| # | Defect | Status |
|---|---|---|
| 1 | CO above ~397 ppm overflows int8 and wraps to the *lowest* representable value — fails toward "safe" | **Live — high severity** |
| 2 | HR = 0 saturated to 13.8 bpm (clamp applied), forcing constant `Health_Emergency`. Measured cost: **macro-F1 0.014**, `Safe` recall 0.000 | **Resolved by scope change** — channel removed |
| 3 | Temp representable only over 22.2–26.3 °C and Hum over 49.7–73.0 % RH — both saturate in normal mine conditions and carry no information | **Live — medium severity** |

Defect 1's root cause is an unclamped int8 cast; the clamp is still required. Defect 3 is upstream
in the generator — neither channel is hazard-coupled, so `SAFE_NOISE` gives them σ = 0.35 and 2.0,
making normalization razor-sharp. Clamping does not fix it.

Defect 2 is retained in `QUANT_BUGS_NOTE.md` as a case study rather than an action item. Its real
cause was never the arithmetic but representing *absence* as a *value* — a clamped `HR = 0` still
reads 13.8 bpm and still alarms forever. CH4 and H2S remain one convenient default away from
repeating it, which is why `INFERENCE_CONTRACT.md` §2.3 forbids zero-filling absent channels.

---

## Repository layout

```
ml/
├── INFERENCE_CONTRACT.md             Binding interface — read first
├── TINY_MODEL_SPEC.md                On-helmet model v0.2
├── PC_MODEL_SPEC.md                  Dashboard-host model
├── QUANT_BUGS_NOTE.md                Active defects
├── PROJECT_NOTES.md                         Working context
│
├── synthetic_generator.py            Data generation module
├── smart_helmet_dataset.npz          12,000 windows — X (12000,10,8) f32, y (12000,) i64
├── smart_helmet_model.keras          Trained v0.1
├── smart_helmet_model.tflite         Quantized v0.1
├── normalization_stats.npz           Per-feature mean/std
├── model_data.h                      Model as C array (firmware)
├── normalization_constants.h         Constants for firmware
│
├── generate_dataset.ipynb            (1) Build the dataset
├── explore_dataset.ipynb             (2) Visual sanity checks
├── train_model.ipynb                 (3) Train
└── convert_to_tflite.ipynb           (4) Quantize, emit headers
```

Notebooks run in numbered order to reproduce v0.1. **All generated artefacts reflect v0.1 and carry
the units, shapes and defects described above.** `normalization_constants.h` in particular is wrong
on four counts: 8 features and 8 classes rather than 7, CH4/H2S statistics in units that will never
occur at inference time, degenerate Temp/Hum σ, and statistics computed at 1/8 class balance rather
than deployment priors.

---

## Setup

Python 3.9+ (3.11 recommended).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy matplotlib jupyter ipykernel scikit-learn seaborn tensorflow
```

Verify:

```bash
python -c "import synthetic_generator as sg; X, y, c, f = sg.load_dataset('smart_helmet_dataset.npz'); print('OK', X.shape)"
```

Should print `OK (12000, 10, 8)` — the **v0.1** shape. v0.2 regenerates this as `(N, 10, 7)`.

---

## Firmware integration

**Not yet implemented.** There is no `MicroInterpreter`, no `model_data` include and no window
builder in the firmware. The skeleton below is a reference, not working code, and it should be
written against v0.2 headers rather than the current ones.

Three files are needed: `model_data.h`, `normalization_constants.h` (a **matched pair** —
regenerate together, never independently) and `smart_helmet_model.tflite` for inspection.

```c
#include "model_data.h"
#include "normalization_constants.h"

// Once at boot:
const tflite::Model* model = tflite::GetModel(g_smart_helmet_model_data);
static tflite::MicroInterpreter interpreter(model, op_resolver, tensor_arena, ARENA_SIZE);
interpreter.AllocateTensors();
TfLiteTensor* input  = interpreter.input(0);
TfLiteTensor* output = interpreter.output(0);

// REQUIRED: clamp. An unclamped cast overflows and wraps -- see QUANT_BUGS_NOTE.md.
static inline int8_t quantize_clamped(float x_norm, int f) {
  int32_t q = (int32_t)lroundf(x_norm / g_input_scale) + g_input_zero_point;
  if (q >  127) { g_saturation_count[f]++; q =  127; }
  if (q < -128) { g_saturation_count[f]++; q = -128; }
  return (int8_t)q;
}

// Each tick, after building the latest window:
for (int t = 0; t < SMART_HELMET_WINDOW_SIZE; t++) {
  for (int f = 0; f < SMART_HELMET_N_FEATURES; f++) {
    float x = (sensor_window[t][f] - g_feature_mean[f]) / g_feature_std[f];
    input->data.int8[t * SMART_HELMET_N_FEATURES + f] = quantize_clamped(x, f);
  }
}
interpreter.Invoke();
// Apply structural class masking (INFERENCE_CONTRACT.md 2.4) BEFORE argmax:
// any class whose required channel is invalid is suppressed.
```

**A channel with no sensor is marked invalid, never zero-filled.** Sentinel values are the direct
cause of defect 2 — a network cannot distinguish `0.0` from a measurement of zero, so absence
must travel out-of-band as a validity bit.

Recommended Arduino libraries: `Chirale_TensorFlowLite` (preferred) or `TensorFlowLite_ESP32`.
Start the tensor arena at 64 KB and tune down; the 54 KB figure is an unverified estimate.

---

## Roadmap

- [x] **v0.1** — synthetic baseline pipeline complete
- [x] **E2 harness** — shifted-generator evaluation of v0.1. Run 9 Aug 2026; results above.
- [ ] **Temp/Hum ablation** — both channels are saturated and neither is hazard-coupled. Cheap on
      the existing harness, and may delete a generator work item before anyone starts it. **Next.**
- [ ] **Generator v0.3** — 7-channel/7-class migration; sensor response model for CH4/H2S ADC;
      realistic Temp/Hum variance; true per-channel cadence; deployment class priors.
      **Re-run E2 after each change individually** so the 24.4% gets attributed, not just improved.
- [ ] **v0.2 edge model** — validity bits, channel-dropout training, structural class masking,
      clamped quantization; arena and latency measured on hardware. **Must clear 0.458.**
- [ ] **Tier 0 firmware** — CH4 and H2S drivers; clean-air baseline capture (blocking for all real
      data)
- [ ] **Tier 1 real Safe baseline** — ≥20 h across ≥5 sessions; unlocks E3. Highest value per hour
      on the project, and the data that fixes generator fidelity.
- [ ] **PC model** — multi-head TCN with imputation and uncertainty
- [ ] **On-helmet validation** in simulated mine conditions

Sequencing rationale is in `PC_MODEL_SPEC.md` §8 and `TINY_MODEL_SPEC.md` §8. The short version:
the E2 gap is a generator problem, so retraining before the generator is fixed produces a number
without an explanation.

---

## References

[1] S. R. Kawale et al., *Design and Implementation of an AI and IoT-Enabled Smart Safety Helmet
for Real-Time Environmental and Health Monitoring*, IEEE ICITEICS 2024.

Prior art, research gaps and novelty collisions are catalogued in
`../Litrature review/synthesis_memo.md` — read it before writing the paper.

> **The memo needs one correction after the HR removal.** Gap 1 rests partly on the claim that *"no
> dataset combines gas and physiological channels on one platform."* With no physiological channel,
> that half no longer describes our system. The surviving and still-valid half — that CO₂, H₂S and
> O₂ have no public wearable time-series source — is enough to carry the gap on its own. Rewrite
> Gap 1 around the gas claim and drop the PPG-DaLiA citation (DOI 10.3390/s19143079), which was
> there for the HR channel.

---

## Team

| Role | Name |
|---|---|
| Hardware integration    | Ujjwal Singh    |
| Embedded programming    | Ruhaab Sehgal   |
| Machine learning        | Abhimanyu Arya  |
| Dashboard & integration | Srijan Kanwal   |

**Mentors:** Dr. Seemu Sharma · Dr. Nidhi Kalra
