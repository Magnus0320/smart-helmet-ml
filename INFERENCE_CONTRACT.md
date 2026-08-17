# INFERENCE_CONTRACT.md — Edge/PC Interface Contract

**Capstone CPG 320 · AI/ML Powered Mining Safety Helmet · Thapar Institute**
Owner: Abhimanyu Arya · Reviewers: Ruhaab Sehgal (firmware), Srijan Kanwal (dashboard)
**`schema_version: 2.0`** · Status: **APPROVED 9 August 2026**

> **BREAKING CHANGE — v1.0 → v2.0 (9 August 2026).** Heart rate is permanently out of scope.
> Channels drop from 8 to 7, `Temp` and `Hum` re-index, `Health_Emergency` is removed and classes
> drop from 8 to 7. Every producer and consumer must be updated together. See §8.

---

## 0. What this document is and why it is separate

Two models produce hazard inferences: the on-helmet TFLite Micro model (`TINY_MODEL_SPEC.md`) and
the dashboard-host model (`PC_MODEL_SPEC.md`). This file defines everything they must agree on —
record schema, orderings, severity semantics, and the rules governing transitions between them.

It is separate from both model specs deliberately. If the contract lived inside either, the other
would drift from it. Neither model spec may redefine anything here; they reference it.

**This contract is also the project's primary claimed contribution.** The two-tier architecture
with an explicit degradation contract is what is novel — not the network architectures. Treat it
as a publishable artefact, not internal plumbing.

Change control: any change to §2, §3 or §4 is breaking and requires sign-off from all three
reviewers plus a `schema_version` bump.

---

## 1. The governing principle

**Revised 16 August 2026 on the project mentor's direction.** This section previously designated the
on-helmet model the safety authority at all times and the PC model an enrichment layer. That is
inverted below. `MODEL_ARCHITECTURE.md` §1 is the authoritative statement of the topology and this
section now matches it.

> **The PC model is primary and runs whenever the helmet has a network link. The on-helmet model is
> an offline-only fallback: it takes over inference when the link is lost, and hands back when it
> returns. The deterministic threshold layer runs continuously on-device, independently of both.**

*Rationale:* the dashboard host has unconstrained compute. It can run a materially larger model,
hold longer context, and be retrained or corrected without reflashing firmware. The higher-quality
inference should therefore be the one that runs whenever it can. The on-helmet model exists so that
classification does not stop when the link does.

**What protects the miner when the link drops — answered structurally, not by model ranking.** This
question does not depend on which model is designated primary, because **the protective function is
not carried by either of them alone**:

1. The **deterministic threshold layer runs on-device, continuously, in every link state.** It is
   not a benchmark and not a fallback — per §4, displayed severity is
   `max(threshold, edge, pc)`, so the threshold layer's alarm is always live. Four of the seven
   alarm classes (`Toxic_CO`, `Toxic_H2S`, `Oxygen_Deficiency`, `CO2_Buildup`) are detected by it
   exclusively and are not in either model's label space at all (§2.2).
2. The **on-helmet model continues inferring** across the transition, on its normal tick.
3. **Alarms latch and severity never decreases across a transition** (§5.4).

So link loss degrades *telemetry and inference quality*, never *alarm coverage*. That is a stronger
answer than the previous framing gave, because it does not rest on a claim about which network
model is better.

**Corollary that survives the inversion unchanged.** The on-helmet model still runs in the
condition where nothing else is available, so *"it's only the fallback"* remains unavailable as a
reason to validate it less. Its arena, latency and quantisation behaviour must be measured on
hardware regardless of its demotion — see `TINY_MODEL_SPEC.md` §5.

---

## 2. Canonical orderings — normative

Fixed. These appear in the generator, both models, the C headers, the firmware loop, the telemetry
payload and the database. Reordering silently corrupts every downstream consumer.

### 2.0 Hardware alignment — 16 August 2026, AUTHORITATIVE OVER §2.1 BELOW

`Sensor-Alignment-Brief.md` (Srijan, 16 Aug) describes the hardware as actually wired and measured
from firmware. It takes precedence over every prior assumption in this document. Two corrections
are factual and unconditional; the third is a branch awaiting Srijan's answer.

**Correction 1 — the CH4 and H2S parts are not what this contract says they are.**

| Channel | Contract said | Actually fitted | Consequence |
|---|---|---|---|
| CH4 | Figaro NGM2611-E13 — *factory-calibrated* per `items list.pdf` | **MQ-4**, uncalibrated MOS | Different sensor class entirely. Saturates at 1.0 % vol; % vol only via a community curve-fit of the datasheet graph; cross-sensitive to LPG, alcohol, smoke and CO |
| H2S | DFRobot Fermion MEMS, 0.5–50 ppm | **DFRobot Fermion SEN0568** | Outputs **state 0/1/2 only**, 2 Hz. Manufacturer states the part is qualitative and publishes no calibration curve |

This was a hardware substitution the ML workstream was not told about. Every §2.1 row, every
`SENSOR_RESPONSE_PARAMS` entry and every part name in `README.md` and the paper is wrong until
corrected. Fix the names before anything else — a report that misidentifies its own sensors is a
viva failure independent of any modelling question.

**Correction 2 — H2S has no calibration curve at all, which is stronger than "ADC-only".**

For CH4 there is at least a community curve-fit (bad, but it exists). For H2S DFRobot publish
nothing. So even under branch (a) below, **there is no honest mapping from an H2S ratio to a
concentration**, and H2S hazard cannot be defined by reference to ppm in any form — including
internally in the generator. It must be defined by the firmware's own state boundaries.

This retires the 20 ppm OSHA PEL derivation and the generator's 10–50 ppm H2S range. Both assumed
a concentration axis that does not exist for this part.

**Branch — pending Srijan.** The question is whether firmware can expose the pre-threshold
resistance ratio. Note the brief already says the firmware *computes* one for H2S: *"The firmware
derives the state from a resistance ratio against a clean-air baseline, with hold counters
requiring ~2 s of consistent readings."* So the quantity exists internally; the question is
purely whether it is exposed. Branch (a) is more likely than it looks.

#### Branch (a) — raw ratio exposed for both channels

| Element | Status |
|---|---|
| §6.1 clause (a), ratio-to-session-baseline features | **Survives.** Prefer `Rs/R₀` directly over `ΔADC/ADC₀` — it is what firmware already computes, it is the standard MOS characterisation variable, and it removes one transform |
| §6.1 clause (b), session-relative triggers | **Survives and is reinforced** — the firmware already baselines against clean air |
| §6.2 clean-air `ADC₀` capture | **Survives**, and is now confirmed by the brief rather than assumed |
| `PC_MODEL_SPEC.md` §4.0a.2 ε model | **Survives**, re-parameterised for MQ-4 / SEN0568 |
| Channel count | 5 model inputs unchanged |
| CH4 domain | **Must be bounded by the 1.0 % vol ceiling** — see §2.0a |
| H2S hazard definition | **Must be stated in ratio space against firmware state boundaries**, never via ppm |

#### Branch (b) — only the derived state is exposed

| Element | Status |
|---|---|
| §6.1 clause (a) for H2S (and CH4 if also categorical) | **Void.** There is no continuous feature to normalise |
| §6.1 clause (b) session-relative trigger | **Moves into firmware.** The hold-counter/threshold logic *is* the trigger. This contract documents it; the ML side does not implement it |
| §6.2 `ADC₀` capture | Still required — firmware needs it — but ceases to be an ML-side modelling concern |
| `PC_MODEL_SPEC.md` §4.0a.2 ε model | **Void on the ML side.** `ADC₀` error still exists physically, but it now manifests as *state-boundary jitter*, not as a continuous-feature distortion. That is a far smaller model: perturb transition thresholds and hold-counter timing |
| Representation | H2S → **3 one-hot columns**, per the brief. Never a 0/1/2 scalar: that asserts 2 is twice 1 and that levels are evenly spaced, neither of which is true of a detection state |
| Channel count | 3 continuous (CO, CO2, O2) + 3 one-hot H2S (+ 3 one-hot CH4 if also categorical) |

**Is the collision smaller than it looks? Partly — and the distinction matters.**

On **units**, yes. The brief's stated objection is *"Don't convert H2S to ppm… any ppm figure would
be invented."* The v2.0 contract already forbade exactly that (§6.1, 12 Aug). On that specific
point we were already compliant, and for CH4 our design is arguably *more* aligned with the brief
than the brief's own fallback, because we never touch the community curve-fit at inference.

On **interface**, no — and this is the part that actually bites. The brief is not only saying the
units are wrong; it is saying the *output is categorical*. That is not a units question, and no
amount of correct unit discipline recovers a continuous quantity the firmware does not expose. Our
error was not inventing ppm; it was assuming a continuous channel existed at all.

**Recommended default if Srijan's answer does not arrive in time: build branch (b).** One-hot is
what the current firmware actually exposes, and it is the safe direction under uncertainty — a
model built on states still works if the ratio later becomes available, whereas a model built on a
ratio that turns out not to be exposed is a rebuild.

### 2.0a The hazard band sits outside the sensor range — on two channels, not one

**RESOLVED 16 August 2026 — both fixed in `synthetic_generator.py`, kept below as the audit trail
that motivated the fix, not a description of current code.**

**CH4 (was).** The MQ-4 ceiling is 1.0 % vol. `gen_methane_risk` drew `end = rng.uniform(1.0, 5.0)`,
so **every** `Methane_Risk` window terminated at or above saturation. The class as generated was
defined entirely in a region the sensor cannot report. **Now:** true concentration drawn over
~0.05–2.0 % vol, density concentrated 0.2–1.0, rejection-sampled so every window's true
concentration crosses the 0.5 % vol action point; the ceiling is applied in the sensor model
(`CH4_SATURATION_CEILING`), not the sampler. `PC_MODEL_SPEC.md` §4.0b.1.

**CO2, same pattern, less severe (was).** `gen_co2_buildup` drew `end = rng.uniform(2000.0, 5000.0)`;
the SCD40's *specified* accuracy range is 400–2000 ppm. The whole `CO2_Buildup` class sat above it.
Unlike the MQ-4 the SCD40 keeps responding — accuracy is merely unspecified — so this degraded
gracefully rather than pinning. **Now:** `end = rng.uniform(1000.0, 2000.0)`, fully inside the
specified range. `PC_MODEL_SPEC.md` §4.0b.3.

**This warranted one systematic audit pass, not two point fixes:** for every class, check that its
defining excursion lies inside the reporting sensor's usable range. CO (50–400 ppm vs 0–500) and
O2 (16–19 % vs 0–25) both pass; CH4 failed hard and CO2 failed softly, both corrected above.

### 2.1 Channel order and units — 7 telemetry channels, 5 model channels, 7 model input columns

**Three different counts and conflating any two of them is a bug.** The system *measures and
records* 7 channels (by sensor). The models *consume* the first 5 of those (by sensor: CO, CO2,
CH4, H2S, O2). But the model's actual input **tensor** is 7 columns wide, because H2S — one sensor,
one validity bit — expands to 3 one-hot columns (§2.0 branch (b), §2.1a). Temp and Hum are
collected, transmitted, stored and displayed exactly as before — they are simply not model inputs,
at the sensor level or the column level.

| Idx | Channel | Model input? | Unit | Sensor | Native cadence | Calibrated? |
|---|---|---|---|---|---|---|
| 0 | CO | **yes** | ppm | Winsen ZE07-CO (UART, digital) | 1 Hz | Yes — factory |
| 1 | CO2 | **yes** | ppm | Sensirion SCD40 (I2C) | 0.2 Hz | Yes — factory, ASC |
| 2 | CH4 | **yes** | **normalized ADC** | **MQ-4** (analog) | ADC-limited | **No — ADC only** |
| 3 | H2S | **yes** | **3 one-hot columns** (§2.0 branch (b)) | **DFRobot Fermion SEN0568** (digital state 0/1/2) | 2 Hz | N/A — firmware-derived state, not a calibratable quantity |
| 4 | O2 | **yes** | % vol | DFRobot Gravity I2C (0x73) | 1 Hz | Yes — field-calibrated to 20.9 |
| 5 | Temp | no — see below | °C | SCD40 | 0.2 Hz | Yes |
| 6 | Hum | no — see below | % RH | SCD40 | 0.2 Hz | Yes |

**H2S occupies 3 columns, not 1** (branch (b), §2.0): the "7 telemetry channels" count is by
*sensor*, not by model-input column. The model's actual input width is **7**: CO, CO2, CH4, O2 (4
scalar channels) plus the H2S one-hot triple — not 5. Full column-by-column layout in §2.1a.

**Temp and Hum were removed from model inputs on 11 August 2026** after the ablation in
`TINY_MODEL_SPEC.md` §1.7 measured them as *actively harmful*: neutralising both improved E2
macro-F1 from 0.1285 to 0.3230, a 2.5× gain. They carry no class-conditional signal by
construction, and their degenerate training variance makes ordinary physical drift a
massive out-of-distribution excursion.

They remain in the telemetry record, the database and the dashboard because they cost nothing to
collect (the SCD40 returns them alongside CO2) and because they are the covariates any future
drift-compensation model would need for the uncalibratable CH4 and H2S channels
(`TINY_MODEL_SPEC.md` §1.9). **Do not remove them from acquisition or storage.**

**Heart rate is removed permanently (v2.0).** Not "temporarily unavailable" — out of scope. The
system is an **environmental** hazard classifier and carries no physiological sensing.

> **Re-index warning.** `Temp` moved 6 → 5 and `Hum` moved 7 → 6. Any code, header, array literal
> or database mapping written against v1.0 indices will now read the *wrong channel* rather than
> failing loudly. This is the highest-risk part of the migration. See §8.

**CH4 remains permanently ADC-only by sensor design.** Not a calibration backlog; the channel will
never carry physical units in this system. See §6.

**H2S is permanently categorical by sensor design (branch (b), §2.0), not ADC-only.** Correction:
prior drafts of this contract described H2S as "ADC-only," implying a continuous quantity in an
uncalibrated unit — the same treatment as CH4. That is wrong. The SEN0568 exposes no continuous
signal to firmware at all; it *is* a 3-state detector. There is no ADC value for the ML side to be
"only" limited to. Treat CH4 and H2S as two different failure modes of "no physical units," not one:
CH4 is a continuous quantity in an uncalibrated domain; H2S is not a continuous quantity in any
domain.

Channels 2 and 3 currently have **no acquisition firmware**. Sensors are purchased; drivers do
not exist. Until they do, CH4 and all three H2S one-hot columns are permanently invalid per §2.3 —
one validity bit still covers all three H2S columns, since validity is per-*sensor*, not per-column.

### 2.1a Model input tensor — explicit column contract, normative

**This is the list a window-builder or training script must reproduce exactly. A silent reorder
here produces a model that runs without error and predicts nonsense** — the failure is silent
because every column is still a valid float in a plausible range; there is no shape mismatch to
catch it. This is the same class of defect as the v1.0→v2.0 Temp/Hum re-index (§2.1), and it is
easier to make here because the column *count* also changes, not just the meaning of an index.

The **7 telemetry channels** (§2.1, by sensor) and the **model input tensor** (by column) are no
longer the same width, because H2S expands from 1 telemetry channel to 3 model-input columns.
`model_input()` is therefore not a slice — it is a slice **and** a one-hot expansion, and every
consumer must go through it rather than hand-indexing.

| Col | Name | Source (§2.1 idx) | Encoding | Range |
|---|---|---|---|---|
| 0 | CO | 0 | ppm, scalar | 0–1000 |
| 1 | CO2 | 1 | ppm, scalar | 380–2000 (§2.0a) |
| 2 | CH4 | 2 | normalized ADC, scalar | ≈[−1, +1] |
| 3 | H2S_state_0 | 3 | one-hot: firmware state == 0 (baseline) | {0.0, 1.0} |
| 4 | H2S_state_1 | 3 | one-hot: firmware state == 1 (warning) | {0.0, 1.0} |
| 5 | H2S_state_2 | 3 | one-hot: firmware state == 2 (danger) | {0.0, 1.0} |
| 6 | O2 | 4 | % vol, scalar | 0–25 |

Temp (§2.1 idx 5) and Hum (idx 6) are not present at any column — excluded per §1.7, not
reordered into it.

**Validity behaviour for the H2S triple.** When the H2S sensor is invalid (no driver, or an
integrity-check failure per §2.3), all three one-hot columns are zero — never a false claim of
state 0. This is the same "the bit carries the information, the zero is a placeholder the network
learns to ignore because the bit tells it to" pattern already used for channel-dropout
augmentation (`TINY_MODEL_SPEC.md` §4.1), applied to a categorical column instead of a scalar one.
A row that is all-zero across columns 3–5 is not a value, it is an absence, exactly like a
zero-filled scalar would be wrong for CH4 — the difference is that here "all zero" is
unambiguous, whereas a zero-filled scalar is indistinguishable from a genuine reading of zero.
Never encode "invalid" as one of the three real states.

**§2.4 structural masking is unaffected in form, changed in what it reads.** `Toxic_H2S`'s required
channel is still "H2S valid," checked the same way (bit 3 of the §2.3 mask); what changed is that
H2S validity no longer gates a *regression-style* feature range, it gates whether the one-hot
triple is meaningful at all. `Toxic_H2S` itself is a deterministic alarm, not a model class
(§2.2 note, §4.0c of `PC_MODEL_SPEC.md`), so §2.4 masking for it lives in firmware/dashboard logic,
not in the model's softmax.

### 2.2 Class order and channel dependencies — 7 classes

| Idx | Class | Required channels | Corroborating |
|---|---|---|---|
| 0 | Safe | — (see note) | — |
| 1 | Toxic_CO | CO | — |
| 2 | Toxic_H2S | H2S | — |
| 3 | Methane_Risk | CH4 | O2 (displacement coupling) |
| 4 | Oxygen_Deficiency | O2 | — |
| 5 | CO2_Buildup | CO2 | — |
| 6 | Combined_Hazard | ≥2 valid hazard channels | — |

> **Class-set revision, SETTLED 16 August 2026.** Branch (b) is decided (§2.0): H2S is 3 one-hot
> columns. `Toxic_H2S ≡ (h2s_state ≥ 1)`, a one-line rule, so it is a **deterministic alarm**, not
> an ML class — §4 already provides for this.
>
> The brief's test — *"classes that a single thresholded channel already answers… an ML model adds
> risk without adding capability"* — was then applied to the three remaining single-required-channel
> classes for consistency, not just H2S: `Toxic_CO`, `Oxygen_Deficiency`, `CO2_Buildup`. None of
> their sensors (ZE07-CO, DFRobot O2, SCD40) has a documented cross-sensitivity problem the way the
> MQ-4 does, so none has a second channel to corroborate against — each is `channel > cutoff`,
> already the threshold baseline's own rule. **All three are deterministic alarms too**, not
> because branch (b) forced it, but because the same reasoning that moved H2S applies to them
> unchanged.
>
> `Methane_Risk` and `Combined_Hazard` were tested the same way rather than assumed exempt — both
> were checked **in-distribution (E1)** against a rule (`PC_MODEL_SPEC.md` §4.0c) and **both
> failed**: the CH4↔O2 corroboration (0.209 % vol O2 per 1 % vol CH4) never clears 3σ at the
> 0.5 % vol decision point on either contract window, and `Combined_Hazard`'s existing
> threshold-conjunction rule already recovers the true label at recall 0.951 / precision 0.999
> under E1, because `gen_combined_hazard` layers full single-hazard excursions with no
> sub-threshold synergy to learn. **v0.2 does not claim in-distribution discrimination for any of
> the seven classes as currently generated** — full evidence and the two feasibility scripts in
> `PC_MODEL_SPEC.md` §4.0c.
>
> **Model's label space, final: `{Safe, Methane_Risk, Combined_Hazard}`.** Both are retained on a
> different argument than in-distribution discrimination: they are the two places a model could
> plausibly degrade *more gracefully than a fixed threshold under sensor drift (E2)* —
> `Combined_Hazard`'s own conjunction rule falls from 0.951/0.999 recall/precision at E1 to
> 0.680/0.335 at E2, a real failure mode worth testing whether ML improves on. That E2 comparison
> is the actual gate (`PC_MODEL_SPEC.md` §4.0a.4's principle) and is what training measures, not
> this section.
>
> The separation to hold onto: the **alarm vocabulary** stays as the 7 classes below — it is what
> the dashboard renders, what the contract encodes and what severities map to. The **model's label
> space** is now 3 classes, sampled from only `Safe`, `Methane_Risk` and `Combined_Hazard`'s
> generators; the other four classes' windows are never part of the model's training or eval data
> and are caught exclusively by the threshold layer, `max()`'d with the model's output per §4. Both
> models (edge, PC) share this reduced space, so §2.2 label-space parity is preserved.
>
> Reporting consequence: **report per-class E1 and E2, model vs. threshold vs. GBT**, for
> `Methane_Risk` and `Combined_Hazard` specifically — the E2 gap per class is what matters, not
> aggregate macro-F1, which would hide exactly this result. If the model does not beat the
> threshold baseline on E2, report that plainly as a legitimate negative result.

**`Health_Emergency` is removed (v2.0).** It was defined solely off HR thresholds (>120 or <50
bpm). With no physiological channel, no remaining input measures the wearer's state.

The class was not redefined against the environmental channels, and deliberately so. Inferring a
cardiac emergency from gas concentrations means asserting a physiological state from evidence that
does not contain one — the same argument that already excluded HR as an imputation target
(`PC_MODEL_SPEC.md` §2.3). A class that cannot be grounded is worse than an absent one: it would
sit permanently masked, produce an all-zero row in every confusion matrix, and invite exactly the
question it cannot answer.

The alternative — retaining it as a permanently-masked placeholder — was rejected for the same
reason. Dead taxonomy entries are a liability in a document examiners will read closely.

**`Safe` means "no hazard detected among currently valid channels" — not "no hazard."** With CH4
and H2S unavailable, a `Safe` output is silent about methane and hydrogen sulphide. Any UI or
paper rendering `Safe` without the accompanying `channels_valid` mask is making a claim the system
cannot support. A display requirement, not a suggestion.

The `Methane_Risk` → O2 corroboration matters: CH4 displaces O2 at roughly 0.21× by volume, so an
uncalibrated CH4 ADC rise can be cross-checked against a *calibrated* O2 drop. That relationship
is the main thing making an ADC-only methane channel useful at all.

### 2.3 Channel validity

A channel is **valid for a window** iff, within that window, it produced at least one genuine
reading passing its integrity check:

| Channel | Integrity check |
|---|---|
| CO | ZE07 frame checksum (`checksumZE07`, already implemented) |
| CO2 / Temp / Hum | SCD40 I2C transaction returns `error == 0` |
| O2 | I2C ACK from 0x73, value within 0–25 % vol |
| CH4 / H2S | ADC read completes; value not railed at 0 or full-scale |

Validity is **per window, not per timestep**. A sensor dropping out mid-window is invalid for the
whole window. This keeps the flag auditable and keeps it out of the convolutional path
(`TINY_MODEL_SPEC.md` §3.2).

**Validity describes sensors, not model inputs.** The mask stays 7 bits and continues to cover Temp
and Hum even though neither feeds the model — a Temp sensor failure is a real fault the dashboard
must surface. Only bits 0–4 are consumed by the models.

**Validity is not a mechanism for suppressing an unhelpful channel.** It encodes *absence*. Temp
and Hum are present, valid and reporting correctly; they were removed from the models because they
are uninformative and drift-corrupted, which is a different failure mode. Marking a healthy sensor
invalid to damp its influence would corrupt the meaning of the flag that CH4, H2S and every future
channel depend on.

**A channel with no driver is invalid. It is never zero-filled.** Feeding a sentinel for a missing
sensor was the direct cause of the HR failure in `QUANT_BUGS_NOTE.md`, whose measured cost was a
collapse to 1.4% accuracy under E2_hardware_reality. That defect is now moot by scope change, but
the rule it produced applies with full force to CH4 and H2S, which still have no drivers.

Encoded as a **7-bit** mask, bit *i* ↔ feature *i*:

```
channels_valid : uint8, bits 0-6 used, bit 7 reserved (must be 0)

0b1110011 = 115 = CO, CO2, O2, Temp, Hum valid; CH4, H2S invalid
                  ^ the current deployed configuration
```

### 2.4 Structural class masking — normative

If a class's required channel is invalid, its logit is set to `-inf` **before** softmax, by fixed
code derived from the §2.2 table. Deterministic and auditable. Never learned, never a trained
behaviour, never left to a dropout-trained network's discretion.

Both models implement identical masking. With today's hardware — CH4 and H2S unavailable — classes
2 and 3 are structurally unreachable, and `Combined_Hazard` can only fire on combinations drawn
from CO, CO2 and O2.

---

## 3. The inference record — normative

One schema, both producers. The edge model fills a subset and leaves the rest explicitly null.

```jsonc
{
  "schema_version": "2.0",
  "timestamp":      "2026-08-09T14:23:11.000Z",  // window END, ISO 8601 UTC
  "miner_id":       "MINER-001",
  "window": {
    "tick_ms":     5000,
    "n_timesteps": 10,
    "span_s":      50
  },
  "channels_valid": 115,        // uint8, 7 bits used, §2.3
  "classification": {
    "hazard_class":   0,        // index into §2.2, range 0-6
    "class_probs":    [0.97, 0.01, 0.0, 0.0, 0.01, 0.01, 0.0],   // 7 entries
    "masked_classes": [2, 3],   // structurally suppressed, §2.4
    "confidence":     0.97
  },
  "imputation": null,           // edge: ALWAYS null. PC: object below.
  "ood": null,                  // edge: ALWAYS null. PC: {"score":..,"is_ood":bool}
  "severity":         "SAFE",   // §4
  "inference_source": "edge_live",
  "data_age_s":       0.0,
  "model_id":         "tiny-v0.2-abc1234"
}
```

PC-model `imputation` block — **unchanged from v1.0**, since HR was never an imputation target:

```jsonc
"imputation": {
  "CO":  { "value": 12.4,  "unit": "ppm",       "sigma": 3.1,   "was_measured": true  },
  "CO2": { "value": 812.0, "unit": "ppm",       "sigma": 45.0,  "was_measured": true  },
  "O2":  { "value": 20.6,  "unit": "pct_vol",   "sigma": 0.2,   "was_measured": true  },
  "CH4": { "value": 0.31,  "unit": "norm_adc",  "sigma": 0.09,  "was_measured": false },
  "H2S": { "value": 0.12,  "unit": "norm_adc",  "sigma": 0.15,  "was_measured": false }
}
```

Rules:

1. `unit` is mandatory and is `norm_adc` for CH4 and H2S. **Never `ppm` for those two.** A consumer
   rendering `norm_adc` with a ppm label has manufactured a measurement.
2. `was_measured: false` means a model reconstruction of an absent channel — an estimate about a
   sensor that did not report. Render it visually distinct from a measurement, always.
3. `sigma` is mandatory. An imputed value without its uncertainty must be rejected by the consumer,
   not defaulted.
4. **Temp and Hum are not imputation targets** — not hazard-coupled in any class trigger, and as of
   11 August not model inputs at all (`TINY_MODEL_SPEC.md` §1.7).

`inference_source` ∈ `{edge_live, pc_live, edge_backfill, pc_backfill}`. Without it the evaluation
in `PC_MODEL_SPEC.md` §4 cannot separate real-time from retrospective results, and neither can an
examiner.

### 3.1 Per-channel measurement provenance — REQUIRED, not yet implemented

Added 12 August 2026. **The PC model cannot compute sample age from the current payload, so this
blocks `PC_MODEL_SPEC.md` §2.1.4.**

A telemetry post is a snapshot of the firmware's *latest* values, sent every 2 s. But channels
update at different rates — CO2 every 5 s, CO and O2 every 1 s — so a given post may repeat a CO2
value that has not changed since two posts ago. One timestamp per post cannot distinguish
"measured now" from "last measured 8 s ago," and age is exactly that distinction.

The telemetry payload must carry, per channel, one of:

```jsonc
"sensors": {
  "co2": { "value": 812.0, "measured_at": "2026-08-12T14:23:07.000Z" },   // preferred
  ...
}
```

or, cheaper on the wire and sufficient:

```jsonc
"sensor_seq": { "co": 4417, "co2": 883, "ch4": 4417, "h2s": 4417, "o2": 4417 }
```

a monotonic per-channel counter incremented only on a genuine new reading. The consumer detects a
repeat by an unchanged counter. This costs 5 integers per post and needs no clock agreement.

**Either is acceptable; the counter is recommended** because it is robust to clock skew between
helmet and host, which the handoff protocol (§5.1) already has to resynchronise.

Until this lands, `age_ticks` is not computable from telemetry and the PC model cannot be trained
against a faithful representation of what it will see at inference time. Owner: Ruhaab (firmware
emit) and Srijan (payload schema, backend persistence).

### 3.2 Tick alignment

Both models bin to **absolute 5 s UTC boundaries** — `floor(epoch_ms / 5000)` — not to device
uptime or first-boot offset. Two models binning on different boundaries would make the inter-model
agreement metric (`PC_MODEL_SPEC.md` §4.3) a measurement of binning rather than of agreement.

This is why §5.1 requires a clock resync on every ONLINE transition: without it the helmet's tick
boundaries drift away from the host's and backfilled windows stop aligning with live ones.

---

## 4. Severity — normative

Ordered ladder: `SAFE < WARNING < DANGER < CRITICAL`.

- `SAFE` — no hazard class above threshold in any valid channel.
- `WARNING` — deterministic threshold band crossed, or model hazard class at moderate confidence.
- `DANGER` — deterministic danger band crossed, or model hazard class at high confidence.
- `CRITICAL` — `Combined_Hazard`, or any danger condition persisting beyond a dwell time.

**Severity is the union of two independent producers**, by design rather than redundancy:

- **Deterministic thresholds** catch fast, single-channel excursions. Instantaneous, no window.
- **The model** catches slow, multivariate, coupled patterns no per-channel threshold sees.

```
severity = max(threshold_severity, model_severity)
```

**The E2 result makes this load-bearing rather than belt-and-braces.** Measured under E2 shift, the
deterministic baseline scored **0.458 against the model's 0.244** — the thresholds are currently
the *better* detector, not a fallback for the model. They are a permanent layer of the system and
remain so regardless of how v0.2 benchmarks. See `PC_MODEL_SPEC.md` §4.4.

---

## 5. Handoff — normative

### 5.1 Connectivity detection

**Helmet side — authoritative.** Firmware POSTs to `/api/data` every 2000 ms.

- Server returns a monotonic `seq` and its own timestamp in the 200 response.
- Firmware tracks `consecutive_post_failures` (non-2xx, timeout, or `WiFi.status() != WL_CONNECTED`).
- → **OFFLINE** after `N_off = 3` consecutive failures (≈6 s), or immediately on WiFi down.
- → **ONLINE** after `N_on = 2` consecutive successes **and** a clock resync against the server
  timestamp.
- Minimum dwell of 10 s in each state. Asymmetric hysteresis (3 down / 2 up) plus dwell prevents
  flapping on a marginal link.
- Helmet-local indication must distinguish **hazard** from **link lost**, and the two must stay
  distinguishable while wearing ear protection.

**Backend side — advisory only.** Raise `HEARTBEAT_TIMEOUT_MS` from **3000 to 7000** (≥3× the post
interval). At 3000 against a 2000 ms post interval, one dropped packet flips the connection state.
Backend detection drives *display state only* and must never influence helmet behaviour.

### 5.2 While offline

- Edge model keeps inferring on its normal tick, in every link state — it does not start only on
  disconnect. What changes offline is which model's output is *displayed*, not whether the on-helmet
  model is running.
- **Offline degrades inference quality and telemetry, never alarm coverage.** The primary (PC) model
  becomes unavailable, so classification falls back to the smaller on-device model; but the
  deterministic threshold layer is unaffected, alarms latch, and severity cannot decrease across the
  transition (§5.4). Per §1, alarm coverage does not depend on which model is primary.
- Each window's features + inference record append to a PSRAM ring buffer. The ESP32-S3-N16R8 has
  8 MB PSRAM; at ~110 B/record on a 5 s tick that is far more than a shift.
- Size the buffer explicitly and **log wrap events**. A silently overwriting buffer discards exactly
  the incident data you most want afterwards.

### 5.3 Reconnection and backfill

- On ONLINE transition, drain the ring buffer to `POST /api/backfill` in batches, oldest first, with
  original timestamps. Live telemetry continues in parallel and takes priority.
- Backend inserts into the existing `sensors` table, which keeps `timestamp` distinct from
  `created_at`, so out-of-order insertion needs no migration — but `inference_source`,
  `channels_valid` and `data_age_s` must be added, and the `heart_rate` column retired (§8).
- PC model reprocesses backfilled windows **non-realtime**, emitting `inference_source: pc_backfill`.
  Enrichment of history only; it never retroactively clears an alarm (§5.4.1).

### 5.4 Invariants during transition — mandatory

1. **Alarms latch.** An alarm raised by the edge model does not clear because the link changed
   state. It clears only on `K = 5` consecutive Safe windows, or explicit logged operator
   acknowledgement.
2. **Severity never decreases across a transition.** While both models have an opinion, displayed
   severity is `max(edge, pc)`. A transition may raise severity; never lower it.
3. **Freeze, do not blank.** On link loss the dashboard must retain last-known values, render them
   visibly degraded, and show a counting age — `"LAST KNOWN — link lost 00:47 ago"`. Keep the alert
   list visible and marked stale.
   *Current behaviour is the opposite:* `useRealtimeData.js` resets all sensors to `null`, clears
   `location`, and sets `alerts: []` on `!esp32Connected`. Underground, link loss is positively
   correlated with the emergency. **Stale data with a visible age is strictly more useful than no
   data, in every scenario.**
4. **The rescue view must show last-known position and hazard state**, never an empty map.
5. **Unavailable is not the same as normal.** Null imputation fields render as explicitly
   unavailable — never interpolated, never hidden, never defaulted to a plausible number.

### 5.5 "Seamless" is the wrong target

The goal is **unambiguous**, not seamless. If the dashboard looks identical online and offline, the
operator cannot tell which mode they are in — a worse failure than visible degradation. Reduced
output with explicit nulls is correct; mismatched output — renamed fields, silently absent keys,
invented placeholders — is not.

For the paper: *"graceful degradation with a defined contract,"* not *"seamless failover."* The
former is provable from §5.4; the latter invites "prove it."

### 5.6 State summary

```
ONLINE     sensors → edge model → LOCAL ALARM  ────────────┐
                  └→ POST 2 s → backend → PC model → dashboard (enriched)
                                     severity = max(threshold, edge, pc)

DEGRADED   hysteresis holds state; last-known shown with counting age

OFFLINE    sensors → edge model → LOCAL ALARM  (UNCHANGED)
                  └→ PSRAM ring buffer (log wraps)
           dashboard: frozen last-known + age + latched alerts

RECOVERY   2 consecutive OK + clock resync → drain to /api/backfill
           → PC model enriches history → severity never decreases
```

---

## 6. Consequences of ADC-only CH4 and H2S

Unchanged from v1.0, restated because they cut across both models, the dashboard and the database.

1. **Class triggers are baseline-relative.** `Methane_Risk` cannot be "CH4 in 1–5 % vol" and
   `Toxic_H2S` cannot be "H2S in 10–50 ppm" — those reference quantities the hardware cannot
   produce. They are trend-and-ratio definitions against a per-session clean-air baseline
   (`ΔADC/ADC₀`), standard practice for uncalibrated MOS gas sensors.

   > **§6.1 has two clauses and they close separately. Assessed 12 August 2026.**
   >
   > **(a) Feature units — CLOSED by step 1.** `synthetic_generator._mos_sensor_response` emits
   > `(adc_raw − adc0) / adc0`, which is literally the quantity this clause names. Correct, and it
   > also strengthens the "physics-grounded" claim by putting a sensor model in the chain.
   >
   > **(b) Trigger definitions — CLOSED 12 August 2026, §4.0a.4 step 1.** Published below. The
   > class generators still *draw* labels in the concentration domain internally
   > (`gen_methane_risk` draws `end = rng.uniform(1.0, 5.0) # % vol`) — that part is unchanged and is
   > fine, per the closure procedure below, which explicitly permits it. What was missing was a
   > canonical, analytically-derived `T` a real recording could be scored against; that now exists.
   >
   > **Derivation — rule 1 of `PC_MODEL_SPEC.md` §4.0a.3, no data touched.** Take the published
   > trigger concentration, push it through `_mos_sensor_response(C_trigger, C_ref, B)`:
   >
   > | Channel | `C_trigger` | Source | `C_ref` | `B` | `T` |
   > |---|---|---|---|---|---|
   > | CH4 | 1.0 % vol | existing dashboard danger threshold, `thresholds.js` (§8 migration table: *"currently `{warning: 0.5, danger: 1.0}` in % vol"*) | 0.05 % vol | 0.45 | **0.5874** |
   > | H2S | 20 ppm | OSHA PEL ceiling, cited in `gen_toxic_h2s`'s own docstring — no prior dashboard band existed (§8: *"Add an h2s band — there is none today"*), so this is a new value, sourced the same way CO2's 2000 ppm and O2's 19.5 % already were, not fitted | 0.2 ppm | 0.35 | **0.6670** |
   >
   > `T` is exact given `B`; both are order-of-magnitude illustrative pending the Tier 1 hardware fit
   > (`PC_MODEL_SPEC.md` §5.2), same status as `B` itself. Re-derive `T` whenever `B` is refit — it is
   > not an independent free parameter.
   >
   > **Rule, published canonical, both models and the dashboard:** fire when `x(t) > T`, where `x` is
   > the channel's own `(ADC − ADC₀)/ADC₀` reading. `x(baseline) = 0` exactly by the normalization's
   > own construction (`_mos_sensor_response(C_ref, C_ref, B) = 0`, verified), so this absolute form
   > and the session-relative form `x(t) − x(baseline) > T` are the **same rule** as long as the
   > baseline used for normalization is the true `ADC₀`.
   >
   > **Where the two forms diverge — carried forward, not resolved here.** They stop being the same
   > rule once `ADC₀` is *estimated* rather than known (§4.0a.2's `ε`, landing in step 3): a true
   > session-relative rule pairs the test window against a baseline window normalised by the *same*
   > `ε`, so the offset term cancels (`PC_MODEL_SPEC.md` §4.0a.3). This harness has no session
   > concept — `ε` is drawn i.i.d. per window (stated limitation, §4.0a.2) — so there is no paired
   > baseline reading to cancel against, and what ships here is the absolute form applied to `x̂`,
   > which gets the **full** `ε` sensitivity the contract describes, not the reduced one. State this
   > every time `T` is cited against an `ε`-corrupted result: the harness has not yet realised the
   > robustness benefit that is the entire argument for the session-relative form. Closing that gap
   > needs session structure in the generator, same blocker as split-by-session hygiene (§4.5).
   >
   > **`thresholds.js` should adopt the same `T` values, same units, same caveat** (§8).

1b. **`ADC₀` is exact in the generator and estimated in reality — this gap is unmodelled.**
   `_mos_sensor_response` uses `adc0 = round(0.5 * ADC_FULL_SCALE)`, a fixed constant, so every
   synthetic window is normalised against a perfectly known baseline. Real firmware must *estimate*
   `ADC₀` during clean-air warm-up (§6.2), and that estimate carries error and drifts between
   sessions.

   Because the entire channel is *defined* as a ratio to `ADC₀`, an error there shifts and scales
   the whole channel — it is not a small additive perturbation. `eval/shift.py` currently models no
   `ADC₀` error at all.

   **This is structurally the Temp/Hum failure again**: a quantity with zero variance in training
   and real variance in deployment. It is the highest-risk unmodelled gap in the pipeline.

   **Model specified 12 August 2026 — `PC_MODEL_SPEC.md` §4.0a.2.** Single-parameter coupled
   offset-and-gain, `x̂ = (1+x)/(1+ε) − 1`; replaces (does not supplement) additive
   `baseline_drift` on CH4/H2S; constant within a window; magnitude grounded by a power-cycle
   experiment rather than chosen, with a mandatory sensitivity sweep.

   **Firmware consequence.** `ε < 0` pushes the feature above the `+1` bound this contract states —
   at `x = 1.0, ε = −0.05` it reaches 1.106. **Firmware must clip CH4/H2S to the contract range
   after normalisation**, and the harness must clip identically, or the model is evaluated on
   values the deployed system cannot emit.
2. **A clean-air baseline capture at power-on is mandatory.** Uncalibrated MOS sensors drift between
   sessions, so `ADC₀` must be established during warm-up in known-clean air and stored per session,
   or historical records stop being interpretable.
3. **Existing threshold config encodes impossible units — dashboard side still open.**
   `thresholds.js` carries `ch4: { warning: 0.5, danger: 1.0 }` in % vol and `evaluateAlerts` tests
   `s.ch4 > 1.0`. Both need restating in normalized-ADC terms, as do the `sensors` column comments.

   `eval/baselines.py` in the ML repo was restated on 12 August and is **not** the dashboard file —
   it is a separate reimplementation used only by the harness. Changing it does not change what
   runs on the helmet or the dashboard. Srijan's remaining work is itemised in §8.

   > **Caveat on the harness thresholds, which affects the gate.** `eval/baselines.py` sets CH4 and
   > H2S at `0.4 ΔADC/ADC₀`, chosen from "the empirical gap between Safe and hazard-class window-max
   > values on the E2 shift distribution." That is a threshold fitted on the evaluation
   > distribution. The threshold baseline is the **0.458 gate** that v0.2 must clear, so a baseline
   > tuned on E2 competes against a model that never saw it.
   >
   > Fix by deriving both thresholds from the response model and the published ADC-domain trigger
   > band (clause b above) with no reference to E2 statistics — or by tuning on a separate split
   > that is then discarded. The CO, O2 and CO2 thresholds are unaffected: those come from domain
   > values (35 ppm, 19.5 %, 2000 ppm), not from fitting.
   >
   > **Separately, 0.458 needs re-measuring regardless.** It was recorded on the 8-class,
   > 8-channel, pre-step-1 configuration, where chance was 12.5 %. Macro-F1 over 7 classes with
   > different units and a 14.3 % chance level is not the same quantity. Keep the *gate* — v0.2
   > must beat the deterministic baseline measured on the same harness run — and re-establish the
   > *number* on the v2.0 contract with untuned thresholds. This tightens the gate rather than
   > relaxing it: the comparison becomes like-for-like.
4. **This strengthens the generator.** Generating "% vol" directly skipped the sensor. Generating a
   concentration trajectory and pushing it through a response model — power-law
   `Rs/R₀ = A·C^(−B)`, through the divider, to ADC counts — models the physical device.
   "Physics-grounded" is materially stronger with the sensor response in the chain.
5. **It simplifies the honesty story.** CH4 and H2S move from *"estimated, uncalibrated"* — which
   reads as unfinished work — to *"not measurable in physical units by design; trend detection
   only."* A stated design constraint is easier to defend than an open task.

---

## 7. Open items

1. Model tick and window span — 5 s / 50 s proposed (`TINY_MODEL_SPEC.md` §3.1).
2. `Combined_Hazard` as a softmax class vs. derived from independent sigmoid heads. Affects both
   models identically; decide once, here.
3. Backfill batch size and rate limit — needs Srijan's input on ingest capacity.
4. Whether `class_probs` transmits at full precision or quantized, for bandwidth.
5. Session-level `ADC₀` baseline storage (§6.2) — new column or new table.

---

## 8. Migration — v1.0 → v2.0

Breaking. Every item below must land before any v2.0 record is emitted.

| Area | Change | Owner |
|---|---|---|
| Feature arrays | 8 → 7 entries; **`Temp` 6→5, `Hum` 7→6** | Abhimanyu |
| `normalization_constants.h` | `N_FEATURES` 8→7, `N_CLASSES` 8→7, regenerate mean/std/class names | Abhimanyu |
| `model_data.h` | Regenerate — matched pair with the above, never independently | Abhimanyu |
| Generator | Drop HR channel and `Health_Emergency` generation | Abhimanyu |
| Firmware | Remove HR from window builder; 7-bit validity mask | Ruhaab |
| Telemetry payload | Remove `heartRate` from `sensors` | Ruhaab + Srijan |
| `sensors` table | Retire `heart_rate` column | Srijan |
| `thresholds.js` | Remove `heartRate` band | Srijan |
| `thresholds.js` | Restate `ch4` as a **session-relative rise** in `ΔADC/ADC₀` (§6.1 clause b) — currently `{warning: 0.5, danger: 1.0}` in % vol, a quantity the hardware cannot produce. An absolute cutoff is fragile to `ADC₀` error; a relative one is not | Srijan |
| `thresholds.js` | **Add an `h2s` band — there is none today.** H2S is a hazard class with no dashboard threshold at all. Same session-relative form | Srijan |
| `server.js` | `evaluateAlerts` tests `s.ch4 > 1.0` in % vol — same unit change; add H2S | Srijan |
| Telemetry + `sensors` table | `ch4`/`h2s` values and column comments are ppm/% vol — must become `ΔADC/ADC₀` | Ruhaab + Srijan |
| `sensors` table | New per-session `ADC₀` storage (§6.2) — without it historical CH4/H2S rows are uninterpretable | Srijan |
| Telemetry payload | Per-channel measurement provenance (§3.1) — blocks PC-model age | Ruhaab + Srijan |
| Firmware | Clip CH4/H2S to the contract range after `ADC₀` normalisation (§6.1 clause 1b) — `ε < 0` otherwise emits values above `+1` | Ruhaab |
| Firmware | Power-cycle `ADC₀` repeatability test, N ≥ 20 in clean air — grounds the shift model's `σ_session` and needs no calibration gas (`PC_MODEL_SPEC.md` §4.0a.2) | Ruhaab |
| `status.js` | Remove `getSensorLevel("heartRate", …)` from `getOverallStatus` | Srijan |
| `server.js` | Remove HR from `latestData` and `evaluateAlerts` | Srijan |
| `useRealtimeData.js` | Remove `heartRate` from `DEFAULT_DATA` | Srijan |
| Dashboard UI | `HealthPanel.jsx` — remove or repurpose | Srijan |
| `miners` table | `health_profile` — keep for medical notes, but no longer sensor-linked | Srijan |

**The re-index is the dangerous item.** Dropping a field fails loudly; shifting an index fails
silently and plausibly — a v1.0 consumer reading index 6 now gets humidity where it expects
temperature, and both are small positive floats. Grep for numeric feature indices before assuming
this is done.

**Literature review impact — flagged for the paper, not code.** Gap 1 in
`../Litrature review/synthesis_memo.md` rests partly on the claim that *"no dataset combines gas
and physiological channels on one platform."* With HR gone, that half of the gap no longer
describes our system. The surviving and still-valid half is that CO₂, H₂S and O₂ have no public
wearable time-series source. Rewrite Gap 1 to rest solely on the gas-channel claim, and drop the
PPG-DaLiA citation (DOI 10.3390/s19143079) — it was there for the HR channel.

## 9. References

- `PC_MODEL_SPEC.md` — dashboard-host model
- `TINY_MODEL_SPEC.md` — on-helmet model
- `QUANT_BUGS_NOTE.md` — quantization defects
