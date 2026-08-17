# PC_MODEL_SPEC.md — Dashboard-Host Model (v0.2 DRAFT)

**Capstone CPG 320 · AI/ML Powered Mining Safety Helmet · Thapar Institute**
ML lead: Abhimanyu Arya · Drafted: 8 August 2026
Status: **APPROVED 9 August 2026.** Revised for `INFERENCE_CONTRACT.md` v2.0 (7 telemetry channels,
7 classes, no heart rate). E2 run 9 Aug — §4.0. Temp/Hum ablation run 11 Aug — **model inputs cut
to 5**, `[CO, CO2, CH4, H2S, O2]` (`TINY_MODEL_SPEC.md` §1.7).

Binding interface: `INFERENCE_CONTRACT.md`. Orderings, validity semantics, class masking, record
schema and handoff rules are contract-owned and are not redefined here.

---

## 0. Scope

A model running on the dashboard host, sized for laptop compute rather than the ESP32-S3's 64 KB
arena. Two heads: hazard classification, and **imputation of absent channels**.

**This is the primary model** per `INFERENCE_CONTRACT.md` §1 (revised 16 Aug 2026 on the mentor's
direction): it runs whenever the helmet has a network link. The on-helmet model
(`TINY_MODEL_SPEC.md`) is the offline-only fallback. Neither carries alarm coverage alone — the
deterministic threshold layer runs on-device continuously and its alarm is `max()`'d with the
model's (§4).

**Changed in v0.2 of this spec:** the concentration head is redefined as imputation (§2.3); the
handoff architecture moved wholesale to `INFERENCE_CONTRACT.md` §5; CH4 and H2S are ADC-only
throughout.

**Changed in v0.3 (9 August 2026):** heart rate removed permanently — 7 channels, 7 classes, no
`Health_Emergency`. Measured E2 results added at §4.0. The imputation head is **unchanged**, since
HR was already excluded as a target (§2.3) — that exclusion turned out to anticipate the scope
decision.

---

## 1. Audit findings that constrain the design

From reading the code, not assumption.

### 1.1 CH4 and H2S can never carry physical units

**Corrected 16 August 2026 (`INFERENCE_CONTRACT.md` §2.0) — the parts named below were wrong; the
conclusion was still right for different reasons per sensor.** CH4 is the **MQ-4**, an uncalibrated
MOS sensor giving an analog voltage; converting to % vol requires per-device calibration against
reference gas this project will not have, so it stays ADC-only, same as originally stated. H2S is
the **DFRobot Fermion SEN0568**, which is stronger than ADC-only — it exposes no continuous signal
to firmware at all, only a 3-state detector output (§2.0 branch (b)). "This is a permanent property
of the sensor selection, not a calibration backlog" holds for both, but H2S was never a calibration
problem to begin with; there is no continuous quantity there to calibrate.

Consequences run wider than the model and are catalogued in `INFERENCE_CONTRACT.md` §6. For this
document: those two channels are dimensionless normalized ADC, baseline-relative, everywhere.

### 1.2 Two of seven channels have no acquisition firmware

Working drivers exist for CO (ZE07 UART), CO2/Temp/Hum (SCD40 I2C) and O2 (DFRobot 0x73). There is
**no driver for CH4 or H2S**, though both sensors are purchased.

Heart rate is no longer among the missing — it is **out of scope entirely** as of
`INFERENCE_CONTRACT.md` v2.0. The suite is 7 environmental channels with no physiological sensing,
and `Health_Emergency` is removed from the taxonomy (contract §2.2 records the reasoning).

Real data for CH4 and H2S is blocked on firmware that has not started. This remains the strongest
motivation for the imputation head (§2.3).

### 1.3 The 1 Hz sampling assumption matches no real channel

| Channel | Real cadence |
|---|---|
| CO2 / Temp / Hum (SCD40) | **0.2 Hz** — `delay(5000)` is the sensor's native period |
| O2 | 1 Hz |
| Telemetry to backend | **0.5 Hz** |
| CH4 / H2S | no driver |

A "10-second, 1 Hz, 8-feature" window is fiction with respect to the hardware. Over 10 s the PC
receives ~5 packets, within which CO2/Temp/Hum changed at most twice. Handled explicitly in §2.1,
not resampled away.

### 1.4 The edge model has never been deployed

No TFLite code exists in the firmware — no `MicroInterpreter`, no `model_data` include, no
window builder. The C++ in `README.md` is an unexercised skeleton. Nothing depends on current
weights, which makes the v0.2 retrain in `TINY_MODEL_SPEC.md` nearly free right now.

### 1.5 Two input channels are structurally dead, and one overflows

Quantization has no clamp. Temp is representable only over 22.2–26.3 °C and Hum over
49.7–73.0 % RH — both saturate across most realistic conditions. CO at 400 ppm overflows int8 and
wraps to the lowest representable value, failing toward "safe."

The companion HR overflow — which E2 measured at a **collapse to 1.4 % accuracy** (§4.0) — is moot
now that the channel is gone, but it is retained as a case study in `QUANT_BUGS_NOTE.md`: the
sentinel-fill pattern that caused it still applies to CH4 and H2S.

The Temp/Hum cause is upstream: neither is hazard-coupled, so the generator gives them σ = 0.35
and 2.0, making normalization razor-sharp. A generator problem surfacing as a quantization symptom.

**The 11 August ablation showed this is worse than information loss.** Because their training
spread is degenerate, E2's ordinary physical drift lands 2.3σ and 2.0σ outside it — every other
channel drifts under 0.3σ. Neutralising both lifts E2 macro-F1 to 0.317–0.324, verified on float
and both int8 quantisation orders. They were removed from model inputs; full analysis in
`TINY_MODEL_SPEC.md` §1.7 and §1.7a.

### 1.6 A deterministic threshold baseline already exists

`thresholds.js` / `status.js` and the server-side `evaluateAlerts` implement warning/danger bands
for O2, CO2, CO, CH4 and HR — the HR band retires with the channel (`INFERENCE_CONTRACT.md` §8),
and the CH4 band needs restating in ADC terms. This is a working rule-based detector, and per
`INFERENCE_CONTRACT.md` §4 it is a **permanent complementary layer**, not merely a baseline to
beat. See §4.4.

### 1.7 Normalization statistics are computed at the wrong priors

`normalization_constants.h` gives CO mean 19.7 ppm against a Safe baseline of 1.0 ppm — an
artefact of the synthetic set's 1/8 class balance. Real priors have Safe at >99 %, so the model
was normalized for a distribution it will never encounter.

---

## 2. Architecture

### 2.1 Input representation

**Normative. Settled 12 August 2026, ahead of step 3.** Binning is a representation decision, not
an implementation detail, so it is fixed here rather than chosen ad hoc during cadence work.
§2.1.6 states exactly what step 3 may still decide.

Five model channels `[CO, CO2, CH4, H2S, O2]`, contract §2.1 indices 0–4. Temp and Hum are
measured and recorded but excluded (`TINY_MODEL_SPEC.md` §1.7).

#### 2.1.1 Per-channel native cadence

| Channel | Acquisition | Genuine samples per 5 s tick | Physical response |
|---|---|---|---|
| CO | ZE07-CO, UART, 1 Hz | ~5 | electrochemical, tens of s |
| CO2 | SCD40, I2C, **0.2 Hz** | **1** (0 or 2 under phase drift) | NDIR, tens of s |
| CH4 | analog ADC, poll-limited | ~5 at 1 Hz | MOS, tens of s |
| H2S | analog ADC, poll-limited | ~5 at 1 Hz | MOS, tens of s |
| O2 | DFRobot Gravity, I2C, 1 Hz | ~5 | electrochemical, tens of s |

Response times are order-of-magnitude; confirm against datasheets during Tier 0. The argument in
§2.1.2 needs only "≫ 1 s", which is not in doubt for electrochemical or MOS cells.

#### 2.1.2 Sub-tick reduction — median, not `[mean, max]`

**`[mean, max]` should not be implemented as proposed.** Three reasons, in increasing order of
severity.

**(a) For CO2 the pair is provably degenerate.** The SCD40 is *sampled* at 0.2 Hz, so a 5 s tick
contains at most one new value. Its mean and its max are the same number. `[mean, max]` on CO2
duplicates a column and adds a second input carrying zero additional information.

This inverts the framing of the question. CO2 is not the channel that most needs an extremum — it
is the one channel where an extremum is meaningless by construction.

**(b) No sensor in the suite can change materially within a tick.** All five are electrochemical,
NDIR or MOS, with response times on the order of tens of seconds. Sub-tick variation is therefore
dominated by *noise*, not by signal. The right estimator for repeated noisy observations of a
near-constant quantity is a central one, not an extremum.

**(c) `max` is a biased estimator whose bias tracks the noise level.** For n samples of a constant
signal plus noise σ, `E[max]` sits roughly 1.16 σ above the true value at n = 5. Under E2 the noise
level itself varies — gain drift, and spike artefacts at 8 σ with 0.08 probability per window — so
the bias moves with the very perturbation the model is supposed to be robust to.

On CH4 and H2S this is acute: their entire dynamic range is `ΔADC/ADC₀ ∈ [−1, +1]`, so a
noise-driven positive bias is not distinguishable from a genuine gas rise.

**We have already paid for this exact mistake.** Temp and Hum cost 0.19 macro-F1 (§1.5) because
they carried variance that was not signal. `max` manufactures that failure deliberately: it
promotes sub-tick noise into a model input.

> **Fixed: the per-tick reduction is the median of genuine sub-tick samples, for all five
> channels.** Median rather than mean because E2 injects 8 σ spike artefacts and the median rejects
> them while the mean does not. At n = 1 the median is the sample; at n = 2 see §2.1.6.

**No extremum and no dispersion feature ships without an ablation** clearing the same
pre-registered bar used for Temp/Hum: rule fixed before the number is seen, `Δ macro-F1 ≥ +0.01`
on E2 to justify inclusion. That applies to `[mean, max]`, to within-tick range or IQR, and to any
other derived column. After §1.7, speculative channels are a known liability, not a free option.

#### 2.1.3 Empty ticks — carry forward, never sentinel-fill

A tick with no genuine sample for a channel carries the last genuine value forward; the age column
(§2.1.4) increments. It is never zero-filled, never NaN-filled, never set to a baseline constant.

This is the tick-level instance of `INFERENCE_CONTRACT.md` §2.3, and the reason is the HR defect: a
network cannot distinguish a sentinel from a measurement, so absence must travel out of band.

#### 2.1.4 Age representation

`age_ticks[t, c]` — ticks since channel c last produced a genuine sample, `log1p`-scaled, clipped
at the window length. Zero when the current tick contains one.

Ticks rather than seconds: the tick is the model's time unit, so the quantity is integer-valued,
bounded, and needs no unit conversion between edge and PC.

**Age is a PC-only input.** On the ESP32 the read schedule is deterministic and there is no packet
loss, so age would be near-constant across training — a degenerate-variance channel, which is
exactly the Temp/Hum failure mode. The edge model does not receive it (§2.1.5).

#### 2.1.5 Tensor layout

**PC model:**

```
X : (T=24, 5)   median-reduced values, contract §2.1 order, indices 0..4
A : (T=24, 5)   age_ticks, log1p, clipped
                -> concatenate to (24, 10) as the convolutional input
V : (5,)        per-window validity, contract §2.3 bits 0..4
                -> injected AFTER temporal pooling, never as a conv channel
```

**Edge model:**

```
X : (T=10, 5)   identical reduction, identical order, 50 s span
V : (5,)        post-pooling
                no age channels (§2.1.4)
```

Two deliberate changes from the previous draft of this section:

**T moves from 120 rows at 1 Hz to 24 ticks at 5 s.** The window is still 120 s. On a 1 Hz grid
four of every five CO2 rows were forward-fill padding and the tensor was 5× larger for no
additional information. Aligning to the 5 s tick also puts the PC and edge models on the same grid,
so the inter-model agreement metric (§4.3) compares *decisions* rather than binning schemes.

**Validity leaves the per-timestep tensor.** `INFERENCE_CONTRACT.md` §2.3 defines validity as
per-window, not per-timestep. Carrying it as a `(T, 5)` channel contradicted the binding contract
and modelled a variation that does not exist. It now matches the edge model's post-pooling
injection (`TINY_MODEL_SPEC.md` §3.2), which is also what makes it affordable there.

**Consequence for §2.2, flagged not resolved.** At T = 24 the dilated stack must be re-sized:
dilations `[1, 2, 4, 8]` at k = 5 give a receptive field near 121, sized for the 1 Hz grid and now
5× the window. Reduce to `[1, 2, 4]` (RF ≈ 43) or similar. **Step 3 does not own this** — it is a
§2.2 change, listed as open in §7.

#### 2.1.6 What step 3 may decide, and what it may not

Step 3 owns implementation. It does not own representation.

**Fixed here — step 3 may not change:**

- 5 s tick, both models
- tick boundaries on a shared absolute epoch (§2.1.7)
- median as the sub-tick reduction, all five channels
- carry-forward on empty ticks; never sentinel-fill
- `age_ticks`, log1p, clipped — PC only, never on the edge
- validity per-window, post-pooling, both models
- the tensor layouts above
- no extremum or dispersion feature without a passing ablation

**Step 3 may decide, and should record the choice:**

- the age clip ceiling (24 proposed) and the exact `log1p` scaling constant
- whether the median is computed streaming or from a buffer
- ring-buffer layout and memory strategy
- the n = 2 convention — mean of both, or the lower value. Not load-bearing; state it.
- forward-fill policy for **display** (the dashboard may fill freely; the model may not)

**Step 3 must escalate rather than decide:**

- any evidence a sensor *does* respond within a tick — that reopens §2.1.2
- any channel where median and mean diverge materially on real data
- receptive-field consequences (§2.2)

#### 2.1.7 Tick alignment

Both models bin on **absolute 5 s UTC boundaries** (`floor(epoch_ms / 5000)`), not on device
uptime. If the two bin on different boundaries the agreement metric measures binning rather than
agreement.

This exposes a gap in the telemetry record: **the PC model cannot currently compute age.** Each
post carries one timestamp, but a post is a snapshot of the firmware's *latest* values — a channel
may not have updated since the previous post, and nothing in the record says so. Age needs to know
when each channel was last genuinely measured. New contract requirement:
`INFERENCE_CONTRACT.md` §3.1.

### 2.2 Backbone

Dilated temporal convolutional network:

- Stem: `Conv1D(64, k=7, same)` → BN → GELU
- 4 residual dilated blocks, dilations `[1, 2, 4, 8]`, each
  `Conv1D(96, k=5, d)` → BN → GELU → dropout(0.15) → `Conv1D(96, k=5, d)` → BN → residual → GELU
  (receptive field ≈ the full window)
- Attention pooling over time rather than GAP — the pooling weights double as a saliency plot
  showing *when* in the window the model decided.

Target ~300–600 k parameters. Minutes on CPU. **Do not scale up**: a large model on 12 k
synthetic windows is a viva liability, not an asset.

Why a TCN over LSTM/Transformer: fixed-length windows, no autoregression needed, parallel
training, and the dilation structure maps onto "this channel updates every 5 s." A Transformer at
this data scale will overfit and the choice will not survive questioning.

### 2.3 Heads

**Head A — hazard classification.** Dense(64) → **Dense(7)** softmax over the contract's fixed
class order, with structural logit masking per `INFERENCE_CONTRACT.md` §2.4. Identical label space
to the edge model — this is what makes the agreement metric in §4.3 possible. Do not "improve" the
taxonomy here.

**Head B — imputation.** *(Corrected from v0.1 of this spec, which specified concentration
regression.)*

The original formulation was degenerate: the model's inputs **are** concentrations, so regressing
CO ppm from a window containing CO ppm is an identity function with extra steps. An examiner
would find that in one question. The head is only meaningful if the target is something the input
does not already contain.

**Target: reconstruct a channel that is absent or invalid, from the remaining channels.**

| Target | Unit | Grounding |
|---|---|---|
| CO | ppm | ZE07 is factory-calibrated |
| CO2 | ppm | SCD40 is factory-calibrated |
| O2 | % vol | field-calibrated to 20.9 in fresh air |
| CH4 | **normalized ADC** | ADC-only by design — never ppm or % vol |
| H2S | **normalized ADC** | ADC-only by design — never ppm |

Heteroscedastic: predict `µ` and `log σ²` per target via `Dense(64) → Dense(10)`. The uncertainty
output is the most defensible element in this document — a model trained largely on synthetic
data *should* be uncertain on real inputs, and a head that can say so is honest in a way a point
estimate is not.

**The target list is unchanged by the v2.0 scope cut**, because HR was already excluded. The
reasoning given then — that inferring a physiological state from environmental channels is weakly
grounded, and a safety decision must never rest on it — turned out to anticipate the decision to
drop the sensor entirely. That is worth noting in the paper as consistency rather than luck: the
same argument that excluded HR as an imputation target also removed `Health_Emergency` from the
taxonomy (`INFERENCE_CONTRACT.md` §2.2).

**Excluded targets, with reasons:**

- **Temp, Hum.** Removed from model inputs entirely on 11 August after the ablation measured them
  as actively harmful (`TINY_MODEL_SPEC.md` §1.7). Not inputs, so not targets.

**Why imputation is the right choice.** It is validatable *today* with zero new hardware — mask a
channel, reconstruct it, measure error against the held-out truth. It directly serves the reality
that two channels have no sensor (§1.2). And it exploits couplings the generator already encodes,
most usefully CH4 displacing O2 at ~0.21× by volume, which lets an uncalibrated CH4 ADC rise be
cross-checked against a *calibrated* O2 drop.

**Head C (recommended) — OOD / abstain.** Energy score (`-logsumexp` of logits) or Mahalanobis
distance on the penultimate embedding, thresholded on held-out real Safe data. When OOD, defer to
the deterministic thresholds of §1.6 rather than reporting a confident class.

### 2.4 Loss

```
L = w_cls · FocalCE(A, γ=2, class-weighted)  +  w_imp · GaussianNLL(B)
```

Balance via Kendall & Gal homoscedastic uncertainty weighting rather than a hand-tuned constant —
learned, and citable.

Impute in **log space for CO and CO2** (2–3 orders of magnitude), linear for O2 (narrow 16–21 %
band), and linear for CH4/H2S normalized ADC. Report errors in native units, and for CH4/H2S
report them explicitly as dimensionless.

### 2.5 What is genuinely novel, stated bluntly

**Not novel — do not claim:**

- Multi-task classification + regression on gas sensors. Prior art: TFA-CNN
  (DOI 10.3390/s24134126), single-sensor multi-task VOC (DOI 10.1016/j.snb.2025.137853),
  binary-mixture multi-task (DOI 10.3390/s25082355).
- 1D-CNN / TCN on gas time series. Ancestor: DOI 10.1109/JSEN.2024.3363698.
- Smart helmet with gas sensors and IoT alerting. Thoroughly occupied; the helmet is the
  platform, not the contribution.
- Heteroscedastic regression, focal loss, attention pooling, dilated convolutions. Standard.

**Defensible as ours, strongest first:**

1. **The two-tier architecture with an explicit degradation contract** (`INFERENCE_CONTRACT.md`).
   Two models over one label space — one at 18 KB / 54 KB arena, one unconstrained — with a
   specified safety-preserving handoff and a measured inter-model agreement rate. The TinyML gas
   literature is single-tier. Wardana et al. (DOI 10.1109/LSENS.2023.3315249) put two models on
   one MCU, which is a different thing.
2. **Cross-channel imputation as a response to permanent sensor limitations.** Using calibrated
   channels to reconstruct uncalibratable ones — O2 corroborating an ADC-only CH4 — is a concrete
   answer to a real constraint, and it is not something we found published for wearable gas
   sensing.
3. **The age/validity representation** (§2.1) for asynchronous, partially-failed multi-rate
   suites.
4. **Uncertainty-gated deferral to deterministic thresholds.** An ML system that knows when to
   hand back to rules is a safety-engineering argument, and it answers the synthetic-data
   objection directly rather than dodging it.
5. **The complete released chain** with real numbers at every stage.

Honest framing: **the contribution is the system and the methodology, not the architecture and
not the accuracy number.**

---

## 3. Handoff architecture

**Moved to `INFERENCE_CONTRACT.md` §5.** It is the interface between the two models, so it lives
in the contract; duplicating it here would guarantee drift.

The parts that constrain *this* model: the PC model is primary but never holds *exclusive* alarm
authority, because the on-device threshold layer runs independently of it in every link state (§1);
it emits the shared record with `inference_source: pc_live` or `pc_backfill` (§3); it reprocesses
backfilled windows non-realtime but never retroactively clears an alarm (§5.3); and displayed
severity is `max(threshold, edge, pc)` (§4).

---

## 4. Evaluation

### 4.0 E2 results — measured, 9 August 2026

The harness has been run against v0.1. This section records outcomes; §4.1–§4.6 remain the
standing methodology.

| Regime | v0.1 | Note |
|---|---|---|
| E1 — i.i.d. synthetic | 100 % | Chance 12.5 % |
| E2 — shifted generator | **24.4 %** | ~2× chance |
| E2_hardware_reality | **1.4 %** | **Below chance** |
| Deterministic thresholds, E2 shift | **0.458** | vs model **0.244** |

**Reading 1 — below-chance is corruption, not weak learning.** A model that has learned something
poor still scores near chance. 1.4 % is the signature of a model pinned to a single class that is
rarely correct — precisely what the HR defect predicted. Per-class recall confirms it:
`Health_Emergency` 0.788, `Safe` **0.000**, all others ~0.

**Mechanism: the original static analysis was right.** `HR = 0` wraps to **161.6 bpm**, above the
120 bpm trigger. The harness's quantisation line *looks* like it clamps but does not —
`.astype(np.int8)` wraps before `np.clip` runs (`QUANT_BUGS_NOTE.md`). Clamping would not have
saved it either: a clamped `HR = 0` reads 13.8 bpm and trips the `< 50` branch instead. The alarm
fires constantly either way, which is the sense in which the clamp was never the fix.

**Reading 2 — the scope change does not rescue the model.** Removing HR should lift
E2_hardware_reality back toward the ~24 % range. It does nothing about 0.244 against a 0.458
threshold baseline. **These are independent findings and the second is the important one.** Treat
any narrative of the form "we found the HR bug, fixed it, and the model works now" as false until
v0.2 clears 0.458 on the same harness.

**Reading 3 — this is a publishable result either way.** A deterministic rule set outperforming a
CNN at this data scale, measured rather than asserted, with a documented diagnosis of why, is a
stronger contribution than an unexamined accuracy figure. §4.4 already made the threshold baseline
mandatory for exactly this reason. Report it prominently rather than burying it.

**Consequence for priorities.** The gap is a *generator* problem, not an architecture problem, and
two further results from the same run pin that down:

- **The GBT baseline collapses too** (0.1532 on E2, *below* the CNN's 0.2441). So this is not
  "classical beats deep." Everything *learned from this generator* fails under shift; only the
  threshold rules — which learned nothing from it — hold up. That isolates the fault to the
  training distribution rather than to model class or capacity.

  > **Refined, 16 Aug 2026 (§4.0h).** Right conclusion, too-broad scope: this GBT trained **without
  > drift augmentation**. With it, the same model class scores **0.664 on E2 vs the threshold's
  > 0.513, on every seed.** The fault was the training distribution's **missing `Safe`-manifold
  > drift width** specifically — not "everything learned from this generator."
- **Float scores worse than int8 on E2** (0.1285 vs 0.2441). The v0.1 README's "quantisation gap
  0.00 pp" was an E1 measurement and is meaningless under shift. **The cause is not regularisation**
  — int8's bounded arithmetic was truncating Temp/Hum corruption that float propagated faithfully.
  Once those channels are removed the three inference paths converge to within 0.007
  (`TINY_MODEL_SPEC.md` §1.7a). The quantisation gap is not interpretable until they are out.

Effort belongs in `TINY_MODEL_SPEC.md` §4.2, with E2 re-run after each individual generator change
so the remaining gap gets attributed rather than merely improved.

**The Temp/Hum ablation (§7.6) has since been run and verified on the real int8 path** — both
channels removed from model inputs, E2 lifted to 0.317–0.324 depending on inference path. Still
short of the 0.458 baseline on every path, so the gate is unchanged. `TINY_MODEL_SPEC.md` §1.7a.

Note the chance level moves to **14.3 %** with 7 classes. Re-baseline before comparing v0.2 numbers
against the table above.

### 4.0b Hardware-alignment corrections — 16 August 2026

`Sensor-Alignment-Brief.md` is authoritative. `INFERENCE_CONTRACT.md` §2.0 carries the channel and
class consequences; this section carries the generator and evaluation ones.

#### 4.0b.1 Corrected CH4 sampling — and what `Methane_Risk` now means

**DONE, 16 August 2026.** `gen_methane_risk` and `_mos_sensor_response` implement exactly the
corrected sampling below. The feasibility check that gated this work (whether O2 corroboration is
even detectable at the action point) is §4.0c; it came back marginal, which is why the class's
justification is now framed around graceful degradation under drift rather than in-distribution
discrimination.

`gen_methane_risk` previously drew `end = rng.uniform(1.0, 5.0)` % vol against an MQ-4 that
saturates at 1.0. Every window in the class terminates at or beyond the ceiling.

**The safety context reframes this more usefully than "the sensor is inadequate."** Methane's LEL
is 5 % vol and mining practice acts at 20–25 % of LEL — so **0.5 and 1.0 % vol are the correct
action numbers**, and the MQ-4 reaches the bottom of that band. For a device whose job is *alarm
and evacuate at the action point*, a sensor that reports up to the action point and then pins is
not useless: you do not need to quantify past the concentration at which you leave.

So `Methane_Risk` stops being a magnitude-estimation problem and becomes an **approach-and-crossing
detection** problem. That is both what the hardware supports and what the operational decision
requires.

**Corrected sampling:**

- Generate true concentration over roughly **0.05 – 2.0 % vol** — realistic, and deliberately
  extending past the ceiling because mines do.
- **Apply saturation in the sensor model, not in the sampler.** The feature pins at the ceiling;
  the underlying concentration does not. A pinned reading is itself information — it means "≥ 1.0",
  which is exactly the actionable statement.
- Label from the *true* concentration crossing the action band, so the training signal is the
  crossing rather than the magnitude.
- Concentrate sampling density in **0.2 – 1.0 % vol**, where the sensor still discriminates. This
  is where the model can actually learn something; above 1.0 every sample looks identical.

**Report the irreducible consequence rather than hiding it:** above 1.0 % vol the model cannot
distinguish 1.0 from 5.0 — action point from LEL. That is a hardware limitation to state plainly.
It is also *why* the O2 corroboration matters: O2 displacement keeps varying above the CH4 ceiling
(0.209 % vol O2 per 1 % vol CH4), so O2 carries severity information after CH4 has pinned. That is
a genuine, defensible reason for the coupling to be in the model.

#### 4.0b.2 Corrected H2S sampling

**DONE, 16 August 2026 — branch (b) built.** `gen_toxic_h2s` generates state sequences directly
(`_h2s_state_sequence` / `_h2s_hazard_candidate` / `_debounce_states`): a random onset tick,
optional escalation, and a firmware-realistic `H2S_HOLD_TICKS = 2` debounce before either
transition commits — the mechanism below, implemented rather than left as a choice between branches.
`eval/baselines.py`'s `THRESHOLDS["H2S"]` (formerly the analytic 0.6670 ADC cutoff) is gone,
replaced by `H2S_STATE_TRIGGER = 1` (fires on state ≥1). `eval/shift.py` drops H2S from every
continuous-domain perturbation (gain drift, additive baseline drift, ADC graininess) and adds
`apply_h2s_state_jitter` in their place — see §4.0a.5's own branch-(b) prediction below, now built
rather than merely anticipated.

The 10–50 ppm range and the 20 ppm OSHA PEL derivation are both retired. Neither survives a part
that publishes no calibration curve (`INFERENCE_CONTRACT.md` §2.0, correction 2).

- ~~Branch (a): generate a resistance-ratio trajectory directly~~ — not built; branch (b) below was
  built per the 16 August decision.
- **Branch (b), built:** state sequences — dwell times, transition timing, and the ~2 s hold counter
  the firmware applies before a state changes. The hold counter is a real temporal feature and is
  modelled, not idealised away.

#### 4.0b.3 CO2 — the same mistake, softer

**DONE, 16 August 2026.** `gen_co2_buildup` now draws `end = rng.uniform(1000.0, 2000.0)`, fully
inside the SCD40's specified accuracy range — brought into spec rather than modelled as
unspecified-accuracy degradation.

`gen_co2_buildup` previously drew `end = rng.uniform(2000.0, 5000.0)`; the SCD40's specified
accuracy range is 400–2000 ppm. The whole class sat above it.

Unlike the MQ-4 the SCD40 keeps responding, so this degraded gracefully rather than pinning, which
is why "bring into spec" was a live option here (unlike CH4, where the sensor genuinely cannot
report past 1.0 %vol) — see `INFERENCE_CONTRACT.md` §2.0a for the systematic version of the check:
for every class, verify the defining excursion lies inside the reporting sensor's usable range.

#### 4.0b.4 Temp and Hum — reinstate, but only with the coupling, and say what supersedes what

The brief says keep both, because both MOS sensors drift with them. **Your reading of the conflict
is correct and it is the important point here:** §1.7 measured that neutralising Temp/Hum improved
E2 by 0.19, but the mechanism §1.7 itself identified was that *the generator never varied them* —
`Hum` was touched by no class generator at all and `Temp` only by the since-deleted
`gen_health_emergency`. That is a measurement of the **generator**, not of the **channels**.

§1.9 already pre-specified this exact situation, so this is not a reversal under pressure — it is
the reinstatement test firing as designed:

> *"Reinstate the channels only if neutralising them hurts by more than 0.01 macro-F1 — the same
> pre-registered rule, run the same way."*

**Status: the §1.7 result is SUPERSEDED PENDING RE-RUN, not reversed.** It remains valid as a
statement about the v0.1 generator and should be reported as such. It stops being a basis for
excluding the channels the moment the generator models the coupling.

**Conditions for the re-run to be a fair test.** Reinstating the columns without modelling the
coupling reproduces precisely the harmful configuration §1.7 measured — degenerate training
variance meeting real deployment variance. So:

1. `R₀` (and hence the ratio) must be a **function of Temp and Hum in the training generator**, not
   only in the E2 shift. This is the substantive work; the column change is trivial beside it.
2. Temp and Hum must vary realistically **across and within sessions** — 18–35 °C, 40–95 % RH, with
   within-session drift.
3. Coupling strength must be grounded, not chosen — same discipline as ε (§4.0a.2). MOS baseline
   varies materially across the humidity range; the honest source is the Tier 1 real Safe
   recordings, which capture Temp, Hum and both MOS baselines simultaneously and at zero extra cost.
4. Re-run the ablation with the **unchanged** pre-registered rule: keep only if neutralising *hurts*
   by ≥ 0.01 macro-F1.

**Under time pressure the conservative choice is to leave them out of v0.2 and document the
disagreement.** Bringing the columns back is nearly free; modelling the coupling is not — and
columns without coupling is the configuration we have already measured as harmful. Accept the
brief's *hardware fact* (MOS sensors drift with T/RH) while deferring its *modelling
recommendation* until the generator can represent it. State both in the report.

**One knock-on if they do come back:** §4.0a.2 notes that `ε_drift` is largely T/RH-driven and that
the model, having lost those channels, cannot compensate it. With them back and coupled, it can —
which removes that limitation and is a further argument for doing the coupling work when time
allows.

#### 4.0b.5 Missing-sensor policy — adopt the brief's safety rule on top of validity bits

The brief reports that firmware emits `NaN` and **drops the field entirely** on sensor failure, and
recommends holding the last valid reading for a bounded staleness window and then **skipping
inference** rather than imputing.

The contract already chose the brief's stated alternative — per-channel validity flags (§2.3) —
which the brief acknowledges is the more robust option. The two are complementary, and the skip
rule adds something validity bits alone do not: **a bound beyond which no inference is emitted at
all.** *"A confident wrong answer is the worst possible output for a safety device"* is the same
principle as §5.4's freeze-don't-blank rule.

Adopt both: validity flags for graceful degradation within the staleness bound, hard skip beyond
it. The skip threshold is a firmware constant and belongs in `INFERENCE_CONTRACT.md` §7 as an open
value.

### 4.0a Shift-model validity — settled 12 August 2026

Three coupled corrections, prompted by the k-sweep on the CH4/H2S shift-magnitude scale
(threshold baseline 0.4785 → 0.3422 → 0.2121 at k = 0, 1, 2, with the chosen k = 1 sitting on the
steepest part of the sigmoid). **They resolve together and in this order.** No post-step-1 E2
number is quotable until all three land.

#### 4.0a.1 `E2_hardware_reality` as written is no longer a valid scenario

`apply_zero_fill_missing_channels` runs after the whole `SHIFT_PIPELINE` loop and unconditionally
sets CH4 and H2S to 0.0. Its own docstring says why: *"absent the validity mask v0.2 introduces,
the most plausible naive window-builder default is 0.0."*

**That condition is now prohibited, not merely improved on.** `INFERENCE_CONTRACT.md` §2.3 requires
a driverless channel to be marked *invalid* and §2.4 requires its classes to be structurally
masked. Zero-filling is exactly the sentinel-fill the contract forbids, for exactly the reason the
HR defect demonstrated. The scenario is currently measuring a bug the v2.0 design makes
unreachable.

The bit-identical 0.2757 across k = 0..1 is the proof: the zero-fill erases the entire shift
pipeline on those two channels, so the scenario is **insensitive to the shift model by
construction**. It is a degenerate-constant-input test, not a hardware-reality test.

There is also a second, quieter defect. With classes 2 and 3 unreachable, macro-F1 still averages
over all 7 classes, two of which score a mechanical zero recall. **That is not a performance
measurement, it is an arithmetic artefact of the denominator.** Any masked scenario must report
macro-F1 over the *reachable* label space and state which classes were excluded.

**Redefinition.** The single `E2_hardware_reality` scenario splits, because it was conflating two
conditions with different lifetimes:

| Scenario | Models | CH4/H2S treatment | Lifetime |
|---|---|---|---|
| **`E2_hw_today`** | No CH4/H2S driver written yet | Validity bits cleared; classes 2, 3 structurally masked; macro-F1 over the 5 reachable classes. Values carried forward, **never zero-filled** | Temporary — closes when Ruhaab's Tier 0 drivers land |
| **`E2_hw_deployed`** | Drivers exist; real measurement conditions | Full shift pipeline **plus** `ADC₀` estimation error (§4.0a.2) | Permanent — this is the deployment condition |

The distinction matters because the reason CH4/H2S are absent changed with step 1. Before, the
model wanted ppm and the sensor could never supply it — a permanent capability gap. Now the model
wants `ΔADC/ADC₀`, which this hardware *can* produce; the channels are missing only because the
driver is unwritten. That is a schedulable backlog item, not a property of the system.

`E2_hw_today` is therefore a **transitional** scenario with an expiry date. Report it as such; do
not let it become the headline hardware number, because it describes a condition the project
intends to remove.

#### 4.0a.2 `ADC₀` estimation error — the model

**Form. One parameter, not two.** Firmware normalises against an *estimate* `ADC₀̂ = ADC₀(1 + ε)`.
Writing `x` for the true feature and `x̂` for what the model actually receives:

```
x̂ = (1 + x) / (1 + ε) − 1
```

exactly, for `x = (ADC − ADC₀)/ADC₀`. To first order `x̂ ≈ x − ε(1 + x)`, i.e. an offset **and** a
gain change — but both driven by a single ε. **Do not model offset and scale as independent
perturbations**; that would double the degrees of freedom and misrepresent the physics.

**Resolve the double-count with `baseline_drift`.** `ShiftConfig.baseline_drift_sigma` currently
applies an *additive* 0.15 drift to CH4 and H2S. For a ratio-normalised channel, `ADC₀` error **is**
the physical mechanism of zero-point drift, and it has a different functional form. Applying both
double-counts the offset term. **For CH4 and H2S, the `ADC₀` error model replaces additive
`baseline_drift`.** Retain additive drift for CO, CO2, O2, Temp and Hum, where it is the correct
form.

**Where in the pipeline.** `ADC₀` normalisation physically happens *after* the ADC reading and
*before* transport. So: after any raw-ADC-domain perturbation (gain drift, spikes, graininess),
before cadence/dropout (transport effects). Concretely it belongs inside `SHIFT_PIPELINE`, not
after it — and unlike the zero-fill, **nothing downstream may overwrite it.**

**Range violation, and what firmware must do.** `x` is bounded ≈[−1, +1] by construction, but
`x̂ = (1+x)/(1+ε) − 1` breaks the upper bound when ε < 0: at `x = 1.0` and `ε = −0.05`, `x̂ = 1.106`.
The lower bound is safe (`x = −1 → x̂ = −1` for any ε). Firmware must clip to the contract range,
so the shift must clip identically after applying ε — otherwise the harness feeds the model values
the deployed system would never emit.

**Per-session constant, not per-timestep.** Decompose `ε = ε_session + ε_drift(t)`:

- `ε_session` — warm-up completeness and clean-air purity at capture. Systematic, fixed for the
  whole session.
- `ε_drift(t)` — slow within-session `R₀` drift, largely temperature- and humidity-driven.

Drift timescales are hours; a window is 50–120 s. **Within a window ε is constant.** Implement as a
single scalar per channel per window, not a time-varying trace.

> **Known limitation, state it in results.** The generator has no session concept (already noted in
> `eval/e2_harness.py`), so ε must currently be drawn i.i.d. per window. Real `ε_session` is
> constant across all windows in a session. This is **optimistic for the threshold baseline**: an
> i.i.d. error averages out across windows, whereas a persistent per-session bias shifts every
> decision the same way. Closing it needs session structure in the generator — the same gap that
> blocks split-by-session hygiene (§4.5).

**Magnitudes — do not hand-pick, and here is why the k-sweep matters.** The k-sweep showed the
threshold baseline moving 0.48 → 0.21 across a plausible range of one hand-chosen constant, with
the default landing on the steepest part of the curve. Choosing σ for ε by the same method would
repeat that mistake on a parameter the whole CH4/H2S channel definition depends on.

Error budget, largest first:

| Source | Character | Rough scale |
|---|---|---|
| Incomplete MOS warm-up at capture | systematic, per session | dominant — MOS `R₀` asymptotes over minutes |
| Capture air not at `C_ref` | systematic, per session | depends on siting |
| Within-session `R₀` drift (T/RH-driven) | slow drift | smaller than the above |
| ADC read noise, averaged over warm-up | random | negligible if averaged (σ/√N) |

**The grounding experiment, which replaces the guess.** `σ_session` is directly measurable and
cheap: **power-cycle the assembled helmet N ≥ 20 times in clean air, record `ADC₀` on each cycle,
and `σ(ADC₀)/mean(ADC₀)` is `σ_session`.** It needs only the Tier 0 driver and a clean room — no
calibration gas, no reference instrument, no approvals. Until it is run, any σ in the config is a
placeholder and must be labelled one.

**Interim default and mandatory sweep.** Use `σ_session = 0.04` as a *declared placeholder*, and
report every E2 number accompanied by a sweep over `σ_session ∈ {0, 0.01, 0.02, 0.04, 0.08, 0.16}`
for both the model and the threshold baseline. Two rules on reading it:

1. **State where the operating point sits on the curve.** The k-sweep's real lesson was not that
   k = 1 was wrong but that it sat on the steepest segment, which is the least defensible place to
   quote a point estimate from.
2. **If no flat region exists across the plausible range, report the curve, not a number.** A
   single macro-F1 on a steep curve is a statement about the config file, not about the model.

**Interaction with §1.7 worth recording.** `ε_drift` is largely temperature- and humidity-driven,
and Temp/Hum were removed from model inputs. The model therefore *cannot* learn to compensate this
term — by construction. It has to be handled by the firmware's re-baselining policy
(`INFERENCE_CONTRACT.md` §7.5) rather than by the network. This is the concrete case §1.9
anticipated when it required both channels to stay in the data pipeline.

#### 4.0a.3 Cutoff derivation — and why it depends on §4.0a.2

`eval/baselines.py` sets CH4 and H2S at 0.4 `ΔADC/ADC₀`, chosen from "the empirical gap between
Safe and hazard-class window-max values on the E2 shift distribution." The threshold baseline is
the gate. **A gate fitted on the evaluation distribution is not a gate.**

**Rule, in strict precedence order:**

1. **Derive analytically from the published trigger band.** Take the class trigger from
   `INFERENCE_CONTRACT.md` §6.1 clause (b) and push it through `_mos_sensor_response`. Touches no
   data at all, is reproducible from the spec, and is how CO (35 ppm), O2 (19.5 %) and CO2
   (2000 ppm) were already derived. **This is the required method** — and note it cannot be done
   until clause (b) is closed, which is the forcing function that closes it.
2. **Fallback — fit on E1 only**, with the fitting rule written down *before* the number is
   computed. E1 is the training distribution, so the baseline sees exactly what the model saw and
   nothing more. That is the fair-comparison line.
3. **Forbidden — E2, `E2_hw_*`, or any shifted or held-out distribution**, by any method, including
   "just looking at the percentiles."

Whatever is used goes in the file with provenance, in the form `baselines.py` already uses.

**Now the coupling the three questions share.** A *fixed absolute* cutoff `T` on `x̂` fires at true
`x = T + ε(1 + T)`. At `T = 0.4` and `σ_session = 0.04`, the effective trigger point swings by
±0.056 at 1σ — **14 % of the nominal cutoff, driven entirely by baseline estimation error.** So:

- The gate number is a function of the ε model. **`σ_session` must be fixed before the gate is
  set**, or the gate gets invalidated by the next shift-model change.
- More usefully: an absolute cutoff is structurally fragile to precisely the error being modelled.
  A **session-relative** rule is not. For a rule of the form `x̂(t) − x̂(baseline) > T`:

  ```
  x̂(t) − x̂(b) = (x(t) − x(b)) / (1 + ε)
  ```

  The offset term cancels exactly and only a `1/(1+ε)` gain error survives — turning a ±14 %
  sensitivity swing into a ~4 % one.

**Recommendation, and it closes §6.1 clause (b) at the same time:** publish the CH4/H2S trigger as
a **rise above the session baseline**, not an absolute `ΔADC/ADC₀` level. That is what "trend-and-
ratio definitions against a per-session clean-air baseline" in §6.1 already implies; it is robust
to the dominant error term; it is derivable analytically per rule 1; and it is applicable to a real
recording with no concentration ground truth, which was the whole reason clause (b) was open. The
dashboard rule (`thresholds.js`) should take the same form.

#### 4.0a.5 What survives the 16 August hardware brief

`Sensor-Alignment-Brief.md` lands after §4.0a was written. Survival of steps 3–5 of §4.0a.4, by
branch:

| §4.0a.4 step | Branch (a), raw ratio | Branch (b), one-hot |
|---|---|---|
| **3 — ε model** | **Survives**, re-parameterised for MQ-4 / SEN0568 | **Void on the ML side.** `ADC₀` error becomes *state-boundary jitter* — perturb transition thresholds and hold-counter timing instead. Much smaller model |
| **4 — `E2_hw` split** | **Survives unchanged** | **Survives unchanged.** It is about validity and masking, not units, so no branch touches it. The brief's NaN/drop-field policy makes it *more* concrete |
| **5 — k × σ sweep** | Survives; both magnitudes must be re-derived for the new parts | Collapses. σ disappears with ε; k is replaced by a much smaller sweep over state-boundary jitter |

**Pausing that work was the right call.** Building an ε model for a channel that may become
one-hot is the single most wasteable piece of work currently queued, and the branch resolves with
one answer from Srijan.

#### 4.0a.4 What must be re-measured before a new gate number is set

In order. Each step invalidates the numbers from the one before it.

1. Close `INFERENCE_CONTRACT.md` §6.1 clause (b) — publish the CH4/H2S trigger, session-relative.
2. Re-derive `baselines.py` CH4/H2S cutoffs analytically from it (§4.0a.3 rule 1). Discard 0.4.
3. Add the `ADC₀` error model; remove additive `baseline_drift` for CH4/H2S (§4.0a.2).
4. Replace `E2_hardware_reality` with `E2_hw_today` and `E2_hw_deployed` (§4.0a.1); report masked
   scenarios over the reachable label space.
5. Re-run E2 with the joint sweep over the CH4/H2S shift scale *k* and `σ_session`, reporting both
   model and threshold baseline.
6. Set the gate at a **declared operating point**, with the sensitivity curve published beside it.

**On the gate itself.** 0.458 was measured on the 8-class, 8-channel, pre-step-1 configuration;
0.3422 is the current k = 1 post-step-1 figure. Neither is quotable as *the* gate. What survives is
the **principle** — v0.2 must beat the deterministic baseline measured in the same harness run,
under the same shift config, at the same operating point. That is stricter than a frozen number,
because it cannot be satisfied by a shift-config change that happens to depress the baseline.

### 4.0c Claim reframe — in-distribution discrimination retested and retired, 16 August 2026

The §2.2 class-set revision (16 Aug, prompted by the hardware brief) asked, for each class with a
single required channel, whether a rule already answers it. Extended past `Toxic_H2S` to the two
classes with a plausible multi-channel story — `Methane_Risk` (CH4 + O2 corroboration) and
`Combined_Hazard` (≥2 simultaneous channels) — because keeping either without asking the same
question would be inconsistent with the reasoning that moved the other four out.

**Both were tested in-distribution (E1) and both failed.**

- **`Methane_Risk`.** The CH4→O2 displacement coupling (0.209 %vol O2 / %vol CH4) against the
  DFRobot Gravity's real noise (σ=0.15) and resolution (~0.1 %vol) never clears a 3σ bar at the
  0.5 %vol action-band decision point, on either contract window — PC (120 s): SNR 1.51 at the
  decision point, doesn't clear 3σ until CH4≈1.0 %vol (the MQ-4's own saturation ceiling); edge
  (50 s), the safety-authority model: SNR 1.11 at the decision point, doesn't clear 3σ until
  CH4≈1.38 %vol, **outside the sensor's reportable range entirely**. A second, independent finding
  from the same check: comparing window O2 against a *fixed* reference (20.9) is unusable at any
  window length under real drift (SNR 0.01–0.03) — `ShiftConfig.gain_drift` is a ±10–20 %
  multiplicative draw made once per window, 20–40× the signal, and does not average down with more
  samples. Any O2 corroboration must be session-relative, never absolute.
  Evidence: `eval/results/ch4_o2_corroboration_feasibility_20260816T201710.json`,
  `eval/ch4_o2_corroboration_feasibility.py`.
- **`Combined_Hazard`.** `eval/baselines.py`'s existing threshold-conjunction rule
  (`n_fired ≥ 2 → Combined_Hazard`) recovers the true label from `gen_combined_hazard` at
  **recall 0.951, precision 0.999 under E1**. `gen_combined_hazard` layers 2–3 *full*
  single-hazard-range excursions via max/min, so every training window already has ≥2 channels
  past their own individual threshold by construction — there is no sub-threshold synergy in the
  label definition for a model to learn. The residual ~5 % recall gap is sampling noise (a layered
  hazard occasionally drawing too mild a magnitude to cross its own threshold), not a pattern.
  Evidence: `eval/results/combined_hazard_feasibility_20260816T200809.json`,
  `eval/combined_hazard_feasibility.py`.

**Consequence — retiring one claim, keeping another.**

**Retired:** *v0.2 does not claim ML discriminates what deterministic rules cannot, in-distribution.*
That was the implicit framing behind keeping any class beyond `Safe` in the model's label space, and
it is now tested and false for all seven classes as currently generated — the five moved to
deterministic alarms outright, and the two retained below are not exceptions to this, only the two
with a different remaining argument (below).

**Retained, and this is now the whole argument for having a model at all:** *v0.2 claims ML degrades
more gracefully than a fixed threshold under sensor drift (E2)* — §4.0a.4's "principle" above,
stated bluntly rather than left implicit. `Combined_Hazard`'s own numbers make the case for why this
is worth testing rather than assumed: the threshold-conjunction rule falls from 0.951/0.999 recall/
precision under E1 to **0.680/0.335 under E2** — a rule at 0.34 precision is two false alarms per
true one, a real failure mode on a device worn continuously. Whether a trained model degrades *less*
than that under the same shift is **untested and is exactly what the E2 gate (§4.0a.4) measures.**
Training is the test, not this check.

**Label space, final: `{Safe, Methane_Risk, Combined_Hazard}`.** Both retained specifically because
they are the two places a learned model could plausibly show drift robustness a fixed threshold
cannot — `Methane_Risk` via a (weak, marginal) multi-channel corroboration signal, `Combined_Hazard`
because it is inherently multi-channel and so the most exposed to compounding single-channel drift
under a rigid rule. Neither is carried on an in-distribution justification. The other four classes
(`Toxic_CO`, `Toxic_H2S`, `Oxygen_Deficiency`, `CO2_Buildup`) are never sampled into the model's
training or eval sets at all; they are caught exclusively by the threshold layer, which runs
independently and whose alarm is `max()`'d with the model's per `INFERENCE_CONTRACT.md` §4. The
7-class alarm vocabulary is unchanged for the dashboard and contract (§2.2).

**`Combined_Hazard` generator limitation, stated rather than patched.** A genuine ML-justified
version needs a real sub-threshold synergy mechanism — two or more channels each individually below
their own alarm threshold, whose combination is nonetheless dangerous (a physiologically real
candidate: CO and hypoxia both impair oxygen delivery via different pathways, so sub-threshold CO
plus sub-threshold O2 depletion could plausibly compound before either alone reaches its danger
point) — with a **cited coupling constant**, not a chosen one. No such mechanism exists in the
generator today, and inventing one now would repeat the exact mistake already corrected twice in
this document: the CH4/H2S shift magnitudes that had to be pulled out and re-derived
(§4.0a.3 — "a gate fitted on the evaluation distribution is not a gate") and the O2 gain-drift σ
this same check exposed as unmeasured. Left as an explicit gap, not built.

**Reporting obligation this creates.** Per-class E1 *and* E2 results, model vs. threshold vs. GBT,
for `Methane_Risk` and `Combined_Hazard` specifically — the E2 gap per class is the number that
matters, not aggregate macro-F1, which would hide exactly the result this section exists to surface.
If the model does not beat the threshold baseline on E2 for either class, that is reported plainly,
alongside this evidence trail, as a legitimate negative result — not softened, and not the last
finding to be added after training makes it inconvenient to say.

### 4.0d NOT YET A FINDING — bug report pending attribution, 16 August 2026

**Status downgraded on review, same day.** The table below was initially written up as a measured
negative result. It is not one yet: the failure mode (Safe predicted on ~0 of 3000 E2 windows,
remaining mass split ~50/50 between the two hazard classes independent of truth) is degenerate
output, and two un-separated causes could produce it — frozen BatchNorm statistics breaking under
E2 covariate shift, **and** an unaddressed train/eval class-prior mismatch (training used balanced
33.3/33.3/33.3 priors; the E2 eval set realizes 90.8/4.6/4.6). Reporting either mechanism as "a
learned model degrades less gracefully than fixed thresholds" would claim something this run did
not test. §4.0e reports the controlled, one-change-at-a-time runs that attribute the gap; this
section is superseded by it and kept only as the raw number that triggered the re-check.

Trained per `eval/train_and_evaluate_v02.py`: TINY_MODEL_SPEC.md §3's edge CNN (Conv1D×2 → GAP →
Dense), 3-class output, contract §2.1a's 7-column input, 5 seeds, mean ± std. Explicit scope
decision, not an oversight: §4.1's channel-dropout augmentation and §3.2's validity injection are
**not** built in this pass — a different concern (missing-sensor robustness) from the
drift-robustness question this section measures.

| Class | E1 (NN / thr / GBT) | E2 (NN / thr / GBT) | E2 gap (NN − thr) |
|---|---|---|---|
| Safe | 1.000 / 0.967 / 1.000 | **0.060** / 0.637 / 0.664 | **−0.577** |
| Methane_Risk | 0.997 / 0.595 / 0.999 | **0.096** / 0.319 / 0.321 | **−0.222** |
| Combined_Hazard | 0.997 / 0.793 / 0.999 | **0.095** / 0.584 / 0.170 | **−0.490** |
| macro (3 classes) | 0.998 / 0.785 / 0.999 | **0.084** / 0.513 / 0.385 | **−0.429** |

**The model does not beat the threshold baseline on any retained class under E2. It loses to GBT
on two of three as well.** This is the legitimate negative result flagged as a possible outcome
above, now measured rather than hypothesised.

**Diagnosed, not left as a bare number** (full detail:
`eval/results/v02_train_eval_20260816T205557_diagnosis.md`). The E2 collapse is worse than a
trivial "always predict Safe" rule would score (~0.33 macro-F1 on this ~99%-Safe distribution),
which is itself the flag that something more specific than "the model generalises poorly" is
happening — the same standard this document already applied to the HR defect (§4.0). Per-class
prediction inspection shows the mechanism: under E2, the model predicts `Safe` on essentially none
of 3000 windows (1 prediction) and splits the rest ~50/50 between `Methane_Risk` and
`Combined_Hazard` **independent of the true class** — not a wrong decision boundary, a coin flip
gated off from a third of its own output space.

**Two un-attributed candidate mechanisms, not one diagnosed cause.** The original write-up here
named frozen BatchNorm statistics (same class of defect as the Temp/Hum finding, §1.5/
`TINY_MODEL_SPEC.md` §1.7: `SAFE_NOISE` training variance is tight, `ShiftConfig.gain_drift` alone
is ±10–20% multiplicative, and BN's running mean/var are frozen from E1) as *the* mechanism. That
was premature — training used balanced class priors (33.3/33.3/33.3) while the E2 eval set is
90.8/4.6/4.6 Safe, an unaddressed prior mismatch that independently predicts under-prediction of
`Safe`. Both were live candidates and neither had been isolated. **No conclusion is drawn in this
section.** §4.0e reports the controlled runs that separate them.

### 4.0e Attributed, 16 August 2026 — one change at a time, per §4.0d's re-check

Four runs, same 5 seeds, same training/eval scaffolding as §4.0d, changing exactly one axis each
(`eval/train_and_evaluate_v02_diagnostics.py`; no dropout or weight decay added in this pass —
bundling generic regularization with the two targeted changes below would make attribution
impossible again):

- **`baseline`** — §4.0d's model, frozen BN, unchanged. Reference point.
- **`groupnorm`** — only the normalization layer changed, BatchNorm → GroupNormalization.
  Per-sample normalization has no running statistic to mismatch train vs. test, so this isolates
  whether frozen BN statistics were the cause.
- **`bn_recalibrated`** — the *same* trained baseline weights, with BN's running mean/var adapted
  to the E2 batch via unlabelled forward passes (`training=True`, no gradient step — Conv/Dense
  weights do not change) before scoring. Not a shippable fix; the gap between this and `baseline`
  is the measurement of how much of the collapse was BN specifically.
- **`logit_adjusted`** — the same baseline model, logits corrected at inference by the log
  train/test prior ratio (Menon et al. logit adjustment), isolating the prior-mismatch
  contribution alone.

**Results** (E2 macro-F1 over the 3 model classes, mean ± std, 5 seeds — full per-class table and
per-seed detail: `eval/results/v02_diagnostics_20260816T211306.json`):

| Variant | Safe | Methane_Risk | Combined_Hazard | Macro | Δ vs. `baseline` |
|---|---|---|---|---|---|
| `baseline` | 0.213 ± 0.162 | 0.121 ± 0.027 | 0.094 ± 0.008 | **0.1426 ± 0.062** | — |
| `groupnorm` | 0.088 ± 0.087 | 0.116 ± 0.035 | 0.117 ± 0.012 | 0.1069 ± 0.041 | **−0.036** |
| `bn_recalibrated` | 0.201 ± 0.142 | 0.118 ± 0.023 | 0.104 ± 0.008 | 0.1410 ± 0.054 | **−0.002** |
| `logit_adjusted` | 0.258 ± 0.188 | 0.133 ± 0.036 | 0.092 ± 0.008 | 0.1613 ± 0.073 | **+0.019** |

**Neither hypothesized mechanism was the dominant cause.**

- **BN statistics ruled out as primary cause.** `bn_recalibrated` — same trained weights, BN's
  running mean/var adapted to the actual E2 batch — is statistically indistinguishable from
  `baseline` (Δ = −0.002, inside noise). If frozen BN statistics were driving the collapse,
  recalibrating them to the distribution actually being scored on should have recovered most of
  the gap. It recovered essentially none. `groupnorm` corroborates this from the other direction:
  a normalization scheme with **no** train/test statistic to mismatch by construction scores no
  better than `baseline` (Δ = −0.036, itself inside the seed-to-seed noise, and if anything
  slightly worse). Frozen BatchNorm statistics do not explain this collapse.
- **Prior mismatch is real but small.** `logit_adjusted` — correcting the training/eval prior
  mismatch (33.3/33.3/33.3 vs. 90.8/4.6/4.6) via the log prior ratio at inference — gives the only
  positive, consistent improvement (Δ = +0.019 macro, concentrated in `Safe` F1: 0.213 → 0.258).
  Real, but small: it closes roughly 5% of the gap to the threshold baseline (0.513), not the bulk
  of it.
- **Most of the gap is unexplained by either tested artifact.** Best single intervention
  (`logit_adjusted`) still leaves macro-F1 at 0.161 against the threshold's 0.513 — a 0.352 gap
  neither mechanism accounts for. That residual is consistent with genuine lack of robustness in
  an under-regularized, small-capacity model trained only on tight-variance i.i.d. E1 data meeting
  substantial E2 shift (gain drift, baseline drift, cadence realism, packet dropout, spikes, H2S
  state-boundary jitter) — not an implementation bug within what was tested here.

**"Honest negative result" was premature — retracted below, same day.** §4.0e as originally written
stopped as soon as the two hypothesized artifacts were ruled out, without re-applying the bar that
flagged the original 0.0835 as suspicious in the first place: **every number in the table above
(0.107–0.161) is still below what a constant always-predict-Safe rule scores on this eval prior**
(0.317 — see §4.0f). A model below a constant predictor is degenerate output, not weak
generalisation, and "ruled out two specific causes" is not the same claim as "therefore this is
weak generalisation." §4.0f re-applies the bar and reclassifies.

### 4.0f Reclassified, 16 August 2026 — degenerate output, not a shift-sensitivity measurement

One more diagnostic run, no new fixes, no new variants
(`eval/train_and_evaluate_v02_diagnostics_v2.py`), answering four questions before drawing any
conclusion:

**1. E1 alongside E2, same realistic (E2-matching) prior for both, all four variants.**

| Variant | E1 macro-F1 | E2 macro-F1 |
|---|---|---|
| `baseline` | 0.999 ± 0.001 | 0.069 ± 0.014 |
| `groupnorm` | 0.998 ± 0.002 | 0.088 ± 0.031 |
| `bn_recalibrated` | 0.998 ± 0.002 | 0.088 ± 0.025 |
| `logit_adjusted` | 0.999 ± 0.001 | 0.074 ± 0.020 |
| **always-Safe (constant)** | **0.317 ± 0.000** | **0.317 ± 0.000** |

E1 is strong for every variant (~0.998–0.999) — rules out a pipeline or input-construction bug in
training. But **every trained variant scores below the constant predictor on E2**, and by a wide
margin (0.069–0.088 against 0.317). E1 strong + E2 below-constant is necessary but not sufficient
for "real shift sensitivity" — question 3 decides which of the two remaining categories this is.

**2. Always-Safe as an explicit row.** Computed analytically from the realized E2 prior
(Safe = 90.8%): `F1_Safe = 2·precision·recall/(precision+recall)` with precision = 0.908,
recall = 1 → 0.9519; `F1_MR = F1_CH = 0` (never predicted). Macro = 0.3173, matching exactly.
Now a standing row — every future model number in this document is compared against it.

**3. Pooled E2 confusion matrix, `logit_adjusted` (the best-scoring variant), 5 seeds combined,
n = 16,350 — raw counts, not a summary:**

```
                    predicted
                Safe    MR     CH
true  Safe    269    7202   7379    (14,850 true)
      MR        0     407    343    (   750 true)
      CH       12     321    417    (   750 true)

predicted totals:  Safe=281   MR=7930   CH=8139
true totals:       Safe=14850 MR=750   CH=750
```

**The prediction distribution is collapsed onto the rare classes, not roughly matched to the true
prior.** True Safe fraction is 90.8%; predicted Safe fraction is 1.7%. `Methane_Risk` and
`Combined_Hazard` together account for 98.3% of predictions against a true combined rate of 9.2%
— close to inverted, not "the model leans hazard-heavy under uncertainty." Safe recall is 1.8%
(269/14,850): the model calls the overwhelming majority of genuinely safe windows a hazard.

**4. `model_input()` column consistency, checked directly.** Training-path and E2-eval-path
tensors verified identical in column count, H2S one-hot validity (sums to 1 in both), and O2/CH4
column alignment against their telemetry source indices, every seed. **No reorder bug** —
`INFERENCE_CONTRACT.md` §2.1a's failure mode is not what happened here.

**Classification, per the pre-registered rule:**

- E1 strong — not a pipeline bug (rules out category 3).
- E2 below-constant **and** the prediction distribution is collapsed onto the rare classes, not
  matched to true priors — **this is category 2: an unresolved implementation issue.**

**This is explicitly not evidence about whether ML degrades more or less gracefully than a fixed
threshold under drift, and must not be characterised that way.** §4.0e's "honest negative result"
and its attribution to "genuine lack of robustness in an under-regularized model" are retracted.
Ruling out frozen BN statistics and prior mismatch as *dominant* causes (§4.0e's runs, which stand
as measurements) does not mean the residual is architecture-robustness signal — the near-total
loss of `Safe` recall (1.8%) alongside intact within-hazard discrimination (`MR` and `CH` are each
correctly recovered more often than their false-positive rate into each other, per the matrix
above) points at something more specific still to find, not general fragility. **Not diagnosed
further in this pass — no fixes, no new variants, per instruction.** Regularization, dropout and
channel-dropout augmentation remain out of scope until the output is non-degenerate; adding them
now would not be testable against anything.

### 4.0g Drift augmentation — hardware-derived magnitudes, PROPOSED, awaiting approval

**Status: magnitudes proposed, not yet run. Nothing in this section has been trained or measured.**

**The mechanism this tests.** §4.0f's matrix shows `Safe` recall at 1.8% while `Methane_Risk` and
`Combined_Hazard` still separate from *each other* at ~54%. The learned representation survived
the shift; one decision boundary did not. `Safe` is the only class defined by *proximity to
baseline on every channel simultaneously*, and the training generator contains only independent
per-sample Gaussian noise — `gain_drift` and `baseline_drift` live in `eval/shift.py` and are
applied at **evaluation time only**. So training presents `Safe` as a tight point cloud, and E2's
per-window multiplicative gain translates every window off it at once. The threshold baseline
survives the same drift because its cutoffs (CO 35 ppm, O2 19.5 %, CO2 2000 ppm) sit far above the
`Safe` range, so the margin absorbs the offset. This also explains why BatchNorm, GroupNorm and
logit adjustment all changed nothing (§4.0e): none of them moves that boundary.

**The test:** retrain with the same *class* of perturbation applied at training time, so the model
sees a `Safe` region with realistic width rather than a point cloud. One run.

#### 4.0g.1 Sourcing rule, and why it matters here specifically

**Magnitudes are derived from hardware plausibility — `Sensor-Alignment-Brief.md` and datasheet
characteristics — never from `ShiftConfig`'s E2 values.** Drawing them from the evaluation
distribution would be training on the test distribution, the identical error §4.0a.3 already
caught and discarded in the `baselines.py` CH4/H2S cutoffs (*"a gate fitted on the evaluation
distribution is not a gate"*). Where a datasheet figure is not available, a **conservative** value
is used and labelled as such below; nothing is reverse-engineered from what would make E2 score
well.

**Anti-gaming note, stated because the direction of the bias matters.** Every derived magnitude
below is *smaller* than its E2 counterpart. That is the conservative direction **against** the
hypothesis being tested, not for it: narrower training augmentation means the model still sees a
narrower `Safe` manifold than E2 presents, making the collapse *less* likely to be fixed, not
more. If the augmentation works despite under-covering E2, the mechanism is real; if it fails,
that is a genuine outcome and not an artifact of having tuned the magnitudes generously.

#### 4.0g.2 Per-channel derivation

**CO — Winsen ZE07-CO, electrochemical, factory-calibrated digital ppm.**
Two physically independent mechanisms, so gain and offset are separate parameters.
*Gain (span drift):* ±5%. Electrochemical CO cell span drift is conventionally quoted at a few
percent per year, with temperature sensitivity on top; ±5% between sessions is generous for that
class of part. **Conservative — not a cited ZE07 figure.**
*Offset (zero drift):* σ = 1.0 ppm. The brief gives 0.1 ppm resolution and alert thresholds at
2/10/20/35 ppm; a 1 ppm zero offset is half the lowest alert threshold — a meaningful but not
absurd between-session zero drift for an electrochemical cell. **Conservative — not a cited
figure.**

**CO2 — Sensirion SCD40. The one channel with a genuine published accuracy spec.**
Datasheet accuracy over the 400–2000 ppm range (the range the brief confirms, and the range
`gen_co2_buildup` was corrected into per §4.0b.3) is **±(50 ppm + 5% of reading)**. That decomposes
directly onto the two mechanisms:
*Gain:* ±5%, the proportional term, read straight off the spec.
*Offset:* σ = 25 ppm, treating the ±50 ppm additive term as an approximate 2σ bound.
ASC (automatic self-calibration, enabled per `INFERENCE_CONTRACT.md` §2.1) continuously re-anchors
the baseline against 400 ppm fresh air, which bounds long-term offset drift and is the reason not
to inflate this further. **Datasheet-derived.**

**O2 — DFRobot Gravity SEN0322, electrochemical, field-calibrated to 20.9 in fresh air.**
*Offset:* σ = 0.15 % vol. Per-session field calibration to 20.9 (`INFERENCE_CONTRACT.md` §2.1)
directly bounds this — after calibration, residual offset is on the order of calibration
precision, and the brief gives resolution ~0.1 % vol, so ~1.5 resolution steps.
*Gain:* ±2%. Electrochemical O2 cell output is temperature-dependent; a couple of percent across a
shift's temperature swing is plausible. Note ±2% of 20.9 is already ±0.42 % vol — **28% of the
entire 19.5–21.0 decision band the brief identifies** — so a larger figure is not defensible for a
cell that is re-zeroed each session. **Conservative, bounded by the calibration argument.**

**CH4 — MQ-4, ratio-normalised ADC. Uses the ε model already in this document, not a new
parameter.**
§4.0a.2 established the correct functional form for a ratio-normalised channel —
`x̂ = (1+x)/(1+ε) − 1`, **one** parameter producing both an offset and a gain change, with the
explicit instruction *"do not model offset and scale as independent perturbations"* — and declared
**σ_session = 0.04** as the interim placeholder, grounded in warm-up completeness and clean-air
purity at capture, pending the N ≥ 20 power-cycle experiment. That value is reused verbatim here.
It was derived independently of and prior to any E2 tuning, and remains **a declared placeholder,
not a measurement**, exactly as §4.0a.2 labels it. Per-window constant (drift timescales are hours;
a window is 50 s). **Spec-derived, placeholder status carried forward.**

**H2S — DFRobot Fermion SEN0568, categorical.**
Calibration drift cannot manifest as a continuous distortion on a 3-state output; per §4.0a.5 it
becomes **state-boundary jitter**. Hardware basis: the firmware's ~2 s hold counter against a 2 Hz
sensor rate makes transition timing uncertain by roughly one hold-counter period, i.e. ±1 tick at
the model's 1 Hz tick. *Probability:* 0.15 per window. **Conservative — deliberately half E2's
0.3, because that 0.3 was itself chosen rather than derived.**

**Temp / Hum:** no augmentation. Not model inputs (§1.5, `TINY_MODEL_SPEC.md` §1.7), so their
perturbation cannot reach the model.

#### 4.0g.3 Proposed training augmentation vs. E2's `ShiftConfig`, per channel

| Channel | Mechanism | **Proposed (training)** | E2 `ShiftConfig` (eval) | Ratio | Basis |
|---|---|---|---|---|---|
| CO | gain | **±5%** | ±10–20% | 2–4× smaller | conservative |
| CO | offset σ | **1.0 ppm** | 1.5 ppm | 1.5× smaller | conservative |
| CO2 | gain | **±5%** | ±10–20% | 2–4× smaller | **datasheet** (5%-of-reading term) |
| CO2 | offset σ | **25 ppm** | 40 ppm | 1.6× smaller | **datasheet** (±50 ppm as 2σ) |
| O2 | gain | **±2%** | ±10–20% | **5–10× smaller** | conservative + calibration bound |
| O2 | offset σ | **0.15 % vol** | 0.2 % vol | 1.3× smaller | resolution + per-session calibration |
| CH4 | ε (single param) | **σ = 0.04**, ratio form | additive σ = 0.15 **and** ±10–20% gain | structurally different | §4.0a.2 placeholder |
| H2S | boundary jitter | **p = 0.15** | p = 0.30 | 2× smaller | conservative |
| Temp/Hum | — | **none** | σ 0.8 / 4.0 | n/a | not model inputs |

**How and why these differ — three distinct kinds of difference, not one:**

1. **Offsets are broadly comparable (1.3–1.6× smaller).** E2's additive zero-drift terms are
   roughly hardware-plausible. This is the part of E2's shift model that holds up.

2. **Gains differ by 2–10×, and O2 is the extreme case.** E2 applies a single shared ±10–20%
   multiplicative range to *every* continuous channel. On O2 that is ±2.09 to ±4.18 % vol against a
   decision band (19.5–21.0) only **1.5 % vol wide** — the gain perturbation alone is **1.4× to
   2.8× the width of the entire band**, on a cell the system field-calibrates to 20.9 every
   session. That is not a hardware-plausible figure for this part, and it is the single largest
   divergence in the table. It is also precisely the perturbation the diagnosed mechanism says
   destroys the `Safe` boundary. **Recorded as an observation about E2's shift model; E2 is NOT
   changed in this run** — it remains the fixed evaluation distribution, and changing the eval
   target mid-diagnosis would invalidate comparison with every prior number in §4.0d–f.

3. **CH4 differs structurally, not just in magnitude.** E2 applies additive drift *and* gain to a
   ratio-normalised channel; §4.0a.2 already established that for such a channel the `ADC₀` error
   model **replaces** additive `baseline_drift`, and that applying both double-counts the offset
   term. The proposal uses the single-parameter ε form. This is following existing spec, not a new
   decision.

**Consistency with the k-sweep finding, worth stating plainly:** §4.0a.2/§4.0a.3 already recorded
that `ShiftConfig`'s CH4/H2S magnitudes were hand-picked and that the threshold baseline swings
0.48 → 0.21 across a plausible range of one such constant. So this table is **hardware-derived vs.
hand-picked**, not *correct vs. wrong* — and the gap it exposes on O2 is a reason to re-derive
E2's own magnitudes later, as its own separately-scoped piece of work, not now.

#### 4.0g.4 Application and scope

- Applied at **training time only**. E1 and E2 evaluation sets are untouched, so all numbers stay
  comparable to §4.0d–f.
- Gain and offset drawn **once per window** (not per sample) — per-sample draws would average out
  and reproduce exactly the point-cloud `Safe` manifold the run exists to widen.
- Applied to **all classes**, not only `Safe`: sensor calibration state is a property of the
  session, not of the hazard present.
- Normalisation statistics refit on the augmented training data, since that is what the model sees.
- **No other change.** No dropout, no weight decay, no architecture edit, no new variants beyond
  the augmented model itself.

#### 4.0g.5 Pre-registered decision rule, fixed before the run

- Beats **0.3173** (always-Safe) **and** beats the threshold baseline on any class under E2 → that
  is the result; set the gate.
- Beats 0.3173 but loses to the threshold baseline → **the honest negative result**, properly
  attributed, reported as one.
- Still below 0.3173 → **stop diagnosing.** Goes in as an unresolved implementation issue with the
  full trail, exactly as §4.0f has it.

Reporting on completion: E1, E2, the always-Safe row, per-class E2 gap against the threshold
baseline, and the pooled confusion matrix, so `Safe` recall recovery is directly visible.

**The evidential asymmetry — fixed here, before the numbers are seen, because it is the thing most
likely to be misread afterwards.** The rule above is a **gate rule**: it decides what ships and
what the report claims about performance. It is *not* a test of the §4.0f mechanism, and the two
must not be conflated when the result is written up:

- **If augmentation fixes the collapse → the mechanism is confirmed.** This direction is
  informative precisely *because* the magnitudes under-cover E2 (§4.0g.1, §4.0g.3): recovering
  `Safe` recall while training on a strictly narrower drift distribution than the eval set applies
  is strong evidence that a too-tight training `Safe` manifold was the cause.
- **If augmentation does not fix it → the mechanism is NOT falsified.** Under-coverage is exactly
  the condition under which a correct diagnosis would still fail to produce a fix. Every derived
  magnitude is 1.3–10× smaller than its E2 counterpart, and on O2 — the channel §4.0g.3 identifies
  as the largest divergence and the most likely driver — training augmentation is **5–10× smaller**
  than the eval perturbation. A model taught a `Safe` region ±2% wide on O2 and then evaluated
  under ±10–20% would still meet windows far outside anything it saw. Failure is therefore
  consistent with the mechanism being right *and* with it being wrong, and cannot distinguish them.

**Consequence for the write-up, binding:** a loss here is reported as *"the pre-registered gate was
not met"* — never as *"the diagnosis was wrong"* or *"the mechanism was ruled out."* Ruling the
mechanism out would need a separate experiment that actually covers E2's magnitudes, and that
experiment is not this one and is not authorised by this approval. The honest statement available
under a loss is: the gate was not met, and the mechanism remains untested at the magnitudes that
matter.

### 4.0h Result — drift augmentation, measured 16 August 2026

Run per §4.0g, `eval/train_with_drift_augmentation.py`, 5 seeds, magnitudes exactly as approved.
Raw: `eval/results/v02_drift_augmented_20260816T235600.json`.

#### 4.0h.1 The mechanism is confirmed

| | pre-augmentation (§4.0f) | drift-augmented | |
|---|---|---|---|
| `Safe` recall (E2, pooled n=16,350) | **0.018** | **0.431** | **24× recovery** |
| `Safe` windows predicted `Safe` | 269 / 14,850 | 6,394 / 14,850 | |
| Total `Safe` predictions | 281 | 6,449 | |
| E2 macro-F1 (NN) | 0.069 ± 0.014 | 0.392 ± 0.099 | |

**The output is no longer degenerate, and §4.0f's category-2 classification is discharged.** The
§4.0f diagnosis was correct: training presented `Safe` as a point cloud, and widening it with
hardware-plausible per-window drift recovered the boundary. Per §4.0g.5's asymmetry note this is
the informative direction — it worked *despite* augmentation magnitudes 1.3–10× smaller than the
eval perturbation they were tested against.

#### 4.0h.2 Full E2 table

| Method | Safe | Methane_Risk | Combined_Hazard | Macro |
|---|---|---|---|---|
| **always-Safe (constant)** | 0.952 | 0.000 | 0.000 | **0.3173** |
| NN (drift-augmented) | 0.590 ± 0.124 | 0.425 ± 0.179 | 0.162 ± 0.012 | 0.392 ± 0.099 |
| Threshold baseline | 0.637 ± 0.009 | 0.319 ± 0.012 | 0.584 ± 0.021 | 0.513 ± 0.011 |
| **GBT (drift-augmented)** | **0.919 ± 0.025** | **0.568 ± 0.039** | 0.507 ± 0.067 | **0.664 ± 0.040** |

E1 is unchanged and near-ceiling for NN and GBT alike (0.998 / 0.998 macro), so augmentation cost
nothing in-distribution.

#### 4.0h.3 The pre-registered rule fires "set the gate" — with two caveats that must travel with it

By §4.0g.5's rule the CNN beats the constant (0.392 > 0.3173) and beats the threshold baseline on
one class (`Methane_Risk`, +0.107), so the rule returns **"that's the result."** Reporting that
without the following would be misleading:

**Caveat 1 — the CNN's per-class win is inside seed noise and flips sign.** `Methane_Risk` per
seed: **+0.131, −0.184, +0.269, +0.332, −0.014** — three wins, two losses, σ = 0.179 against a
mean gap of +0.107. On macro, seed 2 scores 0.224, *below* the 0.3173 constant. **The CNN's
advantage is not reproducible across seeds and must not be quoted as a per-class win.** PROJECT_NOTES.md's
own rule applies: a margin smaller than its own standard deviation is not a result.

**Caveat 2 — `Combined_Hazard` is still badly broken for the CNN** (0.162 vs. the threshold's
0.584). The pooled matrix shows why: 8,168 `Combined_Hazard` predictions against 750 true, with
7,126 `Safe` windows misrouted there. `Safe` recall recovered; the `Safe`→`Combined_Hazard`
boundary did not.

```
                    predicted
                Safe     MR      CH
true  Safe     6394    1330    7126     (14,850)
      MR         44     381     325     (   750)
      CH         11      22     717     (   750)
```

#### 4.0h.4 The actual result: a learned model does beat the thresholds — but it is the GBT

**`GBT` beats the threshold baseline on macro (0.664 vs. 0.513) and on two of three classes, on
every single seed** (0.696 / 0.651 / 0.692 / 0.692 / 0.591 against the threshold's ~0.50–0.53 —
no overlap, unlike the CNN). Per-class: `Safe` +0.282, `Methane_Risk` +0.249, `Combined_Hazard`
−0.078. This is the robust, reproducible finding from this run, and it is a stronger claim than
the CNN's marginal one.

**It also reverses a standing project finding.** §4.0 and `TINY_MODEL_SPEC.md` §1.8 record *"the
GBT baseline collapses too — 0.1532 on E2 … everything learned from this generator fails under
shift; only the threshold rules survive,"* used to argue the fault was the training distribution
rather than model class. That conclusion was drawn from a GBT trained **without** drift
augmentation. With it, the same model class on the same window statistics beats the rule set
decisively. **The corrected statement:** what failed under shift was not "everything learned from
this generator" but "everything learned from a generator whose `Safe` manifold had no drift width."
That is a materially different — and more useful — finding, and it should replace the old one in
the write-up rather than sit beside it.

**Consequence for v0.2's direction.** The gate is met by a model, but not by the *edge* CNN, which
is the arena-constrained artefact `TINY_MODEL_SPEC.md` specifies and the one that must run on the
ESP32-S3. A GBT on window statistics is not deployable under §2's 64 KB arena as-is. So the honest
position is: **drift augmentation is required in the generator regardless** (it is what makes any
learned model viable under shift), and the CNN's remaining gap to both GBT and the thresholds is
now a genuine, non-degenerate architecture/capacity question — the first point in this project at
which regularization, capacity and augmentation-strength are testable questions rather than
noise on top of a broken output. Not pursued in this pass, per the one-run scope.

### 4.1 The rule that prevents repeating the 100 % problem

> **No accuracy figure computed on a held-out split of the same generator that produced the
> training data may appear as a headline result** — not in the paper, the slides, or a README.

That number is a pipeline sanity check. Report it once, in a methods table, labelled *"i.i.d.
synthetic sanity check — not a performance claim."* The v0.1 README's "100 % test accuracy" is the
right instinct half-executed: it carries a caveat but still sits in the headline metrics table,
where an examiner reads it first.

### 4.2 Four regimes, always reported together

| ID | Regime | Measures | Expected |
|---|---|---|---|
| **E1** | Synthetic, i.i.d. held-out | Pipeline correctness only | ~100 % — meaningless |
| **E2** | Synthetic, **shifted generator** | Robustness to misspecification | A **stress test**, not a deployment estimate — see §4.2a |
| **E3** | **Real Safe recordings** | False alarms per hour | Decides deployability |
| **E4** | **Real controlled excursions** | Per-class recall on real signals | Small-n, report CIs |

> ### 4.2a E2 IS A STRESS TEST, NOT A DEPLOYMENT SCENARIO — finding, 16 August 2026
>
> **Every E2 number this project has ever quoted — including the 0.513 threshold baseline, the
> retired 0.458 gate, v0.1's 0.244, and every figure in §4.0d–§4.0h — describes a stress test, and
> none of them is a deployment-performance estimate.** This must appear wherever an E2 number is
> reported.
>
> **The measurement.** `ShiftConfig.gain_drift` applies one shared **±10–20 % multiplicative**
> range to every continuous channel. On O2, whose baseline is 20.9 % vol, that is **±2.09 to
> ±4.18 % vol** — against a decision band (19.5–21.0) only **1.5 % vol wide**. The gain perturbation
> alone is **1.4× to 2.8× the width of the entire decision band**, applied to an electrochemical
> cell the system **field-calibrates to 20.9 in fresh air every session**
> (`INFERENCE_CONTRACT.md` §2.1). A hardware-plausible figure for that part is ±2 % (§4.0g.2),
> making E2's O2 gain **5–10× larger than the hardware supports**.
>
> The same comparison across all channels (§4.0g.3) shows the pattern: E2's *additive* offsets are
> roughly hardware-plausible (within 1.3–1.6× of derived values), while its *gains* are 2–10×
> larger, with O2 the extreme. E2 is therefore not a uniformly-inflated shift — it is specifically
> the gain terms, and specifically worst on the narrowest-band channel.
>
> **Why this was not caught earlier.** The ±10–20 % range is defensible for the channels it was
> presumably reasoned about (CO, CO2, CH4 span two or more orders of magnitude, so a percentage
> gain is modest relative to their decision bands). Applying the same *percentage* to O2 — which
> operates in a 7 % window of its nominal range — makes it enormous in absolute terms. A shared
> multiplicative constant is the wrong parameterisation for a channel set with this much spread in
> band-to-range ratio. The k-sweep (§4.0a.2–§4.0a.3) already established that `ShiftConfig`'s
> CH4/H2S magnitudes were hand-picked and that the threshold baseline swings 0.48 → 0.21 across a
> plausible range of one such constant; this is the same class of defect on a different channel,
> found by deriving from hardware rather than by sweeping.
>
> **What follows, and what does not.**
> - **E2 remains unchanged.** It is the fixed evaluation distribution for §4.0d–§4.0h, and altering
>   it mid-diagnosis would invalidate comparison across every number in that sequence. This is a
>   labelling correction, not a re-run.
> - **E2 stays useful.** A pessimistic stress test is a legitimate and demanding instrument, and
>   "survives a shift larger than the hardware can produce" is a meaningful robustness statement.
>   It is simply not the same statement as "will perform at this level in a mine."
> - **No E2 number may be presented as expected field performance**, in the paper, the slides or a
>   README. Deployment performance is what E3 and E4 measure, and neither has data yet
>   (`INFERENCE_CONTRACT.md` §2.1: no real recordings exist).
> - **Re-deriving `ShiftConfig`'s magnitudes from hardware is queued work**, scoped separately, and
>   should reuse §4.0g.2's per-channel method. Until then, report E2 with this caveat attached.

**E2 is the workhorse and needs no hardware.** Perturb the generator with effects it never saw
and evaluate the trained model *without retraining*:

- multiplicative gain drift (±10–20 %) and slow additive baseline drift
- warm-up transients in the first 30–60 s
- cross-sensitivity — ZE07 CO cells respond to H2S; MEMS methane sensors respond to humidity
- dropped packets and channel outages, exercising the age/validity channels of §2.1
- realistic per-channel cadence per §1.3, including 0.2 Hz CO2 staircase hold
- spike artefacts and ADC quantization
- **realistic class priors** — Safe at >99 %, not 1/8

The gap E1 − E2 *is* the generalisation result. Reporting it shows you measured what your critics
would have measured for you, and answers the *International Journal of Coal Geology* critique
quoted in the synthesis memo.

### 4.3 Metrics

**Classification (Head A)**

- **Macro-F1**, not accuracy. With Safe at 99 % priors, accuracy is uninformative and reads as
  naive.
- Per-class recall with bootstrap 95 % CIs; full confusion matrix.
- **False alarms per hour** on E3 — for a wearable, the metric that decides whether it gets worn.
  Under-reported in the literature, so reporting it is a differentiator.
- **Detection latency** — seconds from hazard onset to first correct alarm, as a distribution
  (median, p90). More meaningful than accuracy for a safety system, and what a mining engineer
  will actually ask.
- **Calibration** — ECE and reliability diagram. A model at 100 % on synthetic data will be
  grossly overconfident on real inputs; measuring that is a defence, not measuring it is an
  ambush waiting to happen.

**Imputation (Head B)**

- MAE / RMSE per target in native units — ppm for CO/CO2, % vol for O2, **dimensionless for
  CH4/H2S**. Never report an ADC-derived quantity with a ppm label.
- **Error within the decision band specifically.** Accuracy at CO 30–40 ppm matters (danger
  threshold 35); accuracy at 400 ppm does not.
- Reconstruction error **as a function of how many other channels are valid** — the operationally
  relevant curve, since the deployed configuration has three channels missing.
- **PICP** at 90 % and the calibration curve for the heteroscedastic head. If the 90 % intervals
  cover 60 % of real values, say so.

**System**

- Edge/PC **agreement rate** (Cohen's κ) over identical windows while online — genuinely novel,
  since nobody publishes it.
- Handoff correctness: alarm persistence across induced link loss, time-to-backfill-complete,
  buffer occupancy and wrap events.

### 4.4 Baselines — non-negotiable

In the same table as the PC model:

1. **The deterministic threshold rules.** **Now measured at 0.458 vs v0.1's 0.244 under E2 shift
   (§4.0) — this is the bar, not a formality.** v0.2 must clear it to justify existing. Per
   `INFERENCE_CONTRACT.md` §4 the thresholds remain in the system either way, since they catch fast
   single-channel excursions the model's 120 s window cannot.
2. **The v0.2 edge model**, so the PC model's added value is quantified rather than assumed.
3. **Gradient-boosted trees on window statistics** (mean, std, slope, min, max per channel).
   Cheap, often strong. Its presence signals you did not reach for deep learning by default. If
   it wins, that is publishable too.

### 4.5 Split hygiene

- **Split by recording session, never by window.** Windows from a continuous recording overlap
  and share drift state; random window splitting leaks, and is exactly how synthetic-data work
  reaches 100 %. State the policy explicitly in the paper.
- Fixed seeds; mean ± std over ≥5 seeds. A single run on 12 k examples is noise.
- Hold real data out of training entirely at first, so E3/E4 are clean. Report zero-shot real
  performance *before* fine-tuning, then both.

### 4.6 Ablations

Synthetic-only vs synthetic+real fine-tune · multi-head vs classification-only (does imputation
help or hurt classification?) · window length 10 / 60 / 120 s · with vs without age and validity
channels · with vs without OOD gating.

---

## 5. Data strategy

### 5.1 Synthetic alone does not hold up

The v0.1 classifier could survive on synthetic data as one component in a hardware-led capstone.
This model cannot.

**Reason 1 — centrality raises the bar.** Once the model is the headline contribution, "trained
and tested entirely on data we generated" stops being a caveat and becomes the whole critique.
The 2024 *International Journal of Coal Geology* review quoted in the synthesis memo — that
outburst datasets are "mostly insufficient," which "questions the reliability of some applied ML
models" — is aimed at exactly this.

**Reason 2 — imputation must be validated against real couplings.** The imputation head learns
cross-channel relationships. If those relationships come only from the generator, the head
measures the generator's internal consistency. The CH4 → O2 displacement coupling is a real
physical relationship at 0.21× by volume, but *how well it survives real sensor noise, drift and
placement* is an empirical question the generator cannot answer about itself.

This is a weaker objection than the one that killed concentration regression — imputation at
least targets something the input does not contain — but it still requires real data before the
numbers mean anything.

**Reason 3 — two channels have no acquisition path** (§1.2). CH4 and H2S cannot be collected today
at any price.

**Reason 4 — E2 has now quantified the cost** (§4.0). 100 % → 24.4 % under generator shift, losing
to a threshold baseline at 45.8 %. This is no longer a theoretical concern about synthetic data;
it is a measured deficit, and the only thing that closes it is generator fidelity fitted to real
measurements.

### 5.2 What real collection takes

**Tier 0 — firmware for the missing channels. Blocking. ~1–2 weeks (Ruhaab).**
Drivers for MQ-4 (CH4) and Fermion SEN0568 (H2S); unified pin map; one combined sketch logging
all seven channels with timestamps to SD and to the backend. Plus the clean-air baseline capture
for `ADC₀` (`INFERENCE_CONTRACT.md` §6.2). Nothing downstream starts without this.

Scope now excludes the heart-rate driver, which removes roughly a third of this task.

**Tier 1 — real Safe baseline. Highest value per hour on the project. ~1 week wall-clock.**
Target **≥20 hours** across ≥5 sessions: stationary, worn while walking, worn during exertion,
different rooms and times of day, and critically **including power-on warm-up** — electrochemical
cells take minutes to stabilise and the generator models none of it.

Unlocks E3 false-alarms-per-hour, real normalization statistics (fixing §1.7), an empirical
noise/drift model to feed back into the generator, `ADC₀` baselines for CH4/H2S, and the OOD
threshold for Head C. Needs no gas cylinders, no approval, no supervision. **Raised in priority by
§4.0** — the E2 gap is a generator-fidelity problem, and this is the data that fixes generator
fidelity.

Dropping HR simplifies this: no physiological recording means no consent question, which removes
the only ethics item that was on the list.

**Tier 2 — controlled excursions:**

| Gas | Feasible? | Method | Risk |
|---|---|---|---|
| **CO2** | Yes, easily | Exhaled breath into an enclosure; dry ice in a vented box | Low |
| **O2** | Yes, with care | N₂ purge of a sealed jar containing *the sensor only* | Moderate — never a human-occupied space |
| **CH4** | Lab only | Calibration gas, fume hood, supervision | Flammable |
| **H2S** | Lab only | Calibration gas, fume hood | **Highly toxic — do not improvise** |
| **CO** | Lab only | Calibration gas, fume hood | **Toxic — do not improvise** |

Realistic outcome: **CO2 and O2 excursions real; CO, CH4 and H2S synthetic** unless the
department can arrange supervised calibration-gas access. Ask Dr. Sharma / Dr. Kalra early — a
chemical engineering lab may already have cylinders and a hood, which turns a "no" into a "yes"
cheaply. Note this affects CO only in terms of *validated excursions*; CH4 and H2S remain
ADC-only regardless of gas access, since the sensors cannot produce physical units at all.

### 5.3 The strategy

**Hybrid, with per-channel provenance stated everywhere.**

1. Harden the generator against real measurements using Tier 1 Safe data — fit noise, drift and
   warm-up empirically instead of guessing. Add the sensor response model for CH4/H2S
   (`TINY_MODEL_SPEC.md` §4.2).
2. Use public data for **realism calibration, not training**: UCI Gas Sensor Array under Dynamic
   Gas Mixtures (DOI 10.24432/C5WP4C) for real CO and CH4 dynamics, De Vito
   (DOI 10.1016/j.snb.2007.09.060) for long-horizon drift. Fit the drift and cross-sensitivity
   models to those, then generate. This converts "we made up the noise model" into "our noise
   model is fitted to published real sensor data" for very little work.
3. Train on synthetic, **fine-tune on real**, report zero-shot *and* fine-tuned so the sim-to-real
   gap is visible rather than hidden.
4. **Publish a per-channel provenance table:**

   | Channel | Safe baseline | Excursions | Physical units? |
   |---|---|---|---|
   | CO2 | real | real | yes — real MAE reportable |
   | O2 | real | real | yes — real MAE reportable |
   | Temp | real | n/a | yes |
   | Hum | real | n/a | yes |
   | CO | real | synthetic | yes, but excursions unvalidated |
   | CH4 | real | synthetic | **no — ADC only, by sensor design** |
   | H2S | real | synthetic | **no — ADC only, by sensor design** |

   Volunteering this table is the strongest move available. It converts the biggest weakness into
   evidence of rigour and pre-empts the question instead of absorbing it. The ADC rows are
   *easier* to defend than the old "uncalibrated estimate" framing, because a stated design
   constraint reads as a decision rather than unfinished work.

5. For channels without real excursion data, **report classification only, and say why.** A
   missing number you explained beats a number you cannot defend.

---

## 6. Claims to avoid at the viva

| # | Do not say | Say instead | Why |
|---|---|---|---|
| 1 | "Physics-informed neural network" | "Physics-grounded synthetic data generation" | A PINN constrains the *loss*; you constrain the *generator*. DOI 10.1038/s41598-025-02320-4 is a real PINN in this domain. |
| 2 | "100 % accuracy" — anywhere | "100 % on i.i.d. synthetic data — a sanity check, not a performance claim", with E2/E3 alongside | A headline 100 % reads as inexperience before it reads as a result. |
| 3 | "Novel multi-task architecture" | "We adopt the established multi-task pattern on a new sensor set and a two-tier deployment" | Prior art is unambiguous. |
| 4 | "Predicts hazards" | "Classifies the current hazard state from a 120 s window" | You do not forecast. Unless you add a horizon and evaluate it, "predict" loses in one question. |
| 5 | **"Measures methane / H2S concentration"** | **"Detects CH4 and H2S trends from uncalibrated ADC, relative to a per-session clean-air baseline"** | ADC-only by sensor design. A ppm figure for these channels is unsupportable in principle, not just unvalidated. |
| 6 | "Estimates gas concentrations" (of the imputation head) | "Reconstructs absent channels from correlated valid ones, with uncertainty" | The inputs *are* concentrations; regressing them would be an identity function. §2.3. |
| 7 | "Rescue Time Remaining: 12 minutes" | "Estimated time to threshold under a stated CFK model, valid only for steady-state CO exposure" + visible caveat | NBK214788 questions CFK under spiking CO and changing ventilation — a helmet's exact regime. |
| 8 | "Seamless failover" | "Graceful degradation with a defined contract: safety function is always local" | "Seamless" invites "prove it." The contract framing is stronger and provable. |
| 9 | "Detects methane and H2S" (unqualified) | "Classifies CH4 and H2S hazard patterns; validated on synthetic data only; no driver at time of writing" | §1.2. |
| 10 | "Validated in mine conditions" | "Validated in laboratory conditions; mine validation is future work" | Only sayable if you do it. |
| 11 | "GPS-based miner localisation" | Drop entirely; cite DOI 10.1080/17538947.2025.2506493 on why GPS fails underground | `USE_GPS_SENSOR = false`. The failure is a *finding*, not an apology. |
| 12 | "Generalises to unseen mines / miners" | "Evaluated on N sessions from M wearers; generalisation beyond this is untested" | No evidence exists. |
| 13 | "Real-time on-device deep learning" as if novel | "TFLite Micro deployment following established TinyML practice" | The novelty is the two-tier system. |
| 14 | "`Safe` means no hazard" | "`Safe` means no hazard among currently valid channels" | With CH4 and H2S down, `Safe` is silent about two hazards. `INFERENCE_CONTRACT.md` §2.2. |
| 15 | "Health monitoring" / "monitors miner vitals" | "Environmental hazard classification" | Heart rate is out of scope as of contract v2.0. There is no physiological sensing. Proposal and paper text both need this correction. |
| 16 | "Our model outperforms rule-based detection" | "Under E2 shift the deterministic baseline scored 0.458 to our 0.244; closing that gap is the object of v0.2" | Measured (§4.0). Claiming otherwise before v0.2 clears 0.458 is contradicted by your own harness. |

**General principle:** every limitation volunteered before it is asked gains more than it costs.
The provenance table (§5.3.4), the E1–E4 table (§4.2), the threshold baseline (§4.4) and the
overflow defects (`QUANT_BUGS_NOTE.md`) are all instances. Examiners reward candidates who have
already found their own weak points.

---

## 7. Open decisions

1. **Multi-label vs multi-class.** Keep the 7-way softmax, or move to independent sigmoid
   hazard-presence heads with `Combined_Hazard` derived? Must be decided once for both models —
   `INFERENCE_CONTRACT.md` §7.2.
2. **Window length.** 120 s proposed. Longer helps slow channels but raises model latency — though
   per §4.4 the thresholds cover fast events, which is what makes a long window acceptable.
3. **Is calibration-gas access obtainable?** Determines whether CO excursions are real. Longest
   lead time of anything here — ask this week. (Does not affect CH4/H2S, ADC-only regardless.)
4. **Who owns Tier 0 firmware, and is it on the Action Plan?** Everything in §5 blocks on it.
5. **Does the proposal or paper promise health monitoring?** Dropping HR makes this an
   environmental system. Check `Capstone Project Proposal Template-2.docx` and the paper drafts for
   physiological claims that now need retracting, and see `INFERENCE_CONTRACT.md` §8 on the
   literature-review consequence — Gap 1 partly rested on combining gas *and* physiological
   channels.
6. ~~Temp/Hum ablation.~~ **RESOLVED 11 August — dropped from model inputs, retained in the data
   pipeline.** Measured +0.1945 macro-F1 improvement on E2 from removing both.
   `TINY_MODEL_SPEC.md` §1.7 and §1.9.

---

## 8. Sequencing

1. ~~E2 harness.~~ **Done, 9 August 2026** — results and consequences in §4.0.
2. ~~Temp/Hum ablation.~~ **Done 11 August** — both dropped from model inputs (§7.6).
3. Generator changes (`TINY_MODEL_SPEC.md` §4.2) — shared by both models, starting with the
   5-channel/7-class migration. Re-run E2 after each individual change so the remaining gap is
   *attributed*, not merely improved.
4. Refactor the generator to emit multi-rate, age-annotated windows per §2.1.
5. Implement §2 behind a config file; train on synthetic; report E1 and E2 only.
6. Baselines from §4.4 in the same harness — v0.2 must clear **0.458**.
7. Handoff simulation asserting `INFERENCE_CONTRACT.md` §5.4 invariants.

**Do not start at step 5.** The E2 gap is a generator problem (§4.0); building the PC model before
steps 2–4 means building it on the same broken distribution that produced 24.4 %.

---

## Appendix — key references

| File | Relevance |
|---|---|
| `INFERENCE_CONTRACT.md` | Orderings, validity, record schema, handoff — binding |
| `TINY_MODEL_SPEC.md` | Edge model v0.2, generator change list |
| `QUANT_BUGS_NOTE.md` | Active overflow and saturation defects |
| `synthetic_generator.py` | 1 Hz assumption (§1.3); degenerate Temp/Hum σ (§1.5) |
| `normalization_constants.h` | Wrong-prior statistics (§1.7); obsolete CH4/H2S units |
| `smart_helmet_dataset.npz` | `X (12000,10,8) f32`, `y (12000,) i64` |
| `Litrature review/synthesis_memo.md` | Prior art, gaps, collisions — read before paper work |
