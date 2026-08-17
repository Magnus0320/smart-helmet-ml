# TINY_MODEL_SPEC.md — On-Helmet Model v0.2 (DRAFT)

**Capstone CPG 320 · AI/ML Powered Mining Safety Helmet · Thapar Institute**
ML lead: Abhimanyu Arya · Firmware counterpart: Ruhaab Sehgal
Status: **APPROVED 9 August 2026.** Revised for `INFERENCE_CONTRACT.md` v2.0 (7 telemetry channels,
7 classes, no heart rate). E2 run 9 Aug — §1.0. Temp/Hum ablation run 11 Aug — §1.7, which cuts
**model inputs to 5**: `[CO, CO2, CH4, H2S, O2]`. Temp and Hum are still measured and recorded;
they are simply not fed to the model.

Binding interface: `INFERENCE_CONTRACT.md`. Nothing here may redefine orderings, validity
semantics, class masking or record schema — those are contract-owned.

---

## 0. Role

The TFLite Micro classifier running on the ESP32-S3. Per `INFERENCE_CONTRACT.md` §1 (revised
16 Aug 2026 on the mentor's direction) it is the **offline-only fallback**: the PC model is primary
and runs whenever the helmet has a link; this model takes over display authority when the link
drops. It infers continuously in both states.

**The validation standard is unchanged by that demotion.** This is still the only model that runs
when nothing else is available, so accepting a weaker result here on the grounds that "the PC model
covers it" is exactly backwards — the PC model is precisely what is *not* covering it in the
condition this model exists for. Arena, latency and quantisation behaviour must be measured on
hardware (§5).

---

## 1. Why v0.1 needs retraining rather than reuse

### 1.0 The E2 result — measured, 9 August 2026

> **E2 is a stress test, not a deployment estimate (finding, 16 Aug 2026).** `ShiftConfig`'s shared
> ±10–20 % gain lands on O2 as ±2.09–4.18 % vol against a 1.5 % vol decision band — larger than the
> whole band, on a cell field-calibrated to 20.9 every session, and 5–10× the hardware-plausible
> ±2 %. **Every number in this table, the 0.458 gate below included, describes survival of a shift
> more severe than deployment.** None is expected field performance; that is E3/E4, which have no
> data. `PC_MODEL_SPEC.md` §4.2a. E2 is deliberately left unchanged — labelling correction, not a
> re-run.

| Regime | Accuracy | Note |
|---|---|---|
| E1 — i.i.d. synthetic | 100 % | Sanity check only |
| E2 — shifted generator | **24.4 %** | Chance is 12.5 % on 8 classes |
| E2_hardware_reality | **1.4 %** | **Far below chance** |
| Deterministic thresholds under E2 shift | **0.458** | vs the model's **0.244** |

Two findings, and they are independent. Conflating them would be the main way to misread this
table.

**Finding 1 — the 1.4 % is corruption, not poor generalisation.** Below-chance performance cannot
be explained by a model that has learned something weak; it is the signature of a model pinned to
one class that is rarely correct. That is exactly what the HR overflow predicted: `HR = 0` wrapping
on every window, forcing a constant `Health_Emergency` prediction — per-class recall was
`Health_Emergency` 0.788, `Safe` **0.000**, all others ~0.

The original static analysis was right: `HR = 0` wraps to **161.6 bpm**, above the 120 bpm
trigger. (The harness *looks* like it clamps but does not — `.astype(np.int8)` wraps before
`np.clip` runs. See `QUANT_BUGS_NOTE.md`.) Clamping would not have helped either: a clamped
`HR = 0` reads 13.8 bpm and trips the `< 50` branch instead. The alarm fires constantly either
way — which is precisely why the clamp was never the fix for this defect.

**Finding 2 — the model loses to the thresholds under shift, and dropping HR will not fix that.**
0.244 against 0.458 is not a quantization artefact. Removing the HR channel should recover the
1.4 % back toward the ~24 % range, but 24 % against a 46 % baseline is still a losing model. Do not
read the scope change as a solution to Finding 2. It is the finding that should drive the whole
v0.2 design.

The specs anticipated both outcomes (`PC_MODEL_SPEC.md` §4.4: *"if the model does not beat the
thresholds, that is the finding"*). It is now measured rather than hypothesised, which is a
stronger position than it sounds — see §5.

### 1.1 Baseline facts

v0.1 is 9,352 params, int8, 18 KB flash, ~54 KB arena, input `(10, 8)`, 8-class output. Five
independent reasons it cannot be deployed as-is.

### 1.2 It has never actually run

There is no TFLite code in the firmware — no `MicroInterpreter`, no `model_data` include, no
window-building buffer anywhere in the sketches. The C++ in `README.md` is an unexercised
skeleton. Nothing depends on the current weights, which makes retraining nearly free right now
and expensive later.

### 1.3 Two input channels are structurally dead

Quantization has no clamp, which fixes a hard representable window per channel:

| Channel | Representable window | Realistic range |
|---|---|---|
| Temp | **22.2 – 26.3 °C** | 18–35 °C |
| Hum | **49.7 – 73.0 % RH** | 40–95 % RH |

Temp and Hum saturate across most of any real operating range and carry no information in
deployment. The cause is upstream: neither is hazard-coupled in the generator, so `SAFE_NOISE`
gives them σ = 0.35 and 2.0, the normalization is razor-sharp, and anything realistic falls
outside.

**Superseded by §1.7** — the ablation shows this is not merely information loss but active harm,
and the resolution is to remove both from the model rather than to fix their variance.

### 1.4 A live overflow defect

`CO = 400 ppm` — the top of the model's own `Toxic_CO` training range — computes `q = 128`,
overflows int8 and wraps to −128, i.e. presents as the *lowest* representable CO. Failure
direction is toward "safe." **Still live, and now the dangerous one.**

The companion `HR = 0` defect (wrapping to 161.6 bpm) is **resolved by scope change** — there is no
HR channel to zero-fill. Its measured cost is recorded in §1.0 and its analysis retained in
`QUANT_BUGS_NOTE.md` as a case study, because the pattern that caused it — sentinel-filling an
absent channel — still applies to CH4 and H2S.

### 1.5 The training distribution does not match the deployment distribution

v0.1 trained on 1 Hz windows from a generator that models no real cadence. Actual rates: SCD40
0.2 Hz, O2 1 Hz, CH4/H2S nonexistent. Two distinct effects:

- **Ramp duration.** Generator hazards ramp across the full window. Real slow-onset hazards present
  far flatter than anything in training — under-detection of the dominant hazard mode.
- **Signal texture.** Training CO2 jitters ±15 ppm every step; real SCD40 CO2 is a staircase, flat
  for several ticks then stepping. Those look very different to a `Conv1D(k=7)`.

The E2 result (§1.0) now bounds the combined cost of these at **100 % → 24.4 %**, with the
threshold baseline at 45.8 % over the same shift. Whichever of the two effects dominates, the
conclusion is the same: the generator, not the architecture, is where v0.2 effort belongs.

Additionally, CH4 and H2S trained in % vol and ppm — units their sensors **cannot produce**
(`INFERENCE_CONTRACT.md` §2.1). Those channels' training data is in a unit system that will never
appear at inference time. That alone forces regeneration and retraining.

### 1.6 The channel and class count changed

`INFERENCE_CONTRACT.md` v2.0 removes heart rate permanently: 8 channels → 7, and
`Health_Emergency` is dropped, 8 classes → 7. v0.1's input and output shapes are both wrong.

### 1.7 Temp and Hum are not merely useless — they are actively harmful

Measured 11 August 2026, `eval/ablation_temp_hum.py`, v0.1 float path, 5 seeds, no retraining.

**Pre-registered decision rule, fixed before the numbers were seen:** `|Δ macro-F1| < 0.01` on E2 →
channel carries nothing; `Δ ≤ −0.01` → carries signal, keep; `Δ ≥ +0.01` → actively harmful, drop.

| Condition | E1 macro-F1 | E2 macro-F1 | Δ E2 |
|---|---|---|---|
| baseline | 1.0000 ± 0.0000 | 0.1285 ± 0.0090 | — |
| Temp neutralised | 0.9999 | 0.2460 ± 0.0084 | **+0.1175** |
| Hum neutralised | 1.0000 | 0.1555 ± 0.0086 | **+0.0270** |
| **both neutralised** | 0.9999 | **0.3230 ± 0.0101** | **+0.1945** |
| both permuted | 0.9990 | 0.1337 ± 0.0087 | +0.0052 |

**Removing both channels improves E2 macro-F1 by 2.5×.**

### 1.7a Verified on the real int8 deployment path, 11 August

The float result above came from a NumPy reimplementation. Re-run on the actual LiteRT int8
interpreter, 5 seeds, no architecture change. The baseline first reproduced the original harness
exactly — E1 0.9999 ± 0.0002 and E2 0.2441 ± 0.0052, matching
`eval/results/e2_v0.1_20260809T121820.json` to four decimals — so the deltas below are trustworthy.

Both quantisation orders were run, because the harness's is not the one the spec mandates
(`QUANT_BUGS_NOTE.md`):

| Path | baseline E2 | both neutralised | Δ | permuted |
|---|---|---|---|---|
| int8 **wrap** (harness / current defective path) | 0.2441 ± 0.0052 | **0.3172 ± 0.0089** | **+0.0731** | −0.0034 |
| int8 **clamp** (corrected path, v0.2) | 0.1949 ± 0.0074 | **0.3242 ± 0.0102** | **+0.1293** | +0.0010 |
| float (NumPy, §1.7) | 0.1285 ± 0.0090 | **0.3230 ± 0.0101** | **+0.1945** | +0.0052 |

**The finding holds on every path.** Δ exceeds the +0.01 "actively harmful" threshold on all three,
and permutation stays inside ±0.01 on all three — no class signal, harm from the values.

**The magnitude differs, and the reason is the most interesting result here.** The three paths
disagree wildly at baseline (0.1285 / 0.1949 / 0.2441, a spread of 0.116) and then agree almost
exactly once Temp and Hum are removed (0.3230 / 0.3242 / 0.3172, a spread of 0.007 — **16× tighter**).

**This supersedes the "quantisation is accidentally regularising" explanation** recorded earlier.
It was not regularisation. Temp and Hum were producing values so far outside their training range
that int8's bounded arithmetic — whether wrapping or clamping — was *truncating the corruption*,
which made the quantised paths look better than float. Remove the corrupted channels and the
distinction disappears. Float was never unstable; it was faithfully propagating garbage that int8
was accidentally discarding.

Practical consequence: **the E2 quantisation gap is not interpretable until Temp and Hum are out.**
Any float-vs-int8 comparison made before that change was measuring channel corruption, not
quantisation.

**The permute/neutralise contrast identifies the mechanism.** Permutation destroys per-sample
dependence while preserving the marginal distribution, and it changes nothing (+0.0052) — so the
model extracts *no class information* from these channels, as the generator guarantees (Hum is
never touched by any class generator; Temp only by `gen_health_emergency`, now deleted).
Neutralisation replaces their *values*, and it helps enormously — so the harm comes from the
values themselves, not from any signal being removed.

**Control — per-channel neutralisation, same harness.** The sign separates cleanly, which rules out
"removing any shifted channel helps":

| Channel | Δ E2 | |
|---|---|---|
| Temp | +0.1175 | harmful |
| Hum | +0.0270 | harmful |
| HR | +0.0095 | marginal (being deleted) |
| CO2 | −0.0009 | neutral |
| CO | −0.0083 | neutral |
| O2 | −0.0209 | carries signal |
| H2S | −0.0262 | carries signal |
| CH4 | −0.0549 | carries signal |

**Root cause, and it is the same bug as the saturation defect.** E2 baseline drift expressed in
normalised units — drift σ divided by the channel's own `feat_std`:

| Channel | drift σ | feat_std | ratio |
|---|---|---|---|
| **Temp** | 0.800 | 0.348 | **2.30** |
| **Hum** | 4.000 | 1.999 | **2.00** |
| HR | 4.000 | 13.796 | 0.29 |
| O2 | 0.200 | 0.845 | 0.24 |
| CH4 | 0.050 | 0.752 | 0.07 |
| CO2 | 40.000 | 710.732 | 0.06 |
| H2S | 0.300 | 8.567 | 0.03 |
| CO | 1.500 | 58.020 | 0.03 |

Temp and Hum drift by **more than their entire training spread**; every other channel drifts by
under 30 % of its own. Because the generator never varies them, their `feat_std` is degenerate
(0.35 and 2.00), so ordinary physical drift becomes a massive excursion in normalised space. The
first-layer weight norms confirm the model already tried to ignore them — Temp 0.83 and Hum 0.85,
the two lowest, against CO 2.49 and CH4 2.48 — but the residual weight is enough to let
out-of-distribution values corrupt the shared convolutional filters for every class.

Saturation (`QUANT_BUGS_NOTE.md` defect 3) and this E2 harm are **the same defect seen through two
instruments**: a degenerate `feat_std` caused by generating a channel that never varies.

### 1.8 What this does and does not fix

Dropping Temp and Hum lifts E2 macro-F1 to **0.317–0.324 depending on inference path** (§1.7a).
The threshold baseline is **0.4579**. The model still loses on every path. **The 0.458 gate stands,
and this result does not soften it.**

Two further findings from the same harness run that bear on where v0.2 effort goes:

- **The GBT baseline collapses too** — 0.1532 on E2, *below* the CNN's int8 0.2441. So this is not
  "classical beats deep." Every model *learned from this generator* fails under shift; the only
  thing that holds up is the threshold rule set, which encodes domain knowledge and learned nothing
  from the synthetic data. That isolates the fault to the training distribution rather than to
  model class or capacity.

  > **Refined, 16 Aug 2026 — the conclusion was right, its scope was too broad.** This GBT was
  > trained **without drift augmentation**. With hardware-derived drift augmentation added to
  > training, the same model class on the same window statistics scores **0.664 on E2, beating the
  > threshold baseline's 0.513 on every seed** (`PC_MODEL_SPEC.md` §4.0h). So the fault was indeed
  > the training distribution — but specifically its **missing `Safe`-manifold drift width**, not
  > "everything learned from this generator." The sharper statement: what fails under shift is
  > anything trained on a generator whose `Safe` region has no drift width; fix that and a learned
  > model does beat the rules.
- **Float scores *worse* than int8 on E2** — 0.1285 against 0.2441. The v0.1 README's "quantisation
  gap 0.00 pp" was measured on E1 and is meaningless under shift. **§1.7a explains why and it is
  not regularisation:** int8 was truncating Temp/Hum corruption that float propagated faithfully.
  The gap closes to near zero once those channels are removed.

### 1.9 Why Temp and Hum stay in the data pipeline

Dropping them from the model is not a claim that temperature and humidity are irrelevant to gas
sensing. The opposite is true, and the harness's own shift model says so — `ShiftConfig` carries
`ch4_humidity_cross_coeff`, because MOS methane sensors genuinely respond to humidity.

That coupling is exactly why they were harmful here: it exists in the **shift** and not in the
**training** distribution, so the model met a humidity-distorted CH4 signal it had never been
taught to associate with humidity. It had the covariate and no reason to use it.

CH4 and H2S are permanently ADC-only and uncalibratable (`INFERENCE_CONTRACT.md` §2.1), which makes
drift compensation *more* valuable for this system than for a calibrated one — and humidity is the
single most useful covariate for that. This is the mechanism behind the nearest published prior
art (Krayden et al. 2025, DOI 10.3390/chemosensors13070223).

So: **keep collecting them.** The SCD40 returns Temp and Hum alongside CO2 at zero marginal cost —
no extra sensor, no extra driver, no extra bus traffic. Tier 1 real-Safe recording
(`PC_MODEL_SPEC.md` §5.2) must capture both, because fitting a real cross-sensitivity model later
is impossible without them.

**Reinstatement test, for whenever the generator models cross-sensitivity in training:** re-run
`eval/ablation_temp_hum.py`. Reinstate the channels only if neutralising them *hurts* by more than
0.01 macro-F1 — the same pre-registered rule, run the same way. Until that test passes, they stay
out of the model.

**On validity bits — they are not the tool for this.** A validity bit encodes *absence*
(`INFERENCE_CONTRACT.md` §2.3). Temp and Hum are present, valid, and reporting correctly; their
problem is that they are uninformative and out-of-distribution under drift. Marking a healthy
sensor invalid to suppress its influence would corrupt the meaning of the flag that CH4, H2S and
every future channel depend on. Different failure mode, different fix.

---

## 2. Constraints

| Constraint | Value | Source |
|---|---|---|
| Target | ESP32-S3-N16R8, 8 MB PSRAM, 16 MB flash | `items list.pdf` |
| Tensor arena ceiling | **64 KB** (hard); 54 KB was v0.1's estimate | v0.1 README |
| Quantization | int8 full-integer, **with saturating clamp** | §4.4 |
| Flash for model | ≤ 32 KB target (v0.1 was 18 KB) | headroom for firmware |
| Inference latency | **≤ 500 ms** on a 5 s tick — must be measured, never estimated | new |
| Label space | Contract §2.2 — **7 classes**, no `Health_Emergency` | contract v2.0 |
| Feature order | Contract §2.1 — **5 model channels** `[CO, CO2, CH4, H2S, O2]`; Temp/Hum collected but not model inputs (§1.7) | contract v2.0 |

Arena is the binding constraint and every §3 decision is made against it.

---

## 3. Architecture

### 3.1 Input: tick, window, and why not longer

**Model tick: 5 s. Window: 10 timesteps = 50 s span.**

The tick matches the slowest sensor (SCD40 at 0.2 Hz), so every channel contributes at least one
genuine reading per tick. Faster channels are aggregated into each 5 s bin as
**`[mean, max]` — not mean alone**. Averaging away a transient CO spike in a safety device is
exactly the wrong reduction.

Keeping 10 timesteps holds convolutional activations — and therefore the arena — at v0.1's
footprint. This is deliberate: a 30-step window at 16 channels would roughly triple activation
memory and blow the 64 KB ceiling.

**On detection latency.** A 50 s window means up to 50 s of model latency. That is acceptable
*because the model is not the fast path*. Per `INFERENCE_CONTRACT.md` §4, deterministic
thresholds run every tick and catch fast single-channel excursions instantly; the model exists to
catch slow, multivariate, coupled patterns that no per-channel threshold can see. The two layers
cover complementary failure modes, and that division of labour is what makes the long window
defensible rather than a compromise.

The alternative — 2 s tick, 20 s window — is listed as an open decision in §7.

### 3.2 Validity injection: post-pooling, not as input channels

Per `INFERENCE_CONTRACT.md` §2.3, validity is a **per-window** property. It therefore enters the
network *after* temporal pooling, not as 8 extra input channels:

```
X (10, 5) ──► Conv1D(24, k=5) ─► BN ─► ReLU
           ─► Conv1D(32, k=3) ─► BN ─► ReLU
           ─► GlobalAveragePooling1D  ──►  (32,)
                                            │
V (5,) validity bits ──► Dense(8) ──────────┤ concat ──► (40,)
                         ^ embedding width, unrelated to channel count — do not "fix" to 5
                                            │
                                   Dense(24) ─► ReLU ─► Dense(7) ─► softmax
                                            │
                              structural logit mask (contract §2.4)
```

**This is the design decision that makes validity affordable.** Adding 8 mask channels to the
convolutional input would double activation memory throughout the conv stack — the expensive
part. Injecting after pooling costs roughly 8×8 + 40×24 additional parameters and leaves
activations untouched. Arena stays near v0.1's 54 KB.

It is also more honest: a per-window flag has no per-timestep structure for a convolution to
extract, so putting it in the conv input would model a variation that does not exist.

Estimated total: **~10–12 k parameters, ~20 KB flash** (below the v1.0 estimate — three fewer
input channels and one fewer output class). Verify against the 64 KB arena before committing;
do not assume.

### 3.3 Output

**7-class** softmax over the contract's fixed class order. **No regression head, no imputation
head, no uncertainty head.**

Rationale for keeping it minimal: imputation cannot be validated without real data
(`PC_MODEL_SPEC.md` §5), and an unvalidatable head on the safety-critical device is strictly
worse than no head. The contract's record schema (§3) already accommodates this — the edge model
emits `imputation: null` and `ood: null`, which is a *reduced* output, not a mismatched one.

**Structural logit masking is mandatory and is fixed code**, derived from the contract §2.2
dependency table and applied before softmax. Not learned, not a trained behaviour, not delegated
to the network's discretion. With CH4 and H2S unavailable today, classes 2 and 3 are structurally
unreachable, and `Combined_Hazard` can only fire on combinations drawn from CO, CO2 and O2.

---

## 4. Training

### 4.1 Channel-dropout augmentation

Train with channels randomly marked invalid, so one model serves both today's 3-channel reality
(CO, CO2, O2) and the full 5-channel configuration with no retrain and no firmware change when
Ruhaab's CH4 and H2S drivers land.

- Per sample, drop each channel independently with p ≈ 0.15.
- Additionally, force the current hardware configuration (**CH4 and H2S invalid** — 3 of 5 valid)
  in ~25 % of samples, so the deployed configuration is well represented rather than merely
  reachable.
- Dropped channels get their normalized value zeroed **and** the corresponding validity bit
  cleared. The bit is what carries the information; the zero is only a placeholder the network
  learns to ignore *because* the bit tells it to.
- Never drop a channel whose class is the sample's label without also relabelling. Dropping CO on
  a `Toxic_CO` sample creates an unlearnable example. Either resample or relabel to `Safe` —
  and note that relabelling to `Safe` is consistent with the contract's definition of `Safe` as
  "no hazard among *valid* channels."

Dropout and masking are the same design decision viewed twice: the dropout teaches graceful
degradation, the structural mask guarantees it. Neither is sufficient alone.

### 4.2 Generator changes required first

Retraining is blocked on generator work. **The E2 result (§1.0) makes this the highest-leverage
work on the project** — a model losing 45.8 % to 24.4 % against threshold rules is not going to be
rescued by architecture changes. In dependency order:

0. **Drop HR, `Health_Emergency`, Temp and Hum from the model.** 8 → **5 channels**
   `[CO, CO2, CH4, H2S, O2]`, 8 → 7 classes (`INFERENCE_CONTRACT.md` §8). Mechanical, do it first
   so everything downstream is built on the right shapes.

   **Temp and Hum leave the model but stay in the pipeline** — telemetry, database, dashboard and
   Tier 1 recording all continue to carry them (§1.9). They cost nothing to collect and they are
   the covariates a drift-compensation model would need later.

   This deletes generator step 2 below.
1. **CH4 and H2S move to normalized ADC.** Generate a concentration trajectory, then push it
   through a sensor response model — power-law `Rs/R₀ = A·C^(−B)`, through the voltage divider,
   to ADC counts, then normalize against a per-session baseline `ADC₀`. This adds the physical
   device to the chain and makes "physics-grounded" a materially stronger claim than generating
   % vol directly ever was.

   **H2S's part of this step is SUPERSEDED, 16 August 2026** (`INFERENCE_CONTRACT.md` §2.0 branch
   (b), `PC_MODEL_SPEC.md` §4.0b.2): the SEN0568 exposes no continuous ratio at all, so "normalized
   ADC" was never achievable for H2S, only assumed. It is now a firmware-state sequence — see
   `synthetic_generator._h2s_state_sequence`. **CH4's part of this step stands, and gained a
   saturation ceiling on top of it** (item 4.0b.1, 16 Aug): the sensor is the MQ-4, not the
   originally-named Figaro part, and its ADC value pins at `CH4_SATURATION_CEILING`.
2. ~~Temp and Hum get realistic variance.~~ **DELETED — superseded by §1.7.** Both channels are out
   of the model, so their degenerate σ no longer matters. Reinstate this item only if §1.9's
   reinstatement test is ever attempted.
3. **True per-channel cadence**, including 0.2 Hz CO2 with staircase hold, and `[mean, max]`
   binning to the 5 s tick.
4. **Realistic class priors.** Safe at >99 %, not 1/7. Balanced sampling may still be used during
   training, but evaluation must be at deployment priors or the numbers are meaningless.
5. **Class triggers restated in baseline-relative terms** for CH4 per `INFERENCE_CONTRACT.md`
   §6.1 — `ΔADC/ADC₀`, not % vol or ppm. **H2S is out of scope for this item as of 16 August 2026**
   (branch (b)): there is no `ADC₀` for a categorical channel, and `Toxic_H2S`'s trigger is now the
   firmware's own state boundary (`baselines.H2S_STATE_TRIGGER`), not a baseline-relative rule.

Re-run E2 after each of steps 1–3 rather than only at the end. The point is to learn *which* shift
the 24.4 % is attributable to, and a single combined re-run cannot tell you that.

### 4.3 Normalization

Regenerate `normalization_constants.h` from the new generator. The current constants are obsolete
on four counts: they carry 8 features and 8 classes, CH4/H2S are in units that will never occur,
Temp/Hum σ is degenerate, and the statistics are computed at the wrong priors.

Compute statistics at **deployment priors**, not on the balanced training set. v0.1's CO mean of
19.7 ppm against a Safe baseline of 1.0 ppm is an artefact of 1/8 hazard balance; at realistic
priors the mean sits near the Safe baseline, where the model actually operates.

`SMART_HELMET_N_FEATURES` → 5 and `SMART_HELMET_N_CLASSES` → 7, and the feature-index comment block
and `g_class_names[]` array both need rewriting.

### 4.4 Quantization

- **Saturating clamp to [−128, 127] is mandatory** in both the conversion path and the firmware
  inference loop. See `QUANT_BUGS_NOTE.md`.
- After clamping, verify no channel saturates within its plausible physical range, and record the
  representable window per channel as a table in the README. This check becomes a regression test.
- Report the quantization gap (float vs int8) on E2, not E1. A gap measured on i.i.d. synthetic
  data is uninformative.
- **Measure the arena**; do not estimate it. v0.1's 54 KB was never verified on hardware.

---

## 5. Evaluation

Regimes E1–E4 are defined in `PC_MODEL_SPEC.md` §4.2 and apply identically here. Edge-specific
requirements on top:

| Metric | Requirement |
|---|---|
| Macro-F1 at deployment priors | Primary. Never accuracy. |
| False alarms / hour on real Safe data (E3) | The metric that decides whether the helmet gets worn |
| Detection latency distribution | Median and p90, from hazard onset to first alarm |
| Per-configuration results | Full 5-channel **and** today's 3-channel config (CH4/H2S absent), reported separately |
| Measured arena (KB) | On hardware, not estimated |
| Measured inference latency (ms) | On hardware, on the ESP32-S3, never extrapolated |
| Energy per inference | For the MLPerf Tiny-style comparison table |
| Quantization gap on E2 | float vs int8 |

**Mandatory baselines**, per `PC_MODEL_SPEC.md` §4.4: the deterministic threshold rules, v0.1
itself, and gradient-boosted trees on window statistics.

**The threshold baseline is now the bar to clear, not a formality.** It scored 0.458 against v0.1's
0.244 under E2 shift (§1.0). v0.2 must beat 0.458 on the same harness to justify its existence at
all — and per `INFERENCE_CONTRACT.md` §4 the thresholds remain in the system either way, since they
catch fast single-channel excursions a 50 s window cannot. If v0.2 cannot clear it, the honest
paper writes itself: a deterministic rule set outperformed a CNN on this problem at this data
scale, and here is the measurement showing it. That is a publishable negative result, not a
failure.

> **Both sides of this comparison are stress-test numbers** (§1.0's box, `PC_MODEL_SPEC.md` §4.2a).
> Clearing the gate means "beats the rules under a shift more severe than the hardware produces,"
> which is the demanding direction and remains the right gate — but it is not a claim about field
> performance, and neither figure may be quoted as one.
>
> **Superseded in part, 16 Aug 2026:** the "deterministic rules beat a CNN" framing above still
> holds for the CNN, but `PC_MODEL_SPEC.md` §4.0h measured a **GBT on window statistics beating the
> threshold baseline on E2 (0.664 vs 0.513, every seed)** once drift augmentation is added to
> training. The publishable negative result is therefore narrower than this paragraph anticipated:
> it is about *this arena-constrained CNN*, not about learned models on this problem.

Note the chance level moved from 12.5 % to **14.3 %** with the drop to 7 classes. Re-baseline
before comparing v0.2 numbers to the v0.1 figures above.

**Edge-specific test — alarm persistence.** Scripted: induce a hazard, kill WiFi mid-hazard,
assert the local alarm persists unchanged, restore WiFi, assert severity does not decrease and
the backfill drains. This exercises `INFERENCE_CONTRACT.md` §5.4 and is worth more in the viva
than another accuracy point.

---

## 6. Firmware deliverables

| Artefact | Note |
|---|---|
| `model_data.h` | Regenerated. Keeps auto-generated header. |
| `normalization_constants.h` | Regenerated **together with** the above — matched pair, never independently. |
| `smart_helmet_model.tflite` | Reference copy |
| Window builder | Does not exist yet. 5 s tick, `[mean, max]` binning, per-channel hold, validity computation per contract §2.3. |
| Clean-air baseline capture | New. Establishes `ADC₀` for CH4/H2S at power-on in known-clean air; stored per session (`INFERENCE_CONTRACT.md` §6.2). |
| Inference loop | With clamp. See `QUANT_BUGS_NOTE.md` for the corrected form. |
| Structural mask table | Fixed code from contract §2.2. |
| Record emitter | Contract §3 schema, `inference_source: edge_live`. |
| PSRAM ring buffer | Contract §5.2, with wrap logging. |

---

## 7. Open decisions

1. **Tick and window: 5 s / 50 s (proposed) vs 2 s / 20 s.** The shorter option cuts worst-case
   model latency to 20 s but gives CO2 only ~4 genuine updates per window, weakening the slow
   channel the model most needs. Recommend 5 s / 50 s, since fast events are the thresholds' job.
2. **`Combined_Hazard`** as a softmax class vs. derived from independent sigmoid heads. Must be
   decided once for both models — see `INFERENCE_CONTRACT.md` §7.2.
3. **Channel-dropout rate** (p ≈ 0.15 proposed) and the forced-configuration fraction (25 %).
   Tune empirically against the E2 harness, which now exists.
4. ~~Whether Temp and Hum stay as inputs.~~ **RESOLVED — measured 11 August 2026. Drop them from
   model inputs; keep them in the data pipeline.** Full result and reasoning in §1.7.
5. **Baseline `ADC₀` re-estimation policy** — once per power-on, or periodically when the model
   is confidently `Safe`? The latter compensates drift but risks baselining during a slow
   hazard.

---

## 8. Sequencing

1. ~~E2 harness against v0.1.~~ **Done, 9 August 2026.** Results in §1.0.
2. **Temp/Hum ablation (§7.4).** Cheap, uses the existing harness, and may remove generator step 2
   before anyone does that work. Run it before step 3.
3. Generator changes §4.2, in the listed order, **re-running E2 after steps 1–3 individually** so
   the 24.4 % is attributed rather than merely improved.
4. Regenerate dataset; retrain v0.2 with §4.1 augmentation, 7 channels and 7 classes.
5. Quantize with clamp; verify representable windows; **measure** arena and latency on hardware.
6. Regenerate the header pair; hand to Ruhaab alongside the migration table
   (`INFERENCE_CONTRACT.md` §8).
7. Alarm-persistence test (§5).

**Do not start at step 4.** Steps 2 and 3 are where the E2 gap actually gets diagnosed; retraining
before then produces a number without an explanation.
