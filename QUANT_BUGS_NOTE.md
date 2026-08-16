# Quantization defects in the helmet inference path

**To:** Srijan (integration) · **cc:** Ruhaab (firmware — the code fix is yours)
**From:** Abhimanyu · **Date:** 8 August 2026 · **Updated:** 9 August 2026, 12 August 2026
**Affects:** `ml/normalization_constants.h` + the inference loop in `ml/README.md`

Three defects, all from one root cause. None has shipped — there is no TFLite code in the firmware
yet — so this is cheap to fix now and expensive after integration.

> **Update, 9 August 2026.** Two changes since this note was written.
>
> **Defect 2 (HR) is resolved by scope change** — heart rate is permanently out of the sensor suite
> (`INFERENCE_CONTRACT.md` v2.0), so there is no HR channel to zero-fill. It is retained below
> as a case study, not an action item, because the pattern that caused it still applies to CH4 and
> H2S and because its measured cost is the strongest argument in the note.
>
> **The E2 harness has since measured that cost:** macro-F1 collapsed to **0.014** under
> E2_hardware_reality, against 0.244 without the hardware-reality shift. Per-class recall confirms
> the mechanism exactly — `Health_Emergency` recall 0.788, `Safe` recall **0.000**, every other
> class ~0. The model was pinned to a single class.
>
> **The original 161.6 bpm analysis was correct.** An intermediate note in this file briefly
> claimed the harness clamped and that the cause was therefore a 13.8 bpm saturation. That was
> wrong, and the reason is worth recording — see the box below. **Defect 1 (CO) remains live and is
> now the dangerous one.**

---

## Latent bug in the E2 harness itself — `eval/e2_harness.py`

Found 11 August while verifying the ablation on the real int8 interpreter. **Fixed 12 August.**
Not a helmet defect, and fixing it does not touch the helmet either — see the scope note below
before drawing any conclusion about the firmware from this section.

```python
x_q = np.round(X_norm[i] / in_scale + in_zp).astype(np.int8)   # <-- wraps HERE
x_q = np.clip(x_q, -128, 127).reshape(in_details["shape"])     # <-- no-op, already in range
```

`.astype(np.int8)` performs the wrap *before* `np.clip` ever runs, so the clip can never fire.
The line reads like a clamp and is not one. Every number the harness produced before 12 August is
from the **wrapping** path.

Demonstrated on the actual defect: `HR = 0` gives raw `q = −150`.

| Order | Result | Dequantizes to |
|---|---|---|
| `np.clip(x.astype(int8), -128, 127)` — harness, pre-fix | **106** | **161.6 bpm** |
| `np.clip(x, -128, 127).astype(int8)` — correct | **−128** | **13.8 bpm** |

**Fixed, 12 August 2026, `eval/e2_harness.py::predict_tflite`:** clip before the cast, not after.
Cross-checked on two independent TFLite runtimes — the harness's own `tf.lite.Interpreter` and
Cowork's separate `ai_edge_litert`-based script — and both now agree on the clamp path to four
decimal places (E2 macro-F1 **0.1949** either way). That agreement is the actual confirmation the
fix is correct: it rules out the result being an artefact of one library's kernel implementation.

**Scope — read this before citing the fix anywhere else.** This fix corrects how the *Python
evaluation harness* simulates int8 quantization when scoring the existing `.tflite` model offline.
It does not touch, and cannot touch, the firmware — there is still no TFLite code in the firmware
(see the top of this note). The C++ inference loop under "Root cause" below has the identical bug
in the identical shape, is still live, and is still Ruhaab's to fix when that loop gets written.
Fixing the harness means we can now *measure* the clamped behaviour correctly; it does not mean
clamping has shipped anywhere. Do not let "the harness bug is fixed" read as "defect 1 is fixed" —
those are two different bugs in two different languages, and only one of them has an owner who has
acted on it so far.

**Measured consequence, 5 seeds, cross-checked on `ai_edge_litert` and `tf.lite.Interpreter`:**
correcting the order moves E2 macro-F1 from **0.2441 (wrap) to 0.1949 (clamp)** *and* moves the E2
false-alarm rate from **74.8% (wrap) to 85.5% (clamp)**. Both get worse, not just accuracy — state
the tradeoff plainly rather than filing this under "safety fix, no cost." On this shifted
evaluation set, real clamping does not net out as a safety improvement: it produces more false
alarms on Safe windows on top of a lower macro-F1, not fewer.

What clamping actually fixes is narrower and specific: the exact silent-failure mode in Defect 1
below, where CO at 400 ppm+ wraps to a dequantized **−280 ppm** — i.e. presents as the *cleanest*
possible air instead of the most dangerous CO in the training range. Clamping turns that into "at
least 397 ppm," which fails toward alarm instead of toward safe. That specific, targeted argument
still holds and is still the reason to do it. But it is not a general improvement, and the E1/E2
aggregate numbers should not be read as "clamping helps" — they show the opposite. The honest
framing is a tradeoff: clamping accepts a worse aggregate accuracy and a worse aggregate
false-alarm rate in exchange for closing off one specific, unusually dangerous silent-fail-toward-
safe direction on CO. Whether that trade is worth taking is a judgement call, not a free win — and
it is one more reason the deterministic threshold baseline (0.458 macro-F1, unaffected by either
wrap or clamp) stays load-bearing rather than decorative.

---

## Root cause

The int8 conversion in the documented inference loop has no bounds check:

```c
int8_t q = (int8_t)(roundf(x / g_input_scale) + g_input_zero_point);   // no clamp
```

With `g_input_scale = 0.0457804352` and `g_input_zero_point = -15`, valid int8 output requires
normalized `x` in **[−5.173, +6.501]**. Outside that, the cast overflows and wraps — a large
positive value silently becomes a large negative one, and vice versa.

Each channel therefore has a hard representable window in native units:

| Channel | Representable window | Realistic range | Status |
|---|---|---|---|
| CO | −280 … **396.9 ppm** | 0 – 1000+ | **Defect 1 — LIVE** |
| CO2 | −2974 … 5323 ppm | 400 – 5000 | OK |
| CH4 | −3.59 … 5.19 (norm ADC) | — | units changing anyway |
| H2S | −40.9 … 59.1 (norm ADC) | — | units changing anyway |
| O2 | 16.2 … 26.0 % vol | 0 – 21 | OK |
| ~~HR~~ | ~~13.8 … 174.9 bpm~~ | — | **Defect 2 — channel removed, see above** |
| Temp | **22.2 … 26.3 °C** | 18 – 35 | **Defect 3 — LIVE** |
| Hum | **49.7 … 73.0 % RH** | 40 – 95 | **Defect 3 — LIVE** |

---

## Defect 1 — CO above 397 ppm reads as *lowest possible* CO

**Severity: high. Fails toward "safe."**

`CO = 400 ppm` is the top of the model's own `Toxic_CO` training range (README: "CO rising into
50–400 ppm"). It computes:

```
x_norm = (400 - 19.706764) / 58.019745 =  6.555
q      = round(6.555 / 0.0457804352) + (-15) = 128     → overflows int8 (max 127)
wraps  → -128  → dequantizes to ≈ -280 ppm
```

So the most dangerous CO concentration the model was trained on presents to it as the *lowest*
value representable. The classifier will not see `Toxic_CO`; it will most likely see something
indistinguishable from clean air.

400 ppm CO is roughly 11× the dashboard's own danger threshold of 35 ppm. This is the failure
mode that matters most, because it is silent and it points the wrong way.

## Defect 2 — missing heart-rate sensor reads as 161.6 bpm

**RESOLVED BY SCOPE CHANGE, 9 August 2026. Retained as a case study — no action required.**

Heart rate is permanently out of the sensor suite, so there is no HR channel to zero-fill. The
analysis is kept because it is the clearest demonstration of the sentinel-fill hazard, and that
hazard is still live for CH4 and H2S.

**Measured cost before removal: accuracy collapsed to 1.4 %** under E2_hardware_reality — below
the 12.5 % chance level, which is what you see when a model is pinned to one rarely-correct class.

The original analysis follows. There was no heart-rate driver in the firmware; if the window
builder filled the HR channel with `0.0` — the obvious default — then:

```
x_norm = (0 - 85.185371) / 13.796377 = -6.174
q      = round(-6.174 / 0.0457804352) + (-15) = -150    → overflows int8 (min -128)
wraps  → +106 → dequantizes to ≈ 161.6 bpm
```

161.6 bpm is above the `Health_Emergency` trigger of 120 bpm — so an *unclamped* build raised a
cardiac alarm on every window, for a sensor that was not connected.

**Clamping would not have saved it either.** `q = −150` clamps to −128, which dequantizes to
13.8 bpm — below the `< 50` bradycardia trigger. The alarm fires constantly either way; only the
branch changes. This is the sense in which the clamp was never the fix for defect 2, and it holds
regardless of which quantisation order the harness used.

The second-order damage was the worse part: a permanent false alarm trains the wearer to ignore
the alarm. That costs more than the bug itself.

**The transferable lesson — this is why the section is retained.** The arithmetic was never the
real fault. The fault was representing *absence* as a *value*, and no clamp would have fixed that:
a clamped `HR = 0` still reads as 13.8 bpm, still trips the `< 50` branch, still alarms forever.
CH4 and H2S have no drivers today and are exactly one convenient default away from repeating this.
Hence the rule in `INFERENCE_CONTRACT.md` §2.3 — a channel with no driver is *invalid*, never
zero-filled — and the structural class masking in §2.4 that enforces it.

## Defect 3 — Temp and Hum are dead channels

**Severity: medium. Silent information loss, not a wrong decision.**

Representable windows are 22.2–26.3 °C and 49.7–73.0 % RH. Mines run 18–35 °C and 40–95 % RH,
so both channels sit pinned at a saturated constant in normal operation and carry no information.

This one is **not fixed by clamping.** The cause is upstream in `synthetic_generator.py`: neither
channel is hazard-coupled, so `SAFE_NOISE` gives them σ = 0.35 and 2.0, which makes the
normalization razor-sharp. The generator has to produce realistic variation before the
normalization constants can be sane. Tracked in `TINY_MODEL_SPEC.md` §4.2.

---

## Fixes

**1. Clamp — firmware, Ruhaab. Still outstanding.** The 12 August fix above corrected the *Python
evaluation harness's* clamp order (`eval/e2_harness.py`) so we can measure the clamped behaviour
correctly offline. It is a separate bug from this one, fixed in a different language in a
different file, and fixing it did not fix this. The firmware inference loop below has never been
written, so it still has the original no-bounds-check form and still needs the fix below applied
when it is:

```c
static inline int8_t quantize_clamped(float x_norm) {
  int32_t q = (int32_t)lroundf(x_norm / g_input_scale) + g_input_zero_point;
  if (q >  127) { g_saturation_count[f]++; q =  127; }
  if (q < -128) { g_saturation_count[f]++; q = -128; }
  return (int8_t)q;
}
```

Clamping converts a wrap into a saturation. That is a large improvement — 400 ppm CO then reads
as "at least 397 ppm" instead of "−280 ppm" — but it is a mitigation, not a cure: the model still
cannot distinguish 400 from 4000 ppm. The real fix is the wider training range in
`TINY_MODEL_SPEC.md` §4.2.

**2. Count and report saturations.** Per-channel counters, surfaced in telemetry. A channel
saturating continuously is a defect indicator that should be visible on the dashboard rather than
discovered later.

**3. Never sentinel-fill an absent channel — ML side, mine.** Defect 2's real cause is not the
arithmetic; it is that a missing sensor was represented as a value. A network cannot distinguish
`0.0` from a measurement of zero. Absence must travel out-of-band, as the validity bit defined in
`INFERENCE_CONTRACT.md` §2.3, with the class structurally masked per §2.4. I am handling this in
the v0.2 retrain.

**4. Regenerate both headers together.** `model_data.h` and `normalization_constants.h` are a
matched pair. Never update one alone.

---

## What I need from each of you

**Ruhaab** — the clamp and the saturation counters, whenever the inference loop gets written. This
is still unstarted: the 12 August update above only fixed a matching bug in the *evaluation*
harness's Python quantization simulation, not the firmware, which doesn't exist yet either way.
Please don't write the window builder against the current constants; they change in v0.2, and the
channel count changes with them (8 → 7).

**Srijan** — three things:

1. Surface per-channel saturation counts in the telemetry payload and somewhere visible on the
   dashboard.
2. Heads-up that `thresholds.js` will need unit changes for CH4 and H2S. Those sensors are
   ADC-only by design, so `ch4: { warning: 0.5, danger: 1.0 }` in % vol references a quantity the
   hardware cannot produce. They become baseline-relative (`ΔADC/ADC₀`) — details in
   `INFERENCE_CONTRACT.md` §6. Same applies to the unit labels on the `sensors` table columns.
3. **Heart rate is out of scope entirely as of 9 August.** That is a wider change than this note —
   `heartRate` comes out of the payload, `thresholds.js`, `status.js`, `useRealtimeData.js` and
   `server.js`, the `heart_rate` column retires, and `HealthPanel.jsx` needs removing or
   repurposing. The full migration table is `INFERENCE_CONTRACT.md` §8.

   **The dangerous item there is not the removal, it is the re-index.** `Temp` moves from feature
   index 6 to 5 and `Hum` from 7 to 6. A dropped field fails loudly; a shifted index fails silently
   and plausibly, because both channels are small positive floats and neither will look obviously
   wrong on a gauge. Grep for numeric feature indices before assuming that migration is done.

---

## Worth keeping for the viva

**Defect 1** is a good thing to have found. "Our int8 conversion overflowed at the top of the CO
hazard range and failed toward safe; we found it in pre-deployment analysis, fixed the clamp, and
widened the training range" is a strong answer to any question about deployment rigour. Volunteer
it rather than waiting to be asked — it demonstrates exactly the kind of checking examiners want to
see and rarely get.

**Defect 2 is the better story, now that it is closed.** The full arc is: predicted from static
analysis before any measurement → quantified by the E2 harness at 1.4 % accuracy, below chance →
root cause identified as representing absence with a value rather than as arithmetic → resolved by
a scope decision → and the general rule extracted into the contract so CH4 and H2S cannot repeat
it.

That is a complete engineering loop, and it is unusual for a capstone to be able to show one.
Note particularly that the fix was *not* the clamp: a clamped `HR = 0` still reads 13.8 bpm and
still alarms forever. Being able to explain why the obvious fix was the wrong fix is what makes
this worth presenting.
