# Sensor Alignment Brief

Specification of what the smart helmet's sensors actually output, for building a hazard-classification model against real hardware constraints.

**To use with an LLM: paste everything below the line, and state what you're building.**

---

## System context

An ESP32-S3 on a mining helmet reads five gas/environment sensors and classifies the current conditions into hazard categories. The model is intended to run **on-device** via TFLite Micro.

Everything below describes the hardware as it is actually wired and working today, measured from the firmware, not from marketing pages.

## The authoritative feature table

| Feature | Sensor | Bus | Unit | Real usable range | Resolution | Update rate |
|---|---|---|---|---|---|---|
| O2 | DFRobot Gravity SEN0322 | I2C 0x73 | % vol | 0–25 | ~0.1 | 1 Hz |
| CO2 | Sensirion SCD40 | I2C 0x62 | ppm | 400–2000 to spec | 1 ppm | **0.2 Hz** |
| CO | Winsen ZE07-CO | UART | ppm | 0–500 | 0.1 ppm | ~1 Hz |
| H2S | DFRobot Fermion SEN0568 | ADC | **state 0/1/2** | {0,1,2} only | categorical | 2 Hz |
| CH4 | MQ-4 | ADC | % vol | 0.02–**1.0** | continuous, noisy | 1 Hz |
| Temp | SCD40 | I2C | °C | −10–60 | 0.01 | **0.2 Hz** |
| Hum | SCD40 | I2C | % RH | 0–100 | 0.01 | **0.2 Hz** |

Three constraints matter more than the rest:

1. **The SCD40 updates only every 5 seconds** — CO2, Temp and Hum all come from it.
2. **The MQ-4 saturates around 1.0 % vol** and its ppm figure is not calibrated.
3. **H2S is categorical, never a concentration.**

---

## Per-sensor detail

### O2 — DFRobot Gravity SEN0322

Reports oxygen as % volume. Clean air is 20.9.

The spec range is 0–25, but **every decision happens between 19.5 and 21.0** — under 6 % of the nominal range. Do not min-max normalize against 0–25; that compresses the entire hazard signal into a sliver. Standardize on the training distribution instead, and make sure that distribution actually spends samples in the 19–21 band rather than sitting at baseline with rare excursions.

Worth encoding as physics: **methane and CO2 displace oxygen.** 1 % vol CH4 pushes out roughly 0.209 % vol O2. That coupling gives a corroborating signal for combined hazards and makes synthetic data more realistic.

### CO2, Temp, Hum — Sensirion SCD40

All three come from one sensor producing a new reading **every 5 seconds**.

This should shape window design more than anything else. At 1 Hz sampling a 10-second window holds at most 2–3 distinct CO2 values, repeated. Any temporal feature a convolution extracts from CO2 over a short window is reading a sample-and-hold staircase, not gas dynamics.

Either use a window long enough that CO2 genuinely varies (30 s+), or treat these three as quasi-static context within the window and don't ask the model for temporal structure from them.

Accuracy note: the SCD40's *specified* accuracy range is 400–2000 ppm. It reports higher values, but accuracy above 2000 ppm is unspecified — which is worth a line in the report, since the CO2 hazard band sits above it.

### CO — Winsen ZE07-CO

The cleanest channel in the system: genuine digital ppm over UART, 0–500 range, 0.1 ppm steps, no calibration needed.

Same normalization caution as O2 — the alert thresholds are 2 / 10 / 20 / 35 ppm, so the decision-relevant band is the bottom 7 % of the range. A log transform is worth considering here, since the channel spans two orders of magnitude but the interesting part is at the bottom.

### H2S — DFRobot Fermion SEN0568

Outputs **0, 1 or 2. Never ppm.**

DFRobot state the part's output is "only qualitative" and publish no calibration curve. The firmware derives the state from a resistance ratio against a clean-air baseline, with hold counters requiring ~2 s of consistent readings before the state changes.

**Encode it one-hot as 3 columns, not as a 0/1/2 scalar.** A scalar implies 2 is twice as bad as 1 and that the levels are evenly spaced — neither is true of a detection state. Two extra input columns is cheap; a false ordinal assumption baked into the input is not.

### CH4 — MQ-4

Analog MOS sensor. Produces % vol only after applying a **community curve-fit of the datasheet graph** — the manufacturer publishes no equation.

Hard limits:

- Saturates around **1.0 % vol** (~10,000 ppm). Above that it stops responding.
- Cross-sensitive to LPG, alcohol, smoke and CO — relevant in a mine with diesel equipment running.
- Needs 24–48 h burn-in and a clean-air R0 calibration before any reading means anything.

**Suggestion: treat CH4 as a coarse state like H2S, not as a continuous value.** The precision implied by "0.47 % vol" from an uncalibrated MOS sensor with a fitted curve isn't real, and a model trained on it learns structure that doesn't exist. Three levels thresholded on the resistance ratio — clear / rising / high — is what the hardware actually supports.

This also sidesteps an awkward problem: the project's danger threshold is 1.0 % vol, which is exactly the sensor's ceiling.

Context for the report: methane's LEL is 5 % vol and mining practice acts at 20–25 % of LEL, so 0.5 / 1.0 % vol are the correct safety numbers. The MQ-4 simply runs out of range right where danger begins. That's a hardware limitation to state plainly, not to hide in the model.

### Temp and Hum

Not hazard features — keep them anyway.

**Both MOS sensors (H2S and CH4) drift with temperature and humidity.** Including these two lets the model learn part of that compensation implicitly, which is most of the difference between a lab demo and something that holds up across a shift.

---

## Recommended feature vector

If CH4 goes categorical (recommended):

| # | Column | Type |
|---|---|---|
| 0 | CO | continuous, ppm |
| 1 | CO2 | continuous, ppm |
| 2 | O2 | continuous, % vol |
| 3 | Temp | continuous, °C |
| 4 | Hum | continuous, % RH |
| 5–7 | H2S | one-hot, 3 cols |
| 8–10 | CH4 | one-hot, 3 cols |

**11 columns.** If CH4 stays continuous instead, it's 9.

Whatever order is chosen becomes a **firmware contract** — the device builds its rolling buffer in exactly that order and normalizes with exported mean/std constants. A silent reorder produces a model that runs without error and predicts nonsense.

## Sampling cadence

Decide first where the model runs, because it changes everything downstream:

| Location | Available rate | Why |
|---|---|---|
| On-device (TFLite Micro) | **1 Hz** | Full sensor cadence |
| On the backend | **0.5 Hz** | Firmware POSTs only every 2 s |

At 1 Hz the slowest channel still refreshes only every 5 s, so a window of 10 samples gives CO2 two distinct values. A 30-second window gives it six, which is enough for a trend to exist.

## Missing-sensor policy — decide explicitly

When a sensor fails, the firmware reports `NaN` and drops the field from the payload entirely. This is currently undefined behaviour on the model side and needs a rule.

Recommended: hold the last valid reading for a bounded staleness window, and **skip inference entirely** beyond it, rather than imputing. A confident wrong answer is the worst possible output for a safety device.

The alternative is a validity flag per channel, which the model can learn to condition on — more robust, more columns, more training complexity.

## A note on class design

Be careful about classes that a single thresholded channel already answers. If "H2S detected" is readable directly from the H2S state column, a two-line rule does that job, and an ML model adds risk without adding capability.

The ML earns its place on the cases rules handle badly: oxygen falling without an obvious cause, slow multi-gas trends, and combinations where individual channels each look survivable but together aren't. Weight the class design toward those.

## Things not to do

- **Don't convert H2S to ppm.** The manufacturer says the part is qualitative. Any ppm figure would be invented.
- **Don't train CH4 above 1.0 % vol.** The sensor cannot produce it.
- **Don't min-max normalize against datasheet ranges.** The decision bands are tiny fractions of them.
- **Don't include heart rate or obstacle distance.** Both are out of project scope; the helmet is a gas and environment system.

## State this in the report

If the training data is synthetic, any reported accuracy is an **upper bound**, not measured performance. Say so before an examiner asks. The step that fixes it is collecting real baseline recordings from the assembled helmet and validating against them.
