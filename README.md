# Smart Mining Helmet — ML Pipeline

**Capstone Project Group 320** · AI/ML Powered Mining Safety Helmet
Thapar Institute of Engineering and Technology

A 1D-CNN hazard classifier for the Smart Mining Helmet, deployed on-device on the ESP32-S3 via TensorFlow Lite Micro. Continuously analyzes 10-second windows of multi-sensor data (gas concentrations, heart rate, environmental readings) and classifies each window into one of 8 hazard categories.

---

## Status

**v0.1 — synthetic baseline.** Full end-to-end pipeline working: data generation, training, TFLite conversion, and C header generation for firmware integration. The model is trained entirely on synthetic data; integration with real sensor recordings is the next planned milestone.

| Metric | Value |
|---|---|
| Model | 1D-CNN (Conv1D × 2 → GAP → Dense) |
| Parameters | 9,352 |
| Input | `(10 timesteps, 8 features)` at 1 Hz |
| Output | 8-class softmax |
| Quantization | int8 (full integer) |
| `.tflite` size | 18 KB |
| Estimated tensor arena | 54 KB |
| Test accuracy (synthetic) | 100% |
| Quantization gap | 0.00 percentage points |

> The 100% test accuracy is on synthetic data and represents an upper bound, not real-world performance. Real-world accuracy will drop until the generator is hardened and real Safe baselines are integrated. See **Roadmap** below.

---

## Sensor suite and class definitions

**Features (in order):** `[CO, CO2, CH4, H2S, O2, HR, Temp, Hum]`

**Hazard classes:**

| Label | Class | Trigger signature |
|---|---|---|
| 0 | Safe | All sensors near baseline |
| 1 | Toxic_CO | CO rising into 50–400 ppm |
| 2 | Toxic_H2S | H2S rising into 10–50 ppm |
| 3 | Methane_Risk | CH4 rising 1–5% with coupled O2 drop |
| 4 | Oxygen_Deficiency | O2 falling toward 16–19% |
| 5 | CO2_Buildup | CO2 rising 2000–5000 ppm |
| 6 | Health_Emergency | HR spike (>120) or drop (<50) |
| 7 | Combined_Hazard | Two or more hazards simultaneously |

---

## Repository layout

```
ml/
├── synthetic_generator.py            Reusable data generation module
├── smart_helmet_dataset.npz          Generated training dataset (12,000 windows)
├── smart_helmet_model.keras          Trained Keras model
├── smart_helmet_model.tflite         Quantized model for deployment
├── normalization_stats.npz           Per-feature mean/std (Python format)
├── model_data.h                      Quantized model as C array (firmware)
├── normalization_constants.h         Constants for firmware (mean, std, scale, zp)
│
├── generate_dataset.ipynb            (1) Build the synthetic dataset
├── explore_dataset.ipynb             (2) Visual sanity checks on the data
├── train_model.ipynb                 (3) Train the 1D-CNN
└── convert_to_tflite.ipynb           (4) Quantize and emit firmware headers
```

Run the notebooks in numbered order to reproduce all artifacts from scratch.

---

## Setup

Requires Python 3.9+ and a working conda or pip environment.

### With conda (recommended)

```bash
conda create -n helmet python=3.11 numpy matplotlib jupyter ipykernel scikit-learn seaborn -y
conda activate helmet
pip install tensorflow
```

### With pip + venv

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy matplotlib jupyter ipykernel scikit-learn seaborn tensorflow
```

### Verify

```bash
python -c "import synthetic_generator as sg; X, y, c, f = sg.load_dataset('smart_helmet_dataset.npz'); print('OK', X.shape)"
```

Should print `OK (12000, 10, 8)`.

---

## Firmware integration

The firmware needs only three files:

| File | Purpose |
|---|---|
| `model_data.h` | Embedded model bytes — `#include` in firmware project |
| `normalization_constants.h` | Per-feature mean/std + quantization params |
| `smart_helmet_model.tflite` | Reference copy for inspection (Netron, etc.) |

### Inference loop (C++ skeleton)

```c
#include "model_data.h"
#include "normalization_constants.h"

// Once at boot:
const tflite::Model* model = tflite::GetModel(g_smart_helmet_model_data);
static tflite::MicroInterpreter interpreter(model, op_resolver, tensor_arena, ARENA_SIZE);
interpreter.AllocateTensors();
TfLiteTensor* input  = interpreter.input(0);
TfLiteTensor* output = interpreter.output(0);

// Every second, after collecting the latest 10x8 sensor window:
for (int t = 0; t < SMART_HELMET_WINDOW_SIZE; t++) {
  for (int f = 0; f < SMART_HELMET_N_FEATURES; f++) {
    float x = (sensor_window[t][f] - g_feature_mean[f]) / g_feature_std[f];
    int8_t q = (int8_t)(roundf(x / g_input_scale) + g_input_zero_point);
    input->data.int8[t * SMART_HELMET_N_FEATURES + f] = q;
  }
}
interpreter.Invoke();
// argmax over output->data.int8[0..7] gives the predicted class index.
```

### Recommended Arduino libraries

- `Chirale_TensorFlowLite` (preferred, actively maintained)
- `TensorFlowLite_ESP32`

### Recommended starting tensor arena

Start at **64 KB**, tune downward if memory is tight. The 54 KB estimate is conservative.

---

## Roadmap

- [x] **v0.1** — synthetic baseline pipeline complete
- [ ] **v0.2** — integrate real Safe baseline recordings (~30 min of normal-condition sensor data from assembled helmet); retrain
- [ ] **v0.3** — harden synthetic generator with sensor drift, warm-up artifacts, cross-sensitivity, occasional spikes
- [ ] **v0.4** — quantization-aware training if needed (only if v0.2/0.3 show large quantization gap)
- [ ] **v0.5** — end-to-end on-helmet validation in simulated mine conditions

---

## References

[1] S. R. Kawale et al., *Design and Implementation of an AI and IoT-Enabled Smart Safety Helmet for Real-Time Environmental and Health Monitoring*, IEEE ICITEICS 2024.

Full literature review in the project proposal document.

---

## Team

| Role | Name |
|---|---|
| Hardware integration    | Ujjwal Singh    |
| Embedded programming    | Ruhaab Sehgal   |
| Machine learning        | Abhimanyu Arya  |
| Dashboard & integration | Srijan Kanwal   |

**Mentors:** Dr. Seemu Sharma · Dr. Nidhi Kalra
