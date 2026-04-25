// Auto-generated -- do not edit by hand.
// Normalization constants and quantization parameters for the smart-helmet CNN.

#ifndef SMART_HELMET_NORMALIZATION_H_
#define SMART_HELMET_NORMALIZATION_H_

#define SMART_HELMET_N_FEATURES 8
#define SMART_HELMET_N_CLASSES  8
#define SMART_HELMET_WINDOW_SIZE 10

// Feature order (must match training):
//   [0] CO
//   [1] CO2
//   [2] CH4
//   [3] H2S
//   [4] O2
//   [5] HR
//   [6] Temp
//   [7] Hum

// Per-feature normalization: x_norm = (x - mean) / std
const float g_feature_mean[SMART_HELMET_N_FEATURES] = { 19.706764f, 702.412537f, 0.300802f, 3.368510f, 20.523106f, 85.185371f, 24.031691f, 59.997135f };
const float g_feature_std [SMART_HELMET_N_FEATURES] = { 58.019745f, 710.731934f, 0.752112f, 8.567109f, 0.845103f, 13.796377f, 0.347930f, 1.998801f };

// Class names (indexed by argmax of model output)
const char* const g_class_names[SMART_HELMET_N_CLASSES] = { "Safe", "Toxic_CO", "Toxic_H2S", "Methane_Risk", "Oxygen_Deficiency", "CO2_Buildup", "Health_Emergency", "Combined_Hazard" };

// Quantization parameters (from the .tflite model)
const float g_input_scale       = 0.0457804352f;
const int   g_input_zero_point  = -15;
const float g_output_scale      = 0.0039062500f;
const int   g_output_zero_point = -128;

#endif  // SMART_HELMET_NORMALIZATION_H_