"""
Synthetic Data Generator for Smart Mining Helmet
=================================================

Generates realistic sensor time-series windows for training an on-device
hazard classifier (TFLite Micro on ESP32-S3).

Input shape for ML model: (10 timesteps, 8 features) per example
Features (in order): [CO, CO2, CH4, H2S, O2, HR, Temp, Hum]
Sampling rate: 1 Hz  ->  each window represents 10 seconds of sensor data

Classes:
    0 = Safe
    1 = Toxic_CO
    2 = Toxic_H2S
    3 = Methane_Risk
    4 = Oxygen_Deficiency
    5 = CO2_Buildup
    6 = Health_Emergency
    7 = Combined_Hazard
"""

import numpy as np

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------

WINDOW_SIZE = 10   # timesteps per example (10 seconds @ 1 Hz)
N_FEATURES  = 8    # sensors: CO, CO2, CH4, H2S, O2, HR, Temp, Hum

# Feature index map -- keep this consistent everywhere
FEATURES = {
    "CO":   0,   # ppm   (ZE07-CO)
    "CO2":  1,   # ppm   (SCD40)
    "CH4":  2,   # % vol (NGM2611-E13)
    "H2S":  3,   # ppm   (Fermion MEMS)
    "O2":   4,   # % vol (DFRobot Gravity)
    "HR":   5,   # bpm   (heart rate)
    "Temp": 6,   # deg C
    "Hum":  7,   # % RH
}

# Class name -> integer label
CLASS_LABELS = {
    "Safe":              0,
    "Toxic_CO":          1,
    "Toxic_H2S":         2,
    "Methane_Risk":      3,
    "Oxygen_Deficiency": 4,
    "CO2_Buildup":       5,
    "Health_Emergency":  6,
    "Combined_Hazard":   7,
}

# Normal baseline values in a healthy mine environment.
# These are the means; noise is added on top.
SAFE_BASELINE = {
    "CO":   1.0,    # ppm  (near-zero, some ambient)
    "CO2":  450.0,  # ppm  (slightly above outdoor ~420)
    "CH4":  0.05,   # % vol (trace, well below 1% LEL)
    "H2S":  0.2,    # ppm  (trace)
    "O2":   20.9,   # % vol (normal atmospheric)
    "HR":   80.0,   # bpm  (working miner at moderate exertion)
    "Temp": 24.0,   # deg C (underground is relatively stable)
    "Hum":  60.0,   # % RH  (mines tend to be humid)
}

# Sensor noise (standard deviation) -- realistic per-reading jitter
SAFE_NOISE = {
    "CO":   0.5,
    "CO2":  15.0,
    "CH4":  0.02,
    "H2S":  0.1,
    "O2":   0.15,
    "HR":   3.0,
    "Temp": 0.3,
    "Hum":  2.0,
}


# ----------------------------------------------------------------------------
# CORE HELPERS
# ----------------------------------------------------------------------------

def _safe_baseline_window(rng):
    """
    Build a (10, 8) window of normal-condition sensor readings.
    Every generator starts from this and then injects a hazard pattern.
    """
    window = np.zeros((WINDOW_SIZE, N_FEATURES), dtype=np.float32)
    for name, idx in FEATURES.items():
        mean  = SAFE_BASELINE[name]
        sigma = SAFE_NOISE[name]
        window[:, idx] = rng.normal(mean, sigma, size=WINDOW_SIZE)
    return window


def _ramp(start, end, n=WINDOW_SIZE, shape="linear", rng=None):
    """
    Build a 1D ramp from `start` to `end` over n points.
    `shape` controls how the rise/fall is distributed over time:
      - "linear"    : steady change
      - "late"      : slow then fast  (hazard builds up suddenly)
      - "early"     : fast then slow  (sharp onset, then plateau)
      - "sigmoid"   : S-curve         (smooth transition)
    """
    t = np.linspace(0, 1, n)
    if shape == "linear":
        curve = t
    elif shape == "late":
        curve = t ** 2
    elif shape == "early":
        curve = np.sqrt(t)
    elif shape == "sigmoid":
        # shift + scale standard sigmoid into [0, 1]
        s = 1 / (1 + np.exp(-10 * (t - 0.5)))
        curve = (s - s.min()) / (s.max() - s.min())
    else:
        curve = t
    return start + (end - start) * curve


# ----------------------------------------------------------------------------
# PER-CLASS GENERATORS
# Each returns a (10, 8) float32 array.
# ----------------------------------------------------------------------------

def gen_safe(rng):
    """Normal mine conditions. All sensors near baseline."""
    return _safe_baseline_window(rng)


def gen_toxic_co(rng):
    """
    CO leak: CO rises from near-zero to a dangerous level.
    NIOSH ceiling is 200 ppm; IDLH is 1200 ppm.
    We pick a final value in 50-400 ppm to cover 'serious but not instant death'.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 5.0)
    end   = rng.uniform(50.0, 400.0)
    shape = rng.choice(["linear", "late", "sigmoid"])
    w[:, FEATURES["CO"]] = _ramp(start, end, shape=shape) + \
                           rng.normal(0, SAFE_NOISE["CO"] * 2, WINDOW_SIZE)
    # Mild HR elevation as a side effect of CO exposure (oxygen uptake drops)
    hr_bump = rng.uniform(5, 20)
    w[:, FEATURES["HR"]] += _ramp(0, hr_bump, shape="late")
    return w


def gen_toxic_h2s(rng):
    """
    H2S leak: extremely toxic, rapid onset.
    OSHA PEL 20 ppm ceiling; 100 ppm = IDLH; >300 ppm rapidly fatal.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 2.0)
    end   = rng.uniform(10.0, 50.0)
    shape = rng.choice(["early", "linear", "sigmoid"])
    w[:, FEATURES["H2S"]] = _ramp(start, end, shape=shape) + \
                            rng.normal(0, SAFE_NOISE["H2S"] * 2, WINDOW_SIZE)
    # H2S paralyzes olfactory nerve and causes rapid HR changes
    w[:, FEATURES["HR"]] += _ramp(0, rng.uniform(10, 30), shape="early")
    return w


def gen_methane_risk(rng):
    """
    Methane release: CH4 rises. Crucially, CH4 displaces air, so O2 falls
    proportionally. This is the physical coupling that makes synthetic
    data realistic.
    LEL is 5% vol. We target 1-5% range = serious hazard.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(0.0, 0.1)
    end   = rng.uniform(1.0, 5.0)   # % vol
    shape = rng.choice(["linear", "late", "sigmoid"])
    ch4_curve = _ramp(start, end, shape=shape)
    w[:, FEATURES["CH4"]] = ch4_curve + \
                            rng.normal(0, SAFE_NOISE["CH4"] * 2, WINDOW_SIZE)

    # Physical coupling: every 1% CH4 displaces ~0.21% of the O2 content
    # (since air is ~21% O2; that fraction of the displaced volume was oxygen).
    o2_drop = ch4_curve * 0.21
    w[:, FEATURES["O2"]] -= o2_drop
    return w


def gen_oxygen_deficiency(rng):
    """
    O2 drop from 20.9% to somewhere in 16-19%.
    Below 19.5% is OSHA-defined oxygen-deficient.
    Below 16% causes impaired judgment; below 12% = unconscious in minutes.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(20.5, 20.9)
    end   = rng.uniform(16.0, 19.0)
    shape = rng.choice(["linear", "late", "sigmoid"])
    w[:, FEATURES["O2"]] = _ramp(start, end, shape=shape) + \
                           rng.normal(0, SAFE_NOISE["O2"], WINDOW_SIZE)
    # Hypoxia -> HR rises to compensate
    w[:, FEATURES["HR"]] += _ramp(0, rng.uniform(10, 25), shape="late")
    return w


def gen_co2_buildup(rng):
    """
    Poor ventilation -> CO2 accumulates.
    1000 ppm = drowsy; 2000 ppm = headaches; 5000 ppm = OSHA 8-hr PEL ceiling.
    """
    w = _safe_baseline_window(rng)
    start = rng.uniform(400.0, 600.0)
    end   = rng.uniform(2000.0, 5000.0)
    shape = rng.choice(["linear", "late"])
    w[:, FEATURES["CO2"]] = _ramp(start, end, shape=shape) + \
                            rng.normal(0, SAFE_NOISE["CO2"] * 2, WINDOW_SIZE)
    # Slight O2 reduction (CO2 displaces some air but less dramatically than CH4)
    w[:, FEATURES["O2"]] -= _ramp(0, rng.uniform(0.1, 0.4), shape="linear")
    return w


def gen_health_emergency(rng):
    """
    Health event: HR spikes (panic, heart attack, extreme exertion) or
    drops abnormally (fainting, cardiac issue). Gases are normal.
    This is the class that forces the model to look beyond gas sensors.
    """
    w = _safe_baseline_window(rng)
    event_type = rng.choice(["tachycardia", "bradycardia"])
    if event_type == "tachycardia":
        # HR shoots up past 120
        end = rng.uniform(130.0, 170.0)
        w[:, FEATURES["HR"]] = _ramp(80, end, shape=rng.choice(["early", "linear"])) + \
                               rng.normal(0, SAFE_NOISE["HR"], WINDOW_SIZE)
    else:
        # HR drops below 50
        end = rng.uniform(35.0, 50.0)
        w[:, FEATURES["HR"]] = _ramp(80, end, shape=rng.choice(["late", "linear"])) + \
                               rng.normal(0, SAFE_NOISE["HR"], WINDOW_SIZE)
    # Body temp may shift slightly with acute stress
    w[:, FEATURES["Temp"]] += rng.uniform(-0.5, 1.0)
    return w


def gen_combined_hazard(rng):
    """
    Multiple hazards at once. This is the class that justifies using ML
    over thresholds -- a threshold system would just fire the 'first' alarm,
    but a combined hazard is more dangerous than either alone.

    Pick 2 or 3 hazard types at random and layer them.
    """
    # Start from Safe and layer hazards by calling the single-hazard generators
    # (and merging -- we take the max for rising signals, min for falling ones)
    w = _safe_baseline_window(rng)

    hazard_pool = [
        gen_toxic_co,
        gen_toxic_h2s,
        gen_methane_risk,
        gen_oxygen_deficiency,
        gen_co2_buildup,
    ]
    n_hazards = rng.choice([2, 3])
    chosen = rng.choice(len(hazard_pool), size=n_hazards, replace=False)

    for idx in chosen:
        layer = hazard_pool[idx](rng)
        # Rising features: take the max (worst-case combined exposure)
        for feat in ["CO", "CO2", "CH4", "H2S"]:
            w[:, FEATURES[feat]] = np.maximum(w[:, FEATURES[feat]],
                                              layer[:, FEATURES[feat]])
        # Falling features: take the min (worst-case oxygen drop)
        w[:, FEATURES["O2"]] = np.minimum(w[:, FEATURES["O2"]],
                                          layer[:, FEATURES["O2"]])
        # HR: take the more extreme deviation from baseline
        baseline_hr = SAFE_BASELINE["HR"]
        if abs(layer[-1, FEATURES["HR"]] - baseline_hr) > abs(w[-1, FEATURES["HR"]] - baseline_hr):
            w[:, FEATURES["HR"]] = layer[:, FEATURES["HR"]]
    return w


# Registry mapping class name -> generator function
GENERATORS = {
    "Safe":              gen_safe,
    "Toxic_CO":          gen_toxic_co,
    "Toxic_H2S":         gen_toxic_h2s,
    "Methane_Risk":      gen_methane_risk,
    "Oxygen_Deficiency": gen_oxygen_deficiency,
    "CO2_Buildup":       gen_co2_buildup,
    "Health_Emergency":  gen_health_emergency,
    "Combined_Hazard":   gen_combined_hazard,
}


# ----------------------------------------------------------------------------
# DATASET ASSEMBLY
# ----------------------------------------------------------------------------

def _clip_to_physical_ranges(X):
    """
    Sensors cannot report impossible values. Clip every feature to the
    physical range the real hardware can actually read.
    This also prevents noise from pushing values into nonsense territory
    (e.g., negative CO concentration).
    """
    ranges = {
        "CO":   (0.0, 1000.0),
        "CO2":  (380.0, 10000.0),
        "CH4":  (0.0, 10.0),       # NGM2611 reads 0-10% vol
        "H2S":  (0.0, 100.0),      # Fermion MEMS reads 0-50, cap at 100
        "O2":   (0.0, 25.0),
        "HR":   (30.0, 200.0),
        "Temp": (0.0, 50.0),
        "Hum":  (10.0, 100.0),
    }
    for name, (lo, hi) in ranges.items():
        X[:, :, FEATURES[name]] = np.clip(X[:, :, FEATURES[name]], lo, hi)
    return X


def generate_dataset(
    n_per_class: int = 1500,
    classes: list | None = None,
    seed: int = 42,
):
    """
    Build the full training dataset.

    Parameters
    ----------
    n_per_class : int
        Number of examples to generate for each class.
    classes : list of str, optional
        Which classes to include. Defaults to all 8.
    seed : int
        RNG seed for reproducibility. Use the same seed -> same data.

    Returns
    -------
    X : ndarray, shape (n_total, 10, 8)
        Sensor windows.
    y : ndarray, shape (n_total,)
        Integer class labels.
    class_names : list of str
        Maps label index -> class name (order matches the label integers).
    """
    if classes is None:
        classes = list(GENERATORS.keys())

    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    for cls_name in classes:
        gen_fn = GENERATORS[cls_name]
        label  = CLASS_LABELS[cls_name]
        for _ in range(n_per_class):
            X_list.append(gen_fn(rng))
            y_list.append(label)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    X = _clip_to_physical_ranges(X)

    # Shuffle so the classes are interleaved (important for training)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    return X, y, classes


def save_dataset(X, y, class_names, path: str):
    """Save the dataset as a compressed .npz archive for quick reloading."""
    np.savez_compressed(
        path,
        X=X,
        y=y,
        class_names=np.array(class_names),
        feature_names=np.array(list(FEATURES.keys())),
    )


def load_dataset(path: str):
    """Load a previously saved .npz dataset."""
    data = np.load(path, allow_pickle=True)
    return (
        data["X"],
        data["y"],
        list(data["class_names"]),
        list(data["feature_names"]),
    )


# ----------------------------------------------------------------------------
# QUICK SELF-TEST (run `python synthetic_generator.py` to sanity check)
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    X, y, names = generate_dataset(n_per_class=50, seed=0)
    print(f"Generated X shape: {X.shape}")
    print(f"Generated y shape: {y.shape}")
    print(f"Classes: {names}")
    print(f"Class distribution: {np.bincount(y)}")
    print(f"Per-feature ranges across all examples:")
    for name, idx in FEATURES.items():
        lo, hi = X[:, :, idx].min(), X[:, :, idx].max()
        print(f"  {name:5s}: min={lo:8.2f}  max={hi:8.2f}")
