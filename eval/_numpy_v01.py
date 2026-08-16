"""NumPy reimplementation of the v0.1 float forward pass.

Exists only because the project .venv is macOS-built and TensorFlow is not
installable in every environment. Architecture read from smart_helmet_model.keras
config.json: Conv1D(32,k3,same,relu) -> Conv1D(64,k3,same,relu) -> GAP ->
Dropout(inference no-op) -> Dense(32,relu) -> Dense(8,softmax).

VALIDATED against the TF harness: E1 float macro-F1 must reproduce 1.0000.
Do not use without running validate().
"""
import zipfile, io
import numpy as np
import h5py


def _load_weights(path="smart_helmet_model.keras"):
    z = zipfile.ZipFile(path)
    f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
    out = []
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out.append((name, np.array(obj)))
    f.visititems(visit)
    return out


def load_params(path="smart_helmet_model.keras"):
    """Explicit path mapping -- no shape heuristics."""
    d = dict(_load_weights(path))
    return {
        "c1_w": d["layers/conv1d/vars/0"],   "c1_b": d["layers/conv1d/vars/1"],
        "c2_w": d["layers/conv1d_1/vars/0"], "c2_b": d["layers/conv1d_1/vars/1"],
        "d1_w": d["layers/dense/vars/0"],    "d1_b": d["layers/dense/vars/1"],
        "d2_w": d["layers/dense_1/vars/0"],  "d2_b": d["layers/dense_1/vars/1"],
    }


def conv1d_same(x, w, b):
    # x (N,T,Cin), w (k,Cin,Cout)
    k = w.shape[0]; pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    N, T = x.shape[0], x.shape[1]
    win = np.stack([xp[:, t:t + k, :] for t in range(T)], axis=1)   # (N,T,k,Cin)
    return np.einsum("ntkc,kco->nto", win, w) + b


def forward(X_norm, p):
    h = np.maximum(conv1d_same(X_norm, p["c1_w"], p["c1_b"]), 0)
    h = np.maximum(conv1d_same(h,      p["c2_w"], p["c2_b"]), 0)
    h = h.mean(axis=1)
    h = np.maximum(h @ p["d1_w"] + p["d1_b"], 0)
    z = h @ p["d2_w"] + p["d2_b"]
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
