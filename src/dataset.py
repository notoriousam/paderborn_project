"""
src/dataset.py
--------------
Dataset loading for the Paderborn two-stage classifier.

TWO MODES
---------
1. REAL DATA (preferred)
   If you have already run `03_build_paderborn_arrays.py` and it produced:
       outputs/paderborn_arrays_vib_wv/X_paderborn.npy
       outputs/paderborn_arrays_vib_wv/y_paderborn.npy
       outputs/paderborn_arrays_vib_wv/groups_paderborn.npy
       outputs/paderborn_arrays_vib_wv/meta_paderborn.csv
   then call `load_real_data(npy_dir)`.

   IMPORTANT: y_paderborn.npy from 03_build_paderborn_arrays.py uses
   the label scheme from `src/paderborn_loader.py`, which is:
       0 = Healthy
       1 = Inner-Ring fault
       2 = Outer-Ring fault
   This module converts that to the two-stage scheme automatically.

2. SYNTHETIC FALLBACK (no .mat files needed)
   Call `build_synthetic_dataset()` to generate physically-motivated
   synthetic signals and extract the same 21-d features.
   Useful for testing the pipeline before you have the real data.

Label scheme used throughout this project
------------------------------------------
Stage-1 (binary):  0 = Healthy,   1 = Fault
Stage-2 (binary):  0 = IR-Fault,  1 = OR-Fault   (-1 means "not applicable / healthy")

Paderborn bearing codes
-----------------------
Healthy : K001–K006
IR fault: KI01, KI03–KI05, KI07–KI08, KI14, KI16–KI18, KI21
OR fault: KA01, KA03–KA09, KA15–KA16, KA22, KA30

Source: Lessmeier et al. (2016), Table 5 and Table 10.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy import signal as sp_signal

from src.features import extract_features, FS_TARGET, N_FEATURES

# ── label constants ───────────────────────────────────────────────────────────
LABEL_HEALTHY = 0
LABEL_FAULT   = 1
LABEL_IR      = 0
LABEL_OR      = 1

# ── bearing code lists (from the paper) ──────────────────────────────────────
HEALTHY_CODES  = ["K001", "K002", "K003", "K004", "K005", "K006"]
IR_FAULT_CODES = [
    "KI01", "KI03", "KI04", "KI05", "KI07", "KI08",
    "KI14", "KI16", "KI17", "KI18", "KI21",
]
OR_FAULT_CODES = [
    "KA01", "KA03", "KA04", "KA05", "KA06", "KA07",
    "KA08", "KA09", "KA15", "KA16", "KA22", "KA30",
]
ALL_CODES = HEALTHY_CODES + IR_FAULT_CODES + OR_FAULT_CODES


# ─────────────────────────────────────────────────────────────────────────────
# REAL DATA PATH
# ─────────────────────────────────────────────────────────────────────────────

def load_real_data(
    npy_dir: str | Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load pre-built .npy arrays from 03_build_paderborn_arrays.py.

    Parameters
    ----------
    npy_dir : path to the folder containing
              X_paderborn.npy, y_paderborn.npy, groups_paderborn.npy

    Returns
    -------
    X      : (N, 21)  float32  feature matrix
    y_s1   : (N,)     int32    Stage-1 labels  {0=Healthy, 1=Fault}
    y_s2   : (N,)     int32    Stage-2 labels  {0=IR, 1=OR, -1=Healthy}
    groups : (N,)     object   bearing code strings (used for GroupKFold)
    """
    npy_dir = Path(npy_dir)
    X      = np.load(npy_dir / "X_paderborn.npy").astype(np.float32)
    y_raw  = np.load(npy_dir / "y_paderborn.npy")        # 0=H, 1=IR, 2=OR
    groups = np.load(npy_dir / "groups_paderborn.npy", allow_pickle=True)

    # Validate feature count
    if X.shape[1] != N_FEATURES:
        raise ValueError(
            f"Expected {N_FEATURES} features, got {X.shape[1]}. "
            "Check that 03_build_paderborn_arrays.py was run with WAVELET_LEVEL=4."
        )

    # Convert 3-class labels → two-stage labels
    y_s1 = np.where(y_raw == 0, LABEL_HEALTHY, LABEL_FAULT).astype(np.int32)
    y_s2 = np.full(len(y_raw), -1, dtype=np.int32)
    y_s2[y_raw == 1] = LABEL_IR   # inner ring
    y_s2[y_raw == 2] = LABEL_OR   # outer ring

    print(f"Loaded real data from {npy_dir}")
    print(f"  X shape : {X.shape}")
    _print_balance(y_s1, y_s2, groups)
    return X, y_s1, y_s2, groups


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC FALLBACK
# ─────────────────────────────────────────────────────────────────────────────

def build_synthetic_dataset(
    windows_per_bearing: int = 100,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a synthetic dataset that mimics the Paderborn feature distributions.

    Signals are constructed using physically-motivated impulse trains filtered
    through butter-bandpass filters to approximate the characteristic frequency
    content of each bearing class:
        - Healthy     : low-level sinusoidal + noise
        - IR fault    : impulse train at BPFI ≈ 123 Hz, bandpassed 80–1500 Hz
        - OR fault    : impulse train at BPFO ≈ 76 Hz,  bandpassed 50–1200 Hz

    Parameters
    ----------
    windows_per_bearing : number of windows to generate per bearing code
    seed                : random seed for reproducibility

    Returns
    -------
    Same four arrays as load_real_data().
    """
    WIN = 2048
    rng = np.random.default_rng(seed)

    X_rows, y_s1_rows, y_s2_rows, g_rows = [], [], [], []

    for code in ALL_CODES:
        for _ in range(windows_per_bearing):
            sig  = _synth_signal(code, WIN, rng)
            feat = extract_features(sig, fs=FS_TARGET)
            X_rows.append(feat)

            if code in HEALTHY_CODES:
                y_s1_rows.append(LABEL_HEALTHY)
                y_s2_rows.append(-1)
            elif code in IR_FAULT_CODES:
                y_s1_rows.append(LABEL_FAULT)
                y_s2_rows.append(LABEL_IR)
            else:
                y_s1_rows.append(LABEL_FAULT)
                y_s2_rows.append(LABEL_OR)

            g_rows.append(code)

    X      = np.vstack(X_rows).astype(np.float32)
    y_s1   = np.array(y_s1_rows, dtype=np.int32)
    y_s2   = np.array(y_s2_rows, dtype=np.int32)
    groups = np.array(g_rows, dtype=object)

    print(f"Built synthetic dataset ({windows_per_bearing} windows/bearing)")
    _print_balance(y_s1, y_s2, groups)
    return X, y_s1, y_s2, groups


def _synth_signal(code: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    t     = np.linspace(0, n_samples / FS_TARGET, n_samples)
    noise = rng.standard_normal(n_samples) * 0.3

    if code in HEALTHY_CODES:
        return (0.5 * np.sin(2 * np.pi * 25 * t) + noise).astype(np.float32)

    elif code in IR_FAULT_CODES:
        # Inner-ring fault: Ball Pass Frequency Inner ≈ 123 Hz
        bpfi = 123.3
        impulse = np.zeros(n_samples)
        for k in np.arange(0, n_samples / FS_TARGET, 1.0 / bpfi):
            idx = int(k * FS_TARGET)
            if idx < n_samples:
                impulse[idx] = rng.uniform(2.0, 4.0)
        b, a = sp_signal.butter(4, [80 / (FS_TARGET / 2), 1500 / (FS_TARGET / 2)], btype="band")
        return (sp_signal.lfilter(b, a, impulse) + noise).astype(np.float32)

    else:  # OR fault
        # Outer-ring fault: Ball Pass Frequency Outer ≈ 76 Hz
        bpfo = 76.25
        impulse = np.zeros(n_samples)
        for k in np.arange(0, n_samples / FS_TARGET, 1.0 / bpfo):
            idx = int(k * FS_TARGET)
            if idx < n_samples:
                impulse[idx] = rng.uniform(1.5, 3.5)
        b, a = sp_signal.butter(4, [50 / (FS_TARGET / 2), 1200 / (FS_TARGET / 2)], btype="band")
        return (sp_signal.lfilter(b, a, impulse) + noise).astype(np.float32)


def _print_balance(y_s1, y_s2, groups):
    u1, c1 = np.unique(y_s1, return_counts=True)
    labels1 = {0: "Healthy", 1: "Fault"}
    print(f"  Stage-1 : { {labels1[k]: int(v) for k, v in zip(u1, c1)} }")
    fault_mask = y_s2 >= 0
    if fault_mask.any():
        u2, c2 = np.unique(y_s2[fault_mask], return_counts=True)
        labels2 = {0: "IR", 1: "OR"}
        print(f"  Stage-2 : { {labels2[k]: int(v) for k, v in zip(u2, c2)} }")
    print(f"  Groups  : {len(set(groups.tolist()))} unique bearing codes")
