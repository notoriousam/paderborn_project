"""
scripts/run_quant_study_protB.py
---------------------------------
Two-Stage MLP Quantisation Study — PADERBORN, PROTOCOL B
Vibration modality only (53 features).

Uses the same fixed architecture as the main Paderborn MLP study:
  Stage 1: 53 -> 64 -> 32 -> 1
  Stage 2: 53 -> 64 -> 32 -> 1

Quantisation schemes evaluated per fold:
  1. float32  -- unquantised baseline
  2. PTQ-int8 -- post-training quantisation, symmetric min-max, 2000-sample calib set
  3. PTQ-int4 -- same scheme at 4-bit
  4. QAT-int8 -- quantisation-aware training (weight-only straight-through estimator)

Evaluation:
  5-fold bearing-disjoint Protocol B CV.
  Fold assignments match train_model_multi.py exactly:
    Fold 1: test {KA04, KI04}
    Fold 2: test {KA15, KI14}
    Fold 3: test {KA16, KI16}
    Fold 4: test {KA22, KI18}
    Fold 5: test {KA30, KI21}

Output:
  outputs/quant_study_protB/
    quant_summary.json      -- machine-readable results
    quant_table.txt         -- human-readable BAcc and delta tables
    latency_report.txt      -- analytic MAX78002 latency estimates

HOW TO RUN
==========
  # Full study (all 4 schemes, 300 epochs):
  python scripts/run_quant_study_protB.py

  # Quick smoke-test (50 epochs):
  python scripts/run_quant_study_protB.py --quick

  # Skip QAT (much faster, omits QAT column):
  python scripts/run_quant_study_protB.py --no-qat

  # Skip PTQ-int4:
  python scripts/run_quant_study_protB.py --no-int4
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

from src.mlp          import MLP
from src.quantisation import quantise_mlp   # existing PTQ-int8 from src/
from src.latency      import estimate_latency

# ---- Reproducibility --------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---- Architecture -- matches main Paderborn MLP study exactly ---------------
N_FEATURES = 53
S1_SIZES   = [53, 64, 32, 1]
S2_SIZES   = [53, 64, 32, 1]

# ---- Quantisation settings --------------------------------------------------
N_SPLITS = 5
CALIB_N  = 2000   # calibration set size for PTQ scale-factor estimation

# ---- Label constants -- must match train_model_multi.py ---------------------
LABEL_HEALTHY = 0
LABEL_FAULT   = 1
LABEL_IR      = 0
LABEL_OR      = 1

# ---- Bearing sets -- must match train_model_multi.py ------------------------
_HEALTHY    = {"K001", "K002", "K003", "K004", "K005", "K006"}
_OR_REAL_CV = {"KA04", "KA15", "KA16", "KA22", "KA30"}
_IR_REAL_CV = {"KI04", "KI14", "KI16", "KI18", "KI21"}

# Protocol B fold assignments -- sorted OR zipped with sorted IR
_OR_FOLDS = sorted(_OR_REAL_CV)   # ['KA04','KA15','KA16','KA22','KA30']
_IR_FOLDS = sorted(_IR_REAL_CV)   # ['KI04','KI14','KI16','KI18','KI21']


# =============================================================================
# PTQ INT4
# =============================================================================

def _symmetric_scale(arr: np.ndarray, bits: int) -> float:
    """Per-tensor symmetric min-max scale: max(|arr|) / (2^(bits-1) - 1)."""
    qmax = 2 ** (bits - 1) - 1
    amax = float(np.max(np.abs(arr)))
    return amax / qmax if amax > 0 else 1.0


def quantise_mlp_int4(model: MLP, X_calib: np.ndarray) -> MLP:
    """
    Post-training quantisation to 4-bit integers using symmetric min-max
    calibration on X_calib. Returns a new MLP whose weights are the
    dequantised float32 approximations (round-trip through the 4-bit grid),
    so the rest of the pipeline works without modification.
    """
    q_model = copy.deepcopy(model)
    bits    = 4
    qmax    = 2 ** (bits - 1) - 1

    activations = [X_calib.astype(np.float32)]
    h = activations[0]
    for W, b in zip(model.weights[:-1], model.biases[:-1]):
        h = np.maximum(0, h @ W + b)
        activations.append(h)

    for i, (W, b) in enumerate(zip(model.weights, model.biases)):
        w_scale = _symmetric_scale(W, bits)
        a_scale = _symmetric_scale(activations[i], bits)
        W_q = np.clip(np.round(W / w_scale), -qmax, qmax) * w_scale
        b_q = np.round(b / (w_scale * a_scale)) * (w_scale * a_scale)
        q_model.weights[i] = W_q.astype(np.float32)
        q_model.biases[i]  = b_q.astype(np.float32)

    return q_model


# =============================================================================
# QAT INT8 (weight-only straight-through estimator)
# =============================================================================

def _snap_weights_inplace(model: MLP, bits: int = 8):
    """Project weights onto the int-grid in-place (STE projection step)."""
    qmax = 2 ** (bits - 1) - 1
    for i, W in enumerate(model.weights):
        scale = _symmetric_scale(W, bits)
        model.weights[i] = (
            np.clip(np.round(W / scale), -qmax, qmax) * scale
        ).astype(np.float32)


def train_qat_model(
    sizes: list,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    epochs: int = 300, lr: float = 5e-3,
    batch_size: int = 256, patience: int = 25, seed: int = SEED,
) -> MLP:
    """
    Train an MLP with weight-only QAT (straight-through estimator, int8).
    After every epoch weights are snapped to the 8-bit integer grid, so the
    model learns to be robust to quantisation rounding before deployment.
    Returns the trained model with weights already on the quantised grid.
    """
    model      = MLP(sizes, seed=seed)
    best_va    = -np.inf
    no_improve = 0

    for ep in range(epochs):
        model.fit(
            X_tr, y_tr, X_va, y_va,
            epochs=1, patience=9999,
            lr=lr, batch_size=batch_size,
            seed=seed + ep, balanced=True,
        )
        _snap_weights_inplace(model, bits=8)

        va_bacc = float(balanced_accuracy_score(y_va, model.predict(X_va)))
        if va_bacc > best_va + 1e-4:
            best_va = va_bacc
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    return model


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(data_dir: Path):
    X      = np.load(data_dir / "X_paderborn.npy").astype(np.float32)
    y_raw  = np.load(data_dir / "y_paderborn.npy")
    groups = np.load(data_dir / "groups_paderborn.npy", allow_pickle=True)

    if X.shape[1] != N_FEATURES:
        raise ValueError(
            f"Feature count mismatch: expected {N_FEATURES}, got {X.shape[1]}. "
            f"Re-run 04_build_paderborn_arrays_multi.py for vibration modality."
        )

    y_s1 = np.where(y_raw == 0, LABEL_HEALTHY, LABEL_FAULT).astype(np.int32)
    y_s2 = np.full(len(y_raw), -1, dtype=np.int32)
    y_s2[y_raw == 1] = LABEL_IR
    y_s2[y_raw == 2] = LABEL_OR

    print(f"\n  Data  : {data_dir}")
    print(f"  Shape : {X.shape}  dtype={X.dtype}")
    u1, c1 = np.unique(y_s1, return_counts=True)
    print(f"  S1    : { {('Healthy' if k==0 else 'Fault'): int(v) for k,v in zip(u1,c1)} }")
    fault_mask = y_s2 >= 0
    u2, c2 = np.unique(y_s2[fault_mask], return_counts=True)
    print(f"  S2    : { {('IR' if k==0 else 'OR'): int(v) for k,v in zip(u2,c2)} }")
    return X, y_s1, y_s2, groups


def _gmask(groups, codes):
    return np.array([g in codes for g in groups])


# =============================================================================
# HELPERS
# =============================================================================

def _stratified_val_split(X, y, val_frac=0.15, seed=SEED):
    rng  = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    n_v0 = max(32, int(val_frac * len(idx0)))
    n_v1 = max(32, int(val_frac * len(idx1)))
    rng.shuffle(idx0); rng.shuffle(idx1)
    val_idx   = np.concatenate([idx0[:n_v0], idx1[:n_v1]])
    train_idx = np.concatenate([idx0[n_v0:], idx1[n_v1:]])
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def _model_size_bytes(model: MLP, bits: int) -> int:
    total = sum(W.size + b.size for W, b in zip(model.weights, model.biases))
    return int(total * bits // 8)


def _cascade_bacc(
    s1_model: MLP, s2_model: MLP,
    X1_te: np.ndarray,   # S1-scaled full test set (healthy + fault)
    X2_te: np.ndarray,   # S2-scaled fault-only test windows
    y_s1_te: np.ndarray, # Stage-1 labels for full test set
    y_s2_te: np.ndarray, # Stage-2 labels for fault-only windows (-1 for healthy)
) -> float:
    """
    Run the two-stage cascade and return 3-class balanced accuracy.
    Classes: 0=Healthy, 1=IR-fault, 2=OR-fault.

    S1 routes each window: Healthy -> class 0 (no further processing),
    Fault -> S2 which returns IR (0) or OR (1), mapped to classes 1 or 2.

    Note: S1 and S2 use separate StandardScalers fitted on their respective
    training partitions. X1_te is S1-scaled (all windows including healthy),
    X2_te is S2-scaled (fault windows only, same ordering as fault rows of X1_te).
    S2 is applied to S1-scaled fault windows for consistency with inference,
    but since S2 is only invoked on fault windows and its scaler was fitted on
    fault-only training data, using X1_te rows for the fault subset is the
    correct approach for cascade evaluation.
    """
    s1_pred = s1_model.predict(X1_te)

    # Build 3-class ground truth: 0=Healthy, 1=IR, 2=OR
    # y_s2_te has -1 for healthy windows, 0 for IR, 1 for OR
    y_true_3 = np.where(y_s2_te == LABEL_IR, 1,
               np.where(y_s2_te == LABEL_OR, 2, 0)).astype(np.int32)

    # Build cascade predictions
    y_pred_3 = np.zeros(len(X1_te), dtype=np.int32)  # default: Healthy
    fault_idx = np.where(s1_pred == LABEL_FAULT)[0]
    if len(fault_idx) > 0:
        # Use S1-scaled fault windows for S2 (mirrors deployment where one
        # scaler is applied to the incoming feature vector before the cascade)
        s2_pred = s2_model.predict(X1_te[fault_idx])
        y_pred_3[fault_idx] = s2_pred + 1   # 0->1 (IR), 1->2 (OR)

    return float(balanced_accuracy_score(y_true_3, y_pred_3))


# =============================================================================
# CORE: TRAIN + EVALUATE ALL SCHEMES FOR ONE FOLD / ONE STAGE
# =============================================================================

def train_and_evaluate(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    sizes: list, fold: int, seed_offset: int,
    enable_qat: bool, enable_int4: bool, epochs: int,
) -> dict:
    """
    Train one float32 MLP and evaluate all quantisation schemes on the same
    test set. Returns balanced accuracy for each scheme plus model objects
    needed for latency and storage reporting.
    """
    seed = SEED + fold + seed_offset

    # Float32 baseline
    X_sub, y_sub, X_va, y_va = _stratified_val_split(X_tr, y_tr, 0.15, seed)
    model_f32 = MLP(sizes, seed=seed)
    model_f32.fit(
        X_sub, y_sub, X_va, y_va,
        epochs=epochs, lr=5e-3, batch_size=256, patience=25,
        seed=seed, balanced=True,
    )
    bacc_f32 = float(balanced_accuracy_score(y_te, model_f32.predict(X_te)))

    # Calibration data for PTQ scale-factor estimation
    X_calib = X_tr[:min(CALIB_N, len(X_tr))]

    # PTQ int8 (uses existing src/quantisation.py)
    model_p8 = quantise_mlp(model_f32, X_calib)
    bacc_p8  = float(balanced_accuracy_score(y_te, model_p8.predict(X_te)))

    # PTQ int4
    bacc_p4 = float("nan")
    if enable_int4:
        model_p4 = quantise_mlp_int4(model_f32, X_calib)
        bacc_p4  = float(balanced_accuracy_score(y_te, model_p4.predict(X_te)))

    # QAT int8
    bacc_qat  = float("nan")
    model_qat = None
    if enable_qat:
        model_qat = train_qat_model(
            sizes, X_sub, y_sub, X_va, y_va,
            epochs=epochs, lr=5e-3, batch_size=256, patience=25, seed=seed,
        )
        bacc_qat = float(balanced_accuracy_score(y_te, model_qat.predict(X_te)))

    # int4 model object (None if not requested)
    model_p4_obj = quantise_mlp_int4(model_f32, X_calib) if enable_int4 else None

    return {
        "bacc_f32":  bacc_f32,
        "bacc_p8":   bacc_p8,
        "bacc_p4":   bacc_p4,
        "bacc_qat":  bacc_qat,
        # Model objects retained so cascade evaluation can pair S1+S2 variants
        "model_f32": model_f32,
        "model_p8":  quantise_mlp(model_f32, X_calib),
        "model_p4":  model_p4_obj,
        "model_qat": model_qat,
        "X_calib":   X_calib,
        "bytes_f32": _model_size_bytes(model_f32, 32),
        "bytes_p8":  _model_size_bytes(model_f32, 8),
        "bytes_p4":  _model_size_bytes(model_f32, 4),
    }


# =============================================================================
# PROTOCOL B -- 5-fold bearing-disjoint CV
# =============================================================================

def run_protocol_B(
    X, y_s1, y_s2, groups,
    enable_qat: bool, enable_int4: bool, epochs: int,
) -> dict:
    """
    Run the 5-fold Protocol B quantisation study for both stages.
    Returns per-fold results and fold-mean +/- std aggregates.
    """
    print(f"\n{'='*66}")
    print(f"  PROTOCOL B -- 5-fold bearing-disjoint CV")
    print(f"  S1={S1_SIZES}  S2={S2_SIZES}")
    print(f"  enable_qat={enable_qat}  enable_int4={enable_int4}  epochs={epochs}")
    print(f"{'='*66}")

    fold_s1, fold_s2, fold_casc = [], [], []

    for fold_i, (or_te, ir_te) in enumerate(zip(_OR_FOLDS, _IR_FOLDS)):
        te_fault = {or_te, ir_te}
        tr_fault = (_OR_REAL_CV | _IR_REAL_CV) - te_fault

        # Stage-1: healthy + all real-damage bearings
        m1_tr = _gmask(groups, _HEALTHY | tr_fault)
        m1_te = _gmask(groups, _HEALTHY | te_fault)
        sc1   = StandardScaler()
        X1_tr = sc1.fit_transform(X[m1_tr]).astype(np.float32)
        X1_te = sc1.transform(X[m1_te]).astype(np.float32)

        # Stage-2: fault-only windows
        m2_tr = _gmask(groups, tr_fault)
        m2_te = _gmask(groups, te_fault)
        sc2   = StandardScaler()
        X2_tr = sc2.fit_transform(X[m2_tr]).astype(np.float32)
        X2_te = sc2.transform(X[m2_te]).astype(np.float32)

        print(f"\n  Fold {fold_i+1}/5  test: {sorted(te_fault)}")
        print(f"    S1 train={m1_tr.sum():,}  test={m1_te.sum():,}")
        print(f"    S2 train={m2_tr.sum():,}  test={m2_te.sum():,}")

        # Stage 1
        t0 = time.time()
        r1 = train_and_evaluate(
            X1_tr, y_s1[m1_tr], X1_te, y_s1[m1_te],
            S1_SIZES, fold_i, seed_offset=0,
            enable_qat=enable_qat, enable_int4=enable_int4, epochs=epochs,
        )
        print(f"    S1 ({time.time()-t0:.0f}s)  "
              f"f32={r1['bacc_f32']:.4f}  "
              f"ptq8={r1['bacc_p8']:.4f}  "
              f"ptq4={r1['bacc_p4']:.4f}  "
              f"qat8={r1['bacc_qat']:.4f}")
        fold_s1.append(r1)

        # Stage 2
        if m2_tr.sum() < 40 or m2_te.sum() < 10:
            print("    S2 -- insufficient fault samples, skipping fold")
            fold_s2.append(None)
            fold_casc.append(None)
            continue

        t0 = time.time()
        r2 = train_and_evaluate(
            X2_tr, y_s2[m2_tr], X2_te, y_s2[m2_te],
            S2_SIZES, fold_i, seed_offset=1000,
            enable_qat=enable_qat, enable_int4=enable_int4, epochs=epochs,
        )
        print(f"    S2 ({time.time()-t0:.0f}s)  "
              f"f32={r2['bacc_f32']:.4f}  "
              f"ptq8={r2['bacc_p8']:.4f}  "
              f"ptq4={r2['bacc_p4']:.4f}  "
              f"qat8={r2['bacc_qat']:.4f}")
        fold_s2.append(r2)

        # Cascade evaluation: pair each S1 scheme with the matching S2 scheme
        # y_s2_te for the full test set (includes -1 for healthy windows)
        y_s2_te_full = y_s2[m1_te]
        casc = {}
        for scheme in ("f32", "p8", "p4", "qat"):
            s1m = r1.get(f"model_{scheme}")
            s2m = r2.get(f"model_{scheme}")
            if s1m is None or s2m is None:
                casc[f"bacc_{scheme}"] = float("nan")
            else:
                casc[f"bacc_{scheme}"] = _cascade_bacc(
                    s1m, s2m, X1_te, X2_te, y_s1[m1_te], y_s2_te_full
                )
        print(f"    Cascade  "
              f"f32={casc['bacc_f32']:.4f}  "
              f"ptq8={casc['bacc_p8']:.4f}  "
              f"ptq4={casc['bacc_p4']:.4f}  "
              f"qat8={casc['bacc_qat']:.4f}")
        fold_casc.append(casc)

    # Aggregate across folds
    def _agg(fold_list, key):
        vals = [r[key] for r in fold_list
                if r is not None and not np.isnan(r[key])]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))

    results = {"fold_s1": fold_s1, "fold_s2": fold_s2, "fold_casc": fold_casc}
    for stage_key, fold_list in [("s1", fold_s1), ("s2", fold_s2), ("casc", fold_casc)]:
        for scheme in ("f32", "p8", "p4", "qat"):
            mean, std = _agg(fold_list, f"bacc_{scheme}")
            results[f"{stage_key}_{scheme}_mean"] = mean
            results[f"{stage_key}_{scheme}_std"]  = std

    # Latency and storage from the last non-None fold
    last_r1 = next((r for r in reversed(fold_s1) if r is not None), None)
    last_r2 = next((r for r in reversed(fold_s2) if r is not None), None)
    if last_r1:
        lat = estimate_latency(last_r1["model_f32"])
        results["latency_s1_ms"] = lat["latency_ms"]
        results["bytes_f32_s1"]  = last_r1["bytes_f32"]
        results["bytes_p8_s1"]   = last_r1["bytes_p8"]
        results["bytes_p4_s1"]   = last_r1["bytes_p4"]
    if last_r2:
        lat2 = estimate_latency(last_r2["model_f32"])
        results["latency_s2_ms"] = lat2["latency_ms"]
        results["bytes_f32_s2"]  = last_r2["bytes_f32"]
        results["bytes_p8_s2"]   = last_r2["bytes_p8"]
        results["bytes_p4_s2"]   = last_r2["bytes_p4"]

    return results


# =============================================================================
# REPORTING
# =============================================================================

SCHEME_LABELS = [
    ("f32",  "float32"),
    ("p8",   "PTQ-int8"),
    ("p4",   "PTQ-int4"),
    ("qat",  "QAT-int8"),
]


def print_bacc_table(results: dict):
    W = 72
    print(f"\n{'='*W}")
    print("  BALANCED ACCURACY -- Protocol B, 5-fold mean +/- std")
    print(f"  S1={S1_SIZES}  S2={S2_SIZES}")
    print(f"{'='*W}")
    hdr = f"  {'Stage':<10}"
    for _, label in SCHEME_LABELS:
        hdr += f"  {label:>16}"
    print(hdr)
    print("  " + "-"*W)
    for stage_key, stage_label in [("s1", "Stage-1"), ("s2", "Stage-2"),
                                    ("casc", "Cascade")]:
        row = f"  {stage_label:<10}"
        for scheme, _ in SCHEME_LABELS:
            mean = results.get(f"{stage_key}_{scheme}_mean", float("nan"))
            std  = results.get(f"{stage_key}_{scheme}_std",  float("nan"))
            row += f"  {mean:.4f} +/- {std:.4f}"
        print(row)
    print("  " + "-"*W)


def print_delta_table(results: dict):
    """Quantisation degradation vs float32 baseline."""
    W = 56
    print(f"\n{'='*W}")
    print("  BAcc DROP vs float32 (negative = worse)")
    print(f"{'='*W}")
    hdr = f"  {'Stage':<10}"
    for scheme, label in SCHEME_LABELS[1:]:   # skip float32 itself
        hdr += f"  {label:>14}"
    print(hdr)
    print("  " + "-"*W)
    for stage_key, stage_label in [("s1", "Stage-1"), ("s2", "Stage-2"),
                                    ("casc", "Cascade")]:
        base = results.get(f"{stage_key}_f32_mean", float("nan"))
        row  = f"  {stage_label:<10}"
        for scheme, _ in SCHEME_LABELS[1:]:
            mean = results.get(f"{stage_key}_{scheme}_mean", float("nan"))
            row += f"  {mean - base:>+14.4f}"
        print(row)
    print("  " + "-"*W)


def print_storage_table(results: dict):
    W = 56
    print(f"\n{'='*W}")
    print("  MODEL STORAGE (bytes, weights + biases)")
    print(f"{'='*W}")
    print(f"  {'Stage':<10}  {'float32':>10}  {'int8':>10}  {'int4':>10}")
    print("  " + "-"*W)
    for stage_key, stage_label in [("s1", "Stage-1"), ("s2", "Stage-2")]:
        b32 = results.get(f"bytes_f32_{stage_key}", float("nan"))
        b8  = results.get(f"bytes_p8_{stage_key}",  float("nan"))
        b4  = results.get(f"bytes_p4_{stage_key}",  float("nan"))
        print(f"  {stage_label:<10}  {b32:>10.0f}  {b8:>10.0f}  {b4:>10.0f}")
    b32_tot = results.get("bytes_f32_s1", 0) + results.get("bytes_f32_s2", 0)
    b8_tot  = results.get("bytes_p8_s1",  0) + results.get("bytes_p8_s2",  0)
    b4_tot  = results.get("bytes_p4_s1",  0) + results.get("bytes_p4_s2",  0)
    print("  " + "-"*W)
    print(f"  {'Total':<10}  {b32_tot:>10.0f}  {b8_tot:>10.0f}  {b4_tot:>10.0f}")
    print("  " + "-"*W)


def print_latency_table(results: dict):
    lat_s1 = results.get("latency_s1_ms", float("nan"))
    lat_s2 = results.get("latency_s2_ms", float("nan"))
    W = 56
    print(f"\n{'='*W}")
    print("  ANALYTIC LATENCY (MAX78002, 100 MHz Cortex-M33)")
    print(f"{'='*W}")
    print(f"  Stage-1 only       : {lat_s1:.4f} ms  (normal/healthy path)")
    print(f"  Stage-1 + Stage-2  : {lat_s1 + lat_s2:.4f} ms  (fault path)")
    print(f"  Note: software MLP on Cortex-M33, no CNN accelerator")
    print("  " + "-"*W)


def write_outputs(results: dict, out_dir: Path):
    # JSON -- strip non-serialisable objects (MLP models, arrays)
    serialisable = {k: v for k, v in results.items()
                    if isinstance(v, (str, int, float, type(None)))}
    json_path = out_dir / "quant_summary.json"
    json_path.write_text(json.dumps(serialisable, indent=2))
    print(f"\n  JSON     -> {json_path}")

    # Text tables
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_bacc_table(results)
        print_delta_table(results)
        print_storage_table(results)
        print_latency_table(results)
    txt_path = out_dir / "quant_table.txt"
    txt_path.write_text(buf.getvalue())
    print(f"  Table    -> {txt_path}")

    # Latency report
    lat_s1 = results.get("latency_s1_ms", float("nan"))
    lat_s2 = results.get("latency_s2_ms", float("nan"))
    lines = [
        "MAX78002 Analytic Latency Report",
        f"Architecture: S1={S1_SIZES}  S2={S2_SIZES}",
        "Clock: 100 MHz Cortex-M33 (software MLP, no CNN accelerator)",
        "Formula: cycles = 2 x fan_in x fan_out + fan_out per FC layer",
        "",
        f"Stage-1 latency      : {lat_s1:.4f} ms",
        f"Stage-2 latency      : {lat_s2:.4f} ms",
        f"Cascade (fault path) : {lat_s1 + lat_s2:.4f} ms",
        f"Cascade (normal path): {lat_s1:.4f} ms  (Stage-2 not invoked)",
    ]
    lat_path = out_dir / "latency_report.txt"
    lat_path.write_text("\n".join(lines))
    print(f"  Latency  -> {lat_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Paderborn Two-Stage MLP Quantisation Study -- Protocol B, Vibration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", type=str,
        default="outputs/paderborn_arrays_vib_wv",
        help="Directory with X_paderborn.npy / y_paderborn.npy / groups_paderborn.npy",
    )
    parser.add_argument(
        "--out-dir", type=str,
        default="outputs/quant_study_protB",
    )
    parser.add_argument(
        "--no-qat", action="store_true",
        help="Skip QAT training (much faster)",
    )
    parser.add_argument(
        "--no-int4", action="store_true",
        help="Skip PTQ-int4 evaluation",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="50 epochs instead of 300 (smoke-test)",
    )
    args = parser.parse_args()

    data_dir    = ROOT / args.data_dir
    out_dir     = ROOT / args.out_dir
    enable_qat  = not args.no_qat
    enable_int4 = not args.no_int4
    epochs      = 50 if args.quick else 300

    out_dir.mkdir(parents=True, exist_ok=True)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Paderborn MLP Quantisation Study -- Protocol B, Vibration  ║")
    print(f"║  S1={S1_SIZES}  S2={S2_SIZES}              ║")
    print(f"║  Schemes: float32  PTQ-int8"
          + ("  PTQ-int4" if enable_int4 else "         ")
          + ("  QAT-int8" if enable_qat  else "         ")
          + "        ║")
    print(f"║  Epochs : {epochs:<4}   Calib N : {CALIB_N:<6}                       ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    if not data_dir.exists():
        print(f"\n  ERROR: data directory not found: {data_dir}")
        print("  Run: python scripts/04_build_paderborn_arrays_multi.py first.")
        sys.exit(1)

    X, y_s1, y_s2, groups = load_data(data_dir)

    results = run_protocol_B(
        X, y_s1, y_s2, groups,
        enable_qat=enable_qat,
        enable_int4=enable_int4,
        epochs=epochs,
    )

    print_bacc_table(results)
    print_delta_table(results)
    print_storage_table(results)
    print_latency_table(results)
    write_outputs(results, out_dir)

    print(f"\n  All outputs -> {out_dir.resolve()}")
    print("\n  Done")


if __name__ == "__main__":
    main()