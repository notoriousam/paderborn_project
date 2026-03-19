"""
scripts/train_model_multi.py
-----------------------------
Two-Stage MLP Bearing Fault Classifier — Multi-Modality Version

Trains and evaluates the two-stage MLP on THREE signal modalities:

    vibration  — vibration_1 channel  (53 features)   [original]
    mcs        — phase_current_1      (53 features)   [NEW]
    both       — vib + mcs concat     (106 features)  [NEW]

Results are compared against the Lessmeier et al. (2016) paper benchmarks.

PROTOCOLS
=========
    A         — Artificial → Real transfer (our implementation, all 4 operating
                conditions; paper uses setting 0 only)
    B         — Real damage 5-fold CV, 1 OR + 1 IR held out per fold (our scheme)
    B_paper   — Real damage leave-2-out CV matching Lessmeier et al. (2016)
                Table 10/11: 10 combinations of 3-train/2-test per class,
                reports 3-class cascaded accuracy to match paper metric

HOW TO RUN
==========
    # Train all modalities, all protocols (A, B, B_paper):
    python scripts/train_model_multi.py

WHAT THIS SCRIPT DOES
=====================
1. For each requested modality, loads the pre-built .npy feature arrays
   (run 04_build_paderborn_arrays_multi.py first to generate MCS / both arrays).
2. Trains the two-stage MLP classifier (same architecture as train_model.py).
3. Reports per-fold / per-combo results with balanced accuracy and confusion matrices.
4. Prints a side-by-side comparison table against the paper's Table 9 and 11.

Paper benchmark reference (Lessmeier et al. 2016, Table 9 & 11)
----------------------------------------------------------------
Protocol A (Artificial → Real, 3-class, best algorithm):
    MCS       : SVM-PSO  60.9%
    Vibration : Ensemble 75.0%

Protocol B / B_paper (Real CV, best algorithm mean accuracy):
    MCS       : RF / Ensemble  93.3%
    Vibration : CART / RF / Ensemble  98.3% / 98.5%

Model save locations (outputs/trained_models/)
----------------------------------------------
    protA_{modality}        — Protocol A
    protB_{modality}        — Protocol B   (best fold by S1 balanced accuracy)
    protBpaper_{modality}   — Protocol B_paper (best combo by cascaded accuracy)
"""

from __future__ import annotations

import sys
import random
import datetime
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (balanced_accuracy_score, accuracy_score,
                              confusion_matrix)

from src.mlp        import MLP
from src.evaluation import print_confusion_matrix
from src.export     import export_numpy_weights

# ── reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ── tee: write to console AND log file simultaneously ──────────────────────────
class _Tee:
    """Redirect stdout so every print() goes to both the console and a file."""
    def __init__(self, filepath):
        self._console = sys.stdout
        self._file    = open(filepath, "w", encoding="utf-8")
        sys.stdout    = self

    def write(self, data):
        self._console.write(data)
        self._file.write(data)

    def flush(self):
        self._console.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._console
        self._file.close()

# ── constants ──────────────────────────────────────────────────────────────────
LABEL_HEALTHY = 0
LABEL_FAULT   = 1
LABEL_IR      = 0
LABEL_OR      = 1

S1_HIDDEN = [64, 32]
S2_HIDDEN = [64, 32]

# Data directories keyed by modality
DATA_DIRS = {
    "vibration": "S:\IOT\Report_Code\paderborn_project\outputs\paderborn_arrays_vib_wv",
    "mcs":       "S:\IOT\Report_Code\paderborn_project\outputs\paderborn_arrays_mcs_wv",
    "both":      "S:\IOT\Report_Code\paderborn_project\outputs\paderborn_arrays_both_wv",
}

# Feature counts keyed by modality
N_FEATURES_MAP = {
    "vibration": 53,
    "mcs":       53,
    "both":      106,   # 53 vib + 53 mcs concatenated
}

# ── Bearing splits ─────────────────────────────────────────────────────────────
# Protocol A train/test sets
_OR_TRAIN_A = {"KA01", "KA05", "KA07"}
_IR_TRAIN_A = {"KI01", "KI05", "KI07"}
_OR_REAL    = {"KA04", "KA15", "KA16", "KA22", "KA30"}
_IR_REAL    = {"KI04", "KI14", "KI16", "KI17", "KI18", "KI21"}
_HEALTHY    = {"K001", "K002", "K003", "K004", "K005", "K006"}

# Protocol B (our scheme) — 5 OR, 5 IR, folded 1+1 per fold
_OR_REAL_CV = {"KA04", "KA15", "KA16", "KA22", "KA30"}
_IR_REAL_CV = {"KI04", "KI14", "KI16", "KI18", "KI21"}

# Protocol B_paper (paper Table 10) — 5 healthy, 5 OR, 5 IR, leave-2-out
_HEALTHY_B_PAPER = {"K001", "K002", "K003", "K004", "K005"}
_OR_B_PAPER      = {"KA04", "KA15", "KA16", "KA22", "KA30"}
_IR_B_PAPER      = {"KI04", "KI14", "KI16", "KI18", "KI21"}

# Paper benchmark values for comparison table
PAPER_BENCHMARKS = {
    "A": {
        "mcs":       {"best_algo": "SVM-PSO",     "accuracy": 60.9},
        "vibration": {"best_algo": "Ensemble",    "accuracy": 75.0},
    },
    "B": {
        "mcs":       {"best_algo": "RF/Ensemble", "accuracy": 93.3},
        "vibration": {"best_algo": "CART/RF/Ens", "accuracy": 98.3},
    },
    "B_paper": {
        "mcs":       {"best_algo": "RF/Ensemble", "accuracy": 93.3},
        "vibration": {"best_algo": "CART/RF/Ens", "accuracy": 98.3},
    },
}


# ═════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_data(data_dir: Path, n_features: int):
    """Load .npy arrays and convert to two-stage label scheme."""
    X      = np.load(data_dir / "X_paderborn.npy").astype(np.float32)
    y_raw  = np.load(data_dir / "y_paderborn.npy")
    groups = np.load(data_dir / "groups_paderborn.npy", allow_pickle=True)

    if X.shape[1] != n_features:
        raise ValueError(
            f"Expected {n_features} features, got {X.shape[1]}.\n"
            f"Re-run 04_build_paderborn_arrays_multi.py for this modality.")

    y_s1 = np.where(y_raw == 0, LABEL_HEALTHY, LABEL_FAULT).astype(np.int32)
    y_s2 = np.full(len(y_raw), -1, dtype=np.int32)
    y_s2[y_raw == 1] = LABEL_IR
    y_s2[y_raw == 2] = LABEL_OR

    print(f"\n{'─'*60}")
    print(f"  Data loaded from: {data_dir}")
    print(f"  Total windows  : {len(X):,}")
    print(f"  Features       : {X.shape[1]}")
    u1, c1 = np.unique(y_s1, return_counts=True)
    print(f"  Stage-1 labels : {{'Healthy': {c1[0]:,}, 'Fault': {c1[1]:,}}}")
    u2, c2 = np.unique(y_s2[y_s2 >= 0], return_counts=True)
    print(f"  Stage-2 labels : {{'IR-fault': {c2[0]:,}, 'OR-fault': {c2[1]:,}}}")
    print(f"  Bearing codes  : {sorted(set(groups.tolist()))}")
    print(f"{'─'*60}")
    return X, y_s1, y_s2, groups


# ═════════════════════════════════════════════════════════════════════════════
# TRAINING HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def gmask(groups, codes):
    return np.array([g in codes for g in groups])


def stratified_val_split(X, y, val_frac=0.15, seed=SEED):
    rng  = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    n0   = max(32, int(val_frac * len(idx0)))
    n1   = max(32, int(val_frac * len(idx1)))
    rng.shuffle(idx0); rng.shuffle(idx1)
    val_idx   = np.concatenate([idx0[:n0], idx1[:n1]])
    train_idx = np.concatenate([idx0[n0:], idx1[n1:]])
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def train_stage(X_tr, y_tr, sizes, fold, seed_offset=0, epochs=300):
    s = SEED + fold + seed_offset
    X_sub, y_sub, X_va, y_va = stratified_val_split(X_tr, y_tr, seed=s)
    model = MLP(sizes, seed=s)
    model.fit(
        X_sub, y_sub, X_va, y_va,
        epochs=epochs, lr=5e-3, batch_size=256, patience=25,
        seed=s, balanced=True,
    )
    return model


def evaluate(model, X_te, y_te, stage_name, class_names):
    y_pred = model.predict(X_te)
    acc    = float(accuracy_score(y_te, y_pred))
    bacc   = float(balanced_accuracy_score(y_te, y_pred))
    cm     = confusion_matrix(y_te, y_pred)
    print(f"\n  {stage_name}")
    print(f"    Accuracy         : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"    Balanced Accuracy: {bacc:.4f}  ({bacc*100:.1f}%)")
    print_confusion_matrix(cm, class_names, f"    Confusion matrix")
    return {"accuracy": acc, "balanced_accuracy": bacc, "confusion_matrix": cm}


def cascaded_eval(s1_model, s2_model, X_te, y_s1_te, y_s2_te, label=""):
    s1_pred   = s1_model.predict(X_te)
    final     = np.zeros(len(X_te), dtype=np.int32)
    fault_idx = np.where(s1_pred == LABEL_FAULT)[0]
    if len(fault_idx) > 0:
        s2_pred          = s2_model.predict(X_te[fault_idx])
        final[fault_idx] = s2_pred + 1

    y_true_3 = np.zeros(len(X_te), dtype=np.int32)
    y_true_3[y_s2_te == LABEL_IR] = 1
    y_true_3[y_s2_te == LABEL_OR] = 2

    acc  = float(accuracy_score(y_true_3, final))
    bacc = float(balanced_accuracy_score(y_true_3, final))
    cm   = confusion_matrix(y_true_3, final, labels=[0, 1, 2])

    tag = f"  Cascaded (3-class){' ' + label if label else ''}"
    print(f"\n{tag}")
    print(f"    Accuracy         : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"    Balanced Accuracy: {bacc:.4f}  ({bacc*100:.1f}%)")
    print_confusion_matrix(cm, ["Healthy","IR-fault","OR-fault"], "    Confusion matrix")
    return {"accuracy": acc, "balanced_accuracy": bacc, "confusion_matrix": cm}


# ═════════════════════════════════════════════════════════════════════════════
# PROTOCOL A — Artificial → Real transfer
# ═════════════════════════════════════════════════════════════════════════════

def run_protocol_A(X, y_s1, y_s2, groups, n_features, s1_h, s2_h,
                   out_dir, epochs=300, modality="vibration"):
    print(f"\n{'='*70}")
    print(f"  PROTOCOL A — Artificial → Real transfer  [{modality}]")
    print(f"  Train: healthy + KA01/05/07 (artificial OR) + KI01/05/07 (artificial IR)")
    print(f"  Test : healthy + real OR (KA04/15/16/22/30) + real IR (KI04/14/16/17/18/21)")
    print(f"{'='*70}")

    s1_sizes = [n_features] + s1_h + [1]
    s2_sizes = [n_features] + s2_h + [1]

    s1_tr_codes = _HEALTHY | _OR_TRAIN_A | _IR_TRAIN_A
    s1_te_codes = _HEALTHY | _OR_REAL    | _IR_REAL
    s2_tr_codes = _OR_TRAIN_A | _IR_TRAIN_A
    s2_te_codes = _OR_REAL    | _IR_REAL

    tr1 = gmask(groups, s1_tr_codes); te1 = gmask(groups, s1_te_codes)
    sc1 = StandardScaler()
    X1_tr = sc1.fit_transform(X[tr1]).astype(np.float32)
    X1_te = sc1.transform(X[te1]).astype(np.float32)

    tr2 = gmask(groups, s2_tr_codes); te2 = gmask(groups, s2_te_codes)
    sc2 = StandardScaler()
    X2_tr = sc2.fit_transform(X[tr2]).astype(np.float32)
    X2_te = sc2.transform(X[te2]).astype(np.float32)

    print(f"\n  Training Stage-1 …  Train: {len(X1_tr):,}  Test: {len(X1_te):,}")
    s1 = train_stage(X1_tr, y_s1[tr1], s1_sizes, 0, 0, epochs)
    r1 = evaluate(s1, X1_te, y_s1[te1], "  Stage-1 results", ["Healthy","Fault"])

    print(f"\n  Training Stage-2 …  Train: {len(X2_tr):,}  Test: {len(X2_te):,}")
    s2 = train_stage(X2_tr, y_s2[tr2], s2_sizes, 0, 1000, epochs)
    r2 = evaluate(s2, X2_te, y_s2[te2], "  Stage-2 results", ["IR-fault","OR-fault"])

    rc = cascaded_eval(s1, s2, X1_te, y_s1[te1], y_s2[te1])
    _save_models(s1, s2, sc1, f"protA_{modality}", out_dir)
    return {"s1": r1, "s2": r2, "cascade": rc}


# ═════════════════════════════════════════════════════════════════════════════
# PROTOCOL B — Real damage 5-fold CV  (our scheme: 1 OR + 1 IR per fold)
# ═════════════════════════════════════════════════════════════════════════════

def run_protocol_B(X, y_s1, y_s2, groups, n_features, s1_h, s2_h,
                   out_dir, epochs=300, modality="vibration"):
    print(f"\n{'='*70}")
    print(f"  PROTOCOL B — Real damage 5-fold CV  [{modality}]")
    print(f"  Scheme : 5 folds, 1 OR + 1 IR bearing held out per fold")
    print(f"  Metric : Stage-1 and Stage-2 balanced accuracy per fold")
    print(f"  OR bearings: {sorted(_OR_REAL_CV)}")
    print(f"  IR bearings: {sorted(_IR_REAL_CV)}")
    print(f"{'='*70}")

    s1_sizes = [n_features] + s1_h + [1]
    or_folds = sorted(_OR_REAL_CV)
    ir_folds = sorted(_IR_REAL_CV)
    s1_baccs, s2_baccs, casc_baccs = [], [], []
    best_bacc, best_s1, best_s2, best_sc = -1.0, None, None, None

    for fold_i, (or_te, ir_te) in enumerate(zip(or_folds, ir_folds)):
        te_fault = {or_te, ir_te}
        tr_fault = (_OR_REAL_CV | _IR_REAL_CV) - te_fault
        tr_codes = _HEALTHY | tr_fault
        te_codes = _HEALTHY | te_fault

        m_tr = gmask(groups, tr_codes); m_te = gmask(groups, te_codes)
        sc   = StandardScaler()
        Xtr  = sc.fit_transform(X[m_tr]).astype(np.float32)
        Xte  = sc.transform(X[m_te]).astype(np.float32)

        print(f"\n  Fold {fold_i+1}/5  test: {sorted(te_fault)}")
        s1 = train_stage(Xtr, y_s1[m_tr], s1_sizes, fold_i, 0, epochs)
        r  = evaluate(s1, Xte, y_s1[m_te],
                      f"  Stage-1 fold {fold_i+1}", ["Healthy","Fault"])
        s1_baccs.append(r["balanced_accuracy"])

        fm_tr = gmask(groups, tr_fault); fm_te = gmask(groups, te_fault)
        s2_sz = [n_features] + s2_h + [1]
        sc2   = StandardScaler()
        X2tr  = sc2.fit_transform(X[fm_tr]).astype(np.float32)
        X2te  = sc2.transform(X[fm_te]).astype(np.float32)
        s2    = train_stage(X2tr, y_s2[fm_tr], s2_sz, fold_i, 1000, epochs)
        r2    = evaluate(s2, X2te, y_s2[fm_te],
                         f"  Stage-2 fold {fold_i+1}", ["IR-fault","OR-fault"])
        s2_baccs.append(r2["balanced_accuracy"])

        # Cascade evaluation for this fold (uses S1 scaler for both stages)
        rc = cascaded_eval(s1, s2, Xte, y_s1[m_te], y_s2[m_te],
                           f"(fold {fold_i+1})")
        casc_baccs.append(rc["balanced_accuracy"])

        # Save every fold individually (tag: protB_{modality}_fold{N})
        # sc2 is the Stage-2 scaler — saved so inference can use the correct scaler
        _save_models(s1, s2, sc,  f"protB_{modality}_fold{fold_i+1}", out_dir,
                     sc2=sc2, te_bearings=sorted(te_fault))

        if r["balanced_accuracy"] > best_bacc:
            best_bacc = r["balanced_accuracy"]
            best_s1, best_s2, best_sc = s1, s2, sc

    print(f"\n  ── Protocol B Summary [{modality}] ──")
    print(f"  Stage-1  mean={np.mean(s1_baccs):.4f}  std={np.std(s1_baccs):.4f}")
    print(f"  Stage-2  mean={np.mean(s2_baccs):.4f}  std={np.std(s2_baccs):.4f}")
    print(f"  Cascade  mean={np.mean(casc_baccs):.4f}  std={np.std(casc_baccs):.4f}")
    # Also save best fold under the original tag for backward compatibility
    if best_s1 is not None:
        _save_models(best_s1, best_s2, best_sc, f"protB_{modality}", out_dir)
    return {"s1_baccs": s1_baccs, "s2_baccs": s2_baccs, "casc_baccs": casc_baccs}


# ═════════════════════════════════════════════════════════════════════════════
# PROTOCOL B_PAPER — Lessmeier et al. (2016) faithful leave-2-out CV
#
# Matches Table 10 of the paper exactly:
#   • Bearing pool  : 5 healthy (K001-K005), 5 OR (KA04/15/16/22/30),
#                     5 IR (KI04/14/16/18/21)
#   • CV scheme     : leave-2-out per class → C(5,2) = 10 combinations
#                     each combo: 3 train + 2 test per class (9 train, 6 test)
#   • Metric        : 3-class cascaded accuracy (matching paper Table 11)
#   • Model saved   : best combo by cascaded accuracy → protBpaper_{modality}
# ═════════════════════════════════════════════════════════════════════════════

def run_protocol_B_paper(X, y_s1, y_s2, groups, n_features, s1_h, s2_h,
                         out_dir, epochs=300, modality="vibration"):
    print(f"\n{'='*70}")
    print(f"  PROTOCOL B_PAPER — Lessmeier et al. (2016) leave-2-out CV  [{modality}]")
    print(f"  Scheme : C(5,2)=10 combinations, 3-train/2-test per class (Table 10)")
    print(f"  Metric : 3-class cascaded accuracy (matching paper Table 11)")
    print(f"  Healthy : {sorted(_HEALTHY_B_PAPER)}")
    print(f"  OR      : {sorted(_OR_B_PAPER)}")
    print(f"  IR      : {sorted(_IR_B_PAPER)}")
    print(f"{'='*70}")

    s1_sizes = [n_features] + s1_h + [1]
    s2_sizes = [n_features] + s2_h + [1]

    healthy_list = sorted(_HEALTHY_B_PAPER)
    or_list      = sorted(_OR_B_PAPER)
    ir_list      = sorted(_IR_B_PAPER)

    combos = list(combinations(range(5), 2))

    combo_results = []
    best_cacc, best_s1, best_s2, best_sc = -1.0, None, None, None

    for combo_i, (idx_a, idx_b) in enumerate(combos):
        h_te = {healthy_list[idx_a], healthy_list[idx_b]}
        o_te = {or_list[idx_a],      or_list[idx_b]}
        i_te = {ir_list[idx_a],      ir_list[idx_b]}
        h_tr = set(healthy_list) - h_te
        o_tr = set(or_list)      - o_te
        i_tr = set(ir_list)      - i_te

        tr_codes = h_tr | o_tr | i_tr
        te_codes = h_te | o_te | i_te

        print(f"\n  ── Combo {combo_i+1}/10 ──")
        print(f"     Train  H:{sorted(h_tr)}  OR:{sorted(o_tr)}  IR:{sorted(i_tr)}")
        print(f"     Test   H:{sorted(h_te)}  OR:{sorted(o_te)}  IR:{sorted(i_te)}")

        m_tr = gmask(groups, tr_codes)
        m_te = gmask(groups, te_codes)

        sc  = StandardScaler()
        Xtr = sc.fit_transform(X[m_tr]).astype(np.float32)
        Xte = sc.transform(X[m_te]).astype(np.float32)

        s1 = train_stage(Xtr, y_s1[m_tr], s1_sizes, combo_i, 0, epochs)
        r1 = evaluate(s1, Xte, y_s1[m_te],
                      f"  Stage-1 combo {combo_i+1}", ["Healthy", "Fault"])

        fault_tr_codes = o_tr | i_tr
        fault_te_codes = o_te | i_te
        fm_tr = gmask(groups, fault_tr_codes)
        fm_te = gmask(groups, fault_te_codes)

        sc2  = StandardScaler()
        X2tr = sc2.fit_transform(X[fm_tr]).astype(np.float32)
        X2te = sc2.transform(X[fm_te]).astype(np.float32)

        s2 = train_stage(X2tr, y_s2[fm_tr], s2_sizes, combo_i, 1000, epochs)
        r2 = evaluate(s2, X2te, y_s2[fm_te],
                      f"  Stage-2 combo {combo_i+1}", ["IR-fault", "OR-fault"])

        rc = cascaded_eval(s1, s2, Xte, y_s1[m_te], y_s2[m_te],
                           f"(combo {combo_i+1})")

        combo_results.append({
            "s1_bacc":   r1["balanced_accuracy"],
            "s2_bacc":   r2["balanced_accuracy"],
            "casc_acc":  rc["accuracy"],
            "casc_bacc": rc["balanced_accuracy"],
        })

        # Save every combo individually (tag: protBpaper_{modality}_combo{N})
        _save_models(s1, s2, sc, f"protBpaper_{modality}_combo{combo_i+1}", out_dir,
                     sc2=sc2, te_bearings=sorted(h_te | o_te | i_te))

        if rc["accuracy"] > best_cacc:
            best_cacc = rc["accuracy"]
            best_s1, best_s2, best_sc = s1, s2, sc

    s1v  = [r["s1_bacc"]   for r in combo_results]
    s2v  = [r["s2_bacc"]   for r in combo_results]
    cav  = [r["casc_acc"]  for r in combo_results]
    cbv  = [r["casc_bacc"] for r in combo_results]

    print(f"\n{'='*70}")
    print(f"  PROTOCOL B_PAPER — SUMMARY [{modality}]")
    print(f"{'='*70}")
    print(f"  {'Combo':>6}  {'S1 Bal.Acc':>12}  {'S2 Bal.Acc':>12}  "
          f"{'Casc.Acc':>10}  {'Casc.BAcc':>10}")
    print(f"  {'─'*60}")
    for i, r in enumerate(combo_results):
        print(f"  {i+1:>6}  {r['s1_bacc']:>12.4f}  {r['s2_bacc']:>12.4f}  "
              f"{r['casc_acc']:>10.4f}  {r['casc_bacc']:>10.4f}")
    print(f"  {'─'*60}")
    print(f"  {'Mean':>6}  {np.mean(s1v):>12.4f}  {np.mean(s2v):>12.4f}  "
          f"{np.mean(cav):>10.4f}  {np.mean(cbv):>10.4f}")
    print(f"  {'Std':>6}  {np.std(s1v):>12.4f}  {np.std(s2v):>12.4f}  "
          f"{np.std(cav):>10.4f}  {np.std(cbv):>10.4f}")
    print(f"{'='*70}")
    print(f"  Paper benchmark (Table 11): Vibration 98.3% | MCS 93.3%  "
          f"(3-class cascaded accuracy)")

    if best_s1 is not None:
        _save_models(best_s1, best_s2, best_sc, f"protBpaper_{modality}", out_dir)

    return {
        "combo_results": combo_results,
        "s1_baccs":      s1v,
        "s2_baccs":      s2v,
        "casc_accs":     cav,
        "casc_baccs":    cbv,
    }


# ═════════════════════════════════════════════════════════════════════════════
# OUTPUT HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _save_models(s1, s2, scaler, tag, out_dir, sc2=None, te_bearings=None):
    """Save model weights, scaler(s), and optional metadata.

    sc2          : Stage-2 StandardScaler (fitted on fault-only training windows).
                   If provided, saved as scaler2_mean.npy / scaler2_std.npy so that
                   inference can use the correct scaler for each stage.
    te_bearings  : list of test bearing codes for this fold/combo, written to
                   test_bearings.txt so the inference script knows exactly which
                   bearings to evaluate this model on.
    """
    model_dir = out_dir / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    for i, (W, b) in enumerate(zip(s1.weights, s1.biases)):
        np.save(model_dir / f"s1_W{i}.npy", W)
        np.save(model_dir / f"s1_b{i}.npy", b)
    if s2 is not None:
        for i, (W, b) in enumerate(zip(s2.weights, s2.biases)):
            np.save(model_dir / f"s2_W{i}.npy", W)
            np.save(model_dir / f"s2_b{i}.npy", b)
    # Stage-1 scaler (always saved)
    np.save(model_dir / "scaler_mean.npy", scaler.mean_)
    np.save(model_dir / "scaler_std.npy",  scaler.scale_)
    # Stage-2 scaler (saved when provided — fault-only distribution)
    if sc2 is not None:
        np.save(model_dir / "scaler2_mean.npy", sc2.mean_)
        np.save(model_dir / "scaler2_std.npy",  sc2.scale_)
    # Test bearing list (saved when provided — for accurate inference)
    if te_bearings is not None:
        with open(model_dir / "test_bearings.txt", "w") as f:
            f.write("\n".join(str(b) for b in te_bearings))
    print(f"\n  Model saved to: {model_dir.resolve()}")


def _model_info(n_features, s1_h, s2_h, modality):
    s1_sizes = [n_features] + s1_h + [1]
    s2_sizes = [n_features] + s2_h + [1]
    p1 = sum(s1_sizes[i]*s1_sizes[i+1] + s1_sizes[i+1] for i in range(len(s1_sizes)-1))
    p2 = sum(s2_sizes[i]*s2_sizes[i+1] + s2_sizes[i+1] for i in range(len(s2_sizes)-1))
    total = p1 + p2
    print(f"\n  Modality          : {modality}")
    print(f"  Stage-1 arch      : {s1_sizes}  ({p1:,} params)")
    print(f"  Stage-2 arch      : {s2_sizes}  ({p2:,} params)")
    print(f"  Total parameters  : {total:,}")
    print(f"  Size (float32)    : {total*4/1024:.2f} KB")
    print(f"  Size (int8)       : {total/1024:.2f} KB")


# ═════════════════════════════════════════════════════════════════════════════
# PAPER COMPARISON TABLE
# ═════════════════════════════════════════════════════════════════════════════

def print_paper_comparison(results: dict):
    print("\n")
    print("╔════════════════════════════════════════════════════════════════════════════════╗")
    print("║                COMPARISON vs. Lessmeier et al. (2016)                        ║")
    print("╠════════════════════════════════════════════════════════════════════════════════╣")
    print("║  Protocol A — Artificial → Real  (3-class cascaded accuracy)                 ║")
    print("╠════════════╦══════════════╦════════════════╦══════════════════════════════╣   ║")
    print("║  Modality  ║ Our MLP (%)  ║ Paper best (%) ║ Paper algorithm              ║   ║")
    print("╠════════════╬══════════════╬════════════════╬══════════════════════════════╣   ║")
    for mod in ["vibration", "mcs", "both"]:
        key = (mod, "A")
        if key in results:
            our = results[key].get("cascade", {}).get("accuracy", float("nan")) * 100
            our_str = f"{our:.1f}" if not np.isnan(our) else " N/A "
        else:
            our_str = " N/A "
        if mod in PAPER_BENCHMARKS["A"]:
            paper_acc  = PAPER_BENCHMARKS["A"][mod]["accuracy"]
            paper_algo = PAPER_BENCHMARKS["A"][mod]["best_algo"]
            paper_str  = f"{paper_acc:.1f}"
        elif mod == "both":
            paper_str = "  N/A "; paper_algo = "(not in paper)"
        else:
            paper_str = "  N/A "; paper_algo = ""
        print(f"║  {mod:<10}║  {our_str:>10}  ║  {paper_str:>12}  ║ {paper_algo:<28} ║   ║")

    print("╠════════════╩══════════════╩════════════════╩══════════════════════════════╣   ║")
    print("║  Protocol B — Our 5-fold CV  (Stage-1 mean balanced accuracy)             ║   ║")
    print("║  [5 folds, 1 OR + 1 IR held out per fold, all healthy in train+test]      ║   ║")
    print("╠════════════╦══════════════╦════════════════╦══════════════════════════════╣   ║")
    print("║  Modality  ║ Our MLP (%)  ║ Paper best (%) ║ Paper algorithm              ║   ║")
    print("╠════════════╬══════════════╬════════════════╬══════════════════════════════╣   ║")
    for mod in ["vibration", "mcs", "both"]:
        key = (mod, "B")
        if key in results:
            s1_baccs = results[key].get("s1_baccs", [])
            our = np.mean(s1_baccs) * 100 if s1_baccs else float("nan")
            our_str = f"{our:.1f}" if not np.isnan(our) else " N/A "
        else:
            our_str = " N/A "
        if mod in PAPER_BENCHMARKS["B"]:
            paper_acc  = PAPER_BENCHMARKS["B"][mod]["accuracy"]
            paper_algo = PAPER_BENCHMARKS["B"][mod]["best_algo"]
            paper_str  = f"{paper_acc:.1f}"
        elif mod == "both":
            paper_str = "  N/A "; paper_algo = "(not in paper)"
        else:
            paper_str = "  N/A "; paper_algo = ""
        print(f"║  {mod:<10}║  {our_str:>10}  ║  {paper_str:>12}  ║ {paper_algo:<28} ║   ║")

    print("╠════════════╩══════════════╩════════════════╩══════════════════════════════╣   ║")
    print("║  Protocol B_paper — Paper leave-2-out CV  (mean 3-class cascaded acc.)    ║   ║")
    print("║  [C(5,2)=10 combos, 3-train/2-test per class, Table 10 bearing pool]      ║   ║")
    print("╠════════════╦══════════════╦════════════════╦══════════════════════════════╣   ║")
    print("║  Modality  ║ Our MLP (%)  ║ Paper best (%) ║ Paper algorithm              ║   ║")
    print("╠════════════╬══════════════╬════════════════╬══════════════════════════════╣   ║")
    for mod in ["vibration", "mcs", "both"]:
        key = (mod, "B_paper")
        if key in results:
            cav = results[key].get("casc_accs", [])
            our = np.mean(cav) * 100 if cav else float("nan")
            our_str = f"{our:.1f}" if not np.isnan(our) else " N/A "
        else:
            our_str = " N/A "
        if mod in PAPER_BENCHMARKS["B_paper"]:
            paper_acc  = PAPER_BENCHMARKS["B_paper"][mod]["accuracy"]
            paper_algo = PAPER_BENCHMARKS["B_paper"][mod]["best_algo"]
            paper_str  = f"{paper_acc:.1f}"
        elif mod == "both":
            paper_str = "  N/A "; paper_algo = "(not in paper)"
        else:
            paper_str = "  N/A "; paper_algo = ""
        print(f"║  {mod:<10}║  {our_str:>10}  ║  {paper_str:>12}  ║ {paper_algo:<28} ║   ║")

    print("╠════════════╩══════════════╩════════════════╩══════════════════════════════╣   ║")
    print("║  Notes:                                                                   ║   ║")
    print("║  • Paper uses hand-selected features + multiple classical ML algorithms   ║   ║")
    print("║  • Protocol A: paper evaluates on setting N15_M07_F10 only; ours all 4   ║   ║")
    print("║  • Protocol B_paper metric is 3-class cascaded acc. (directly comparable) ║   ║")
    print("║  • 'both' modality (vib+MCS) has no direct paper equivalent              ║   ║")
    print("╚════════════════════════════════════════════════════════════════════════════════╝")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    # ── configuration — edit these if needed ──────────────────────────────────
    MODALITIES = ["vibration", "mcs", "both"]
    PROTOCOLS  = ["A", "B"]
    OUT_DIR    = "outputs/trained_models"
    EPOCHS     = 300
    # ──────────────────────────────────────────────────────────────────────────

    out_dir = ROOT / OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_h, s2_h = S1_HIDDEN, S2_HIDDEN

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = out_dir / f"training_results_{timestamp}.txt"
    tee       = _Tee(log_path)
    print(f"  Logging to: {log_path.resolve()}\n")

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Paderborn Two-Stage MLP — Multi-Modality Training          ║")
    print(f"║  Modalities : {', '.join(MODALITIES):<49}║")
    print(f"║  Protocols  : {', '.join(PROTOCOLS):<49}║")
    print(f"║  Model      : {'base32':<49}║")
    print(f"║  Epochs     : {EPOCHS:<49}║")
    print("╚══════════════════════════════════════════════════════════════╝")

    all_results = {}

    for modality in MODALITIES:
        data_dir = ROOT / DATA_DIRS[modality]

        if not data_dir.exists():
            print(f"\n  [SKIP] {modality}: data directory not found: {data_dir}")
            print(f"         Run: python scripts/04_build_paderborn_arrays_multi.py")
            continue

        n_features = N_FEATURES_MAP[modality]
        _model_info(n_features, s1_h, s2_h, modality)

        try:
            X, y_s1, y_s2, groups = load_data(data_dir, n_features)
        except ValueError as e:
            print(f"\n  [SKIP] {modality}: {e}")
            continue

        if "A" in PROTOCOLS:
            r = run_protocol_A(X, y_s1, y_s2, groups, n_features,
                               s1_h, s2_h, out_dir, EPOCHS, modality)
            all_results[(modality, "A")] = r

        if "B" in PROTOCOLS:
            r = run_protocol_B(X, y_s1, y_s2, groups, n_features,
                               s1_h, s2_h, out_dir, EPOCHS, modality)
            all_results[(modality, "B")] = r

        if "B_paper" in PROTOCOLS:
            r = run_protocol_B_paper(X, y_s1, y_s2, groups, n_features,
                                     s1_h, s2_h, out_dir, EPOCHS, modality)
            all_results[(modality, "B_paper")] = r

    if all_results:
        print_paper_comparison(all_results)

    print(f"\n  Outputs saved to: {out_dir.resolve()}")
    print(f"  Results log    : {log_path.resolve()}")
    print("\n  Done ✓")
    tee.close()


if __name__ == "__main__":
    main()