# export_paderborn_all_folds.py
"""
Export ALL 5 Protocol B Folds into a Single Set of C Headers
=============================================================
Produces three header files containing all five folds' weights,
scalers, and cascade test vectors. The MCU firmware loops over
all five folds, runs each model on its held-out test vectors,
and reports per-fold and mean balanced accuracy -- exactly
replicating the Python quantisation study evaluation.

Outputs (written to OUT_DIR):
  all_folds_models.h          -- int8 weights + scales, all 5 folds
  all_folds_scalers.h         -- scaler mean/std + isolated test vectors
  all_folds_cascade_vectors.h -- matched S1+S2 cascade vectors

Naming convention:
  S1_W1_F1[], S1_W1_F2[], ...  Stage 1 Layer 1 weights, fold 1/2/...
  S1_W1_SCALE_F1, ...          Scale factors per fold
  S1_TEST_X_F1[][], ...        Test feature vectors per fold

Architecture (same for all folds):
  Stage 1: 53 -> 64 -> 32 -> 1   (Healthy vs Fault, sigmoid)
  Stage 2: 53 -> 64 -> 32 -> 1   (IR vs OR, sigmoid)

Quantisation: symmetric per-tensor int8, W transposed to (out, in).
"""

import numpy as np
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score

# ---- Paths -----------------------------------------------------------------
MODELS_DIR = Path(r"S:\IOT\Report_Code\paderborn_project\outputs\trained_models")
DATA_DIR   = Path(r"S:\IOT\Report_Code\paderborn_project\outputs\paderborn_arrays_vib_wv")
OUT_DIR    = Path(r"S:\IOT\Report_Code\paderborn_project\outputs\hw_export")
OUT_DIR.mkdir(exist_ok=True, parents=True)

# ---- Architecture ----------------------------------------------------------
NUM_FEATURES = 53
S1_SIZES = [53, 64, 32, 1]
S2_SIZES = [53, 64, 32, 1]
N_LAYERS = 3   # both stages have 3 weight matrices

# ---- Fold assignments (matches train_model_multi.py) -----------------------
FOLD_BEARINGS = [
    (1, "KA04", "KI04"),
    (2, "KA15", "KI14"),
    (3, "KA16", "KI16"),
    (4, "KA22", "KI18"),
    (5, "KA30", "KI21"),
]

# ---- Test set sizes --------------------------------------------------------
SEED         = 42
N_TEST_S1    = 200   # 100 Healthy + 100 Fault  per fold
N_TEST_S2    = 200   # 100 IR + 100 OR          per fold
N_CAS        = 300   # 100 Healthy + 100 IR + 100 OR  per fold

# ---- Bearing sets (matches train_model_multi.py) ---------------------------
_HEALTHY    = {"K001","K002","K003","K004","K005","K006"}
_OR_REAL_CV = {"KA04","KA15","KA16","KA22","KA30"}
_IR_REAL_CV = {"KI04","KI14","KI16","KI18","KI21"}

LABEL_HEALTHY = 0
LABEL_FAULT   = 1
LABEL_IR      = 0
LABEL_OR      = 1


# =============================================================================
# QUANTISATION
# =============================================================================

def per_tensor_int8_quant(x: np.ndarray):
    maxv  = float(np.max(np.abs(x))) + 1e-12
    scale = maxv / 127.0
    q     = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


# =============================================================================
# PTQ-INT8 FORWARD PASS (Python equivalent of C kernel, for sanity check)
# =============================================================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def ptq_forward(X, q_layers):
    """q_layers: list of (qW (out,in), sW, qb, sb)"""
    h = X.astype(np.float32)
    for k, (qW, sW, qb, sb) in enumerate(q_layers):
        W_deq = qW.astype(np.float32) * sW   # (out, in)
        h     = h @ W_deq.T + qb.astype(np.float32) * sb
        if k < len(q_layers) - 1:
            h = np.maximum(h, 0.0)
    return (sigmoid(h[:, 0]) >= 0.5).astype(np.int32)


# =============================================================================
# C ARRAY WRITERS
# =============================================================================

def write_int8_array(f, name: str, arr: np.ndarray, per_line: int = 16):
    flat = arr.reshape(-1)
    f.write(f"static const int8_t {name}[{len(flat)}] = {{\n  ")
    for i, v in enumerate(flat):
        f.write(f"{int(v)}")
        if i < len(flat) - 1:
            f.write(",")
            if (i + 1) % per_line == 0:
                f.write("\n  ")
            else:
                f.write(" ")
    f.write("\n};\n\n")


def write_float_array_1d(f, name: str, arr: np.ndarray, per_line: int = 8):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    f.write(f"static const float {name}[{len(arr)}] = {{\n  ")
    for i, v in enumerate(arr):
        f.write(f"{float(v):.9f}f")
        if i < len(arr) - 1:
            f.write(",")
            if (i + 1) % per_line == 0:
                f.write("\n  ")
            else:
                f.write(" ")
    f.write("\n};\n\n")


def write_float_array_2d(f, name: str, arr: np.ndarray, cols: int):
    f.write(f"static const float {name}[][{cols}] = {{\n")
    for i, row in enumerate(arr):
        f.write("  {" + ", ".join(f"{float(v):.7f}f" for v in row) + "}")
        f.write(",\n" if i < len(arr) - 1 else "\n")
    f.write("};\n\n")


def write_int8_labels(f, name: str, arr: np.ndarray):
    f.write(f"static const int8_t {name}[{len(arr)}] = {{")
    f.write(", ".join(str(int(v)) for v in arr))
    f.write("};\n\n")


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data():
    X      = np.load(DATA_DIR / "X_paderborn.npy").astype(np.float32)
    y_raw  = np.load(DATA_DIR / "y_paderborn.npy")
    groups = np.load(DATA_DIR / "groups_paderborn.npy", allow_pickle=True)
    y_s1   = np.where(y_raw == 0, LABEL_HEALTHY, LABEL_FAULT).astype(np.int32)
    y_s2   = np.full(len(y_raw), -1, dtype=np.int32)
    y_s2[y_raw == 1] = LABEL_IR
    y_s2[y_raw == 2] = LABEL_OR
    return X, y_s1, y_s2, groups


def gmask(groups, codes):
    return np.array([g in codes for g in groups])


def load_weights(model_dir: Path, prefix: str):
    layers, i = [], 0
    while (model_dir / f"{prefix}_W{i}.npy").exists():
        W = np.load(model_dir / f"{prefix}_W{i}.npy").astype(np.float32)
        b = np.load(model_dir / f"{prefix}_b{i}.npy").astype(np.float32)
        layers.append((W, b))
        i += 1
    if not layers:
        raise FileNotFoundError(f"No weights for '{prefix}' in {model_dir}")
    return layers


def load_scalers(model_dir: Path):
    s1_mean = np.load(model_dir / "scaler_mean.npy").astype(np.float32)
    s1_std  = np.load(model_dir / "scaler_std.npy").astype(np.float32)
    sc2_path = model_dir / "scaler2_mean.npy"
    if sc2_path.exists():
        s2_mean = np.load(sc2_path).astype(np.float32)
        s2_std  = np.load(model_dir / "scaler2_std.npy").astype(np.float32)
    else:
        s2_mean, s2_std = s1_mean.copy(), s1_std.copy()
    return s1_mean, s1_std, s2_mean, s2_std


# =============================================================================
# BUILD TEST SETS FOR ONE FOLD
# =============================================================================

def build_fold_test_sets(fold_i, or_te, ir_te,
                         X, y_s1, y_s2, groups,
                         s1_mean, s1_std, s2_mean, s2_std):
    """
    Build the three test sets for one fold, scaled with the fold's scalers.
    Returns:
      X1_test, y1_test   -- Stage 1 isolated  (200 samples)
      X2_test, y2_test   -- Stage 2 isolated  (200 samples)
      Xc_s1, Xc_s2, yc  -- Cascade vectors    (300 samples)
    """
    te_fault  = {or_te, ir_te}
    te_s1_all = gmask(groups, _HEALTHY | te_fault)
    te_s2_all = gmask(groups, te_fault)

    s1_std_safe = np.where(s1_std < 1e-12, 1.0, s1_std)
    s2_std_safe = np.where(s2_std < 1e-12, 1.0, s2_std)

    X1_pool = ((X[te_s1_all] - s1_mean) / s1_std_safe).astype(np.float32)
    y1_pool = y_s1[te_s1_all]
    X2_pool = ((X[te_s2_all] - s2_mean) / s2_std_safe).astype(np.float32)
    y2_pool = y_s2[te_s2_all]

    X_raw_pool = X[te_s1_all]
    y1_full    = y_s1[te_s1_all]
    y2_full    = y_s2[te_s1_all]

    rng = np.random.default_rng(SEED + fold_i)

    # Stage 1 isolated: 100 Healthy + 100 Fault
    n_pc1  = N_TEST_S1 // 2
    idx_h  = rng.choice(np.where(y1_pool == LABEL_HEALTHY)[0],
                        size=min(n_pc1, int(np.sum(y1_pool==LABEL_HEALTHY))), replace=False)
    idx_f  = rng.choice(np.where(y1_pool == LABEL_FAULT)[0],
                        size=min(n_pc1, int(np.sum(y1_pool==LABEL_FAULT))),   replace=False)
    sel1   = np.concatenate([idx_h, idx_f])
    rng.shuffle(sel1)
    X1_test, y1_test = X1_pool[sel1], y1_pool[sel1]

    # Stage 2 isolated: 100 IR + 100 OR
    n_pc2  = N_TEST_S2 // 2
    idx_ir = rng.choice(np.where(y2_pool == LABEL_IR)[0],
                        size=min(n_pc2, int(np.sum(y2_pool==LABEL_IR))), replace=False)
    idx_or = rng.choice(np.where(y2_pool == LABEL_OR)[0],
                        size=min(n_pc2, int(np.sum(y2_pool==LABEL_OR))), replace=False)
    sel2   = np.concatenate([idx_ir, idx_or])
    rng.shuffle(sel2)
    X2_test, y2_test = X2_pool[sel2], y2_pool[sel2]

    # Cascade: 100 Healthy + 100 IR + 100 OR
    rng_c = np.random.default_rng(SEED + fold_i + 100)
    n_h   = N_CAS // 3
    n_f   = N_CAS // 3
    idx_hc  = rng_c.choice(np.where(y1_full==LABEL_HEALTHY)[0],
                           size=min(n_h, int(np.sum(y1_full==LABEL_HEALTHY))), replace=False)
    idx_irc = rng_c.choice(np.where(y2_full==LABEL_IR)[0],
                           size=min(n_f, int(np.sum(y2_full==LABEL_IR))),      replace=False)
    idx_orc = rng_c.choice(np.where(y2_full==LABEL_OR)[0],
                           size=min(n_f, int(np.sum(y2_full==LABEL_OR))),      replace=False)

    X_cas_raw = np.concatenate([X_raw_pool[idx_hc],
                                 X_raw_pool[idx_irc],
                                 X_raw_pool[idx_orc]], axis=0)
    y_cas = np.concatenate([
        np.zeros(len(idx_hc),  dtype=np.int8),
        np.ones(len(idx_irc),  dtype=np.int8),
        np.full(len(idx_orc), 2, dtype=np.int8),
    ])
    perm = rng_c.permutation(len(y_cas))
    X_cas_raw, y_cas = X_cas_raw[perm], y_cas[perm]

    Xc_s1 = ((X_cas_raw - s1_mean) / s1_std_safe).astype(np.float32)
    Xc_s2 = ((X_cas_raw - s2_mean) / s2_std_safe).astype(np.float32)
    Xc_s2[y_cas == 0] = 0.0   # zero S2 vectors for Healthy windows

    return X1_test, y1_test, X2_test, y2_test, Xc_s1, Xc_s2, y_cas


# =============================================================================
# MAIN EXPORT
# =============================================================================

def main():
    print("\n" + "="*60)
    print("  PADERBORN ALL-FOLDS EXPORT (PTQ-int8, Protocol B)")
    print("="*60)

    X, y_s1, y_s2, groups = load_data()
    print(f"  Data: X{X.shape}")

    # ---- Collect per-fold data ---------------------------------------------
    all_q_s1, all_q_s2     = [], []
    all_s1_mean, all_s1_std = [], []
    all_s2_mean, all_s2_std = [], []
    all_X1, all_y1          = [], []
    all_X2, all_y2          = [], []
    all_Xc_s1, all_Xc_s2   = [], []
    all_yc                  = []

    print()
    for fold_i, or_te, ir_te in FOLD_BEARINGS:
        model_dir = MODELS_DIR / f"protB_vibration_fold{fold_i}"
        if not model_dir.exists():
            raise FileNotFoundError(f"Model dir not found: {model_dir}\n"
                                    "Run train_model_multi.py first.")

        print(f"  Fold {fold_i}  OR={or_te}  IR={ir_te}")

        # Load and quantise weights
        raw_s1 = load_weights(model_dir, "s1")
        raw_s2 = load_weights(model_dir, "s2")

        q_s1, q_s2 = [], []
        for W, b in raw_s1:
            qW, sW = per_tensor_int8_quant(W.T)   # transpose (in,out)->(out,in)
            qb, sb = per_tensor_int8_quant(b)
            q_s1.append((qW, sW, qb, sb))
        for W, b in raw_s2:
            qW, sW = per_tensor_int8_quant(W.T)
            qb, sb = per_tensor_int8_quant(b)
            q_s2.append((qW, sW, qb, sb))

        # Load scalers
        s1_mean, s1_std, s2_mean, s2_std = load_scalers(model_dir)

        # Build test sets
        X1, y1, X2, y2, Xcs1, Xcs2, yc = build_fold_test_sets(
            fold_i, or_te, ir_te, X, y_s1, y_s2, groups,
            s1_mean, s1_std, s2_mean, s2_std)

        # Python PTQ sanity check
        s1_pred = ptq_forward(X1, q_s1)
        s2_pred = ptq_forward(X2, q_s2)
        s1_bacc = balanced_accuracy_score(y1, s1_pred)
        s2_bacc = balanced_accuracy_score(y2, s2_pred)
        print(f"    Python PTQ BAcc: S1={s1_bacc:.4f}  S2={s2_bacc:.4f}")

        all_q_s1.append(q_s1);  all_q_s2.append(q_s2)
        all_s1_mean.append(s1_mean); all_s1_std.append(s1_std)
        all_s2_mean.append(s2_mean); all_s2_std.append(s2_std)
        all_X1.append(X1); all_y1.append(y1)
        all_X2.append(X2); all_y2.append(y2)
        all_Xc_s1.append(Xcs1); all_Xc_s2.append(Xcs2); all_yc.append(yc)

    n_folds = len(FOLD_BEARINGS)

    # =========================================================================
    # WRITE all_folds_models.h
    # =========================================================================
    out_models = OUT_DIR / "all_folds_models.h"
    print(f"\n  Writing {out_models.name} ...")
    with open(out_models, "w") as f:
        f.write("#ifndef ALL_FOLDS_MODELS_H\n#define ALL_FOLDS_MODELS_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write("/*\n"
                " * Paderborn Two-Stage MLP -- All 5 Protocol B Folds\n"
                " * Architecture: 53->64->32->1 (both stages)\n"
                " * W stored as (out, in) -- transposed from Python (in, out)\n"
                " * Quantisation: int8 per-tensor symmetric\n"
                " */\n\n")
        f.write(f"#define N_FOLDS      {n_folds}\n")
        f.write(f"#define NUM_FEATURES {NUM_FEATURES}\n\n")
        f.write("/* Architecture size macros (same for all folds) */\n")
        for stage, sizes in [(1, S1_SIZES), (2, S2_SIZES)]:
            names = ([f"S{stage}_IN"] +
                     [f"S{stage}_H{j+1}" for j in range(N_LAYERS-1)] +
                     [f"S{stage}_OUT"])
            for name, val in zip(names, sizes):
                f.write(f"#define {name:12s} {val}\n")
        f.write("\n")

        # Scale macros and weight arrays per fold
        for fi, (fold_i, or_te, ir_te) in enumerate(FOLD_BEARINGS):
            f.write(f"/* ---- Fold {fold_i}: OR={or_te}  IR={ir_te} ---- */\n")
            for stage, q_list in [(1, all_q_s1[fi]), (2, all_q_s2[fi])]:
                for k, (qW, sW, qb, sb) in enumerate(q_list):
                    f.write(f"#define S{stage}_W{k+1}_SCALE_F{fold_i} {sW:.9f}f\n")
                    f.write(f"#define S{stage}_B{k+1}_SCALE_F{fold_i} {sb:.9f}f\n")
            f.write("\n")
            for stage, q_list, sizes in [(1, all_q_s1[fi], S1_SIZES),
                                         (2, all_q_s2[fi], S2_SIZES)]:
                for k, (qW, sW, qb, sb) in enumerate(q_list):
                    in_d, out_d = sizes[k], sizes[k+1]
                    f.write(f"// S{stage} L{k+1} fold {fold_i}: {in_d}->{out_d} "
                            f"(stored {out_d}x{in_d})\n")
                    write_int8_array(f, f"S{stage}_W{k+1}_F{fold_i}", qW)
                    write_int8_array(f, f"S{stage}_B{k+1}_F{fold_i}", qb)
            f.write("\n")

        # Pointer arrays so C can index by fold index
        for stage in (1, 2):
            for k in range(N_LAYERS):
                f.write(f"static const int8_t * const S{stage}_W{k+1}[N_FOLDS] = {{\n")
                f.write("  " + ", ".join(f"S{stage}_W{k+1}_F{fi+1}"
                                         for fi in range(n_folds)) + "\n};\n")
                f.write(f"static const int8_t * const S{stage}_B{k+1}[N_FOLDS] = {{\n")
                f.write("  " + ", ".join(f"S{stage}_B{k+1}_F{fi+1}"
                                         for fi in range(n_folds)) + "\n};\n\n")

        # Scale factor arrays indexed by fold
        for stage in (1, 2):
            for k in range(N_LAYERS):
                f.write(f"static const float S{stage}_W{k+1}_SCALE[N_FOLDS] = {{"
                        + ", ".join(f"S{stage}_W{k+1}_SCALE_F{fi+1}"
                                    for fi in range(n_folds)) + "};\n")
                f.write(f"static const float S{stage}_B{k+1}_SCALE[N_FOLDS] = {{"
                        + ", ".join(f"S{stage}_B{k+1}_SCALE_F{fi+1}"
                                    for fi in range(n_folds)) + "};\n")
            f.write("\n")

        f.write("#endif /* ALL_FOLDS_MODELS_H */\n")
    print(f"    ✅ {out_models.stat().st_size:,} bytes")

    # =========================================================================
    # WRITE all_folds_scalers.h
    # =========================================================================
    out_scalers = OUT_DIR / "all_folds_scalers.h"
    print(f"  Writing {out_scalers.name} ...")
    with open(out_scalers, "w") as f:
        f.write("#ifndef ALL_FOLDS_SCALERS_H\n#define ALL_FOLDS_SCALERS_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write("/* Scaler arrays and isolated test vectors for all 5 folds */\n\n")
        f.write(f"#define S1_NUM_TEST {N_TEST_S1}\n")
        f.write(f"#define S2_NUM_TEST {N_TEST_S2}\n\n")

        for fi, (fold_i, or_te, ir_te) in enumerate(FOLD_BEARINGS):
            f.write(f"/* Fold {fold_i}: OR={or_te}  IR={ir_te} */\n")
            write_float_array_1d(f, f"S1_MEAN_F{fold_i}", all_s1_mean[fi])
            write_float_array_1d(f, f"S1_STD_F{fold_i}",  all_s1_std[fi])
            write_float_array_1d(f, f"S2_MEAN_F{fold_i}", all_s2_mean[fi])
            write_float_array_1d(f, f"S2_STD_F{fold_i}",  all_s2_std[fi])
            write_float_array_2d(f, f"S1_TEST_X_F{fold_i}", all_X1[fi], NUM_FEATURES)
            write_int8_labels(f,    f"S1_TEST_Y_F{fold_i}", all_y1[fi])
            write_float_array_2d(f, f"S2_TEST_X_F{fold_i}", all_X2[fi], NUM_FEATURES)
            write_int8_labels(f,    f"S2_TEST_Y_F{fold_i}", all_y2[fi])

        # Pointer arrays indexed by fold
        for tag, n in [("S1_MEAN", NUM_FEATURES), ("S1_STD",  NUM_FEATURES),
                       ("S2_MEAN", NUM_FEATURES), ("S2_STD",  NUM_FEATURES)]:
            f.write(f"static const float * const {tag}[N_FOLDS] = {{\n  "
                    + ", ".join(f"{tag}_F{fi+1}" for fi in range(n_folds))
                    + "\n};\n\n")

        f.write(f"static const float (* const S1_TEST_X[N_FOLDS])[{NUM_FEATURES}] = {{\n  "
                + ", ".join(f"S1_TEST_X_F{fi+1}" for fi in range(n_folds)) + "\n};\n")
        f.write(f"static const int8_t * const S1_TEST_Y[N_FOLDS] = {{\n  "
                + ", ".join(f"S1_TEST_Y_F{fi+1}" for fi in range(n_folds)) + "\n};\n\n")
        f.write(f"static const float (* const S2_TEST_X[N_FOLDS])[{NUM_FEATURES}] = {{\n  "
                + ", ".join(f"S2_TEST_X_F{fi+1}" for fi in range(n_folds)) + "\n};\n")
        f.write(f"static const int8_t * const S2_TEST_Y[N_FOLDS] = {{\n  "
                + ", ".join(f"S2_TEST_Y_F{fi+1}" for fi in range(n_folds)) + "\n};\n\n")

        f.write('static const char* FOLD_OR[N_FOLDS] = {'
                + ", ".join(f'"{or_te}"' for _, or_te, _ in FOLD_BEARINGS) + "};\n")
        f.write('static const char* FOLD_IR[N_FOLDS] = {'
                + ", ".join(f'"{ir_te}"' for _, _, ir_te in FOLD_BEARINGS) + "};\n\n")
        f.write("#endif /* ALL_FOLDS_SCALERS_H */\n")
    print(f"    ✅ {out_scalers.stat().st_size:,} bytes")

    # =========================================================================
    # WRITE all_folds_cascade_vectors.h
    # =========================================================================
    out_cas = OUT_DIR / "all_folds_cascade_vectors.h"
    print(f"  Writing {out_cas.name} ...")
    with open(out_cas, "w") as f:
        f.write("#ifndef ALL_FOLDS_CASCADE_VECTORS_H\n"
                "#define ALL_FOLDS_CASCADE_VECTORS_H\n\n"
                "#include <stdint.h>\n\n")
        f.write("/* Matched cascade test vectors for all 5 folds.\n"
                " * CAS_X_S1_FN[i]: S1-scaled input -> stage1_infer()\n"
                " * CAS_X_S2_FN[i]: S2-scaled input -> stage2_infer() if Fault\n"
                " * CAS_Y_FN[i]:    0=Healthy  1=IR-fault  2=OR-fault\n"
                " * For Healthy windows CAS_X_S2 is all-zeros.\n"
                " */\n\n")
        f.write(f"#define CAS_NUM_TEST {N_CAS}\n\n")

        for fi, (fold_i, or_te, ir_te) in enumerate(FOLD_BEARINGS):
            f.write(f"/* Fold {fold_i}: OR={or_te}  IR={ir_te} */\n")
            write_float_array_2d(f, f"CAS_X_S1_F{fold_i}", all_Xc_s1[fi], NUM_FEATURES)
            write_float_array_2d(f, f"CAS_X_S2_F{fold_i}", all_Xc_s2[fi], NUM_FEATURES)
            write_int8_labels(f,    f"CAS_Y_F{fold_i}",    all_yc[fi])

        f.write(f"static const float (* const CAS_X_S1[N_FOLDS])[{NUM_FEATURES}] = {{\n  "
                + ", ".join(f"CAS_X_S1_F{fi+1}" for fi in range(n_folds)) + "\n};\n")
        f.write(f"static const float (* const CAS_X_S2[N_FOLDS])[{NUM_FEATURES}] = {{\n  "
                + ", ".join(f"CAS_X_S2_F{fi+1}" for fi in range(n_folds)) + "\n};\n")
        f.write(f"static const int8_t * const CAS_Y[N_FOLDS] = {{\n  "
                + ", ".join(f"CAS_Y_F{fi+1}" for fi in range(n_folds)) + "\n};\n\n")
        f.write('static const char* __attribute__((unused)) CAS_LABELS[] = '
                '{"Healthy","IR-fault","OR-fault"};\n\n')
        f.write("#endif /* ALL_FOLDS_CASCADE_VECTORS_H */\n")
    print(f"    ✅ {out_cas.stat().st_size:,} bytes")

    print(f"\n✅ All outputs -> {OUT_DIR.absolute()}")
    print("\nNext step: copy the 3 .h files to CFS project m4/src/ and rebuild.")


if __name__ == "__main__":
    main()