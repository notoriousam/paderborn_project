#!/usr/bin/env python3
"""
scripts/04_build_paderborn_arrays_multi.py
------------------------------------------
Builds three sets of 53-feature .npy arrays from the Paderborn dataset:

    outputs/paderborn_arrays_vib_wv/    <- vibration signal
    outputs/paderborn_arrays_mcs_wv/    <- MCS (phase_current_1) signal
    outputs/paderborn_arrays_both_wv/   <- vibration + MCS concatenated (106 features)

HOW TO RUN (from PyCharm — run this script directly)
=====================================================
    Right-click -> Run '04_build_paderborn_arrays_multi'

    To build only one modality, edit MODALITIES in main() below.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# ── ROOT is always the paderborn_project/ directory ───────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── CRITICAL: clear __pycache__ before importing feature modules ───────────────
# This forces Python to re-read the .py files rather than using stale .pyc files.
# Without this, edits to features_bpf.py etc. may be silently ignored.
for cache_dir in (ROOT / "src").glob("__pycache__"):
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"[INFO] Cleared pycache: {cache_dir}")

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew

# ── import the multi-channel loader ───────────────────────────────────────────
try:
    from src.paderborn_loader_multi import load_paderborn_records, FS_TARGET
except ModuleNotFoundError:
    from paderborn_loader_multi import load_paderborn_records, FS_TARGET

# ── import feature modules — ABORT if wrong geometry ──────────────────────────
try:
    from src.features_wavelet  import wavelet_energy_features
    from src.features_bpf      import bpf_features, N_BPF_FEATURES, Z as BPF_Z
    from src.features_envelope import envelope_bpf_features, N_ENV_FEATURES
    from src.features_wpd      import wpd_features, N_WPD_FEATURES
    HAS_EXTRA_FEATURES = True
    print(f"[INFO] Feature modules loaded from src/")
    print(f"[INFO] features_bpf.Z = {BPF_Z}  (must be 8 for Paderborn 6203 bearing)")
    if BPF_Z != 8:
        print(f"[FATAL] Wrong bearing geometry! Z={BPF_Z} but Paderborn uses Z=8.")
        print(f"[FATAL] Edit src/features_bpf.py: set Z=8, Dp=28.55, Db=6.75")
        print(f"[FATAL] Then delete src/__pycache__/ and re-run.")
        sys.exit(1)
    print(f"[INFO] Bearing geometry OK (Z=8, 6203 bearing)")
except Exception as e:
    HAS_EXTRA_FEATURES = False
    BPF_Z = None
    print(f"[WARN] Feature modules failed to load: {e}")
    print(f"[WARN] Using fallback feature functions (fixed BPF bands)")
    N_BPF_FEATURES = 8
    N_WPD_FEATURES = 8
    N_ENV_FEATURES = 12

# ── CONFIG ────────────────────────────────────────────────────────────────────
WIN  = 2048
HOP  = 512

WAVELET       = "db4"
WAVELET_LEVEL = 4     # -> 5 DWT energies

CONDITIONS_ONEHOT = {
    "N09_M07_F10": [1, 0, 0, 0],
    "N15_M07_F10": [0, 1, 0, 0],
    "N15_M01_F10": [0, 0, 1, 0],
    "N15_M07_F04": [0, 0, 0, 1],
}
N_COND_FEATURES = 4

# Per-signal feature count: 16 + 5 + 8 + 8 + 12 + 4 = 53
N_FEATURES_PER_SIGNAL = 16 + 5 + N_BPF_FEATURES + N_WPD_FEATURES + N_ENV_FEATURES + N_COND_FEATURES

# Output dirs keyed by modality
OUT_DIRS = {
    "vibration": Path("outputs/paderborn_arrays_vib_wv"),
    "mcs":       Path("outputs/paderborn_arrays_mcs_wv"),
    "both":      Path("outputs/paderborn_arrays_both_wv"),
}

print(f"[INFO] N_FEATURES_PER_SIGNAL = {N_FEATURES_PER_SIGNAL}  (expected 53)")
print(f"[INFO] ROOT = {ROOT}")


# ── Feature helpers ───────────────────────────────────────────────────────────

def band_energy(x: np.ndarray, fs: float, f1: float, f2: float) -> float:
    X     = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    m     = (freqs >= f1) & (freqs < f2)
    return float((np.abs(X[m]) ** 2).sum()) if np.any(m) else 0.0


def envelope_band_energies(x, fs, bands):
    env = np.abs(sp_signal.hilbert(x)) - float(np.mean(np.abs(sp_signal.hilbert(x))))
    return [band_energy(env, fs, a, b) for (a, b) in bands]


def extract_features_16(x: np.ndarray, fs: float) -> np.ndarray:
    x   = np.asarray(x, dtype=np.float32) - float(np.mean(x))
    eps = 1e-12
    rms   = float(np.sqrt(np.mean(x * x) + eps))
    peak  = float(np.max(np.abs(x)) + eps)
    crest = float(peak / (rms + eps))
    sk    = float(skew(x))
    ku    = float(kurtosis(x, fisher=False))
    var   = float(np.var(x))
    spec_bands = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 6000)]
    specE = [band_energy(x, fs, a, b) for (a, b) in spec_bands]
    env_bands = [(0, 200), (200, 500), (500, 1000), (1000, 2000)]
    envE = envelope_band_energies(x, fs, env_bands)
    ratio_spec = float((specE[0] + specE[1]) / (specE[2] + specE[3] + eps))
    ratio_env  = float((envE[0] + envE[1])  / (envE[2] + envE[3]  + eps))
    feats = np.array([rms, peak, crest, sk, ku, var] + specE + envE +
                     [ratio_spec, ratio_env], dtype=np.float32)
    assert feats.size == 16
    return feats


def _dwt_features_fallback(x: np.ndarray) -> np.ndarray:
    bands = np.array_split(np.abs(np.fft.rfft(x)), 5)
    energies = [float(np.sum(b ** 2)) for b in bands]
    return np.log1p(np.array(energies, dtype=np.float32))


def _bpf_fallback(x: np.ndarray, fs: float, condition: str) -> np.ndarray:
    # Correct 6203 BPFO/BPFI at 1500 rpm
    bpfo, bpfi = 76.36, 123.64
    feats = []
    for freq in [bpfo, bpfi]:
        for mult in [1, 2, 3, 4]:
            f = freq * mult
            feats.append(band_energy(x, fs, f * 0.85, f * 1.15))  # +-15%
    return np.array(feats[:N_BPF_FEATURES], dtype=np.float32)


def _wpd_fallback(x: np.ndarray) -> np.ndarray:
    X     = np.abs(np.fft.rfft(x))
    bands = np.array_split(X, N_WPD_FEATURES)
    return np.log1p(np.array([float(np.sum(b ** 2)) for b in bands], dtype=np.float32))


def _env_fallback(x: np.ndarray, fs: float, condition: str) -> np.ndarray:
    env = np.abs(sp_signal.hilbert(x))
    bpfo, bpfi = 76.36, 123.64
    feats = []
    for freq in [bpfo, bpfi]:
        for mult in [1, 2, 3]:
            f = freq * mult
            feats.append(band_energy(env, fs, f * 0.85, f * 1.15))
    fn = 25.0
    for sb in [-1, 1, -2, 2, -3, 3]:
        fc = bpfi + sb * fn
        feats.append(band_energy(env, fs, fc * 0.85, fc * 1.15))
    return np.array(feats[:N_ENV_FEATURES], dtype=np.float32)


def condition_to_onehot(condition: str) -> np.ndarray:
    vec = CONDITIONS_ONEHOT.get(condition, [0, 1, 0, 0])
    return np.array(vec, dtype=np.float32)


def extract_features_53(x: np.ndarray, fs: float,
                         condition: str = "N15_M07_F10") -> np.ndarray:
    f16 = extract_features_16(x, fs)

    if HAS_EXTRA_FEATURES:
        fdwt = wavelet_energy_features(x, wavelet=WAVELET, level=WAVELET_LEVEL, use_log=True)
        fbpf = bpf_features(x, fs=fs, condition=condition)
        fwpd = wpd_features(x)
        fenv = envelope_bpf_features(x, fs=fs, condition=condition)
    else:
        fdwt = _dwt_features_fallback(x)
        fbpf = _bpf_fallback(x, fs, condition)
        fwpd = _wpd_fallback(x)
        fenv = _env_fallback(x, fs, condition)

    fcond = condition_to_onehot(condition)
    feat  = np.concatenate([f16, fdwt, fbpf, fwpd, fenv, fcond]).astype(np.float32)
    if feat.size != N_FEATURES_PER_SIGNAL:
        raise ValueError(f"Feature size mismatch: got {feat.size}, expected {N_FEATURES_PER_SIGNAL}")
    return feat


def sliding_windows(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    n = x.size
    if n < win:
        return np.empty((0, win), dtype=np.float32)
    nwin = 1 + (n - win) // hop
    out  = np.empty((nwin, win), dtype=np.float32)
    for i in range(nwin):
        s = i * hop
        out[i] = x[s:s + win]
    return out


# ── Main builder ──────────────────────────────────────────────────────────────

@dataclass
class RowMeta:
    file: str; bearing_code: str; condition: str
    group: str; label: int; chosen_key: str; modality: str


def build_arrays(pad_root: Path, modality: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_out_features = N_FEATURES_PER_SIGNAL * (2 if modality == "both" else 1)

    print(f"\n{'='*70}")
    print(f"  Building arrays  [modality={modality}]")
    print(f"  Output dir      : {out_dir}")
    print(f"  Features/window : {n_out_features}")
    print(f"{'='*70}")

    # Record old file timestamp so we can confirm it changed
    out_npy = out_dir / "X_paderborn.npy"
    old_mtime = out_npy.stat().st_mtime if out_npy.exists() else None
    if old_mtime:
        import datetime
        print(f"  [INFO] Existing file timestamp: "
              f"{datetime.datetime.fromtimestamp(old_mtime):%Y-%m-%d %H:%M:%S}")

    records = load_paderborn_records(pad_root, modality=modality)
    if not records:
        print(f"  [ERROR] No records loaded for modality={modality}.")
        return

    X_rows:    list[np.ndarray] = []
    y_rows:    list[int]        = []
    g_rows:    list[str]        = []
    meta_rows: list[RowMeta]    = []

    errors = 0
    for r in records:
        W_a = sliding_windows(r.signal_a.astype(np.float32), WIN, HOP)
        if W_a.shape[0] == 0:
            continue

        if modality == "both":
            if r.signal_b is None:
                continue
            W_b = sliding_windows(r.signal_b.astype(np.float32), WIN, HOP)
            n_windows = min(W_a.shape[0], W_b.shape[0])
            W_a = W_a[:n_windows]
            W_b = W_b[:n_windows]
        else:
            n_windows = W_a.shape[0]

        for i in range(n_windows):
            try:
                feat_a = extract_features_53(W_a[i], FS_TARGET, condition=r.condition)
                if modality == "both":
                    feat_b = extract_features_53(W_b[i], FS_TARGET, condition=r.condition)
                    feat   = np.concatenate([feat_a, feat_b])
                else:
                    feat = feat_a

                if feat.size != n_out_features:
                    raise ValueError(f"Feature size mismatch: {feat.size} != {n_out_features}")

                X_rows.append(feat)
                y_rows.append(int(r.label))
                g_rows.append(str(r.group))
                meta_rows.append(RowMeta(
                    file=str(r.mat_path), bearing_code=r.bearing_code,
                    condition=r.condition, group=str(r.group),
                    label=int(r.label), chosen_key=r.chosen_key,
                    modality=modality,
                ))
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"  [ERROR] Window {i} of {r.mat_path.name}: {e}")
                elif errors == 4:
                    print(f"  [ERROR] Further errors suppressed...")

    if errors:
        print(f"  [WARN] {errors} windows failed feature extraction and were skipped.")

    if not X_rows:
        print("  [ERROR] No windows extracted. Aborting — nothing saved.")
        return

    X      = np.vstack(X_rows).astype(np.float32)
    y      = np.asarray(y_rows,  dtype=np.int64)
    groups = np.asarray(g_rows,  dtype=object)

    np.save(out_npy,                           X)
    np.save(out_dir / "y_paderborn.npy",      y)
    np.save(out_dir / "groups_paderborn.npy", groups)

    # Verify the file was actually written with a new timestamp
    new_mtime = out_npy.stat().st_mtime
    import datetime
    print(f"\n  Saved arrays:")
    print(f"    X      : {X.shape}  -> {out_npy}")
    print(f"    New file timestamp : {datetime.datetime.fromtimestamp(new_mtime):%Y-%m-%d %H:%M:%S}")
    if old_mtime and abs(new_mtime - old_mtime) < 1:
        print(f"  [WARN] File timestamp did NOT change — file may not have been overwritten!")
    else:
        print(f"  [OK] File successfully overwritten.")

    # Spot-check: print BPF features from first window to confirm geometry
    print(f"\n  Spot-check BPF features (row 0, indices 21-29): {X[0, 21:29]}")
    print(f"  (These should be non-zero; all-zero means BPF bands missed signal)")

    meta_csv = out_dir / "meta_paderborn.csv"
    with meta_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file","bearing_code","condition","group","label","chosen_key","modality"])
        for r in meta_rows:
            w.writerow([r.file, r.bearing_code, r.condition, r.group,
                        r.label, r.chosen_key, r.modality])

    unique_groups = len(set(g_rows))
    counts        = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    label_names   = {0: "Healthy", 1: "IR-fault", 2: "OR-fault"}

    print(f"    y      : {y.shape}  "
          f"class_counts={{{', '.join(f'{label_names[k]}: {v}' for k,v in counts.items())}}}")
    print(f"    groups : {groups.shape}  unique_groups={unique_groups}")
    print(f"    meta   : {meta_csv}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    # ── configuration ─────────────────────────────────────────────────────────
    PAD_ROOT   = Path(r"S:\IOT\paderborn")
    MODALITIES = ["vibration", "mcs", "both"]   # edit to run just one, e.g. ["vibration"]
    # ──────────────────────────────────────────────────────────────────────────

    # Also support --modality argument if run from terminal
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--modality", choices=["vibration", "mcs", "both"], default=None)
    parser.add_argument("--pad-root", default=None)
    args, _ = parser.parse_known_args()
    if args.modality:
        MODALITIES = [args.modality]
    if args.pad_root:
        PAD_ROOT = Path(args.pad_root)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Paderborn Multi-Modality Array Builder                     ║")
    print(f"║  Dataset root : {str(PAD_ROOT):<46}║")
    print(f"║  Modalities   : {', '.join(MODALITIES):<46}║")
    print("╚══════════════════════════════════════════════════════════════╝")

    if not PAD_ROOT.exists():
        print(f"\n  ERROR: Dataset root not found: {PAD_ROOT}")
        sys.exit(1)

    t0 = time.time()
    for mod in MODALITIES:
        build_arrays(PAD_ROOT, mod, ROOT / OUT_DIRS[mod])

    print(f"\n  Done ✓  (total time: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()