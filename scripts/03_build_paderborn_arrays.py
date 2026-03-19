# scripts/03_build_paderborn_arrays.py
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import csv
from dataclasses import dataclass

import numpy as np
from src.paderborn_loader  import load_paderborn_records, FS_TARGET
from src.features_wavelet  import wavelet_energy_features
from src.features_bpf      import bpf_features, N_BPF_FEATURES
from src.features_envelope import envelope_bpf_features, N_ENV_FEATURES
from src.features_wpd      import wpd_features, N_WPD_FEATURES

from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew


# ----------------------------
# CONFIG
# ----------------------------
PAD_ROOT = Path("S:/IOT/paderborn")
OUT_DIR  = Path("outputs/paderborn_arrays_vib_wv")

WIN  = 2048
HOP  = 512

WAVELET       = "db4"
WAVELET_LEVEL = 4       # → 5 DWT energies (kept for continuity)

# Operating conditions one-hot (4 conditions from Table 6)
CONDITIONS_ONEHOT = {
    "N09_M07_F10": [1, 0, 0, 0],
    "N15_M07_F10": [0, 1, 0, 0],
    "N15_M01_F10": [0, 0, 1, 0],
    "N15_M07_F04": [0, 0, 0, 1],
}
N_COND_FEATURES = 4

# Feature counts:
#   16 hand-crafted
#   + 5 DWT wavelet
#   + 8 BPF (raw FFT, harmonics 2x-5x)
#   + 8 WPD (wavelet packet, level 3, 8 sub-bands)
#   + 12 envelope BPF (BPFO/BPFI harmonics + BPFI sidebands)
#   + 4 operating condition one-hot
#   = 53 total
N_FEATURES_EXPECTED = 16 + 5 + N_BPF_FEATURES + N_WPD_FEATURES + N_ENV_FEATURES + N_COND_FEATURES


# ----------------------------
# Helpers
# ----------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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


def band_energy(x: np.ndarray, fs: float, f1: float, f2: float) -> float:
    X     = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0/fs)
    m     = (freqs >= f1) & (freqs < f2)
    if not np.any(m):
        return 0.0
    return float((np.abs(X[m]) ** 2).sum())


def envelope_band_energies(x: np.ndarray, fs: float,
                            bands: list[tuple[float, float]]) -> list[float]:
    env = np.abs(sp_signal.hilbert(x))
    env = env - float(np.mean(env))
    return [band_energy(env, fs, a, b) for (a, b) in bands]


def extract_features_16(x: np.ndarray, fs: float) -> np.ndarray:
    x   = np.asarray(x, dtype=np.float32)
    x   = x - float(np.mean(x))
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

    low        = specE[0] + specE[1]
    high       = specE[2] + specE[3]
    ratio_spec = float(low / (high + eps))

    env_low   = envE[0] + envE[1]
    env_high  = envE[2] + envE[3]
    ratio_env = float(env_low / (env_high + eps))

    feats = np.array(
        [rms, peak, crest, sk, ku, var] + specE + envE + [ratio_spec, ratio_env],
        dtype=np.float32
    )
    assert feats.size == 16
    return feats


def condition_to_onehot(condition: str) -> np.ndarray:
    """Map full condition string to one-hot vector (4 features)."""
    # condition is like "N15_M07_F10" — match exactly
    vec = CONDITIONS_ONEHOT.get(condition, [0, 1, 0, 0])   # default N15_M07_F10
    return np.array(vec, dtype=np.float32)


def extract_features_53(x: np.ndarray, fs: float, condition: str = "N15_M07_F10") -> np.ndarray:
    """53 features: 16 hand-crafted + 5 DWT + 8 BPF + 8 WPD + 12 EnvBPF + 4 cond."""
    f16   = extract_features_16(x, fs)
    fdwt  = wavelet_energy_features(x, wavelet=WAVELET, level=WAVELET_LEVEL, use_log=True)
    fbpf  = bpf_features(x, fs=fs, condition=condition)
    fwpd  = wpd_features(x)
    fenv  = envelope_bpf_features(x, fs=fs, condition=condition)
    fcond = condition_to_onehot(condition)
    feat = np.concatenate([f16, fdwt, fbpf, fwpd, fenv, fcond]).astype(np.float32)
    assert feat.size == N_FEATURES_EXPECTED, (
        f"Expected {N_FEATURES_EXPECTED} features, got {feat.size}"
    )
    return feat


@dataclass
class RowMeta:
    file:         str
    bearing_code: str
    condition:    str
    group:        str
    label:        int
    chosen_key:   str


def main():
    ensure_dir(OUT_DIR)

    records = load_paderborn_records(PAD_ROOT, group_by="bearing", prefer="vibration")
    print(f"Loaded Paderborn .mat recordings: {len(records)}")
    print(f"Feature vector size: {N_FEATURES_EXPECTED}  "
          f"(16 hand-crafted + 5 DWT + {N_BPF_FEATURES} BPF-raw + "
          f"{N_WPD_FEATURES} WPD + {N_ENV_FEATURES} Env-BPF + "
          f"{N_COND_FEATURES} cond-onehot)")

    X_rows:    list[np.ndarray] = []
    y_rows:    list[int]        = []
    g_rows:    list[str]        = []
    meta_rows: list[RowMeta]    = []

    chosen_keys: dict[str, int] = {}

    for r in records:
        sig = r.signal.astype(np.float32)
        W   = sliding_windows(sig, WIN, HOP)
        if W.shape[0] == 0:
            continue

        chosen_keys[r.chosen_key] = chosen_keys.get(r.chosen_key, 0) + W.shape[0]

        for w in W:
            feats = extract_features_53(w, FS_TARGET, condition=r.condition)
            X_rows.append(feats)
            y_rows.append(int(r.label))
            g_rows.append(str(r.group))
            meta_rows.append(RowMeta(
                file=str(r.mat_path), bearing_code=r.bearing_code,
                condition=r.condition, group=str(r.group),
                label=int(r.label), chosen_key=r.chosen_key,
            ))

    X      = np.vstack(X_rows).astype(np.float32)
    y      = np.asarray(y_rows,  dtype=np.int64)
    groups = np.asarray(g_rows,  dtype=object)

    np.save(OUT_DIR / "X_paderborn.npy",      X)
    np.save(OUT_DIR / "y_paderborn.npy",      y)
    np.save(OUT_DIR / "groups_paderborn.npy", groups)

    meta_csv = OUT_DIR / "meta_paderborn.csv"
    with meta_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "bearing_code", "condition", "group", "label", "chosen_key"])
        for r in meta_rows:
            w.writerow([r.file, r.bearing_code, r.condition, r.group, r.label, r.chosen_key])

    unique_groups = len(set(map(str, groups.tolist())))
    counts        = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    print(f"Saved {N_FEATURES_EXPECTED}-feature arrays:")
    print(f"  X: {X.shape} -> {OUT_DIR/'X_paderborn.npy'}")
    print(f"  y: {y.shape} -> {OUT_DIR/'y_paderborn.npy'}  class_counts={counts}")
    print(f"  groups: {groups.shape} unique_groups={unique_groups} -> "
          f"{OUT_DIR/'groups_paderborn.npy'}")
    print(f"  meta:   {meta_csv}")
    print()
    print("Top chosen .mat key paths (by windows):")
    for k, v in sorted(chosen_keys.items(), key=lambda kv: kv[1], reverse=True)[:15]:
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()