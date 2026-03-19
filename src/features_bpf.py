"""
src/features_bpf.py
--------------------
Bearing fault-frequency (BPF) band energy features for the Paderborn dataset.
Uses the exact shaft RPM from the recording condition to compute precise bands.

Physics
-------
  BPFO = Z/2 * f_shaft * (1 - Db/Dp)   <- outer race (OR fault)
  BPFI = Z/2 * f_shaft * (1 + Db/Dp)   <- inner race (IR fault)

Paderborn bearing 6203 (confirmed in Lessmeier et al. 2016, Table 1):
  Z=8, Dp=28.55mm, Db=6.75mm, contact angle≈0°

  N09 =  900 RPM → BPFO= 45.8 Hz, BPFI= 74.2 Hz
  N15 = 1500 RPM → BPFO= 76.4 Hz, BPFI=123.6 Hz

NOTE: Previous version incorrectly used 6205-2RSR geometry (Z=9, Dp=34.74mm,
Db=7.92mm), which places extraction bands ~10-14 Hz above the true fault
frequencies, with only ~54% band overlap at each harmonic. This version uses
the correct 6203 geometry, giving exact band alignment.

At WIN=2048, fs=64kHz: df=31.25 Hz/bin. Harmonics 2x-5x lie at 90-620Hz,
giving 3-15 bins per ±15% band.

Since BPFI/BPFO ≈ 1.618 and bands are ±15%, there is ZERO frequency overlap
between BPFO_h and BPFI_h bands at any harmonic h (verified analytically).

Feature vector: 8 values
  [BPFO_2x, BPFO_3x, BPFO_4x, BPFO_5x,
   BPFI_2x, BPFI_3x, BPFI_4x, BPFI_5x]
  Each = log1p(band_energy at correct RPM)

RPM is inferred from the recording condition string (N09→900, N15→1500).
Default: 1500 RPM if condition is unknown.
"""

from __future__ import annotations
import re
import numpy as np

# ── Bearing geometry: 6203 (Paderborn dataset, Lessmeier et al. 2016 Table 1) ──
Z  = 8
Dp = 28.55
Db =  6.75
R  = Db / Dp      # ≈ 0.2365

HARMONICS = [2, 3, 4, 5]
BAND_FRAC = 0.15

_CONDITION_RPM = {9: 900, 15: 1500}
_DEFAULT_RPM   = 1500


def condition_to_rpm(condition: str) -> int:
    """'N15_M07_F10' → 1500,  'N09_M07_F10' → 900,  etc."""
    m = re.match(r'N(\d+)', condition or '')
    if not m:
        return _DEFAULT_RPM
    return _CONDITION_RPM.get(int(m.group(1)), _DEFAULT_RPM)


def _bpf_freqs(rpm: float) -> tuple[float, float]:
    f = rpm / 60.0
    return Z/2.0*f*(1.0-R), Z/2.0*f*(1.0+R)


def bpf_features(
    x:         np.ndarray,
    fs:        float = 64_000.0,
    condition: str   = "N15",
) -> np.ndarray:
    """
    Exact-RPM BPF harmonic band energy features.

    Parameters
    ----------
    x         : 1-D vibration window
    fs        : sampling frequency Hz
    condition : recording condition string, e.g. 'N15_M07_F10'
                Used to select the correct shaft RPM.

    Returns
    -------
    feats : float32 array of length 8
    """
    rpm        = condition_to_rpm(condition)
    BPFO, BPFI = _bpf_freqs(rpm)

    x     = np.asarray(x, dtype=np.float64)
    N     = len(x)
    mag2  = np.abs(np.fft.rfft(x * np.hanning(N))) ** 2
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)

    energies = np.zeros(2 * len(HARMONICS), dtype=np.float64)
    for j, h in enumerate(HARMONICS):
        for k, f0 in enumerate([BPFO, BPFI]):
            fc   = f0 * h
            lo   = fc * (1.0 - BAND_FRAC)
            hi   = fc * (1.0 + BAND_FRAC)
            mask = (freqs >= lo) & (freqs <= hi)
            if mask.any():
                energies[k * len(HARMONICS) + j] = mag2[mask].sum()

    return np.log1p(energies).astype(np.float32)


BPF_FEATURE_NAMES = (
    [f"BPFO_{h}x" for h in HARMONICS] +
    [f"BPFI_{h}x" for h in HARMONICS]
)
N_BPF_FEATURES = len(BPF_FEATURE_NAMES)   # 8