"""
src/features_envelope.py
------------------------
Envelope-spectrum BPF features for Paderborn bearing data.

Background
----------
The paper (Lessmeier et al. 2016, Figs 6-7) shows BPFO and BPFI are
invisible in the raw FFT but clearly visible in the ENVELOPE spectrum.
The envelope is computed via the Hilbert transform:

  envelope(x) = |analytic_signal(x)| = |x + j·H{x}|

Taking the FFT of the envelope (squared) gives the envelope power spectrum,
which demodulates the amplitude-modulated fault impulses and reveals the
fault frequencies as peaks.

For IR faults: BPFI peak + sidebands at BPFI ± k*f_shaft
For OR faults: BPFO peak (no sidebands — load zone is fixed for OR)

Bearing geometry: 6203 (Paderborn dataset, Lessmeier et al. 2016 Table 1)
  Z=8, Dp=28.55mm, Db=6.75mm, contact angle≈0°

  N09 =  900 RPM → f_shaft=15.0 Hz, BPFO= 45.8 Hz, BPFI= 74.2 Hz
  N15 = 1500 RPM → f_shaft=25.0 Hz, BPFO= 76.4 Hz, BPFI=123.6 Hz

NOTE: Previous version incorrectly used 6205-2RSR geometry (Z=9, Dp=34.74mm,
Db=7.92mm), placing bands ~10-14 Hz above the true fault frequencies with only
~54% overlap. This version uses correct 6203 geometry.

Features extracted
------------------
For each operating condition (RPM → exact BPFO/BPFI):
  8 × envelope BPF band energies (BPFO 2x-5x, BPFI 2x-5x)
  4 × BPFI sideband energies (BPFI ± f_shaft at harmonics 2x and 3x)
= 12 features total

The sideband features are the key Stage-2 discriminator:
  IR faults produce sideband pairs (BPFI ± fn) → sideband energy HIGH
  OR faults do NOT produce sidebands in envelope → sideband energy LOW
"""
from __future__ import annotations
import numpy as np
from scipy.signal import hilbert

# ── Bearing geometry: 6203 (Paderborn dataset, Lessmeier et al. 2016 Table 1) ──
_Z     = 8
_Dp    = 28.55
_Db    =  6.75
_RATIO = _Db / _Dp   # ≈ 0.2365


def _bpf_freqs(rpm: float) -> tuple[float, float, float]:
    """Return (f_shaft, BPFO, BPFI) in Hz for a given RPM."""
    f_shaft = rpm / 60.0
    bpfo = (_Z / 2.0) * f_shaft * (1.0 - _RATIO)
    bpfi = (_Z / 2.0) * f_shaft * (1.0 + _RATIO)
    return f_shaft, bpfo, bpfi


_CONDITIONS: dict[str, float] = {
    "N09": 900.0,
    "N15": 1500.0,
}

# ── Band width ────────────────────────────────────────────────────────────────
_BW_PCT = 0.15   # ±15% band around each harmonic centre frequency

# ── Public API ────────────────────────────────────────────────────────────────
N_ENV_FEATURES = 12
ENV_FEATURE_NAMES = [
    "Env_BPFO_2x", "Env_BPFO_3x", "Env_BPFO_4x", "Env_BPFO_5x",
    "Env_BPFI_2x", "Env_BPFI_3x", "Env_BPFI_4x", "Env_BPFI_5x",
    "Env_BPFI_2x+fn", "Env_BPFI_2x-fn", "Env_BPFI_3x+fn", "Env_BPFI_3x-fn",
]


def _band_energy(psd: np.ndarray, freqs: np.ndarray,
                 centre: float, bw_pct: float = _BW_PCT) -> float:
    """Sum PSD over [centre*(1-bw), centre*(1+bw)] Hz."""
    if centre <= 0:
        return 0.0
    lo = centre * (1.0 - bw_pct)
    hi = centre * (1.0 + bw_pct)
    mask = (freqs >= lo) & (freqs <= hi)
    return float(psd[mask].sum()) if mask.any() else 0.0


def envelope_bpf_features(
    x: np.ndarray,
    fs: float = 64_000.0,
    condition: str = "N15",
) -> np.ndarray:
    """
    Compute 12 envelope-spectrum BPF features.

    Parameters
    ----------
    x         : 1-D float32 vibration window (length WIN)
    fs        : sampling rate in Hz (default 64 kHz)
    condition : operating condition prefix  "N09" | "N15"
                (full string like "N15_M07_F10" is also accepted)

    Returns
    -------
    feats : np.ndarray, shape (12,), dtype float32
        log1p-scaled envelope band energies
    """
    rpm = _CONDITIONS.get(condition[:3], 1500.0)
    f_shaft, bpfo, bpfi = _bpf_freqs(rpm)

    # 1. Compute envelope via Hilbert transform
    analytic = hilbert(x.astype(np.float64))
    env = np.abs(analytic)

    # 2. Remove DC and apply Hann window before FFT
    env -= env.mean()
    win = np.hanning(len(env))
    env_windowed = env * win

    # 3. One-sided power spectrum of envelope
    N = len(env_windowed)
    E = np.fft.rfft(env_windowed)
    psd = (np.abs(E) ** 2) / N
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)

    # 4. BPF harmonic band energies (2x – 5x)
    feats = []
    for harmonic in (2, 3, 4, 5):
        feats.append(_band_energy(psd, freqs, harmonic * bpfo))
    for harmonic in (2, 3, 4, 5):
        feats.append(_band_energy(psd, freqs, harmonic * bpfi))

    # 5. BPFI sideband energies: BPFI_h ± f_shaft  (h=2,3)
    #    IR faults produce sideband pairs; OR faults do NOT
    for harmonic in (2, 3):
        centre = harmonic * bpfi
        feats.append(_band_energy(psd, freqs, centre + f_shaft))
        feats.append(_band_energy(psd, freqs, centre - f_shaft))

    out = np.log1p(np.array(feats, dtype=np.float32))
    return out