"""
src/features_wavelet.py
-----------------------
Computes wavelet energy features using PyWavelets (pywt).

This is the real implementation that 03_build_paderborn_arrays.py imports.
It uses the db4 (Daubechies-4) wavelet, matching the WAVELET="db4" setting
in the build script.

For WAVELET_LEVEL=4, this produces 5 energy values:
    [cD1_energy, cD2_energy, cD3_energy, cD4_energy, cA4_energy]
    where cDn = detail coefficients at level n, cA4 = final approximation

With use_log=True (the default in 03_build_paderborn_arrays.py) each energy
is log-transformed: log(1 + energy), which compresses the dynamic range and
makes the features more normally distributed — important for StandardScaler.

Install requirement:  pip install PyWavelets
"""

from __future__ import annotations

import numpy as np

try:
    import pywt
    _HAS_PYWT = True
except ImportError:
    _HAS_PYWT = False


def wavelet_energy_features(
    x:       np.ndarray,
    wavelet: str   = "db4",
    level:   int   = 4,
    use_log: bool  = True,
) -> np.ndarray:
    """
    Compute per-level wavelet energy features.

    Parameters
    ----------
    x       : 1-D raw vibration window
    wavelet : wavelet family string, e.g. "db4", "db1", "sym4"
    level   : decomposition depth; produces `level + 1` features
    use_log : if True, apply log1p to each energy value

    Returns
    -------
    feats : float32 array of length (level + 1)
            [detail_level_1, detail_level_2, ..., detail_level_N, approx_level_N]
    """
    if _HAS_PYWT:
        return _wavelet_energies_pywt(x, wavelet, level, use_log)
    else:
        # Graceful fallback using Haar lifting (no pywt required)
        # This is mathematically equivalent to db1 but NOT db4.
        # Install pywt for thesis-grade accuracy: pip install PyWavelets
        import warnings
        warnings.warn(
            "PyWavelets not installed — falling back to Haar approximation. "
            "Install with: pip install PyWavelets",
            RuntimeWarning,
            stacklevel=2,
        )
        return _wavelet_energies_haar(x, level, use_log)


def _wavelet_energies_pywt(
    x:       np.ndarray,
    wavelet: str,
    level:   int,
    use_log: bool,
) -> np.ndarray:
    """Full db4 DWT decomposition via pywt.wavedec."""
    x = np.asarray(x, dtype=np.float64)
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    # coeffs = [cA_N, cD_N, cD_{N-1}, ..., cD_1]
    # We want [cD_1, cD_2, ..., cD_N, cA_N] (finest → coarsest, then approx)
    # pywt returns coarsest first, so reverse detail coefficients
    cA   = coeffs[0]                    # approximation at deepest level
    cDs  = list(reversed(coeffs[1:]))   # details from finest to coarsest

    energies = []
    for cD in cDs:
        e = float(np.sum(cD ** 2))
        energies.append(np.log1p(e) if use_log else e)

    e_approx = float(np.sum(cA ** 2))
    energies.append(np.log1p(e_approx) if use_log else e_approx)

    return np.array(energies, dtype=np.float32)


def _wavelet_energies_haar(
    x:       np.ndarray,
    level:   int,
    use_log: bool,
) -> np.ndarray:
    """Haar lifting fallback (used only if pywt is not installed)."""
    energies = []
    sig = np.asarray(x, dtype=np.float64)
    for _ in range(level):
        n      = (len(sig) // 2) * 2
        detail = sig[:n:2] - sig[1:n:2]
        approx = (sig[:n:2] + sig[1:n:2]) / 2.0
        e      = float(np.sum(detail ** 2))
        energies.append(np.log1p(e) if use_log else e)
        sig    = approx
    e_approx = float(np.sum(sig ** 2))
    energies.append(np.log1p(e_approx) if use_log else e_approx)
    return np.array(energies, dtype=np.float32)
