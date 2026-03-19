"""
src/features_wpd.py
--------------------
Wavelet Packet Decomposition (WPD) features for Paderborn bearing data.

The Lessmeier et al. paper uses WPD level 3, which gives 8 uniform
sub-bands across the full frequency range — much better than standard
DWT which only recursively splits the LOW frequency band.

At fs=64 kHz, WPD level 3 gives 8 bands each ~4 kHz wide:
  Node (3,0):  0     – 4 kHz
  Node (3,1):  4     – 8 kHz
  Node (3,2):  8     – 12 kHz
  Node (3,3):  12    – 16 kHz
  Node (3,4):  16    – 20 kHz
  Node (3,5):  20    – 24 kHz
  Node (3,6):  24    – 28 kHz
  Node (3,7):  28    – 32 kHz

We extend to level 4 for 16 sub-bands (2 kHz each), more granular.
Feature = log1p(sum of squared WPD coefficients) = log1p(band energy)
"""
from __future__ import annotations
import numpy as np
import pywt

WPD_LEVEL   = 3          # matches Lessmeier et al. — 8 sub-bands
WPD_WAVELET = "db4"
N_WPD_FEATURES = 2 ** WPD_LEVEL   # 8

WPD_FEATURE_NAMES = [f"WPD_L{WPD_LEVEL}_{i}" for i in range(N_WPD_FEATURES)]


def wpd_features(x: np.ndarray) -> np.ndarray:
    """
    Compute 8 WPD energy features (log1p-scaled).

    Parameters
    ----------
    x : 1-D float array, vibration window

    Returns
    -------
    feats : np.ndarray, shape (8,), dtype float32
    """
    wp = pywt.WaveletPacket(data=x.astype(np.float64),
                             wavelet=WPD_WAVELET,
                             mode='symmetric',
                             maxlevel=WPD_LEVEL)

    feats = np.zeros(N_WPD_FEATURES, dtype=np.float32)
    nodes = wp.get_level(WPD_LEVEL, order='freq')   # ordered by frequency
    for i, node in enumerate(nodes):
        coeffs = node.data
        feats[i] = float(np.log1p(np.sum(coeffs ** 2)))

    return feats
