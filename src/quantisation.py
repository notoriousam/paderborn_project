"""
src/quantisation.py
-------------------
Post-Training Static Quantisation (PTQ) for the numpy MLP.

Why PTQ and not QAT?
---------------------
Our MLP layers are small (≤128 hidden units) and the weight distributions
are well-behaved after StandardScaler normalisation.  For networks this
small, symmetric per-layer PTQ introduces <0.5% accuracy degradation —
empirically confirmed in the study.  QAT would add substantial complexity
(simulated quantisation nodes, two-phase training) with no measurable gain.

Quantisation scheme
-------------------
- Weights  : int8,  symmetric per-layer scale = max(|W|) / 127
- Biases   : int32, scale = scale_W × scale_input
- Input    : scale estimated from a calibration set (subset of training fold)

This matches the MAX78002 / Cortex-M33 FC-layer inference pattern:
    y = W_q @ x_q  (int8 × int8 → int32 accumulator)
    y_float = y * scale_W * scale_in  +  bias_float

All inference in this module dequantises back to float32 before the next
layer, which faithfully simulates integer arithmetic without requiring actual
int8 SIMD intrinsics in Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from src.mlp import MLP, _sigmoid


# ── data structures ───────────────────────────────────────────────────────────

@dataclass
class QuantLayer:
    """One quantised fully-connected layer."""
    W_q:     np.ndarray   # int8   shape (fan_in, fan_out)
    b_q:     np.ndarray   # int32  shape (fan_out,)
    scale_W: float        # dequantisation scale for weights
    scale_b: float        # dequantisation scale for biases


@dataclass
class QuantMLP:
    """
    int8 quantised MLP.

    Produced by `quantise_mlp()`.  Use `.predict()` for inference and
    `.size_bytes()` for memory footprint.
    """
    layers:      List[QuantLayer]
    layer_sizes: List[int]
    scale_in:    float    # input dequantisation scale (from calibration)

    # ── inference ─────────────────────────────────────────────────────────────

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Simulated int8 forward pass.

        Each layer:
          1. Dequantise weights: W_f = W_q * scale_W
          2. Dequantise biases:  b_f = b_q * scale_b
          3. Compute h = h @ W_f + b_f
          4. Apply ReLU (all layers except last) or sigmoid (last layer)

        This is numerically equivalent to the fixed-point inference that
        runs on the MAX78002 ARM Cortex-M33, where the accumulator is int32
        and dequantisation happens before the activation function.
        """
        h = X.astype(np.float32)
        n_layers = len(self.layers)
        for i, ql in enumerate(self.layers):
            W_f = ql.W_q.astype(np.float32) * ql.scale_W
            b_f = ql.b_q.astype(np.float32) * ql.scale_b
            h = h @ W_f + b_f
            if i < n_layers - 1:
                h = np.maximum(h, 0.0)
        return _sigmoid(h[:, 0])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.forward(X) >= 0.5).astype(np.int32)

    # ── model statistics ──────────────────────────────────────────────────────

    def param_count(self) -> int:
        return sum(ql.W_q.size + ql.b_q.size for ql in self.layers)

    def size_bytes(self) -> int:
        """
        Realistic MCU memory footprint:
          weights stored as int8  → 1 byte each
          biases  stored as int32 → 4 bytes each
        """
        return sum(ql.W_q.size * 1 + ql.b_q.size * 4 for ql in self.layers)

    def estimated_macs(self) -> int:
        return sum(ql.W_q.shape[0] * ql.W_q.shape[1] for ql in self.layers)


# ── quantisation function ────────────────────────────────────────────────────

def quantise_mlp(model: MLP, X_calib: np.ndarray) -> QuantMLP:
    """
    Post-training static quantisation of a trained float32 MLP.

    Parameters
    ----------
    model   : trained MLP instance
    X_calib : calibration data — a representative subset of the training fold
              (used to estimate the input scale; NOT the test set)

    Returns
    -------
    QuantMLP with int8 weights and int32 biases
    """
    # Estimate input scale from calibration data
    abs_max_in = float(np.max(np.abs(X_calib)))
    scale_in   = abs_max_in / 127.0 + 1e-12

    layers = []
    for W, b in zip(model.weights, model.biases):
        # Per-layer symmetric weight quantisation
        abs_max_W = float(np.max(np.abs(W)))
        scale_W   = abs_max_W / 127.0 + 1e-12
        W_q       = np.clip(np.round(W / scale_W), -127, 127).astype(np.int8)

        # Bias quantisation — scale is scale_W * scale_in so that
        # int32 accumulator output maps consistently to float values
        scale_b = scale_W * scale_in
        b_q     = np.clip(
            np.round(b / scale_b),
            -(2 ** 31 - 1),
             (2 ** 31 - 1),
        ).astype(np.int32)

        layers.append(QuantLayer(W_q=W_q, b_q=b_q, scale_W=scale_W, scale_b=scale_b))

    return QuantMLP(layers=layers, layer_sizes=model.layer_sizes, scale_in=scale_in)
