"""
src/mlp.py
----------
Numpy-only MLP binary classifier for embedded bearing fault diagnosis.

Architecture: fully-connected layers, ReLU hidden, sigmoid output.
Training:     mini-batch SGD with momentum + early stopping.
              Balanced batch sampling to handle class imbalance.
Weights:      plain float32 numpy arrays — directly exportable to C.

Class imbalance strategy — balanced batch sampling
---------------------------------------------------
The Paderborn dataset has:
  Stage-1: ~22% Healthy (label=0) vs ~78% Fault (label=1)
  Stage-2: ~52% IR      (label=0) vs ~48% OR    (label=1)

Without correction, Stage-1 collapses to always predicting Fault
(achieves 78% accuracy while correctly classifying 0 Healthy samples).

Fix: each mini-batch is constructed by sampling EQUALLY from each class:
  - half the batch from class-0 indices (with replacement if needed)
  - half the batch from class-1 indices (with replacement if needed)

This is equivalent to sklearn's class_weight='balanced' but implemented
as balanced batch sampling, which is more stable with SGD than loss
weighting (loss weighting with large weights like 3.5x causes gradient
magnitude spikes that destabilise momentum).

The class indices are computed from the TRAINING fold labels only —
never from validation or test data.
"""

from __future__ import annotations
from typing import List
import numpy as np

SEED_DEFAULT = 42


class MLP:
    def __init__(self, layer_sizes: List[int], seed: int = SEED_DEFAULT):
        if layer_sizes[-1] != 1:
            raise ValueError("Last layer size must be 1 (binary classifier).")
        self.layer_sizes = layer_sizes
        rng = np.random.default_rng(seed)
        self.weights: List[np.ndarray] = []
        self.biases:  List[np.ndarray] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            std = np.sqrt(2.0 / fan_in)
            self.weights.append(
                rng.standard_normal((fan_in, fan_out)).astype(np.float32) * std)
            self.biases.append(np.zeros(fan_out, dtype=np.float32))

    def forward(self, X: np.ndarray) -> np.ndarray:
        h = X.astype(np.float32)
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ W + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        return _sigmoid(h[:, 0])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.forward(X) >= 0.5).astype(np.int32)

    def fit(
        self,
        X_tr: np.ndarray, y_tr: np.ndarray,
        X_va: np.ndarray, y_va: np.ndarray,
        epochs:     int   = 300,
        lr:         float = 5e-3,
        batch_size: int   = 256,
        patience:   int   = 25,
        seed:       int   = SEED_DEFAULT,
        balanced:   bool  = True,    # use balanced batch sampling
    ) -> None:
        """
        Parameters
        ----------
        balanced : if True, each mini-batch contains equal numbers of
                   class-0 and class-1 samples (sampled with replacement).
                   Recommended for imbalanced datasets like Paderborn Stage-1.
        """
        n        = X_tr.shape[0]
        n_layers = len(self.weights)
        vel_w    = [np.zeros_like(W) for W in self.weights]
        vel_b    = [np.zeros_like(b) for b in self.biases]
        mu       = 0.9
        best_weights = [W.copy() for W in self.weights]
        best_biases  = [b.copy() for b in self.biases]
        best_loss    = np.inf
        no_improve   = 0
        rng = np.random.default_rng(seed)

        # Pre-compute per-class index arrays for balanced sampling
        if balanced:
            idx0 = np.where(y_tr == 0)[0]
            idx1 = np.where(y_tr == 1)[0]
            half = batch_size // 2

        for _ in range(epochs):

            if balanced:
                # Build an epoch of balanced batches
                # Each batch: half from class-0, half from class-1 (with replacement)
                n_batches = max(1, n // batch_size)
                batches = []
                for _ in range(n_batches):
                    b0 = rng.choice(idx0, size=half, replace=True)
                    b1 = rng.choice(idx1, size=half, replace=True)
                    batch = np.concatenate([b0, b1])
                    rng.shuffle(batch)
                    batches.append(batch)
            else:
                idx  = rng.permutation(n)
                batches = [idx[s:s + batch_size]
                           for s in range(0, n, batch_size)]

            for batch in batches:
                Xb = X_tr[batch].astype(np.float32)
                yb = y_tr[batch].astype(np.float32).reshape(-1, 1)

                # ── forward ───────────────────────────────────────────────────
                z_list, a_list = [], [Xb]
                h = Xb
                for i, (W, b) in enumerate(zip(self.weights, self.biases)):
                    z = h @ W + b
                    z_list.append(z)
                    h = np.maximum(z, 0.0) if i < n_layers - 1 else _sigmoid(z)
                    a_list.append(h)

                # ── standard BCE gradient: p - y ──────────────────────────────
                delta = a_list[-1] - yb

                # ── backward ──────────────────────────────────────────────────
                grads_w = [None] * n_layers
                grads_b = [None] * n_layers
                for i in range(n_layers - 1, -1, -1):
                    grads_w[i] = (a_list[i].T @ delta) / len(batch)
                    grads_b[i] = delta.mean(axis=0)
                    if i > 0:
                        delta = delta @ self.weights[i].T
                        delta = delta * (z_list[i - 1] > 0)

                # ── SGD + momentum ────────────────────────────────────────────
                for i in range(n_layers):
                    vel_w[i] = mu * vel_w[i] - lr * grads_w[i]
                    vel_b[i] = mu * vel_b[i] - lr * grads_b[i]
                    self.weights[i] += vel_w[i]
                    self.biases[i]  += vel_b[i]

            # ── validation loss & early stopping ──────────────────────────────
            val_loss = _bce(y_va.astype(np.float32), self.forward(X_va))
            if val_loss < best_loss - 1e-4:
                best_loss    = val_loss
                best_weights = [W.copy() for W in self.weights]
                best_biases  = [b.copy() for b in self.biases]
                no_improve   = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break

        self.weights = best_weights
        self.biases  = best_biases

    def param_count(self)        -> int: return sum(W.size + b.size for W, b in zip(self.weights, self.biases))
    def size_bytes(self, d: int = 4) -> int: return self.param_count() * d
    def estimated_macs(self)     -> int: return sum(W.shape[0] * W.shape[1] for W in self.weights)


# ── helpers ────────────────────────────────────────────────────────────────────

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _bce(y: np.ndarray, p: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_pos_weight(y: np.ndarray) -> float:
    """
    Kept for API compatibility. Not used internally — we use balanced
    batch sampling instead. Returns n_neg/n_pos for reference/logging.
    """
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    return n_neg / n_pos if n_pos > 0 else 1.0