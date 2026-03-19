from __future__ import annotations

import sys
import csv
import argparse
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    f1_score,
)

from src.evaluation import print_confusion_matrix

# ── Global figure styling: larger + bold text for report readability ─────────
matplotlib.rcParams["font.weight"] = "bold"
matplotlib.rcParams["axes.labelweight"] = "bold"
matplotlib.rcParams["axes.titleweight"] = "bold"
matplotlib.rcParams["figure.titleweight"] = "bold"

matplotlib.rcParams["font.size"] = 13
matplotlib.rcParams["axes.titlesize"] = 16
matplotlib.rcParams["axes.labelsize"] = 14
matplotlib.rcParams["xtick.labelsize"] = 13
matplotlib.rcParams["ytick.labelsize"] = 13
matplotlib.rcParams["legend.fontsize"] = 13
matplotlib.rcParams["figure.titlesize"] = 16
matplotlib.rcParams["axes.titlepad"] = 12

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIRS = {
    "vibration": ROOT / "outputs/paderborn_arrays_vib_wv",
    "mcs":       ROOT / "outputs/paderborn_arrays_mcs_wv",
    "both":      ROOT / "outputs/paderborn_arrays_both_wv",
}
MODELS_DIR   = ROOT / "outputs/trained_models"
N_FEATURES   = {"vibration": 53, "mcs": 53, "both": 106}

# ── Label constants — must match train_model_multi.py exactly ─────────────────
LABEL_HEALTHY = 0
LABEL_FAULT   = 1
LABEL_IR      = 0
LABEL_OR      = 1

# ── Bearing splits — must match train_model_multi.py exactly ──────────────────
_OR_TRAIN_A  = {"KA01", "KA05", "KA07"}
_IR_TRAIN_A  = {"KI01", "KI05", "KI07"}
_OR_REAL     = {"KA04", "KA15", "KA16", "KA22", "KA30"}
_IR_REAL     = {"KI04", "KI14", "KI16", "KI17", "KI18", "KI21"}
_HEALTHY     = {"K001", "K002", "K003", "K004", "K005", "K006"}
_OR_REAL_CV  = {"KA04", "KA15", "KA16", "KA22", "KA30"}
_IR_REAL_CV  = {"KI04", "KI14", "KI16", "KI18", "KI21"}

# Damage character labels for Protocol B folds — used for figure colouring
# Single-point higher severity folds (3, 4) vs hard folds (1, 2, 5)
_FOLD_DAMAGE_CHAR = {
    1: "Low-severity / distributed",
    2: "Low-severity / distributed",
    3: "Single-point (high severity)",
    4: "Single-point (high severity)",
    5: "Low-severity / distributed",
}

FIG_DIR: Path | None = None
CSV_DIR: Path | None = None


# ══════════════════════════════════════════════════════════════════════════════
# MLP FORWARD PASS
# ══════════════════════════════════════════════════════════════════════════════

def _load_weights(model_dir: Path, prefix: str):
    Ws, bs = [], []
    i = 0
    while (model_dir / f"{prefix}_W{i}.npy").exists():
        Ws.append(np.load(model_dir / f"{prefix}_W{i}.npy").astype(np.float32))
        bs.append(np.load(model_dir / f"{prefix}_b{i}.npy").astype(np.float32))
        i += 1
    if not Ws:
        raise FileNotFoundError(
            f"No weight files found for prefix '{prefix}' in {model_dir}"
        )
    return Ws, bs


def _mlp_predict(X: np.ndarray, Ws: list, bs: list) -> np.ndarray:
    h = X.astype(np.float32)
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if i < len(Ws) - 1:
            h = np.maximum(h, 0.0)
    return (h[:, 0] > 0.0).astype(np.int32)


# ══════════════════════════════════════════════════════════════════════════════
# SAVED MODEL LOADER
# ══════════════════════════════════════════════════════════════════════════════

class SavedModel:
    def __init__(self, model_dir: Path):
        d = Path(model_dir)
        if not d.exists():
            raise FileNotFoundError(f"Model directory not found: {d}")

        self.s1_W, self.s1_b = _load_weights(d, "s1")
        self.s2_W, self.s2_b = _load_weights(d, "s2")

        self.sc1_mean = np.load(d / "scaler_mean.npy").astype(np.float32)
        self.sc1_std  = np.load(d / "scaler_std.npy").astype(np.float32)

        sc2_path = d / "scaler2_mean.npy"
        if sc2_path.exists():
            self.sc2_mean      = np.load(d / "scaler2_mean.npy").astype(np.float32)
            self.sc2_std       = np.load(d / "scaler2_std.npy").astype(np.float32)
            self.sc2_available = True
        else:
            self.sc2_mean      = self.sc1_mean
            self.sc2_std       = self.sc1_std
            self.sc2_available = False

    def _sc1(self, X):
        return ((X - self.sc1_mean) / self.sc1_std).astype(np.float32)

    def _sc2(self, X):
        return ((X - self.sc2_mean) / self.sc2_std).astype(np.float32)

    def predict_s1(self, X_raw):
        return _mlp_predict(self._sc1(X_raw), self.s1_W, self.s1_b)

    def predict_s2_standalone(self, X_raw_fault):
        return _mlp_predict(self._sc2(X_raw_fault), self.s2_W, self.s2_b)

    def predict_cascade(self, X_raw):
        X_sc1   = self._sc1(X_raw)
        s1_pred = _mlp_predict(X_sc1, self.s1_W, self.s1_b)
        out     = np.zeros(len(X_raw), dtype=np.int32)
        fault_idx = np.where(s1_pred == LABEL_FAULT)[0]
        if len(fault_idx) > 0:
            out[fault_idx] = _mlp_predict(X_sc1[fault_idx], self.s2_W, self.s2_b) + 1
        return out


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(modality: str):
    d = DATA_DIRS[modality]
    if not d.exists():
        raise FileNotFoundError(
            f"Data directory not found: {d}\n"
            f"  → Run: python scripts/04_build_paderborn_arrays_multi.py"
        )

    n_feat = N_FEATURES[modality]
    X      = np.load(d / "X_paderborn.npy").astype(np.float32)
    y_raw  = np.load(d / "y_paderborn.npy")
    groups = np.load(d / "groups_paderborn.npy", allow_pickle=True)

    if X.shape[1] != n_feat:
        raise ValueError(
            f"Expected {n_feat} features, got {X.shape[1]} — "
            f"re-run 04_build_paderborn_arrays_multi.py for {modality}"
        )

    y_s1 = np.where(y_raw == 0, LABEL_HEALTHY, LABEL_FAULT).astype(np.int32)
    y_s2 = np.full(len(y_raw), -1, dtype=np.int32)
    y_s2[y_raw == 1] = LABEL_IR
    y_s2[y_raw == 2] = LABEL_OR

    print(f"\n  {'─'*56}")
    print(f"  Data : {d}")
    print(f"  Shape: {X.shape}   bearings: {sorted(set(groups.tolist()))}")
    print(f"  {'─'*56}")
    return X, y_s1, y_s2, groups


def gmask(groups, codes):
    return np.array([g in codes for g in groups])


# ══════════════════════════════════════════════════════════════════════════════
# METRICS HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def compute_classification_metrics(y_true, y_pred, labels):
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    return {
        "accuracy":           float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy":  float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision":    float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall":       float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1":           float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "weighted_recall":    float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "weighted_f1":        float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class_precision": prec,
        "per_class_recall":    rec,
        "per_class_f1":        f1,
        "per_class_support":   support,
    }


def print_detailed_metrics(metrics, class_names, indent="    "):
    print(f"{indent}Macro Precision  : {metrics['macro_precision']:.4f}")
    print(f"{indent}Macro Recall     : {metrics['macro_recall']:.4f}")
    print(f"{indent}Macro F1-score   : {metrics['macro_f1']:.4f}")
    print(f"{indent}Weighted F1-score: {metrics['weighted_f1']:.4f}")
    print(f"\n{indent}Per-class metrics")
    print(f"{indent}{'Class':<12}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for name, p, r, f1_val, s in zip(
        class_names,
        metrics["per_class_precision"],
        metrics["per_class_recall"],
        metrics["per_class_f1"],
        metrics["per_class_support"],
    ):
        print(f"{indent}{name:<12}{p:>12.4f}{r:>12.4f}{f1_val:>12.4f}{int(s):>12}")


def average_normalised_confusion_matrices(cms):
    norm_cms = []
    for cm in cms:
        denom = cm.sum(axis=1, keepdims=True).astype(np.float64)
        denom[denom == 0] = 1.0
        norm_cms.append(cm.astype(np.float64) / denom)
    return np.mean(norm_cms, axis=0)


def average_per_class_metrics(metric_dicts):
    prec = np.mean([m["per_class_precision"] for m in metric_dicts], axis=0)
    rec  = np.mean([m["per_class_recall"]    for m in metric_dicts], axis=0)
    f1   = np.mean([m["per_class_f1"]        for m in metric_dicts], axis=0)
    return prec, rec, f1


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_dirs():
    if FIG_DIR is None or CSV_DIR is None:
        raise RuntimeError("FIG_DIR and CSV_DIR must be initialised in main().")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)


def _normalise_cm(cm):
    denom = cm.sum(axis=1, keepdims=True).astype(np.float64)
    denom[denom == 0] = 1.0
    return cm.astype(np.float64) / denom


def _apply_bold_style(ax, title_size=16, label_size=14, tick_size=13):
    """Apply consistent bold styling to all text elements on an Axes."""
    if ax.get_title():
        ax.set_title(ax.get_title(), fontsize=title_size, fontweight="bold", pad=12)
    if ax.get_xlabel():
        ax.set_xlabel(ax.get_xlabel(), fontsize=label_size, fontweight="bold")
    if ax.get_ylabel():
        ax.set_ylabel(ax.get_ylabel(), fontsize=label_size, fontweight="bold")
    for lbl in ax.get_xticklabels():
        lbl.set_fontsize(tick_size)
        lbl.set_fontweight("bold")
    for lbl in ax.get_yticklabels():
        lbl.set_fontsize(tick_size)
        lbl.set_fontweight("bold")
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(tick_size)
            text.set_fontweight("bold")


def _draw_cm_on_ax(ax, cm_norm, class_names, title, cbar_label,
                   title_size=16, label_size=14, tick_size=13, cell_size=14):
    """Render a normalised confusion matrix onto an existing Axes."""
    im = ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=tick_size, fontweight="bold")
    ax.set_yticklabels(class_names, fontsize=tick_size, fontweight="bold")
    ax.set_xlabel("Predicted class", fontsize=label_size, fontweight="bold")
    ax.set_ylabel("True class", fontsize=label_size, fontweight="bold")
    ax.set_title(title, fontsize=title_size, fontweight="bold", pad=12)

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            val   = cm_norm[i, j]
            color = "white" if val >= 0.55 else "black"
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=color, fontsize=cell_size, fontweight="bold"
            )

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im, cbar_label


def save_avg_cm_figure(avg_cm, class_names, title, out_path):
    """Single confusion matrix figure — bold, high-res, Word-readable."""
    _ensure_dirs()
    fig, ax = plt.subplots(figsize=(6.8, 5.8), constrained_layout=True)
    im, cbar_label = _draw_cm_on_ax(
        ax, avg_cm, class_names, title,
        cbar_label="Mean row-normalised proportion",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(cbar_label, rotation=90, fontsize=13, fontweight="bold")
    cbar.ax.tick_params(labelsize=12)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")

    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_combined_s1_cascade_cm(s1_cm_norm, cascade_cm_norm,
                                 s1_class_names, cascade_class_names,
                                 out_path):
    """
    Combined figure: Stage-1 and cascade confusion matrices side by side.
    (a) Stage-1 Healthy/Fault 2×2
    (b) Cascade Healthy/IR-fault/OR-fault 3×3
    """
    _ensure_dirs()
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14.5, 6.2),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1.35]},
    )

    _, _ = _draw_cm_on_ax(
        axes[0], s1_cm_norm, s1_class_names,
        title="(a)  Stage-1: Healthy vs Fault",
        cbar_label="",
        title_size=16, label_size=14, tick_size=13, cell_size=15,
    )

    im2, _ = _draw_cm_on_ax(
        axes[1], cascade_cm_norm, cascade_class_names,
        title="(b)  Cascade: Healthy / IR-fault / OR-fault",
        cbar_label="",
        title_size=16, label_size=14, tick_size=13, cell_size=14,
    )

    cbar = fig.colorbar(im2, ax=axes.tolist(), fraction=0.025, pad=0.02)
    cbar.ax.set_ylabel(
        "Mean row-normalised proportion",
        rotation=90, fontsize=13, fontweight="bold"
    )
    cbar.ax.tick_params(labelsize=12)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")

    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_avg_prf_figure(prec, rec, f1, class_names, title, out_path):
    """Per-class precision / recall / F1 bar chart — bold, high-res."""
    _ensure_dirs()
    x     = np.arange(len(class_names))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)
    bars1 = ax.bar(x - width, prec, width, label="Precision",  color="#2c7bb6")
    bars2 = ax.bar(x,         rec,  width, label="Recall",     color="#1a9641")
    bars3 = ax.bar(x + width, f1,   width, label="F1-score",   color="#d7191c")

    ax.set_ylim(0.0, 1.10)
    ax.set_ylabel("Mean score across folds", fontsize=14, fontweight="bold")
    ax.set_xlabel("Class", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for lbl in ax.get_yticklabels():
        lbl.set_fontsize(13)
        lbl.set_fontweight("bold")
    legend = ax.get_legend()
    if legend:
        for t in legend.get_texts():
            t.set_fontsize(13)
            t.set_fontweight("bold")

    for bars in [bars1, bars2, bars3]:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11, fontweight="bold")

    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_modality_summary_chart(rows, title, out_path):
    """
    Figure 6.2 — Protocol B S1 and S2 BAcc grouped by modality.
    """
    _ensure_dirs()
    modalities  = ["vibration", "mcs", "both"]
    mod_labels  = ["Vibration", "MCS", "Both"]
    colours     = {"Stage 1": "#2c7bb6", "Stage 2": "#d7191c"}
    stage_keys  = [("Stage 1", "s1_bacc"), ("Stage 2", "s2_bacc")]

    x     = np.arange(len(modalities))
    width = 0.32

    fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)
    offsets = [-width / 2, width / 2]

    for (stage_label, key), offset in zip(stage_keys, offsets):
        vals = []
        for mod in modalities:
            row = next((r for r in rows if r["modality"] == mod), None)
            vals.append(row[key] if row is not None else np.nan)
        bars = ax.bar(
            x + offset, vals, width, label=stage_label,
            color=colours[stage_label], edgecolor="white", linewidth=0.8
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=11, fontweight="bold")

    ax.set_ylim(0.0, 1.10)
    ax.set_ylabel("Mean balanced accuracy", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(mod_labels, fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for lbl in ax.get_yticklabels():
        lbl.set_fontsize(13)
        lbl.set_fontweight("bold")
    legend = ax.get_legend()
    if legend:
        for t in legend.get_texts():
            t.set_fontsize(13)
            t.set_fontweight("bold")

    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_protB_fold_s2_bacc(fold_s2_baccs, title, out_path):
    """
    Figure 6.1 — Protocol B Stage-2 BAcc per fold (vibration only).
    """
    from matplotlib.patches import Patch
    _ensure_dirs()
    folds   = list(range(1, len(fold_s2_baccs) + 1))
    colours = [
        "#d7191c" if _FOLD_DAMAGE_CHAR.get(f, "") == "Low-severity / distributed"
        else "#2c7bb6"
        for f in folds
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)
    bars = ax.bar(
        folds, fold_s2_baccs, color=colours,
        edgecolor="white", linewidth=0.8, width=0.55
    )
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=11, fontweight="bold")

    mean_val = float(np.mean(fold_s2_baccs))
    ax.axhline(
        mean_val, color="black", linestyle="--", linewidth=1.5,
        label=f"Mean = {mean_val:.3f}"
    )

    legend_elements = [
        Patch(facecolor="#2c7bb6", label="Single-point (high severity)"),
        Patch(facecolor="#d7191c", label="Low-severity / distributed"),
    ]
    ax.legend(handles=legend_elements, frameon=False, fontsize=13, loc="upper left")

    ax.set_ylim(0.0, 1.10)
    ax.set_xlabel("Fold", fontsize=14, fontweight="bold")
    ax.set_ylabel("Stage-2 balanced accuracy", fontsize=14, fontweight="bold")
    ax.set_xticks(folds)
    ax.set_xticklabels([str(f) for f in folds], fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for lbl in ax.get_yticklabels():
        lbl.set_fontsize(13)
        lbl.set_fontweight("bold")
    legend = ax.get_legend()
    if legend:
        for t in legend.get_texts():
            t.set_fontsize(13)
            t.set_fontweight("bold")

    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_protB_cascade_prf_figure(cascade_results_list, title, out_path):
    """
    Protocol B (vibration) cascade per-class precision / recall / F1,
    averaged across folds. Three classes: Healthy / IR-fault / OR-fault.
    Matches the CWRU Section 5 bar chart style. Bold, 400 dpi, no reference line.
    """
    _ensure_dirs()

    prec = np.mean([r["per_class_precision"] for r in cascade_results_list], axis=0)
    rec  = np.mean([r["per_class_recall"]    for r in cascade_results_list], axis=0)
    f1   = np.mean([r["per_class_f1"]        for r in cascade_results_list], axis=0)
    class_names = ["Healthy", "IR-fault", "OR-fault"]

    x     = np.arange(len(class_names))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)

    bars1 = ax.bar(x - width, prec, width, label="Precision",  color="#2c7bb6")
    bars2 = ax.bar(x,         rec,  width, label="Recall",     color="#1a9641")
    bars3 = ax.bar(x + width, f1,   width, label="F1-score",   color="#d7191c")

    ax.set_ylim(0.0, 1.10)
    ax.set_ylabel("Mean score across folds", fontsize=14, fontweight="bold")
    ax.set_xlabel("Fault class", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for lbl in ax.get_yticklabels():
        lbl.set_fontsize(13)
        lbl.set_fontweight("bold")
    legend = ax.get_legend()
    if legend:
        for t in legend.get_texts():
            t.set_fontsize(13)
            t.set_fontweight("bold")

    for bars in [bars1, bars2, bars3]:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11, fontweight="bold")

    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# CSV HELPER
# ══════════════════════════════════════════════════════════════════════════════

def write_csv(path, fieldnames, rows):
    _ensure_dirs()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def eval_s1(model, X_raw, y_s1_te, label):
    y_pred  = model.predict_s1(X_raw)
    cm      = confusion_matrix(y_s1_te, y_pred, labels=[LABEL_HEALTHY, LABEL_FAULT])
    metrics = compute_classification_metrics(y_s1_te, y_pred, labels=[LABEL_HEALTHY, LABEL_FAULT])

    print(f"\n  {label}")
    print(f"    Accuracy         : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.1f}%)")
    print(f"    Balanced Accuracy: {metrics['balanced_accuracy']:.4f}  ({metrics['balanced_accuracy']*100:.1f}%)")
    print_detailed_metrics(metrics, ["Healthy", "Fault"])
    print_confusion_matrix(cm, ["Healthy", "Fault"], "    Confusion matrix")

    return {**metrics, "confusion_matrix": cm, "y_true": y_s1_te, "y_pred": y_pred}


def eval_s2(model, X_raw_fault, y_s2_te, label):
    if not model.sc2_available:
        print(
            f"\n  [NOTE] scaler2 not saved for this model — standalone S2 result "
            f"uses sc1 as fallback and may differ slightly from training. "
            f"Re-run training with the updated train_model_multi.py to fix."
        )

    y_pred  = model.predict_s2_standalone(X_raw_fault)
    cm      = confusion_matrix(y_s2_te, y_pred, labels=[LABEL_IR, LABEL_OR])
    metrics = compute_classification_metrics(y_s2_te, y_pred, labels=[LABEL_IR, LABEL_OR])

    print(f"\n  {label}")
    print(f"    Accuracy         : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.1f}%)")
    print(f"    Balanced Accuracy: {metrics['balanced_accuracy']:.4f}  ({metrics['balanced_accuracy']*100:.1f}%)")
    print_detailed_metrics(metrics, ["IR-fault", "OR-fault"])
    print_confusion_matrix(cm, ["IR-fault", "OR-fault"], "    Confusion matrix")

    return {**metrics, "confusion_matrix": cm, "y_true": y_s2_te, "y_pred": y_pred}


def eval_cascade(model, X_raw, y_s1_te, y_s2_te, label):
    y_pred = model.predict_cascade(X_raw)
    y_true = np.zeros(len(X_raw), dtype=np.int32)
    y_true[y_s2_te == LABEL_IR] = 1
    y_true[y_s2_te == LABEL_OR] = 2

    cm      = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    metrics = compute_classification_metrics(y_true, y_pred, labels=[0, 1, 2])

    tag = f"Cascaded (3-class) {label}".strip()
    print(f"\n  {tag}")
    print(f"    Accuracy         : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.1f}%)")
    print(f"    Balanced Accuracy: {metrics['balanced_accuracy']:.4f}  ({metrics['balanced_accuracy']*100:.1f}%)")
    print_detailed_metrics(metrics, ["Healthy", "IR-fault", "OR-fault"])
    print_confusion_matrix(cm, ["Healthy", "IR-fault", "OR-fault"], "    Confusion matrix")

    return {**metrics, "confusion_matrix": cm, "y_true": y_true, "y_pred": y_pred}


def _section(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


# ══════════════════════════════════════════════════════════════════════════════
# PROTOCOL A
# ══════════════════════════════════════════════════════════════════════════════

def run_protocol_A(X, y_s1, y_s2, groups, modality):
    _section(f"PROTOCOL A — Artificial -> Real transfer  [{modality}]")
    print("  Train: healthy + KA01/05/07 (artificial OR) + KI01/05/07 (artificial IR)")
    print("  Test : healthy + real OR (KA04/15/16/22/30) + real IR (KI04/14/16/17/18/21)")

    model_dir = MODELS_DIR / f"protA_{modality}"
    if not model_dir.exists():
        print(f"\n  [SKIP] Model not found: {model_dir}")
        return None

    model = SavedModel(model_dir)

    te_s1 = gmask(groups, _HEALTHY | _OR_REAL | _IR_REAL)
    te_s2 = gmask(groups, _OR_REAL | _IR_REAL)

    X_te      = X[te_s1]
    y_s1_te   = y_s1[te_s1]
    y_s2_te   = y_s2[te_s1]
    y_s2_only = y_s2[te_s2]

    print(f"\n  Test windows — S1: {te_s1.sum():,}   S2 (fault-only): {te_s2.sum():,}")

    r1 = eval_s1(model, X_te, y_s1_te, "Stage-1 results")
    r2 = eval_s2(model, X[te_s2], y_s2_only, "Stage-2 results")
    rc = eval_cascade(model, X_te, y_s1_te, y_s2_te, "")

    return {"s1": r1, "s2": r2, "cascade": rc}


# ══════════════════════════════════════════════════════════════════════════════
# PROTOCOL B
# ══════════════════════════════════════════════════════════════════════════════

def run_protocol_B(X, y_s1, y_s2, groups, modality):
    _section(f"PROTOCOL B — Real damage 5-fold CV  [{modality}]")
    print("  Scheme : 5 folds, 1 OR + 1 IR bearing held out per fold")
    print(f"  OR     : {sorted(_OR_REAL_CV)}")
    print(f"  IR     : {sorted(_IR_REAL_CV)}")

    or_folds = sorted(_OR_REAL_CV)
    ir_folds = sorted(_IR_REAL_CV)

    s1_baccs, s2_baccs, casc_baccs         = [], [], []
    s1_macro_f1s, s2_macro_f1s, casc_macro_f1s = [], [], []
    fold_rows       = []
    cascade_results = []
    s1_results      = []

    for fold_i, (or_te, ir_te) in enumerate(zip(or_folds, ir_folds)):
        te_fault = {or_te, ir_te}
        te_codes = _HEALTHY | te_fault

        model_dir = MODELS_DIR / f"protB_{modality}_fold{fold_i+1}"
        if not model_dir.exists():
            print(f"\n  [SKIP] Fold {fold_i+1}: model not found: {model_dir}")
            continue

        model = SavedModel(model_dir)

        tb_path = model_dir / "test_bearings.txt"
        if tb_path.exists():
            saved = set(tb_path.read_text().strip().splitlines())
            if saved != te_fault:
                print(
                    f"\n  [WARN] Fold {fold_i+1}: test_bearings.txt "
                    f"{sorted(saved)} != expected {sorted(te_fault)}"
                )

        te_s1     = gmask(groups, te_codes)
        te_s2     = gmask(groups, te_fault)
        X_te      = X[te_s1]
        y_s1_te   = y_s1[te_s1]
        y_s2_te   = y_s2[te_s1]
        y_s2_only = y_s2[te_s2]

        print(f"\n  Fold {fold_i+1}/5  test: {sorted(te_fault)}")
        print(f"  Windows — S1: {te_s1.sum():,}   S2 (fault-only): {te_s2.sum():,}")

        r1 = eval_s1(model, X_te, y_s1_te, f"Stage-1 fold {fold_i+1}")
        r2 = eval_s2(model, X[te_s2], y_s2_only, f"Stage-2 fold {fold_i+1}")
        rc = eval_cascade(model, X_te, y_s1_te, y_s2_te, f"fold {fold_i+1}")

        s1_baccs.append(r1["balanced_accuracy"])
        s2_baccs.append(r2["balanced_accuracy"])
        casc_baccs.append(rc["balanced_accuracy"])
        s1_macro_f1s.append(r1["macro_f1"])
        s2_macro_f1s.append(r2["macro_f1"])
        casc_macro_f1s.append(rc["macro_f1"])

        fold_rows.append({
            "fold":           fold_i + 1,
            "test_or":        or_te,
            "test_ir":        ir_te,
            "damage_char":    _FOLD_DAMAGE_CHAR.get(fold_i + 1, ""),
            "s1_accuracy":    r1["accuracy"],
            "s1_bacc":        r1["balanced_accuracy"],
            "s1_macro_f1":    r1["macro_f1"],
            "s2_accuracy":    r2["accuracy"],
            "s2_bacc":        r2["balanced_accuracy"],
            "s2_macro_f1":    r2["macro_f1"],
            "cascade_accuracy": rc["accuracy"],
            "cascade_bacc":   rc["balanced_accuracy"],
            "cascade_macro_f1": rc["macro_f1"],
        })

        cascade_results.append({"fold": fold_i + 1, **rc})
        s1_results.append({"fold": fold_i + 1, **r1})

    if s1_baccs:
        print(f"\n  {'─'*50}")
        print(f"  Protocol B Summary [{modality}]")
        print(f"  Stage-1  mean BAcc={np.mean(s1_baccs):.4f}  std={np.std(s1_baccs):.4f} | mean Macro-F1={np.mean(s1_macro_f1s):.4f}")
        print(f"  Stage-2  mean BAcc={np.mean(s2_baccs):.4f}  std={np.std(s2_baccs):.4f} | mean Macro-F1={np.mean(s2_macro_f1s):.4f}")
        print(f"  Cascade  mean BAcc={np.mean(casc_baccs):.4f}  std={np.std(casc_baccs):.4f} | mean Macro-F1={np.mean(casc_macro_f1s):.4f}")

    return {
        "s1_baccs":         s1_baccs,
        "s2_baccs":         s2_baccs,
        "casc_baccs":       casc_baccs,
        "s1_macro_f1s":     s1_macro_f1s,
        "s2_macro_f1s":     s2_macro_f1s,
        "casc_macro_f1s":   casc_macro_f1s,
        "fold_rows":        fold_rows,
        "cascade_results":  cascade_results,
        "s1_results":       s1_results,
    }


# ══════════════════════════════════════════════════════════════════════════════
# EXPORT: TABLES AND FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def export_summary_tables_and_figures(results_by_protocol: dict):
    protocol_a_rows = []
    protocol_b_rows = []

    for modality in ["vibration", "mcs", "both"]:
        a = results_by_protocol.get("A", {}).get(modality)
        if a is not None:
            protocol_a_rows.append({
                "modality":        modality,
                "s1_accuracy":     a["s1"]["accuracy"],
                "s1_bacc":         a["s1"]["balanced_accuracy"],
                "s1_macro_f1":     a["s1"]["macro_f1"],
                "s2_accuracy":     a["s2"]["accuracy"],
                "s2_bacc":         a["s2"]["balanced_accuracy"],
                "s2_macro_f1":     a["s2"]["macro_f1"],
                "cascade_accuracy": a["cascade"]["accuracy"],
                "cascade_bacc":    a["cascade"]["balanced_accuracy"],
                "cascade_macro_f1": a["cascade"]["macro_f1"],
            })

        b = results_by_protocol.get("B", {}).get(modality)
        if b is not None and b["s1_baccs"]:
            protocol_b_rows.append({
                "modality":        modality,
                "s1_bacc":         float(np.mean(b["s1_baccs"])),
                "s1_std":          float(np.std(b["s1_baccs"])),
                "s2_bacc":         float(np.mean(b["s2_baccs"])),
                "s2_std":          float(np.std(b["s2_baccs"])),
                "cascade_bacc":    float(np.mean(b["casc_baccs"])),
                "cascade_std":     float(np.std(b["casc_baccs"])),
                "s1_macro_f1":     float(np.mean(b["s1_macro_f1s"])),
                "s2_macro_f1":     float(np.mean(b["s2_macro_f1s"])),
                "cascade_macro_f1": float(np.mean(b["casc_macro_f1s"])),
            })
            write_csv(
                CSV_DIR / f"protocolB_{modality}_fold_metrics.csv",
                ["fold", "test_or", "test_ir", "damage_char",
                 "s1_accuracy", "s1_bacc", "s1_macro_f1",
                 "s2_accuracy", "s2_bacc", "s2_macro_f1",
                 "cascade_accuracy", "cascade_bacc", "cascade_macro_f1"],
                b["fold_rows"],
            )

    if protocol_a_rows:
        write_csv(
            CSV_DIR / "protocolA_summary.csv",
            ["modality", "s1_accuracy", "s1_bacc", "s1_macro_f1",
             "s2_accuracy", "s2_bacc", "s2_macro_f1",
             "cascade_accuracy", "cascade_bacc", "cascade_macro_f1"],
            protocol_a_rows,
        )

    if protocol_b_rows:
        write_csv(
            CSV_DIR / "protocolB_summary.csv",
            ["modality", "s1_bacc", "s1_std", "s2_bacc", "s2_std",
             "cascade_bacc", "cascade_std",
             "s1_macro_f1", "s2_macro_f1", "cascade_macro_f1"],
            protocol_b_rows,
        )

    b_vib = results_by_protocol.get("B", {}).get("vibration")
    if (b_vib is not None
            and b_vib.get("s1_results")
            and b_vib.get("cascade_results")):
        avg_s1_cm = average_normalised_confusion_matrices(
            [r["confusion_matrix"] for r in b_vib["s1_results"]]
        )
        avg_casc_cm = average_normalised_confusion_matrices(
            [r["confusion_matrix"] for r in b_vib["cascade_results"]]
        )
        save_combined_s1_cascade_cm(
            avg_s1_cm,
            avg_casc_cm,
            s1_class_names=["Healthy", "Fault"],
            cascade_class_names=["Healthy", "IR-fault", "OR-fault"],
            out_path=FIG_DIR / "figure_6_1_protocolB_vib_s1_cascade_cm_combined.png",
        )
    if b_vib is not None and b_vib["s2_baccs"]:
        save_protB_fold_s2_bacc(
            b_vib["s2_baccs"],
            "Protocol B (vibration) — Stage-2 balanced accuracy per fold",
            FIG_DIR / "figure_6_1_protocolB_vib_fold_s2_bacc.png",
        )

    if protocol_b_rows:
        save_modality_summary_chart(
            protocol_b_rows,
            "Protocol B — Stage-1 and Stage-2 balanced accuracy by modality",
            FIG_DIR / "figure_6_2_protocolB_modality_s1_s2_bacc.png",
        )

    # Figure 6.3 — Protocol B vibration cascade per-class precision/recall/F1
    if b_vib is not None and b_vib.get("cascade_results"):
        save_protB_cascade_prf_figure(
            b_vib["cascade_results"],
            "Protocol B (vibration) — Cascade mean per-class precision / recall / F1",
            FIG_DIR / "figure_6_3_protocolB_vib_cascade_prf.png",
        )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global FIG_DIR, CSV_DIR

    parser = argparse.ArgumentParser(
        description="Inference on saved Paderborn MLP models (exact training replication).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--protocol", choices=["A", "B"],
                        help="Only run this protocol (default: both)")
    parser.add_argument("--modality", choices=["vibration", "mcs", "both"],
                        help="Only run this modality (default: all three)")
    parser.add_argument("--no_figures", action="store_true",
                        help="Skip CSV / PNG export and only print console output.")
    args = parser.parse_args()

    protocols  = [args.protocol] if args.protocol else ["A", "B"]
    modalities = [args.modality] if args.modality else ["vibration", "mcs", "both"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ts      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log     = MODELS_DIR / f"inference_results_{ts}.txt"
    FIG_DIR = ROOT / "outputs/figures"
    CSV_DIR = MODELS_DIR / f"inference_tables_{ts}"
    _stdout = sys.stdout

    class _Tee:
        def __init__(self, path):
            self._f = open(path, "w", encoding="utf-8")
        def write(self, s):
            _stdout.write(s)
            self._f.write(s)
        def flush(self):
            _stdout.flush()
            self._f.flush()
        def close(self):
            sys.stdout = _stdout
            self._f.close()

    tee = _Tee(log)
    sys.stdout = tee

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Paderborn MLP — Inference (no retraining)                  ║")
    print("║  Exact replication of train_model_multi.py evaluation       ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"\n  Protocols  : {protocols}")
    print(f"  Modalities : {modalities}")
    print(f"  Log        : {log}")
    if not args.no_figures:
        print(f"  Figures    : {FIG_DIR}")
        print(f"  Tables     : {CSV_DIR}")

    results_by_protocol = {"A": {}, "B": {}}

    for modality in modalities:
        print(f"\n{'█'*70}")
        print(f"  MODALITY: {modality.upper()}")
        print(f"{'█'*70}")

        try:
            X, y_s1, y_s2, groups = load_data(modality)
        except (FileNotFoundError, ValueError) as e:
            print(f"\n  [SKIP] {e}")
            continue

        for protocol in protocols:
            if protocol == "A":
                results_by_protocol["A"][modality] = run_protocol_A(X, y_s1, y_s2, groups, modality)
            elif protocol == "B":
                results_by_protocol["B"][modality] = run_protocol_B(X, y_s1, y_s2, groups, modality)

    if not args.no_figures:
        export_summary_tables_and_figures(results_by_protocol)
        print(f"\n  Figure outputs saved to:\n  {FIG_DIR}")
        print(f"\n  Table outputs saved to:\n  {CSV_DIR}")

    print(f"\n  Done. Results saved to:\n  {log}")
    tee.close()


if __name__ == "__main__":
    main()