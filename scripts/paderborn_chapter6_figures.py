# paderborn_chapter6_figures_improved.py
"""
Improved publication-quality figures for Chapter 6 (Paderborn Results).

Outputs:
    Figure 6.1 — Balanced accuracy comparison across protocols/modalities
    Figure 6.2 — Representative cascade confusion matrices

Designed to better match the visual style used in the CWRU chapter:
- cleaner layout
- larger fonts
- blue/teal/orange grouped bars
- blue confusion matrix style
- clearer annotation

Usage:
    python paderborn_chapter6_figures_improved.py
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# =============================================================================
# Global style
# =============================================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
})

# CWRU-like palette
COLOR_VIB = "#1f4b99"   # deep blue
COLOR_MCS = "#1b7a8a"   # teal
COLOR_BOTH = "#f05a22"  # orange

# =============================================================================
# Hard-coded results from inference output
# =============================================================================

protocols = ["A", "B", "B_paper"]

summary = {
    "Stage 1": {
        "Vibration": [0.8497, 0.9088, 0.7717],
        "MCS":       [0.7965, 0.7550, 0.5180],
        "Both":      [0.9127, 0.9038, 0.7629],
    },
    "Stage 2": {
        "Vibration": [0.4853, 0.6355, 0.5831],
        "MCS":       [0.5570, 0.3057, 0.3502],
        "Both":      [0.5034, 0.5724, 0.5318],
    },
    "Cascade": {
        "Vibration": [0.5328, 0.6794, 0.5709],
        "MCS":       [0.5570, 0.4483, 0.2849],
        "Both":      [0.5896, 0.6903, 0.5441],
    }
}

summary_std = {
    "Stage 1": {
        "Vibration": [0.0, 0.0977, 0.1042],
        "MCS":       [0.0, 0.1092, 0.0581],
        "Both":      [0.0, 0.0938, 0.1043],
    },
    "Stage 2": {
        "Vibration": [0.0, 0.2788, 0.1483],
        "MCS":       [0.0, 0.1534, 0.0955],
        "Both":      [0.0, 0.3077, 0.1303],
    },
    "Cascade": {
        "Vibration": [0.0, 0.1303, 0.1101],
        "MCS":       [0.0, 0.1062, 0.0626],
        "Both":      [0.0, 0.1523, 0.1035],
    }
}

# Representative confusion matrices
# Chosen to show realistic, interpretable outcomes
# Left: Protocol B, vibration, Fold 3
# Right: Protocol B_paper, vibration, Combo 5

cm_left_counts = np.array([
    [238916,    10,    97],
    [     0, 26897, 13212],
    [     0,    21, 39783]
], dtype=float)
left_title = "Protocol B — Vibration"

cm_right_counts = np.array([
    [64871,  2515, 12355],
    [ 8282, 63674,  8013],
    [14834, 17857, 46915]
], dtype=float)
right_title = "Protocol B_paper — Vibration"

class_labels = ["Healthy", "IR-fault", "OR-fault"]

# =============================================================================
# Helpers
# =============================================================================

def normalise_rows(cm: np.ndarray) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, where=row_sums != 0)

def add_bar_labels(ax, bars, values):
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

# =============================================================================
# Figure 6.1 — grouped bar chart
# =============================================================================

def plot_balanced_accuracy_summary(save_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8), constrained_layout=True)

    stage_order = ["Stage 1", "Stage 2", "Cascade"]
    modality_order = ["Vibration", "MCS", "Both"]
    modality_colors = [COLOR_VIB, COLOR_MCS, COLOR_BOTH]

    x = np.arange(len(protocols))
    width = 0.24

    for ax, stage in zip(axes, stage_order):
        for i, (modality, color) in enumerate(zip(modality_order, modality_colors)):
            vals = summary[stage][modality]
            errs = summary_std[stage][modality]

            bars = ax.bar(
                x + (i - 1) * width,
                vals,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                yerr=errs,
                capsize=4,
                ecolor="black",
                label=modality
            )

            add_bar_labels(ax, bars, vals)

        ax.set_title(stage, weight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(protocols)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Balanced Accuracy")
        style_axes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=3,
        frameon=False
    )

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# =============================================================================
# Figure 6.2 — confusion matrices
# =============================================================================

def plot_single_confusion(ax, cm_counts: np.ndarray, title: str, cmap):
    cm_norm = normalise_rows(cm_counts)
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_title(title, weight="bold", pad=8)
    ax.set_xticks(np.arange(len(class_labels)))
    ax.set_yticks(np.arange(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=0)
    ax.set_yticklabels(class_labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            pct = 100.0 * cm_norm[i, j]
            count = int(cm_counts[i, j])
            label = f"{pct:.1f}%\n({count:,})"
            ax.text(
                j, i, label,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if cm_norm[i, j] > 0.55 else "#1a1a1a",
                fontweight="bold" if i == j else "semibold"
            )

    # subtle cell borders
    ax.set_xticks(np.arange(-.5, len(class_labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(class_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im

def plot_representative_confusions(save_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), constrained_layout=True)

    # slightly softer blue gradient to resemble the CWRU matrices
    blues_cmap = LinearSegmentedColormap.from_list(
        "custom_blues",
        ["#f7fbff", "#deebf7", "#9ecae1", "#4a90d9", "#08306b"]
    )

    im = plot_single_confusion(axes[0], cm_left_counts, left_title, blues_cmap)
    plot_single_confusion(axes[1], cm_right_counts, right_title, blues_cmap)

    cbar = fig.colorbar(im, ax=axes, fraction=0.046, pad=0.03)
    cbar.set_label("Row percentage (%)")
    cbar.set_ticks(np.linspace(0, 1, 6))
    cbar.set_ticklabels([f"{int(t*100)}" for t in np.linspace(0, 1, 6)])

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# =============================================================================
# Main
# =============================================================================

def main():
    out_dir = Path(__file__).resolve().parent

    fig1_path = out_dir / "figure_6_1_paderborn_balanced_accuracy_improved.png"
    fig2_path = out_dir / "figure_6_2_paderborn_confusion_matrices_improved.png"

    plot_balanced_accuracy_summary(fig1_path)
    plot_representative_confusions(fig2_path)

    print("Saved improved figures:")
    print(f"  {fig1_path}")
    print(f"  {fig2_path}")

if __name__ == "__main__":
    main()