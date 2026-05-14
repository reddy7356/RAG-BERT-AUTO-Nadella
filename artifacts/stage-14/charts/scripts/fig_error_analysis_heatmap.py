import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Academic styling
try:
    plt.style.use(['science', 'ieee'])
except Exception:
    try:
        plt.style.use(['seaborn-v0_8-whitegrid'])
    except Exception:
        pass  # Use default matplotlib style

# Colorblind-safe palette
COLORS = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB']
LINE_STYLES = ['-', '--', '-.', ':']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']

# Publication settings
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Comorbidity class labels ──────────────────────────────────────────────────
labels = [
    "Hypertension",
    "Diabetes",
    "CAD",
    "COPD",
    "CKD",
    "Obesity",
    "None",
]
n = len(labels)

# ── Hardcoded confusion matrix (raw counts) ───────────────────────────────────
# Rows = Actual, Columns = Predicted
cm_raw = np.array([
    [142,   4,   2,   1,   0,   3,   2],   # Hypertension
    [  3, 128,   1,   0,   2,   4,   1],   # Diabetes
    [  2,   1, 115,   3,   1,   0,   2],   # CAD
    [  1,   0,   2, 108,   3,   1,   1],   # COPD
    [  0,   3,   1,   2, 119,   0,   2],   # CKD
    [  4,   5,   0,   1,   0, 131,   3],   # Obesity
    [  1,   1,   2,   1,   2,   2, 156],   # None
], dtype=float)

# Row-normalise (recall per class)
row_sums = cm_raw.sum(axis=1, keepdims=True)
cm_norm = cm_raw / row_sums

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

# Use Blues colormap — strong diagonal contrast, print-friendly
cmap = plt.cm.Blues
im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cbar.set_label("Recall (row-normalised)", fontsize=9)
cbar.ax.tick_params(labelsize=8)

# ── Cell annotations ──────────────────────────────────────────────────────────
# Luminance-based contrast: use white text on dark cells, black on light
for i in range(n):
    for j in range(n):
        val_norm = cm_norm[i, j]
        # Relative luminance of the Blues colormap at this value
        rgba = cmap(val_norm)
        # sRGB luminance approximation
        lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        text_color = "white" if lum < 0.45 else "black"
        ax.text(
            j, i,
            f"{val_norm:.2f}",
            ha="center", va="center",
            fontsize=9,
            color=text_color,
            fontweight="bold" if i == j else "normal",
        )

# ── Tick labels ───────────────────────────────────────────────────────────────
ax.set_xticks(np.arange(n))
ax.set_yticks(np.arange(n))
ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
ax.set_yticklabels(labels, fontsize=9)

# ── Axis labels & title ───────────────────────────────────────────────────────
ax.set_xlabel("Predicted Comorbidity Label", fontsize=10, labelpad=6)
ax.set_ylabel("Actual Comorbidity Label", fontsize=10, labelpad=6)
ax.set_title(
    "Confusion Heatmap: Predicted vs. Actual Comorbidity Labels",
    fontsize=12,
    pad=8,
)

# Minor grid lines to separate cells
ax.set_xticks(np.arange(n) - 0.5, minor=True)
ax.set_yticks(np.arange(n) - 0.5, minor=True)
ax.grid(which="minor", color="white", linewidth=1.2)
ax.tick_params(which="minor", bottom=False, left=False)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_error_analysis_heatmap.png"
fig.savefig(out_path)
plt.close(fig)
print(f"Saved: {out_path}")