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
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Hardcoded precision-recall data at various operating thresholds ──────────
thresholds = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65,
                       0.70, 0.75, 0.80, 0.85, 0.90, 0.95])

recall    = np.array([0.97, 0.94, 0.91, 0.88, 0.84, 0.81, 0.77, 0.72,
                      0.66, 0.59, 0.50, 0.39, 0.26, 0.13])

precision = np.array([0.51, 0.58, 0.64, 0.69, 0.74, 0.77, 0.80, 0.83,
                      0.86, 0.88, 0.91, 0.93, 0.95, 0.97])

# AUC-PR via trapezoidal rule (recall must be sorted ascending for trapz)
sort_idx = np.argsort(recall)
auc_pr = np.trapz(precision[sort_idx], recall[sort_idx])

# ── Figure ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

# Scatter: colour-encode by threshold
sc = ax.scatter(recall, precision,
                c=thresholds,
                cmap='viridis',
                s=40,
                zorder=3,
                label='Operating threshold',
                edgecolors='k',
                linewidths=0.4)

# Thin connecting line to show the curve
ax.plot(recall, precision,
        color=COLORS[6], linewidth=0.8, linestyle='--', zorder=2, alpha=0.7)

# Ideal point
ax.scatter([1.0], [1.0],
           marker='*',
           s=120,
           color=COLORS[1],
           zorder=4,
           label='Ideal point (1, 1)',
           edgecolors='k',
           linewidths=0.4)

# Colorbar for threshold values
cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
cbar.set_label('Threshold', fontsize=7)
cbar.ax.tick_params(labelsize=7)

# AUC-PR annotation inside the plot (lower-left, away from data)
ax.text(0.04, 0.06,
        f'AUC-PR = {auc_pr:.3f}',
        transform=ax.transAxes,
        fontsize=7,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor='grey', alpha=0.8))

# Axis labels and title
ax.set_xlabel('Recall', fontsize=8)
ax.set_ylabel('Precision', fontsize=8)
ax.set_title('Precision-Recall Trade-off for Comorbidity Retrieval', fontsize=9)

# Axis limits — ensure ideal point is fully visible
ax.set_xlim(0.0, 1.08)
ax.set_ylim(0.45, 1.08)

# Grid
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.6)

# Legend outside data area
ax.legend(loc='lower right', fontsize=7,
          framealpha=0.9, edgecolor='grey')

# ── Save ─────────────────────────────────────────────────────────────────────
out_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_precision_recall_tradeoff.png"
fig.savefig(out_path)
plt.close(fig)
print(f"Saved: {out_path}")