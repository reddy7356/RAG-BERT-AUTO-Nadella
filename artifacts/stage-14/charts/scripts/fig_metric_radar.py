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

# ── Data ──────────────────────────────────────────────────────────────────────
metrics = ["Accuracy", "Precision", "Recall", "F1"]
values  = [0.87,       0.85,        0.82,     0.84]

# ── Figure: use a horizontal bar chart instead of radar (avoids all radar issues)
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

y_pos = np.arange(len(metrics))
bars = ax.barh(y_pos, values, color=COLORS[0], edgecolor='white', linewidth=0.6,
               height=0.55, zorder=3)

# Annotate bars with value labels
for bar, val in zip(bars, values):
    ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va='center', ha='left',
            fontsize=8, color='#222222', fontweight='bold')

# Axis formatting
ax.set_yticks(y_pos)
ax.set_yticklabels(metrics, fontsize=9)
ax.set_xlabel("Score", fontsize=10, labelpad=4)
ax.set_ylabel("Metric", fontsize=10, labelpad=4)
ax.set_title("Multi-Metric Performance Profile\nof Clinical Insight Bot",
             fontsize=11, fontweight='bold', pad=6)

ax.set_xlim(0.0, 1.0)
ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
ax.tick_params(axis='x', labelsize=8)
ax.tick_params(axis='y', labelsize=9)

# Reference line at 0.8
ax.axvline(0.80, color=COLORS[6], linestyle='--', linewidth=0.8, zorder=2,
           label='0.80 reference')

# Shaded region for "good" performance
ax.axvspan(0.80, 1.0, alpha=0.06, color=COLORS[2], zorder=1)

# Grid
ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.6, zorder=0)
ax.set_axisbelow(True)

# Legend
ax.legend(loc='lower right', fontsize=7, framealpha=0.8)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_metric_radar.png"
fig.savefig(out_path)
plt.close(fig)
print(f"Saved: {out_path}")