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
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Hardcoded data ──────────────────────────────────────────────────────────
# Comorbidity categories with precision / recall values at various thresholds
categories = [
    "Diabetes",
    "Hypertension",
    "Heart Disease",
    "COPD",
    "Depression",
    "Obesity",
    "CKD",
]

recall    = np.array([0.82, 0.88, 0.75, 0.70, 0.78, 0.85, 0.72])
precision = np.array([0.91, 0.86, 0.89, 0.84, 0.80, 0.83, 0.88])

# F1 scores (used for marker size)
f1 = 2 * precision * recall / (precision + recall)

# ── Figure ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

# Background grid
ax.set_axisbelow(True)
ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6, color='#CCCCCC')

# Scatter points — size proportional to F1
scatter_sizes = (f1 * 200).astype(float)

for i, (cat, r, p, sz) in enumerate(zip(categories, recall, precision, scatter_sizes)):
    ax.scatter(r, p,
               s=sz,
               color=COLORS[i % len(COLORS)],
               marker=MARKERS[i % len(MARKERS)],
               edgecolors='white',
               linewidths=0.5,
               zorder=4,
               label=f"{cat} (F1={f1[i]:.2f})")

# Annotate each point with category abbreviation
abbrev = ["DM", "HTN", "HD", "COPD", "Dep", "Ob", "CKD"]
for i, (r, p, ab) in enumerate(zip(recall, precision, abbrev)):
    ax.annotate(ab,
                xy=(r, p),
                xytext=(4, 4),
                textcoords='offset points',
                fontsize=8,
                color=COLORS[i % len(COLORS)],
                fontweight='bold')

# Ideal point marker
ax.scatter(1.0, 1.0,
           s=120,
           marker='*',
           color='#BBBBBB',
           edgecolors='#555555',
           linewidths=0.8,
           zorder=5,
           label='Ideal point')
ax.annotate('Ideal',
            xy=(1.0, 1.0),
            xytext=(-28, -12),
            textcoords='offset points',
            fontsize=8,
            color='#555555')

# Axis limits with padding
ax.set_xlim(0.60, 1.05)
ax.set_ylim(0.70, 1.05)

# Labels and title
ax.set_xlabel("Recall", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_title("Precision vs. Recall Trade-off\nfor Comorbidity Detection", fontsize=12)

# Legend outside the data area
ax.legend(bbox_to_anchor=(1.02, 1.0),
          loc='upper left',
          borderaxespad=0,
          frameon=True,
          framealpha=0.9,
          edgecolor='#CCCCCC')

# ── Save ─────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_precision_recall_tradeoff.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")