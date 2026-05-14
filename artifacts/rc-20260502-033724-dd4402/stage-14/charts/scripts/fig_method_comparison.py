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
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Data ──────────────────────────────────────────────────────────────────────
methods = ["Keyword\nSearch", "Rule-Based\nNLP", "Standard\nLLM", "Clinical\nInsight Bot"]
precision = [0.61, 0.68, 0.74, 0.87]
recall    = [0.54, 0.63, 0.71, 0.85]
f1        = [0.57, 0.65, 0.72, 0.86]

metrics      = ["Precision", "Recall", "F1-Score"]
metric_data  = [precision, recall, f1]
metric_colors = [COLORS[0], COLORS[1], COLORS[2]]

n_methods = len(methods)
n_metrics = len(metrics)
x = np.arange(n_methods)
bar_width = 0.22
offsets = np.array([-1, 0, 1]) * bar_width

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

# Highlight the proposed method column
proposed_idx = n_methods - 1
ax.axvspan(
    x[proposed_idx] - 0.42, x[proposed_idx] + 0.42,
    color='#CCCCCC', alpha=0.30, zorder=0, linewidth=0
)

# Draw bars
bars_list = []
for m_idx, (metric, data, color) in enumerate(zip(metrics, metric_data, metric_colors)):
    bars = ax.bar(
        x + offsets[m_idx], data,
        width=bar_width,
        color=color,
        edgecolor='white',
        linewidth=0.6,
        label=metric,
        zorder=3
    )
    bars_list.append(bars)
    # Value labels above bars
    for bar, val in zip(bars, data):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.012,
            f"{val:.2f}",
            ha='center', va='bottom',
            fontsize=9, color='#333333',
            zorder=4
        )

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=10)
ax.set_xlabel("Method", fontsize=10, labelpad=4)
ax.set_ylabel("Score", fontsize=10, labelpad=4)
ax.set_title(
    "Clinical Insight Bot vs. Baseline Methods on Comorbidity Detection",
    fontsize=12, pad=6
)
ax.set_ylim(0.0, 1.05)
ax.yaxis.grid(True, linestyle='--', linewidth=0.6, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

# Annotate proposed method
ax.annotate(
    "Proposed",
    xy=(x[proposed_idx], 0.92),
    ha='center', va='bottom',
    fontsize=8.5, color='#555555',
    style='italic'
)

# Legend outside plot area
ax.legend(
    title="Metric",
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    frameon=True,
    framealpha=0.9,
    edgecolor='#CCCCCC'
)

# Remove top/right spines for cleanliness
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ── Save ──────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/rc-20260502-033724-dd4402/stage-14/charts/fig_method_comparison.png"
fig.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.15)
plt.close(fig)
print(f"Saved: {output_path}")