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
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Hardcoded data ──────────────────────────────────────────────────────────
systems = [
    "Baseline NLP\nPipeline",
    "Manual Chart\nReview",
    "Clinical Insight\nBot (Proposed)",
]

precision = [0.71, 0.84, 0.89]
recall    = [0.63, 0.79, 0.87]
f1        = [0.67, 0.81, 0.88]

metrics      = ["Precision", "Recall", "F1 Score"]
metric_vals  = [precision, recall, f1]
metric_colors = [COLORS[0], COLORS[1], COLORS[2]]

n_systems = len(systems)
n_metrics = len(metrics)
x = np.arange(n_systems)
bar_width = 0.22
offsets = np.array([-1, 0, 1]) * bar_width

# ── Figure ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

bars_list = []
for i, (metric, vals, color) in enumerate(zip(metrics, metric_vals, metric_colors)):
    bars = ax.bar(
        x + offsets[i],
        vals,
        width=bar_width,
        color=color,
        label=metric,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    bars_list.append(bars)
    # Value labels on top of each bar
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.008,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="black",
        )

ax.set_xticks(x)
ax.set_xticklabels(systems)
ax.set_xlabel("System Configuration")
ax.set_ylabel("Score")
ax.set_title("Precision, Recall, and F1 Score Across System Configurations")
ax.set_ylim(0, 1.05)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

# Legend outside the data area
ax.legend(
    title="Metric",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    frameon=True,
    framealpha=0.9,
    edgecolor="#cccccc",
)

# ── Save ─────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_precision_recall.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")