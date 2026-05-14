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

# --- Data ---
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
scores  = [0.91, 0.89, 0.87, 0.88]

# --- Figure ---
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

x = np.arange(len(metrics))
bar_width = 0.45

bars = ax.bar(
    x, scores,
    width=bar_width,
    color=COLORS[:len(metrics)],
    edgecolor='black',
    linewidth=0.6,
    zorder=3,
)

# Annotate bars with values
for bar, score in zip(bars, scores):
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        bar.get_height() + 0.005,
        f"{score:.2f}",
        ha='center', va='bottom',
        fontsize=9, fontweight='bold'
    )

# Axes formatting
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Score")
ax.set_title("Overall Performance of Clinical Insight Bot on Preoperative Comorbidity Retrieval")
ax.set_ylim(0, 1.05)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

# Save
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_main_results.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")