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

# --- Data ---
metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
values = [0.87, 0.85, 0.82, 0.836]  # Hardcoded performance scores

N = len(metrics)

# Compute angle for each metric
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
# Close the polygon
angles += angles[:1]
values_plot = values + values[:1]

# --- Figure ---
fig, ax = plt.subplots(
    figsize=(3.5, 3.0),
    subplot_kw=dict(polar=True),
    constrained_layout=True
)

# Draw the filled polygon
ax.fill(angles, values_plot, color=COLORS[0], alpha=0.25)
ax.plot(angles, values_plot, color=COLORS[0], linewidth=1.5, linestyle='-', marker='o', markersize=4)

# Set the labels for each metric
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=8)

# Set radial limits and ticks
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=6, color='grey')
ax.yaxis.set_tick_params(labelsize=6)

# Gridline styling
ax.grid(color='grey', linestyle='--', linewidth=0.5, alpha=0.6)
ax.spines['polar'].set_color('grey')
ax.spines['polar'].set_linewidth(0.5)

# Annotate each point with its value
for angle, val, label in zip(angles[:-1], values, metrics):
    offset = 0.07
    ax.text(
        angle, val + offset, f'{val:.2f}',
        ha='center', va='center',
        fontsize=6.5, color=COLORS[0], fontweight='bold'
    )

# Title
ax.set_title(
    "Multi-Metric Performance Profile\nof Clinical Insight Bot",
    fontsize=9, pad=14, fontweight='bold'
)

# Save
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_radar_overall.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")