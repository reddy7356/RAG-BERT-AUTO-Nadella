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
categories = [
    "Precision",
    "Recall",
    "F1 Score",
    "Latency\nEfficiency",
    "Rare-Comorbidity\nDetection",
    "Clinician\nSatisfaction",
]
N = len(categories)

methods = {
    "Clinical Insight Bot": [0.91, 0.88, 0.89, 0.85, 0.87, 0.92],
    "BM25 Baseline":        [0.72, 0.68, 0.70, 0.78, 0.55, 0.65],
    "TF-IDF Baseline":      [0.69, 0.65, 0.67, 0.80, 0.50, 0.60],
    "BERT (no RAG)":        [0.82, 0.79, 0.80, 0.70, 0.72, 0.78],
}

# ── Radar setup ───────────────────────────────────────────────────────────────
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # close the polygon

fig, ax = plt.subplots(
    figsize=(3.5, 3.0),
    subplot_kw=dict(polar=True),
    constrained_layout=True,
)

# Draw one polygon per method
for idx, (method, values) in enumerate(methods.items()):
    vals = values + values[:1]
    color = COLORS[idx]
    ls = LINE_STYLES[idx % len(LINE_STYLES)]
    ax.plot(angles, vals, color=color, linestyle=ls, linewidth=1.4,
            marker=MARKERS[idx], markersize=3, label=method)
    ax.fill(angles, vals, color=color, alpha=0.08)

# ── Axis formatting ───────────────────────────────────────────────────────────
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=6.5)

ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], size=5.5)
ax.yaxis.set_tick_params(labelcolor="grey")

ax.set_title(
    "Multi-Dimensional Performance Profile\nof Clinical Insight Bot",
    size=8, pad=12, fontweight="bold",
)

# Legend outside the radar
ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.18, 1.10),
    frameon=True,
    framealpha=0.9,
    edgecolor="#cccccc",
)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "/workspace/output/fig_radar_overall.png"
fig.savefig(out_path, dpi=300)
plt.close(fig)
print(f"Saved: {out_path}")