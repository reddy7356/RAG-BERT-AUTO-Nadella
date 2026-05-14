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
    "Retrieval\nAccuracy",
    "Clinical\nRelevance",
    "Processing\nSpeed",
    "Abbreviation\nRobustness",
    "Negation\nHandling",
    "Multi-Comorbidity\nDetection",
]
N = len(categories)

systems = {
    "Proposed Bot":  [0.91, 0.89, 0.82, 0.87, 0.85, 0.88],
    "BM25 Baseline": [0.72, 0.68, 0.90, 0.61, 0.55, 0.60],
    "TF-IDF":        [0.69, 0.65, 0.88, 0.58, 0.50, 0.55],
}

system_colors = [COLORS[0], COLORS[1], COLORS[2]]
system_alphas = [0.35, 0.30, 0.25]

# ── Angles ────────────────────────────────────────────────────────────────────
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]   # close the polygon

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(5.0, 4.2), dpi=300)
ax = fig.add_subplot(111, polar=True)

# ── Draw each system ──────────────────────────────────────────────────────────
for idx, (name, values) in enumerate(systems.items()):
    vals = values + values[:1]
    ax.plot(
        angles, vals,
        color=system_colors[idx],
        linewidth=1.8,
        linestyle=LINE_STYLES[idx],
        marker=MARKERS[idx],
        markersize=4,
        label=name,
        zorder=3 + idx,
    )
    ax.fill(
        angles, vals,
        color=system_colors[idx],
        alpha=system_alphas[idx],
        zorder=2 + idx,
    )

# ── Radial grid & ticks ───────────────────────────────────────────────────────
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(
    ["0.2", "0.4", "0.6", "0.8", "1.0"],
    fontsize=8,
    color="grey",
)
ax.yaxis.set_tick_params(labelsize=8)

# ── Category labels ───────────────────────────────────────────────────────────
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=9, fontweight="bold")

# ── Grid styling ──────────────────────────────────────────────────────────────
ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.6)
ax.spines["polar"].set_visible(True)
ax.spines["polar"].set_linewidth(0.8)

# ── Title ─────────────────────────────────────────────────────────────────────
ax.set_title(
    "Multi-Dimensional Performance Profile\nof Clinical Insight Bot",
    fontsize=11,
    fontweight="bold",
    pad=18,
)

# ── Legend outside the radar area ─────────────────────────────────────────────
ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.12, 1.10),
    fontsize=9,
    frameon=True,
    framealpha=0.9,
    edgecolor="grey",
    title="System",
    title_fontsize=9,
)

# ── Axis labels (annotated as text near the chart) ────────────────────────────
# For a polar chart the conventional x/y labels are replaced by the
# category spoke labels and the radial tick labels; we add a small
# descriptive note for the radial axis.
fig.text(
    0.01, 0.01,
    "Radial axis: Score (0–1)   |   Spokes: Evaluation Dimension",
    fontsize=7.5,
    color="dimgrey",
    ha="left",
    va="bottom",
)

# ── Save ──────────────────────────────────────────────────────────────────────
output_path = (
    "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/"
    "fig_radar_capabilities.png"
)
fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
plt.close(fig)
print(f"Saved: {output_path}")