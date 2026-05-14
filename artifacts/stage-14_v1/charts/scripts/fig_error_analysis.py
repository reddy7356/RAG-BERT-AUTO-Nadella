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
error_types = [
    "False\nNegatives",
    "False\nPositives",
    "Partial\nMatches",
    "Negation\nErrors",
    "Abbrev.\nMismatches",
]

# Proportion of total errors (%) per system
clinical_bot  = [30.2, 18.5, 22.1, 14.3,  9.8]
tfidf_baseline = [38.7, 21.4, 17.6, 11.2, 11.1]
bm25_baseline  = [35.4, 24.8, 15.3, 13.6, 10.9]

systems = ["Clinical Insight Bot", "TF-IDF Baseline", "BM25 Baseline"]
data    = [clinical_bot, tfidf_baseline, bm25_baseline]
colors  = [COLORS[0], COLORS[1], COLORS[2]]

n_groups = len(error_types)
n_bars   = len(systems)
x        = np.arange(n_groups)
bar_w    = 0.22
offsets  = np.array([-1, 0, 1]) * bar_w

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

for i, (vals, color, system) in enumerate(zip(data, colors, systems)):
    bars = ax.bar(
        x + offsets[i],
        vals,
        width=bar_w,
        color=color,
        alpha=1.0,
        label=system,
        edgecolor="white",
        linewidth=0.4,
    )

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(error_types, fontsize=7)
ax.set_xlabel("Error Type", fontsize=8)
ax.set_ylabel("Proportion of Total Errors (%)", fontsize=8)
ax.set_title("Error Type Distribution in Comorbidity Retrieval", fontsize=9)
ax.set_ylim(0, 48)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

# ── Legend outside data area ──────────────────────────────────────────────────
ax.legend(
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    fontsize=7,
    frameon=True,
    framealpha=0.9,
    edgecolor='#CCCCCC',
)

# ── Save ──────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_error_analysis.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")