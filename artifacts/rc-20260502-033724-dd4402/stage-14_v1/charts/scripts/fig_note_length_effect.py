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
note_length_bins = [256, 512, 768, 1024, 1280, 1536, 1792, 2048]

# Proposed RAG-BERT bot
bot_f1 = [0.712, 0.748, 0.771, 0.783, 0.779, 0.774, 0.768, 0.761]

# Baseline 1: BM25 retrieval
bm25_f1 = [0.681, 0.703, 0.714, 0.708, 0.692, 0.675, 0.658, 0.641]

# Baseline 2: Dense retrieval (DPR)
dpr_f1  = [0.695, 0.724, 0.738, 0.735, 0.721, 0.706, 0.690, 0.672]

methods = ["Proposed Bot (RAG-BERT)", "BM25 Baseline", "DPR Baseline"]
f1_data = [bot_f1, bm25_f1, dpr_f1]

# ── Plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

for i, (label, f1) in enumerate(zip(methods, f1_data)):
    ax.plot(
        note_length_bins, f1,
        color=COLORS[i],
        linestyle=LINE_STYLES[i],
        marker=MARKERS[i],
        markersize=5,
        linewidth=1.6,
        label=label,
    )

ax.set_xlabel("Clinical Note Length (tokens)")
ax.set_ylabel("F1 Score")
ax.set_title("Retrieval Performance vs. Clinical Note Length")
ax.set_xticks(note_length_bins)
ax.set_xticklabels([str(x) for x in note_length_bins], rotation=30, ha='right')
ax.set_ylim(0.60, 0.82)
ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.6)
ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.4)

ax.legend(
    loc='upper left',
    bbox_to_anchor=(1.02, 1),
    borderaxespad=0,
    frameon=True,
)

# ── Save ────────────────────────────────────────────────────────────────────
output_path = "/workspace/output/fig_note_length_effect.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")