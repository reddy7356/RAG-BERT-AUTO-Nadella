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

# ── Data ──────────────────────────────────────────────────────────────────────
note_types = [
    "Admission\nNotes",
    "Anesthesia\nAssessments",
    "Discharge\nSummaries",
    "Nursing\nNotes",
    "Operative\nReports",
]

systems = [
    "Clinical Insight Bot",
    "RAG-BERT",
    "BM25 Baseline",
    "TF-IDF Baseline",
]

# F1 scores [system × note_type]
f1_scores = np.array([
    [0.847, 0.812, 0.879, 0.763, 0.831],   # Clinical Insight Bot
    [0.793, 0.761, 0.824, 0.712, 0.778],   # RAG-BERT
    [0.681, 0.643, 0.714, 0.598, 0.662],   # BM25 Baseline
    [0.654, 0.618, 0.689, 0.571, 0.637],   # TF-IDF Baseline
])

# ── Plot ──────────────────────────────────────────────────────────────────────
n_groups = len(note_types)
n_systems = len(systems)
bar_width = 0.18
group_spacing = 0.05
x = np.arange(n_groups)

fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

for i, (system, scores) in enumerate(zip(systems, f1_scores)):
    offset = (i - (n_systems - 1) / 2) * (bar_width + group_spacing / n_systems)
    bars = ax.bar(
        x + offset,
        scores,
        width=bar_width,
        label=system,
        color=COLORS[i],
        edgecolor='white',
        linewidth=0.5,
        zorder=3,
    )

# Grid behind bars
ax.set_axisbelow(True)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

ax.set_xticks(x)
ax.set_xticklabels(note_types, fontsize=9)
ax.set_xlabel("Clinical Note Type", fontsize=10)
ax.set_ylabel("F1 Score", fontsize=10)
ax.set_title("Retrieval Performance Across Clinical Note Types", fontsize=11)
ax.set_ylim(0.0, 1.0)
ax.set_xlim(-0.6, n_groups - 0.4)

# Legend outside plot area
ax.legend(
    title="System",
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    frameon=True,
    framealpha=0.9,
    edgecolor='#cccccc',
)

# ── Save ──────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_retrieval_by_note_type.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")