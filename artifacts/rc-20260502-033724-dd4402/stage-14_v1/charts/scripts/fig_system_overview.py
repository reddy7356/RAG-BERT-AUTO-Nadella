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
categories = [
    "Cardiovascular",
    "Pulmonary",
    "Metabolic",
    "Renal",
    "Neurological",
    "Hematologic",
]

# Retrieval accuracy (%) for three system variants
clinical_bot   = [91.4, 88.7, 86.2, 84.5, 82.1, 79.8]
keyword_search = [72.3, 68.9, 65.4, 61.7, 58.3, 55.6]
rule_based     = [80.1, 76.5, 74.2, 70.8, 67.4, 63.9]

x = np.arange(len(categories))
n_groups = 3
bar_width = 0.25
offsets = np.array([-1, 0, 1]) * bar_width

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

bars1 = ax.bar(x + offsets[0], clinical_bot,   bar_width,
               label="Clinical Insight Bot (RAG-BERT)",
               color=COLORS[0], edgecolor='white', linewidth=0.5, zorder=3)
bars2 = ax.bar(x + offsets[1], keyword_search, bar_width,
               label="Keyword Search (Baseline)",
               color=COLORS[1], edgecolor='white', linewidth=0.5, zorder=3)
bars3 = ax.bar(x + offsets[2], rule_based,     bar_width,
               label="Rule-Based System",
               color=COLORS[2], edgecolor='white', linewidth=0.5, zorder=3)

# Value labels on top of bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6,
                f"{h:.1f}", ha='center', va='bottom',
                fontsize=7, color='#333333')

# Axes formatting
ax.set_xticks(x)
ax.set_xticklabels(categories, rotation=15, ha='right')
ax.set_xlabel("Comorbidity Category")
ax.set_ylabel("Retrieval Accuracy (%)")
ax.set_title("Preoperative Comorbidity Retrieval Accuracy by Category")
ax.set_ylim(0, 105)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

# Legend outside plot area
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1),
          frameon=True, framealpha=0.9, edgecolor='#cccccc')

# ── Save ──────────────────────────────────────────────────────────────────────
output_path = "/workspace/output/fig_system_overview.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")