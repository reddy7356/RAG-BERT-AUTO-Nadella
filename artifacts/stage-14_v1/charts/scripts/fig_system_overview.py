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
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Data ──────────────────────────────────────────────────────────────────────
categories = ['Cardiovascular', 'Pulmonary', 'Metabolic', 'Renal', 'Neurological', 'Hematologic']

clinical_bot   = [91.2, 88.7, 85.4, 83.1, 79.6, 76.3]
keyword_search = [68.4, 65.2, 61.8, 59.3, 54.7, 51.2]
rule_based     = [74.1, 70.8, 67.5, 64.9, 60.3, 56.8]

x = np.arange(len(categories))
bar_width = 0.25

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

bars1 = ax.bar(x - bar_width,     clinical_bot,   width=bar_width, label='Clinical Insight Bot',
               color=COLORS[0], edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x,                 keyword_search, width=bar_width, label='Keyword Search',
               color=COLORS[1], edgecolor='white', linewidth=0.5)
bars3 = ax.bar(x + bar_width,     rule_based,     width=bar_width, label='Rule-Based',
               color=COLORS[2], edgecolor='white', linewidth=0.5)

# ── Annotations ───────────────────────────────────────────────────────────────
def annotate_bars(bars, values):
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.8,
            f'{val:.1f}',
            ha='center', va='bottom',
            fontsize=6.5, color='#333333'
        )

annotate_bars(bars1, clinical_bot)
annotate_bars(bars2, keyword_search)
annotate_bars(bars3, rule_based)

# ── Axes formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(categories, rotation=30, ha='right', fontsize=9)
ax.set_xlabel('Comorbidity Category', fontsize=10)
ax.set_ylabel('Retrieval Accuracy (%)', fontsize=10)
ax.set_title('Preoperative Comorbidity Retrieval Accuracy by Category', fontsize=12, pad=6)
ax.set_ylim(40, 105)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

# ── Legend outside data area ──────────────────────────────────────────────────
ax.legend(
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    borderaxespad=0,
    frameon=True,
    framealpha=0.9,
    edgecolor='#cccccc'
)

# ── Save ──────────────────────────────────────────────────────────────────────
output_path = '/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_system_overview.png'
fig.savefig(output_path)
plt.close(fig)
print(f'Saved: {output_path}')