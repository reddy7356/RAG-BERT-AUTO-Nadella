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
comorbidity_types = [
    "Hypertension",
    "Diabetes",
    "CAD",
    "COPD",
    "CKD",
    "Obesity",
    "Hypothyroidism",
    "Anemia",
]

precision = [0.91, 0.87, 0.83, 0.78, 0.85, 0.80, 0.76, 0.82]
recall    = [0.88, 0.84, 0.79, 0.85, 0.77, 0.88, 0.82, 0.74]

# ── Layout ──────────────────────────────────────────────────────────────────
x = np.arange(len(comorbidity_types))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

bars_p = ax.bar(x - bar_width / 2, precision, width=bar_width,
                color=COLORS[0], label="Precision", edgecolor="white", linewidth=0.5)
bars_r = ax.bar(x + bar_width / 2, recall,    width=bar_width,
                color=COLORS[1], label="Recall",    edgecolor="white", linewidth=0.5)

# Value annotations
for bar in bars_p:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
            f"{bar.get_height():.2f}", ha="center", va="bottom",
            fontsize=7, color=COLORS[0])

for bar in bars_r:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
            f"{bar.get_height():.2f}", ha="center", va="bottom",
            fontsize=7, color=COLORS[1])

ax.set_xticks(x)
ax.set_xticklabels(comorbidity_types, rotation=30, ha="right")
ax.set_xlabel("Comorbidity Type")
ax.set_ylabel("Score")
ax.set_title("Per-Class Precision and Recall Across Comorbidity Types")
ax.set_ylim(0, 1.08)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=True, borderpad=0.6)

# ── Save ────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_precision_recall_per_class.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")