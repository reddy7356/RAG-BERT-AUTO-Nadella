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
categories = [
    "Cardiovascular",
    "Pulmonary",
    "Diabetes",
    "Renal",
    "Hepatic",
    "Neurological",
    "Oncological",
]

f1_scores   = [0.87, 0.82, 0.91, 0.78, 0.74, 0.80, 0.85]
accuracies  = [0.89, 0.84, 0.93, 0.81, 0.77, 0.83, 0.88]

# ── Plot ────────────────────────────────────────────────────────────────────
x = np.arange(len(categories))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

bars_f1  = ax.bar(x - bar_width / 2, f1_scores,  bar_width,
                  label="F1 Score",  color=COLORS[0], edgecolor='white', linewidth=0.5)
bars_acc = ax.bar(x + bar_width / 2, accuracies, bar_width,
                  label="Accuracy",  color=COLORS[1], edgecolor='white', linewidth=0.5)

# Value labels on bars
for bar in bars_f1:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.2f}",
            ha='center', va='bottom', fontsize=7)

for bar in bars_acc:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.2f}",
            ha='center', va='bottom', fontsize=7)

ax.set_xticks(x)
ax.set_xticklabels(categories, rotation=25, ha='right')
ax.set_xlabel("Comorbidity Category")
ax.set_ylabel("Score")
ax.set_title("F1 Score and Accuracy by Comorbidity Category")
ax.set_ylim(0.0, 1.05)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

# ── Save ────────────────────────────────────────────────────────────────────
output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_f1_accuracy_comparison.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")