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

# --- Hardcoded Data ---
categories = [
    "Diabetes",
    "Hypertension",
    "Cardiac\nDisease",
    "Pulmonary\nDisease",
    "Renal\nDisease",
    "Obesity",
    "Coagulation\nDisorders",
]

f1_scores   = [0.87, 0.91, 0.83, 0.79, 0.85, 0.88, 0.76]
accuracies  = [0.89, 0.93, 0.85, 0.81, 0.87, 0.90, 0.78]

x = np.arange(len(categories))
bar_width = 0.35

# --- Figure ---
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

bars_f1  = ax.bar(x - bar_width / 2, f1_scores,  width=bar_width,
                  color=COLORS[0], label='F1 Score',  edgecolor='white', linewidth=0.5)
bars_acc = ax.bar(x + bar_width / 2, accuracies, width=bar_width,
                  color=COLORS[1], label='Accuracy', edgecolor='white', linewidth=0.5)

# Value annotations
for bar in bars_f1:
    ax.text(bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.005,
            f'{bar.get_height():.2f}',
            ha='center', va='bottom', fontsize=7.5, color=COLORS[0])

for bar in bars_acc:
    ax.text(bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.005,
            f'{bar.get_height():.2f}',
            ha='center', va='bottom', fontsize=7.5, color=COLORS[1])

ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=8.5)
ax.set_xlabel("Comorbidity Category")
ax.set_ylabel("Score")
ax.set_title("F1 Score vs. Accuracy Breakdown for Comorbidity Categories")
ax.set_ylim(0.0, 1.05)
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_axisbelow(True)

ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)

output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_f1_accuracy_comparison.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")