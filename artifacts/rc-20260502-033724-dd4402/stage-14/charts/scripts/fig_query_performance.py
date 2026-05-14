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

# Publication settings - override with larger fonts for readability
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# Data
query_types = [
    "Structured\nQuery",
    "Free-Text\nNote",
    "ICD-Code\nLookup",
    "Physician\nNarrative"
]

# F1 scores for two systems: Baseline and Clinical Insight Bot
baseline_f1    = [0.72, 0.65, 0.78, 0.61]
our_system_f1  = [0.89, 0.83, 0.92, 0.85]

x = np.arange(len(query_types))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

bars1 = ax.bar(x - bar_width / 2, baseline_f1, bar_width,
               label='Baseline', color=COLORS[0], edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x + bar_width / 2, our_system_f1, bar_width,
               label='Clinical Insight Bot', color=COLORS[1], edgecolor='white', linewidth=0.5)

# Value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords='offset points',
                ha='center', va='bottom', fontsize=9)

for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords='offset points',
                ha='center', va='bottom', fontsize=9)

# Axes formatting
ax.set_xticks(x)
ax.set_xticklabels(query_types, fontsize=10)
ax.set_xlabel("Query Input Type", fontsize=12)
ax.set_ylabel("F1 Score", fontsize=12)
ax.set_title("System Performance Across Clinical Query Types", fontsize=12, pad=6)
ax.set_ylim(0, 1.05)
ax.yaxis.set_tick_params(labelsize=10)

# Grid styling
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

# Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Legend inside axes at upper left to avoid clipping on small figure
ax.legend(loc='upper left', frameon=True, framealpha=0.9,
          edgecolor='#CCCCCC', fontsize=10)

output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/rc-20260502-033724-dd4402/stage-14/charts/fig_query_performance.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")