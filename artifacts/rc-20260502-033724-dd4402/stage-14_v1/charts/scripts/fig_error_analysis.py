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

# --- Hardcoded data ---
methods = ['BM25', 'DPR', 'RAG-BERT', 'TF-IDF']

error_types = ['False Negatives', 'False Positives', 'Partial Matches', 'Ambiguous']

# Proportions (%) of each error type per method (rows=methods, cols=error types)
data = np.array([
    [38.2, 22.5, 25.1, 14.2],   # BM25
    [29.7, 28.3, 27.4, 14.6],   # DPR
    [18.4, 19.8, 35.6, 26.2],   # RAG-BERT
    [41.5, 20.1, 24.3, 14.1],   # TF-IDF
])

# --- Plot ---
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

n_methods = len(methods)
n_error_types = len(error_types)
x = np.arange(n_error_types)
bar_width = 0.18
offsets = np.linspace(-(n_methods - 1) / 2, (n_methods - 1) / 2, n_methods) * bar_width

for i, (method, offset) in enumerate(zip(methods, offsets)):
    bars = ax.bar(
        x + offset,
        data[i],
        width=bar_width,
        label=method,
        color=COLORS[i],
        edgecolor='white',
        linewidth=0.4,
    )

ax.set_xlabel('Error Type')
ax.set_ylabel('Proportion of Total Errors (%)')
ax.set_title('Error Type Distribution Across Retrieval Methods')
ax.set_xticks(x)
ax.set_xticklabels(error_types, rotation=15, ha='right')
ax.set_ylim(0, 55)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

ax.legend(
    title='Method',
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    borderaxespad=0,
    frameon=True,
    title_fontsize=7,
)

output_path = "/workspace/output/fig_error_analysis.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")