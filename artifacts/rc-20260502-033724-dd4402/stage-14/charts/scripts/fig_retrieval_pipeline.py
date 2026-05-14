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

# Comorbidity labels (7 conditions for manageable layout)
labels = [
    "Hypertension",
    "Diabetes",
    "CAD",
    "COPD",
    "CKD",
    "Obesity",
    "Heart Failure"
]

n = len(labels)

# Co-occurrence / retrieval confidence matrix (symmetric, diagonal = 1.0)
# Values represent normalized retrieval confidence scores [0, 1]
data = np.array([
    [1.00, 0.82, 0.74, 0.45, 0.68, 0.71, 0.63],
    [0.82, 1.00, 0.58, 0.31, 0.76, 0.85, 0.52],
    [0.74, 0.58, 1.00, 0.29, 0.55, 0.47, 0.88],
    [0.45, 0.31, 0.29, 1.00, 0.38, 0.42, 0.35],
    [0.68, 0.76, 0.55, 0.38, 1.00, 0.61, 0.59],
    [0.71, 0.85, 0.47, 0.42, 0.61, 1.00, 0.44],
    [0.63, 0.52, 0.88, 0.35, 0.59, 0.44, 1.00],
])

# Use a larger figure to ensure readability
fig, ax = plt.subplots(figsize=(7.0, 6.2), constrained_layout=True)

# Use viridis — colorblind-safe sequential colormap
cmap = "viridis"
im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Retrieval Confidence Score", fontsize=10)
cbar.ax.tick_params(labelsize=9)

# Annotate cells
for i in range(n):
    for j in range(n):
        val = data[i, j]
        # For viridis: dark at low end, bright/yellow at high end
        # Use white text for dark cells (low values), black for bright cells (high values)
        text_color = "white" if val < 0.55 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=9, color=text_color, fontweight="normal")

# Axis ticks and labels
ax.set_xticks(np.arange(n))
ax.set_yticks(np.arange(n))
ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9.5)
ax.set_yticklabels(labels, fontsize=9.5)

# Grid lines between cells
ax.set_xticks(np.arange(n) - 0.5, minor=True)
ax.set_yticks(np.arange(n) - 0.5, minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", bottom=False, left=False)

# Axis labels and title
ax.set_xlabel("Comorbidity Type (Primary)", fontsize=10, labelpad=8)
ax.set_ylabel("Comorbidity Type (Secondary)", fontsize=10, labelpad=8)
ax.set_title("Comorbidity Co-occurrence Retrieval Heatmap", fontsize=12, pad=10)

# Remove top and right spines for cleaner look
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

output_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/rc-20260502-033724-dd4402/stage-14/charts/fig_retrieval_pipeline.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")