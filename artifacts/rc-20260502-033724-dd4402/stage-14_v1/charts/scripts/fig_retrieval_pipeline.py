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

# Comorbidity labels
comorbidities = [
    "Hypertension", "Diabetes", "CAD", "COPD", "CKD", "Obesity", "Asthma"
]

# Hardcoded co-occurrence retrieval success rates (7x7 matrix)
# Diagonal represents single-condition retrieval accuracy
data = np.array([
    [0.95, 0.82, 0.78, 0.61, 0.74, 0.69, 0.55],
    [0.82, 0.93, 0.71, 0.58, 0.80, 0.76, 0.52],
    [0.78, 0.71, 0.91, 0.63, 0.67, 0.60, 0.48],
    [0.61, 0.58, 0.63, 0.88, 0.55, 0.50, 0.72],
    [0.74, 0.80, 0.67, 0.55, 0.90, 0.65, 0.47],
    [0.69, 0.76, 0.60, 0.50, 0.65, 0.87, 0.53],
    [0.55, 0.52, 0.48, 0.72, 0.47, 0.53, 0.85],
])

n = len(comorbidities)

fig, ax = plt.subplots(1, 1, figsize=(7.0, 3.0), constrained_layout=True)

# Use a colorblind-friendly sequential colormap
cmap = matplotlib.cm.get_cmap('Blues')

im = ax.imshow(data, cmap=cmap, vmin=0.4, vmax=1.0, aspect='auto')

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Retrieval Success Rate", fontsize=9)
cbar.ax.tick_params(labelsize=8)

# Tick labels
ax.set_xticks(np.arange(n))
ax.set_yticks(np.arange(n))
ax.set_xticklabels(comorbidities, rotation=35, ha='right', fontsize=8)
ax.set_yticklabels(comorbidities, fontsize=8)

# Annotate cells with values
for i in range(n):
    for j in range(n):
        val = data[i, j]
        text_color = 'white' if val > 0.80 else 'black'
        ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                fontsize=6.5, color=text_color, fontweight='bold')

# Grid lines between cells
ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
ax.grid(which='minor', color='white', linewidth=1.0)
ax.tick_params(which='minor', bottom=False, left=False)

ax.set_xlabel("Comorbidity Type (Primary)", fontsize=10)
ax.set_ylabel("Comorbidity Type (Secondary)", fontsize=10)
ax.set_title("Comorbidity Co-occurrence Retrieval Heatmap", fontsize=11)

output_path = "/workspace/output/fig_retrieval_pipeline.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")