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

# ── Hardcoded data ──────────────────────────────────────────────────────────
methods = [
    "Clinical Insight Bot\n(RAG-BERT)",
    "Standard LLM\nPrompting",
    "Rule-Based\nExtraction",
    "TF-IDF\nRetrieval",
]

recall    = [0.883, 0.761, 0.694, 0.612]
precision = [0.912, 0.804, 0.831, 0.743]

# F1 scores for annotation
f1 = [2 * p * r / (p + r) for p, r in zip(precision, recall)]

# ── Plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

for i, (method, r, p) in enumerate(zip(methods, recall, precision)):
    ax.scatter(
        r, p,
        color=COLORS[i],
        marker=MARKERS[i],
        s=80,
        zorder=5,
        label=f"{method.replace(chr(10), ' ')} (F1={f1[i]:.3f})",
        edgecolors='white',
        linewidths=0.5,
    )

# Ideal point annotation
ax.annotate(
    "Ideal",
    xy=(1.0, 1.0),
    xytext=(0.93, 0.97),
    fontsize=6,
    color='gray',
    arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
)
ax.scatter(1.0, 1.0, marker='*', color='gray', s=60, zorder=4, alpha=0.5)

# Iso-F1 curves
f1_levels = [0.70, 0.80, 0.90]
r_vals = np.linspace(0.01, 1.0, 300)
for f_val in f1_levels:
    p_vals = f_val * r_vals / (2 * r_vals - f_val)
    mask = (p_vals >= 0) & (p_vals <= 1.0)
    ax.plot(
        r_vals[mask], p_vals[mask],
        color='#BBBBBB', lw=0.7, ls='--', zorder=1, alpha=0.7
    )
    # Label near top-right of each curve
    idx = np.where(mask)[0]
    if len(idx) > 0:
        mid = idx[len(idx) // 2]
        ax.text(
            r_vals[mid], p_vals[mid] + 0.015,
            f"F1={f_val:.2f}",
            fontsize=5.5, color='#888888', ha='center', va='bottom'
        )

ax.set_xlim(0.55, 1.05)
ax.set_ylim(0.68, 1.02)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision vs. Recall Trade-off\nfor Comorbidity Extraction")

ax.legend(
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    borderaxespad=0,
    frameon=True,
    handletextpad=0.4,
)

# ── Save ────────────────────────────────────────────────────────────────────
output_path = "/workspace/output/fig_precision_recall.png"
fig.savefig(output_path)
plt.close(fig)
print(f"Saved: {output_path}")