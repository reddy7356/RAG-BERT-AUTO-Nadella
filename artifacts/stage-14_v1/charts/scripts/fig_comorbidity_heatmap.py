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
comorbidities = ["HTN", "DM", "CAD", "HF", "CKD", "COPD", "Obesity", "Afib"]
n = len(comorbidities)

# Co-occurrence counts (symmetric, diagonal = prevalence)
cooccurrence = np.array([
    [850, 420, 310, 180, 230, 140, 390, 160],
    [420, 720, 260, 150, 280, 110, 430, 130],
    [310, 260, 580, 210, 170, 130, 200, 220],
    [180, 150, 210, 410, 190, 160, 140, 250],
    [230, 280, 170, 190, 390, 100, 180, 120],
    [140, 110, 130, 160, 100, 310,  90, 140],
    [390, 430, 200, 140, 180,  90, 640, 110],
    [160, 130, 220, 250, 120, 140, 110, 370],
], dtype=float)

# Per-pair retrieval F1 scores (symmetric; diagonal = single-entity F1)
f1_scores = np.array([
    [0.91, 0.84, 0.79, 0.72, 0.75, 0.68, 0.82, 0.70],
    [0.84, 0.88, 0.76, 0.69, 0.77, 0.65, 0.80, 0.67],
    [0.79, 0.76, 0.85, 0.73, 0.68, 0.66, 0.71, 0.74],
    [0.72, 0.69, 0.73, 0.83, 0.70, 0.64, 0.67, 0.76],
    [0.75, 0.77, 0.68, 0.70, 0.81, 0.61, 0.69, 0.63],
    [0.68, 0.65, 0.66, 0.64, 0.61, 0.78, 0.62, 0.65],
    [0.82, 0.80, 0.71, 0.67, 0.69, 0.62, 0.87, 0.64],
    [0.70, 0.67, 0.74, 0.76, 0.63, 0.65, 0.64, 0.82],
])

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)

tick_kw = dict(rotation=45, ha='right', fontsize=8)

# ── Panel A: Co-occurrence heatmap ────────────────────────────────────────────
ax0 = axes[0]
im0 = ax0.imshow(cooccurrence, cmap='Blues', aspect='auto',
                 vmin=0, vmax=cooccurrence.max())

ax0.set_xticks(range(n))
ax0.set_yticks(range(n))
ax0.set_xticklabels(comorbidities, **tick_kw)
ax0.set_yticklabels(comorbidities, fontsize=8)
ax0.set_xlabel("Comorbidity Type", fontsize=9)
ax0.set_ylabel("Comorbidity Type", fontsize=9)
ax0.set_title("(A) Co-occurrence Frequency", fontsize=10)

# Annotate cells
thresh0 = cooccurrence.max() * 0.6
for i in range(n):
    for j in range(n):
        val = cooccurrence[i, j]
        color = 'white' if val > thresh0 else 'black'
        ax0.text(j, i, f"{int(val)}", ha='center', va='center',
                 fontsize=5.5, color=color)

cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
cb0.set_label("Count", fontsize=8)
cb0.ax.tick_params(labelsize=7)

# ── Panel B: Retrieval F1 heatmap ─────────────────────────────────────────────
ax1 = axes[1]
# Use RdYlGn: green = high F1 (easy), red = low F1 (difficult)
im1 = ax1.imshow(f1_scores, cmap='RdYlGn', aspect='auto',
                 vmin=0.55, vmax=0.95)

ax1.set_xticks(range(n))
ax1.set_yticks(range(n))
ax1.set_xticklabels(comorbidities, **tick_kw)
ax1.set_yticklabels(comorbidities, fontsize=8)
ax1.set_xlabel("Comorbidity Type", fontsize=9)
ax1.set_ylabel("Comorbidity Type", fontsize=9)
ax1.set_title("(B) Retrieval F1 Score", fontsize=10)

# Annotate cells
thresh1 = 0.75
for i in range(n):
    for j in range(n):
        val = f1_scores[i, j]
        color = 'white' if val < thresh1 else 'black'
        ax1.text(j, i, f"{val:.2f}", ha='center', va='center',
                 fontsize=5.5, color=color)

cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
cb1.set_label("F1 Score", fontsize=8)
cb1.ax.tick_params(labelsize=7)

# ── Overall title ─────────────────────────────────────────────────────────────
fig.suptitle("Comorbidity Co-occurrence and Retrieval Performance Matrix",
             fontsize=11, fontweight='bold')

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/stage-14/charts/fig_comorbidity_heatmap.png"
fig.savefig(out_path, dpi=300)
plt.close(fig)
print(f"Saved: {out_path}")