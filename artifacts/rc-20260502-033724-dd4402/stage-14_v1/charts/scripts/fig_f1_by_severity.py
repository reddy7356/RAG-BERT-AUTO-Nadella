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
severity_levels = ["Mild", "Moderate", "Severe"]
doc_styles      = ["Structured", "Free-text"]

# F1 scores [severity × doc_style]
f1_scores = np.array([
    [0.912, 0.874],   # Mild
    [0.883, 0.841],   # Moderate
    [0.851, 0.803],   # Severe
])

# Error bars (±1 std)
f1_errors = np.array([
    [0.018, 0.024],
    [0.021, 0.027],
    [0.025, 0.031],
])

# ── Layout ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)

n_severity  = len(severity_levels)
n_styles    = len(doc_styles)
bar_width   = 0.30
group_gap   = 0.15
group_width = n_styles * bar_width + group_gap

x_centers = np.arange(n_severity) * (group_width + 0.15)

bar_colors  = [COLORS[0], COLORS[1]]
hatch_pats  = ['', '//']

for j, (style, color, hatch) in enumerate(zip(doc_styles, bar_colors, hatch_pats)):
    offsets = x_centers + j * bar_width - (n_styles - 1) * bar_width / 2
    bars = ax.bar(
        offsets,
        f1_scores[:, j],
        width=bar_width,
        yerr=f1_errors[:, j],
        label=style,
        color=color,
        hatch=hatch,
        edgecolor='white',
        linewidth=0.6,
        error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'),
        alpha=0.88,
        zorder=3,
    )

# ── Axes formatting ─────────────────────────────────────────────────────────
ax.set_xticks(x_centers)
ax.set_xticklabels(severity_levels)
ax.set_xlabel("Comorbidity Severity Level")
ax.set_ylabel("F1 Score")
ax.set_title("F1 Score by Comorbidity Severity and Documentation Style")
ax.set_ylim(0.75, 0.96)
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

# Value annotations on bars
for j in range(n_styles):
    offsets = x_centers + j * bar_width - (n_styles - 1) * bar_width / 2
    for i, (xpos, val) in enumerate(zip(offsets, f1_scores[:, j])):
        ax.text(xpos, val + f1_errors[i, j] + 0.004, f"{val:.3f}",
                ha='center', va='bottom', fontsize=7.5, color='#222222')

# Legend outside data area
ax.legend(
    title="Documentation Style",
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    frameon=True,
    framealpha=0.9,
    edgecolor='#cccccc',
)

# ── Save ─────────────────────────────────────────────────────────────────────
out_path = "/workspace/output/fig_f1_by_severity.png"
fig.savefig(out_path, dpi=300)
plt.close(fig)
print(f"Saved: {out_path}")