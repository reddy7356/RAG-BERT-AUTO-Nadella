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

# ── Data ──────────────────────────────────────────────────────────────────────
specialties = ['Cardiac', 'Orthopedic', 'General', 'Neurosurgery', 'Urology', 'Thoracic']
N = len(specialties)

systems = {
    'RAG-BERT':   [0.87, 0.83, 0.81, 0.85, 0.79, 0.84],
    'BM25':       [0.72, 0.68, 0.70, 0.66, 0.64, 0.69],
    'Dense Only': [0.78, 0.75, 0.74, 0.77, 0.72, 0.76],
}

# ── Radar helpers ─────────────────────────────────────────────────────────────
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]          # close the polygon

def close(values):
    return list(values) + [values[0]]

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(3.5, 3.0), constrained_layout=True)
ax = fig.add_subplot(111, polar=True)

system_colors = [COLORS[0], COLORS[1], COLORS[2]]
system_ls     = ['-', '--', '-.']

for (label, vals), color, ls in zip(systems.items(), system_colors, system_ls):
    closed_vals = close(vals)
    ax.plot(angles, closed_vals, color=color, linestyle=ls, linewidth=1.4, label=label)
    ax.fill(angles, closed_vals, color=color, alpha=0.18)

# ── Axis cosmetics ────────────────────────────────────────────────────────────
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(specialties, fontsize=7)

ax.set_ylim(0.0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=6, color='grey')
ax.yaxis.set_tick_params(labelsize=6)

ax.set_title('Comorbidity Retrieval Performance\nAcross Surgical Specialties',
             fontsize=9, pad=10)

# Radial axis label (y-label equivalent for radar)
ax.text(np.pi / 4, 1.18, 'F1 Score', ha='center', va='center',
        fontsize=7, color='dimgrey')

# ── Legend outside the polar axes ─────────────────────────────────────────────
ax.legend(
    loc='upper left',
    bbox_to_anchor=(1.08, 1.10),
    frameon=True,
    framealpha=0.9,
    edgecolor='#cccccc',
    fontsize=7,
    title='System',
    title_fontsize=7,
)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = ('/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/'
            'rc-20260502-033724-dd4402/stage-14/charts/fig_specialty_breakdown.png')
fig.savefig(out_path)
plt.close(fig)
print(f'Saved: {out_path}')