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

# ── Reproducible synthetic latency data ──────────────────────────────────────
rng = np.random.default_rng(42)

configs = [
    "Baseline\n(No Cache)",
    "Embedding\nCache",
    "Full Cache\n+ Rerank",
    "Quantized\nModel",
]

# Simulate 500 latency samples per configuration (milliseconds)
n = 500
data = [
    rng.lognormal(mean=np.log(820),  sigma=0.18, size=n),   # Baseline
    rng.lognormal(mean=np.log(540),  sigma=0.20, size=n),   # Embedding Cache
    rng.lognormal(mean=np.log(210),  sigma=0.15, size=n),   # Full Cache + Rerank
    rng.lognormal(mean=np.log(310),  sigma=0.22, size=n),   # Quantized Model
]

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

positions = np.arange(1, len(configs) + 1)

# Violin plots
vp = ax.violinplot(
    data,
    positions=positions,
    widths=0.55,
    showmeans=False,
    showmedians=False,
    showextrema=False,
)
for i, body in enumerate(vp["bodies"]):
    body.set_facecolor(COLORS[i % len(COLORS)])
    body.set_edgecolor("none")
    body.set_alpha(0.45)

# Box plots overlaid
bp = ax.boxplot(
    data,
    positions=positions,
    widths=0.22,
    patch_artist=True,
    notch=False,
    showfliers=True,
    flierprops=dict(marker=".", markersize=2, linestyle="none",
                    markerfacecolor="#888888", alpha=0.4),
    medianprops=dict(color="white", linewidth=1.8),
    whiskerprops=dict(linewidth=0.9),
    capprops=dict(linewidth=0.9),
    boxprops=dict(linewidth=0.9),
)
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(COLORS[i % len(COLORS)])
    patch.set_alpha(0.85)

# Median annotations (relative offset = 6 % of median value)
for i, d in enumerate(data):
    med = np.median(d)
    offset = med * 0.06
    ax.text(
        positions[i],
        med + offset,
        f"{med:.0f}",
        ha="center",
        va="bottom",
        fontsize=7,
        color=COLORS[i % len(COLORS)],
        fontweight="bold",
    )

# Axes labels and title
ax.set_title("Query Response Latency Distribution\nfor Clinical Insight Bot", fontsize=9)
ax.set_ylabel("Response Latency (ms)", fontsize=8)
ax.set_xlabel("System Configuration", fontsize=8)
ax.set_xticks(positions)
ax.set_xticklabels(configs, fontsize=7)
ax.set_xlim(0.4, len(configs) + 0.6)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)

# Output
out_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/rc-20260502-033724-dd4402/stage-14/charts/fig_latency_analysis.png"
fig.savefig(out_path, dpi=300)
plt.close(fig)
print(f"Saved: {out_path}")