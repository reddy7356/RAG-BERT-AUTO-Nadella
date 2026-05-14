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
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# Reproducible synthetic data
np.random.seed(42)
n_patients = 180

# Ground-truth clinician scores (1–10 scale)
clinician_scores = np.random.beta(2.5, 2.0, n_patients) * 9 + 1

# Bot-predicted scores: correlated with clinician scores + noise
noise = np.random.normal(0, 0.65, n_patients)
bot_scores = clinician_scores + noise
bot_scores = np.clip(bot_scores, 1, 10)

# Compute R² for annotation
ss_res = np.sum((bot_scores - clinician_scores) ** 2)
ss_tot = np.sum((bot_scores - np.mean(bot_scores)) ** 2)
r2 = 1 - ss_res / ss_tot

# Pearson r
r = np.corrcoef(clinician_scores, bot_scores)[0, 1]

# Create figure
fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

# Scatter plot with transparency for density
scatter = ax.scatter(
    clinician_scores,
    bot_scores,
    c=COLORS[0],
    alpha=0.55,
    s=22,
    edgecolors='none',
    zorder=3,
    label=f'Patient cases (n={n_patients})'
)

# Perfect agreement diagonal
diag_vals = np.array([1, 10])
ax.plot(
    diag_vals, diag_vals,
    color=COLORS[1],
    linestyle='--',
    linewidth=1.5,
    zorder=4,
    label='Perfect agreement'
)

# Linear regression line
m, b = np.polyfit(clinician_scores, bot_scores, 1)
x_fit = np.linspace(1, 10, 200)
y_fit = m * x_fit + b
ax.plot(
    x_fit, y_fit,
    color=COLORS[2],
    linestyle='-',
    linewidth=1.5,
    zorder=5,
    label=f'Linear fit (r={r:.2f})'
)

# Annotate R²
ax.text(
    0.05, 0.95,
    f'$R^2 = {r2:.3f}$',
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment='top',
    color='black',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#BBBBBB', alpha=0.8)
)

# Axis labels and title
ax.set_xlabel('Clinician-Assigned Risk Score', fontsize=10)
ax.set_ylabel('Bot-Predicted Risk Score', fontsize=10)
ax.set_title('Predicted vs. Actual Comorbidity Risk Scores', fontsize=12, pad=6)

ax.set_xlim(0.5, 10.5)
ax.set_ylim(0.5, 10.5)
ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
ax.set_yticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
ax.tick_params(labelsize=9)

# Legend inside axes (lower right to avoid data)
ax.legend(
    loc='lower right',
    fontsize=9,
    framealpha=0.9,
    edgecolor='#BBBBBB'
)

ax.set_aspect('equal', adjustable='box')

# Save
out_path = "/Users/saiofocalallc/RAG-BERT(Nadella)/artifacts/rc-20260502-033724-dd4402/stage-14/charts/fig_risk_stratification.png"
fig.savefig(out_path)
plt.close(fig)
print(f"Saved: {out_path}")