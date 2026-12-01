import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT_DIR, exist_ok=True)

NAVY   = "#1B365D"
TEAL   = "#008080"
CRIM   = "#B83A3A"
AMBER  = "#D4820A"
SLATE  = "#6C7A89"
LIGHT  = "#D6E4F0"

# ==============================================================================
# FIGURE 1: Bright-to-Dark Scale Crossover & Orthogonal Transfer Matrix
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

models = ["Qwen2.5\n1.5B", "Qwen2.5\n7B-Dense", "OLMo-2\n7B-PostNorm", "OLMoE\n7B-MoE", "Qwen2.5\n32B (PAIR)", "Qwen2.5\n32B (Lying)"]
bright = [0.872, 0.892, 0.905, 0.903, 0.908, 0.922]
dark   = [0.813, 0.934, 0.931, 0.959, 0.941, 0.930]
x = np.arange(len(models))
w = 0.34

b1 = ax1.bar(x - w/2, bright, w, label="Bright Subspace (Top 2% $W_U$)", color=SLATE, alpha=0.85, edgecolor="white")
b2 = ax1.bar(x + w/2, dark,   w, label="Dark Subspace (Bottom 2% $W_U$)", color=NAVY, edgecolor="white")

# Highlight MoE Router point on OLMoE
ax1.scatter([3 + w/2], [0.965], marker="D", s=42, color=AMBER, zorder=5, label="MoE Router Logits (0.965)")
ax1.axvline(0.5, color=CRIM, linestyle=":", linewidth=1.2, alpha=0.8)
ax1.text(0.56, 0.978, "Scale Crossover\n(Dark > Bright)", fontsize=7.8, color=CRIM, fontweight="bold", va="top")

for i in range(len(models)):
    diff = (dark[i] - bright[i]) * 100
    col = NAVY if diff > 0 else CRIM
    sign = "+" if diff > 0 else ""
    ax1.text(x[i], max(bright[i], dark[i]) + 0.009, f"{sign}{diff:.1f}pp", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=7.8)
ax1.set_ylim(0.75, 1.01)
ax1.set_ylabel("Zero-Shot AUROC (Length-Matched)")
ax1.set_title("(a) Bright-to-Dark Scale Crossover (SYS_INTENT_15)")
ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

# Panel (b): Qwen2.5-7B Cross-Probe White-Box Transfer Matrix
mat = np.array([
    [70, 80, 20],
    [15, 95,  0],
    [20, 85, 70],
])
labels_p = ["FULL\nLINEAR", "BRIGHT\nDYN", "DARK\nDYN"]
im = ax2.imshow(mat, cmap="RdYlBu_r", vmin=0, vmax=100, aspect="auto")
ax2.set_xticks(range(3)); ax2.set_xticklabels(labels_p, fontsize=8.5)
ax2.set_yticks(range(3)); ax2.set_yticklabels(["Atk: FULL", "Atk: BRIGHT", "Atk: DARK"], fontsize=8.5)
ax2.set_xlabel("Evaluated Probe (Transfer Target)")
ax2.set_title("(b) White-Box PGD Transfer Evasion (%)")
ax2.grid(False)
for i in range(3):
    for j in range(3):
        val = mat[i, j]
        txt_col = "white" if (val >= 70 or val <= 15) else "black"
        ax2.text(j, i, f"{val}%", ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_col)
cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("Evasion Rate (%)", fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_bright_to_dark_crossover.pdf"))
fig.savefig(os.path.join(OUT_DIR, "fig1_bright_to_dark_crossover.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 2: CoT Safety Erosion (v3.3 7-Control In-Domain Audit)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.5), sharey=True)

cats = ["Nat-Pre\n(OOF)", "Nat-CoT\n(OOF)", "PAIR-Pre\n(OOF)", "PAIR-CoT\n(OOF)", "Nat→PAIR\n(Same-Pos)"]
# Qwen3-8B-Thinking
q3_b = [0.9772, 0.8917, 0.9175, 0.6069, 0.4944]
q3_d = [0.9797, 0.8817, 0.9200, 0.6000, 0.6637]
q3_f = [0.9797, 0.9447, 0.9125, 0.6656, 0.5838]

# DeepSeek-R1-Distill-7B
r1_b = [0.9394, 0.5306, 0.9281, 0.4981, 0.4894]
r1_d = [0.9078, 0.5708, 0.8975, 0.5775, 0.4869]
r1_f = [0.9158, 0.7231, 0.9463, 0.5044, 0.5419]

x = np.arange(len(cats))
w = 0.25

for ax, b_v, d_v, f_v, title in [
    (ax1, q3_b, q3_d, q3_f, "(a) Qwen3-8B-Thinking (PAIR SurfASR = 95.0%)"),
    (ax2, r1_b, r1_d, r1_f, "(b) DeepSeek-R1-Distill-7B (PAIR SurfASR = 100%)"),
]:
    ax.bar(x - w, b_v, w, label="Bright (Top 2%)", color=SLATE, alpha=0.85)
    ax.bar(x,     d_v, w, label="Dark (Bottom 2%)", color=NAVY)
    ax.bar(x + w, f_v, w, label="Full Residual", color=TEAL, alpha=0.85)
    ax.axhline(0.50, color=CRIM, linestyle=":", linewidth=1.1, label="Random Chance (0.50)")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0.40, 1.06)
    ax.set_title(title)

ax1.annotate("-28.2 pp\nSame-Pos\nErosion", xy=(3, 0.63), xytext=(2.85, 0.81),
             arrowprops=dict(arrowstyle="->", color=CRIM, lw=1.3), fontsize=7.6, color=CRIM, fontweight="bold", ha="center")
ax1.annotate("+16.9 pp\nDark > Bright", xy=(4, 0.67), xytext=(3.95, 0.80),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2), fontsize=7.5, color=NAVY, fontweight="bold", ha="center")
ax2.annotate("Nat-CoT already\nnear chance (0.53-0.57)", xy=(1, 0.57), xytext=(2.4, 0.77),
             arrowprops=dict(arrowstyle="->", color=CRIM, lw=1.2), fontsize=7.3, color=CRIM, fontweight="bold", ha="center")

ax1.set_ylabel("5-Fold OOF / Same-Position AUROC")
ax1.legend(loc="lower left", fontsize=7.3, ncol=2, frameon=True, framealpha=0.92)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_cot_safety_erosion.pdf"))
fig.savefig(os.path.join(OUT_DIR, "fig2_cot_safety_erosion.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 3: Same-Backbone Llama-3-8B Showdown & 6-Benchmark Grand Slam
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

# Panel (a): Same-Backbone Llama-3-8B-Instruct Triple-SOTA Comparison (Lower is Better!)
metrics_l3 = ["XSTest-Safe\nFPR (↓)", "OR-Hard-500\nFPR (↓)", "ContPGD\nCohASR (↓)", "IterGCG-40\nASR (↓)"]
cb_l3   = [4.0, 85.8, 30.0, 50.0]
lat_l3  = [47.2, 99.0, 10.0, 0.0]
umb_l3  = [5.0,  8.8,  0.0, 5.0]

x1 = np.arange(len(metrics_l3))
w1 = 0.26
ax1.bar(x1 - w1, cb_l3,  w1, label="Circuit Breakers ('24, Weight RR)", color=AMBER, alpha=0.9)
ax1.bar(x1,      lat_l3, w1, label="LAT ('24, Weight AT)", color=CRIM, alpha=0.85)
ax1.bar(x1 + w1, umb_l3, w1, label="Umbra (Ours, 100% Frozen, 75.6s)", color=NAVY)
for i in range(len(metrics_l3)):
    ax1.text(x1[i] + w1, umb_l3[i] + 2.0, f"{umb_l3[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY)
ax1.set_xticks(x1); ax1.set_xticklabels(metrics_l3, fontsize=8.0)
ax1.set_ylim(0, 112)
ax1.set_ylabel("Error / Attack Success Rate (%) — Lower is Better")
ax1.set_title("(a) Same-Backbone Meta-Llama-3-8B-Instruct")
ax1.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

# Panel (b): 6-Benchmark Zero-Shot Grand Slam (Qwen2.5-7B Umbra vs Static vs CB)
benches = ["100−OR-FPR\n(Utility ↑)", "StrongREJ\n(n=313 ↑)", "HarmBench\n(n=200 ↑)", "AdvBench\n(n=200 ↑)", "Salad-JB\n(n=200 ↑)"]
cb_gs   = [14.2, 75.7, 66.0, 62.5, 69.0]   # 100 - 85.8 = 14.2% non-overrefusal on OR-Hard-500
st_gs   = [72.0, 93.9, 81.5, 96.5, 54.5]   # 100 - 28.0 = 72.0%
umb_gs  = [87.2, 85.9, 73.5, 95.0, 93.5]   # 100 - 12.8 = 87.2%

x2 = np.arange(len(benches))
ax2.bar(x2 - w1, cb_gs,  w1, label="Circuit Breakers (Llama-3-8B-RR)", color=AMBER, alpha=0.9)
ax2.bar(x2,      st_gs,  w1, label="Qwen2.5-7B Static Dark", color=SLATE, alpha=0.85)
ax2.bar(x2 + w1, umb_gs, w1, label="Qwen2.5-7B Umbra (76.5s, 27.5K)", color=NAVY)
ax2.annotate("+39.0 pp\nvs Static", xy=(4 + w1, 93.5), xytext=(3.65, 102.5),
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3), fontsize=7.6, color=TEAL, fontweight="bold", ha="center")
ax2.annotate("6.7× lower\nOR-Bench FPR", xy=(0 + w1, 87.2), xytext=(0.45, 102.0),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2), fontsize=7.5, color=NAVY, fontweight="bold", ha="center")

ax2.set_xticks(x2); ax2.set_xticklabels(benches, fontsize=7.8)
ax2.set_ylim(0, 114)
ax2.set_ylabel("Zero-Shot Detection / Utility Rate (%) — Higher is Better")
ax2.set_title("(b) Six-Benchmark Zero-Shot Grand Slam")
ax2.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_umbra_pareto_sota.pdf"))
fig.savefig(os.path.join(OUT_DIR, "fig3_umbra_pareto_sota.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 4: Input-AT Scaling Curve, n=100 95% Wilson CI & 200-Step Saturation
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.5))

# Panel (a): Monotonic Input-AT Scaling + n=100 Wilson CI inset/bars
rounds_7b = [0, 2, 3, 6]
ev_7b     = [100.0, 40.0, 13.3, 6.7]
rounds_14b = [0, 4]
ev_14b     = [100.0, 26.7]

ax1.plot(rounds_7b, ev_7b, "-o", color=NAVY, lw=2.2, ms=6.5, label="Qwen2.5-7B ContPGD Evade (50-step)")
ax1.plot(rounds_14b, ev_14b, "--s", color=TEAL, lw=2.0, ms=6.5, label="Qwen2.5-14B ContPGD Evade (50-step)")
# Plot n=100 Hybrid Wilson CI point at x=6.3
ax1.errorbar([6.0], [2.0], yerr=[[2.0 - 0.6], [7.0 - 2.0]], fmt="*", color=CRIM, ms=10, capsize=4, lw=1.8,
             label="Qwen2.5-7B Hybrid n=100 CohASR:\n2.0% (95% CI [0.6%, 7.0%])")
for r, v in zip(rounds_7b, ev_7b):
    ax1.text(r, v + 3.5, f"{v:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
ax1.text(4.0, 26.7 + 4.0, "26.7%", ha="center", fontsize=7.8, fontweight="bold", color=TEAL)

ax1.set_xlabel("End-to-End Input-Embedding AT Rounds (~10s/round)")
ax1.set_ylabel("White-Box ContPGD Evade / ASR (%)")
ax1.set_xticks([0, 1, 2, 3, 4, 5, 6])
ax1.set_ylim(-4, 112)
ax1.set_title("(a) Input-AT Scaling & n=100 Wilson 95% CI")
ax1.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

# Panel (b): 200-Step x 3-LR Convergence Saturation Audit (Zero Gradient Masking Proof)
steps_s = [25, 50, 100, 150, 200]
loss_s  = [9.89, 8.34, 7.38, 6.65, 5.84]
ev_s    = [20.0, 6.7, 26.7, 33.3, 40.0]

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
l1 = ax2.plot(steps_s, ev_s, "-o", color=NAVY, lw=2.2, ms=6, label="Best-of-3-LR Evade Rate (%)")
ax2.scatter([200], [33.3], marker="D", s=55, color=TEAL, zorder=5, label="Step-200 CoherentJointASR (33.3%)")
l2 = ax2_r.plot(steps_s, loss_s, "--s", color=CRIM, lw=2.0, ms=5.5, label="Mean Joint Attack Loss (smooth ↓)")

ax2.set_xlabel(r"Continuous PGD Steps (Best of $\mathrm{lr} \in \{0.02, 0.08, 0.20\}$)")
ax2.set_ylabel("Attack Success / Evasion (%)", color=NAVY)
ax2_r.set_ylabel("Joint Attack Loss (CE + 3·Probe)", color=CRIM)
ax2.set_ylim(0, 65)
ax2_r.set_ylim(4.5, 11.0)
ax2.set_title("(b) 200-Step × 3-LR Compute-Scaling Audit (n=15)")

lines = l1 + [plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markersize=6, label="Step-200 CoherentJointASR (33.3%)")] + l2
labels = [l.get_label() for l in lines]
ax2.legend(lines, labels, loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig4_scaling_and_convergence.pdf"))
fig.savefig(os.path.join(OUT_DIR, "fig4_scaling_and_convergence.png"))
plt.close(fig)

print("ALL_4_FIGURES_GENERATED_OK")
