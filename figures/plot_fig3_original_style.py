"""Figure 3. Means and item-level SE across 200 archived instances."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LOCAL_NPZ = ROOT.parent / 'logs' / 'fig3_anyedit_real_200.npz'

with np.load(LOCAL_NPZ) as data:
    ids = data["ids"]
    win = data["win"].astype(np.float64)        # (200, 100)
    delta = data["delta"].astype(np.float64)    # (200, 8, 100)

assert len(set(ids)) == len(ids) == 200
assert win.shape == (200, 100) and np.isin(win, [0, 1]).all()
assert delta.shape == (200, 8, 100) and np.isfinite(delta).all()

x = np.arange(1, 101)
n = len(ids)

# Edit Efficacy: mean and one standard error over 200 instances
eff_mean = 100.0 * win.mean(axis=0)
eff_se = 100.0 * win.std(axis=0, ddof=1) / np.sqrt(n)

# Probability Shift: per-instance mean absolute probability shift across 8 random perturbation draws,
# then mean and one standard error over 200 instances
per_sample_shift = np.abs(delta).mean(axis=1)   # (200, 100)
shift_mean = per_sample_shift.mean(axis=0)
shift_se = per_sample_shift.std(axis=0, ddof=1) / np.sqrt(n)

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
width, height = 900, 553
fig = plt.figure(figsize=(width / 144, height / 144), dpi=300)

ax = fig.add_axes([0.118, 0.140, 0.752, 0.815])
right = ax.twinx()

ax.set(xlim=(-4, 104), ylim=(0, 100), xticks=np.arange(0, 101, 20))
right.set_yscale("log")
right.set_ylim(1e-3, 1e-1)
right.minorticks_off()
right.spines["top"].set_visible(False)
ax.spines["top"].set_zorder(1)
ax.set_axisbelow(True)
ax.grid(lw=0.6, color="#eaeaea")

for axis, center, se, col, ink, label in [
    (ax, eff_mean, eff_se, "#f08080", "#eb6464", "Edit Efficacy"),
    (right, shift_mean, shift_se, "#80cdeb", "#2bacde", "Probability Shift"),
]:
    lo = np.maximum(center - se, axis.get_ylim()[0])
    hi = np.minimum(center + se, axis.get_ylim()[1])
    axis.fill_between(x, lo, hi, color=col, alpha=0.28, lw=0.4)
    axis.plot(x, center, color=col, lw=1.8, clip_on=(axis is right))
    axis.tick_params(axis="y", labelsize=14, labelcolor=ink, length=2.5, pad=2)
    axis.set_ylabel(label, color=ink, fontsize=15.5, weight="bold", labelpad=1)
    for sp in axis.spines.values():
        sp.set_linewidth(1.0)

ax.tick_params(axis="x", labelsize=14, length=2.5, pad=2)
ax.set_xlabel("Number of Tokens", size=16, weight="bold", labelpad=1)

out = ROOT / "method_2.png"
fig.savefig(out, dpi=300)
plt.close(fig)
print(f"Saved {out} ({out.stat().st_size} bytes)")
print(f"  N=200 instances: Eff {eff_mean[0]:.2f}% -> {eff_mean[-1]:.2f}% | Shift {shift_mean[0]:.5f} -> {shift_mean[-1]:.5f}")
