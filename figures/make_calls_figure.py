"""Sequential network calls against the horizon (Table tab:properties formulas). Run from project root."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prisma" / "code"))
import paper_style as ps  # noqa: E402
ps.apply(base=8)

K, TOK = 50, 4          # noise levels (Sundial, Aurora); tokens unmasked per round
H = np.arange(24, 721)

def calls(h, P):
    units = -(-h // P)                  # ceil(H/P)
    return {"Autoregressive": units, "Hybrid": units * K,
            "Full-window diffusion or flow": np.full_like(h, K),
            "Masked diffusion": -(-units // TOK),
            "Direct multi-step": np.ones_like(h)}

style = {"Direct multi-step": (ps.GRAY, "--", 1.4), "Autoregressive": (ps.BLUE, "-", 1.4),
         "Hybrid": (ps.EXTRA[0], "-", 1.4), "Full-window diffusion or flow": (ps.RED, "-", 1.4),
         "Masked diffusion": (ps.EXTRA[2], "-", 1.4)}
fig, axes = plt.subplots(1, 2, figsize=(6.10, 2.6), sharey=True)
for i, (ax, P, t) in enumerate(zip(axes, (1, 32), ("One value per output unit", "Patches of 32 values"))):
    c = calls(H, P)
    for k, (col, ls, lw) in style.items():
        ax.step(H, c[k], where="post", color=col, ls=ls, lw=lw, label=k, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([24, 96, 336, 720]); ax.set_xticklabels(["24", "96", "336", "720"])
    ax.minorticks_off()
    ax.set_xlim(24, 720); ax.set_ylim(0.7, 6e4)
    ax.set_xlabel("Horizon $H$"); ps.panel_title(ax, i, t)
    ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1000", "10000"])
    print(f"P = {P}, K = {K}, tokens per round = {TOK}")
    for h in (24, 96, 336, 720):
        print(f"  H={h:4d} " + "  ".join(f"{k}={int(c[k][h-24])}" for k in style))
axes[0].set_ylabel("Sequential network calls")
fig.subplots_adjust(left=0.07, right=0.985, top=0.92, bottom=0.27, wspace=0.12)
h, l = axes[0].get_legend_handles_labels()   # reference line first
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.075), ncol=len(h), frameon=False,
           handlelength=1.8, columnspacing=1.3, handletextpad=0.5)
ps.save(fig, "figures/calls")
