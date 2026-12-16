"""Sequential network calls against the horizon, backbone and head calls kept apart (Table tab:properties).

Formulas of the table, for one sample path:
  autoregressive           backbone ceil(H/P)
  direct multi-step        backbone 1
  hybrid (flow head)       backbone ceil(H/P); head ceil(H/P) * N
  full-window flow         backbone 1; head N        (Aurora type; a diffusion denoiser gives K calls, the same line for K = N)
  masked diffusion         backbone R = ceil(ceil(H/P) / tokens per round)
Solid lines are backbone calls and dashed lines head calls. Where two types share a line (autoregressive and
hybrid backbone; direct and full-window backbone) the first is drawn thick underneath.
Colors are the type-of-generation colors of figstyle.py. CPU only: plotting of closed-form counts.
Run from the project root:  python figures/make_calls_figure.py   (writes figures/calls.pdf and calls.png, 600 dpi)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prisma" / "code"))
import figstyle  # noqa: E402
import paper_style as ps  # noqa: E402

ps.apply(base=8)                      # one text size, 8 pt, black, full frame, as before
C = {"ar": figstyle.MODEL_COLOR["ar"], "direct": figstyle.MODEL_COLOR["direct"],
     "hybrid": figstyle.MODEL_COLOR["ardiff"], "full": figstyle.MODEL_COLOR["flow"],
     "masked": figstyle.MODEL_COLOR["masked"]}
N, TOK = 50, 4                        # flow sampler steps (Sundial, Aurora); tokens unmasked per round
H = np.arange(24, 721)

fig, axes = plt.subplots(1, 2, figsize=(6.10, 2.75), sharey=True)
for i, (ax, P, t) in enumerate(zip(axes, (1, 32), ("One value per output unit", "Patches of 32 values"))):
    units = -(-H // P)
    one = np.ones_like(H)
    kw = dict(where="post")
    ax.step(H, units, color=C["ar"], lw=3.6, zorder=2, **kw)                       # autoregressive backbone
    ax.step(H, one, color=C["direct"], lw=3.6, zorder=2, **kw)                     # direct backbone
    ax.step(H, units, color=C["hybrid"], lw=1.3, zorder=3, **kw)                   # hybrid backbone
    ax.step(H, units * N, color=C["hybrid"], lw=1.4, ls=(0, (4, 2)), zorder=3, **kw)   # hybrid head
    ax.step(H, one, color=C["full"], lw=1.3, zorder=3, **kw)                       # full-window flow backbone
    ax.step(H, np.full_like(H, N), color=C["full"], lw=1.4, ls=(0, (4, 2)), zorder=3, **kw)   # full-window head
    ax.step(H, -(-units // TOK), color=C["masked"], lw=1.4, zorder=3, **kw)        # masked diffusion backbone
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([24, 96, 336, 720]); ax.set_xticklabels(["24", "96", "336", "720"])
    ax.minorticks_off()
    ax.set_xlim(24, 720); ax.set_ylim(0.7, 6e4)
    ax.set_xlabel("Horizon $H$"); ps.panel_title(ax, i, t)
    ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1000", "10000"])
    print(f"P = {P}, N = {N}, tokens per round = {TOK}")
    for h in (24, 96, 336, 720):
        u = -(-h // P)
        print(f"  H={h:4d} AR backbone={u} direct backbone=1 hybrid backbone={u} hybrid head={u * N} "
              f"full-window backbone=1 head={N} masked R={-(-u // TOK)}")
axes[0].set_ylabel("Sequential network calls")
fig.subplots_adjust(left=0.07, right=0.985, top=0.92, bottom=0.31, wspace=0.12)
types = [("Autoregressive", C["ar"]), ("Direct multi-step", C["direct"]), ("Hybrid", C["hybrid"]),
         ("Full-window diffusion or flow", C["full"]), ("Masked diffusion", C["masked"])]
h = [Line2D([0], [0], color=c, lw=1.8) for _, c in types]
h += [Line2D([0], [0], lw=0), Line2D([0], [0], color="#000000", lw=1.3), Line2D([0], [0], color="#000000", lw=1.4, ls=(0, (4, 2)))]
lab = [n for n, _ in types] + ["", "Backbone calls", "Head calls"]   # blank entry fills the column
fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.115), ncol=4, frameon=False,
           handlelength=2.2, columnspacing=1.4, handletextpad=0.5, labelspacing=0.3)
out = ROOT / "figures"
fig.savefig(out / "calls.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(out / "calls.png", dpi=600, bbox_inches="tight", pad_inches=0.03)   # PNG carries its 600 dpi
print("calls.pdf and calls.png written")
