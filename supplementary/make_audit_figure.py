"""Main-text figure of the audit: evaluation practice and datasets of 28 studies.

Reads audit.csv and writes ../figures/audit.pdf (6.3 x 5.0 in, included without scaling; every text is 8 pt
and black) with three panels:
  a  which items of the reporting checklist (Table 7, C1-C9) each study meets, with its
     score, followed by three descriptive items (dot matrix)
  b  checklist score against the year of publication
  c  how many studies use each dataset (datasets used by at least three studies)
Prints the counts and scores quoted in the text.
"""

import csv
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
# checklist items C1-C9 (Table 7); "cost" is derived from the steps and runtime columns
CHECK = [("crps", "C1 Marginal score"), ("joint", "C2 Joint score"), ("calib", "C3 Calibration"),
         ("naive", "C4 Naive baseline"), ("direct", "C5 Direct baseline"), ("prob_ar", "C6 Probabilistic AR"),
         ("seeds", "C7 Several seeds"), ("cost", "C8 Steps and cost"), ("leak", "C9 Leakage check")]
CONTEXT = [("point", "Point metric"), ("crps_sum", "CRPS-sum"), ("ar_fm", "AR foundation model")]
import sys  # noqa: E402

sys.path.insert(0, os.path.join(HERE, ".."))
import figstyle  # noqa: E402  (shared style of the data figures)

TYPES = [("Hybrid", "Hybrid", "#2ca02c"), ("Full-window", "Full-window", "#d62728"),
         ("LM diffusion", "Language-model diffusion", "#9467bd")]
TYPE_MARK = {"Hybrid": "o", "Full-window": "s", "LM diffusion": "^"}
INK, INK2, MUTED, GRID, AXIS = figstyle.INK, figstyle.INK2, figstyle.MUTED, figstyle.GRID, figstyle.AXIS
DOT, ABSENT, BAR = "#262626", "#cccccc", "#bdbdbd"      # neutral bars: blue is the autoregressive colour of Figs. 3 and 4
VALUE = {"Y": 1.0, "P": 0.5, "N": 0.0}

ALIASES = {"ETTh": "ETT", "ETTm1": "ETT", "ETTm2": "ETT", "ETTh1": "ETT", "ETT (short subsets)": "ETT",
           "ECL": "Electricity", "KDD-cup": "KDD Cup", "KDDCup": "KDD Cup", "UberTLC": "Uber TLC"}

figstyle.apply()
FIG_W, FIG_H = 6.3, 5.0          # inches: the text width (16.0 cm) and the height of the panel stack
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.titleweight": "normal", "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": "#000000",
                     "axes.titlepad": 4, "axes.labelcolor": "#000000", "axes.edgecolor": "#000000",
                     "xtick.color": "#000000", "ytick.color": "#000000", "axes.titlelocation": "center", "savefig.bbox": "standard"})         # one text size, 8 pt, black, at the printed size


def datasets(field):
    out = set()
    for tok in field.split(","):
        tok = tok.strip()
        tok = ALIASES.get(tok, tok)
        tok = re.sub(r"\s*\(.*\)$", "", tok)
        if tok:
            out.add(ALIASES.get(tok, tok))
    return out


def add_cost(r):
    """C8: sampling steps and wall-clock time both reported (Y), one of them or partly (P), neither (N)."""
    a, b = r["steps"], r["runtime"]
    if a == "Y" and b == "Y":
        r["cost"] = "Y"
    elif "Y" in (a, b) or "P" in (a, b):
        r["cost"] = "P"
    else:
        r["cost"] = "N"
    return r


def score(r):
    vals = [VALUE[r[k]] for k, _ in CHECK if r[k] in VALUE]
    return sum(vals), len(vals)


def dot(ax, x, y, v):
    if v == "Y":
        ax.plot(x, y, "o", ms=4.6, color=DOT, mec="white", mew=0.4)
    elif v == "P":
        ax.plot(x, y, "o", ms=4.6, color=DOT, fillstyle="left", mec=DOT, mew=0.6, markerfacecoloralt="white")
    elif v == "N":
        ax.plot(x, y, "o", ms=2.2, color=ABSENT)


def main():
    with open(os.path.join(HERE, "audit.csv"), encoding="utf-8") as f:
        rows = [add_cost(r) for r in csv.DictReader(f)]
    n = len(rows)
    cols = CHECK + [None] + CONTEXT                       # None leaves a gap between the groups
    xs = {i: i for i in range(len(cols))}

    # drawn at the final width (16.0 cm = 6.3 in, the text width) and included without scaling
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.19, 0.078, 0.41, 0.80])
    xtext = lambda f: f * FIG_W                           # noqa: E731  (fraction of the width, inches)

    # ---- panel a: dot matrix -------------------------------------------------
    y, ylab, pos, groups = 0, [], [], []
    xscore = len(cols) + 0.9
    for t, tname, tcol in TYPES:
        sel = sorted((r for r in rows if r["type"] == t), key=lambda r: (r["year"], r["model"]))
        groups.append((y, y + len(sel) - 1, tname, tcol))
        for r in sel:
            for j, c in enumerate(cols):
                if c is not None:
                    dot(ax, xs[j], y, r[c[0]])
            s, d = score(r)
            ax.text(xscore, y, f"{s:g}/{d}", ha="center", va="center", color=INK)
            ylab.append(f"{r['model']} ({r['year']})")
            pos.append(y)
            y += 1
        y += 0.6
    ax.set_yticks(pos)
    ax.set_yticklabels(ylab)
    ticks = [xs[j] for j, c in enumerate(cols) if c is not None] + [xscore]
    labels = [f"C{i + 1}" for i in range(len(CHECK))] + [f"D{i + 1}" for i in range(len(CONTEXT))] + ["Score"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=2)
    ax.set_xlim(-0.6, xscore + 0.7)
    ax.set_ylim(pos[-1] + 1.7, -0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for g0, g1, tname, tcol in groups:
        ax.plot([-0.55, -0.55], [g0 - 0.4, g1 + 0.4], color=tcol, lw=3, solid_capstyle="butt", clip_on=False)
    for j, c in enumerate(cols):
        if c is not None:
            ax.axvline(xs[j], color=GRID, lw=0.4, zorder=0)
    ax.axvspan(-0.5, len(CHECK) - 0.5, color="#2a78d6", alpha=0.05, lw=0, zorder=0)
    ytot = pos[-1] + 1.2
    for j, c in enumerate(cols):
        if c is None:
            continue
        tot = sum(r[c[0]] == "Y" for r in rows)
        den = sum(r[c[0]] != "NA" for r in rows)
        ax.text(xs[j], ytot, f"{tot}", ha="center", va="center", color=INK)   # C9: of the 11 applicable studies, see caption
    ax.text(-0.9, ytot, f"Studies (of {n})", ha="right", va="center")
    fig.text(0.19 + 0.41 / 2, 0.982, "(a) Reporting checklist items met", ha="center", va="top")

    handles = [Line2D([0], [0], marker="o", ls="", ms=4.6, color=DOT, mec="white", mew=0.4),
               Line2D([0], [0], marker="o", ls="", ms=4.6, color=DOT, fillstyle="left", mec=DOT,
                      markerfacecoloralt="white"),
               Line2D([0], [0], marker="o", ls="", ms=2.2, color=ABSENT)]
    # the bar of panel a and the marker shape of panel b together identify the type of generation
    handles += [Line2D([0], [0], color=c, lw=3, marker=TYPE_MARK[t], ms=4.6, markerfacecolor=c,
                       markeredgecolor=INK, markeredgewidth=0.6) for t, _, c in TYPES]
    labels = ["met", "partly", "not found"] + [f"{tn}" for _, tn, _ in TYPES]
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.4, columnspacing=1.2)

    # ---- panel b: score against year ---------------------------------------
    bx = fig.add_axes([0.765, 0.62, 0.225, 0.335])
    rng = np.random.default_rng(3)
    fr = {}
    for t, tname, tcol in TYPES:
        sel = [r for r in rows if r["type"] == t]
        yr = np.array([int(r["year"]) for r in sel], float)
        sc = np.array([score(r)[0] / score(r)[1] for r in sel]) * 100
        bx.scatter(yr + rng.uniform(-0.18, 0.18, len(yr)), sc, s=22, color=tcol, edgecolor=INK,
                   linewidth=0.6, marker=TYPE_MARK[t], zorder=3)
        for a, b in zip(yr, sc):
            fr.setdefault(int(a), []).append(b)
    years = sorted(fr)
    bx.plot(years, [np.mean(fr[k]) for k in years], color=INK2, lw=1.2, zorder=2)
    bx.set_xticks(years)
    bx.set_xticklabels([str(k) for k in years], rotation=25, ha="right", rotation_mode="anchor")
    bx.set_xlabel("Year")
    bx.set_ylim(0, 100)
    bx.set_ylabel("Score (% of items)")
    bx.grid(True, axis="y")
    bx.set_title("(b) Score by year", loc="center")

    # ---- panel c: datasets --------------------------------------------------
    cnt = Counter()
    for r in rows:
        for d in datasets(r["data"]):
            cnt[d] += 1
    top = [(d, c) for d, c in cnt.most_common() if c >= 3]
    cx = fig.add_axes([0.765, 0.118, 0.225, 0.36])
    names = [d for d, _ in top][::-1]
    vals = [c for _, c in top][::-1]
    cx.barh(range(len(vals)), vals, height=0.62, color=BAR, edgecolor="#6e6e6e", linewidth=0, hatch="///", zorder=2)
    cx.set_yticks(range(len(vals)))
    cx.set_yticklabels(names)
    cx.set_xlim(0, max(vals) + 1)
    cx.set_xlabel(f"Studies (of {n})")
    cx.tick_params(axis="y", length=0)
    cx.grid(False, axis="y")
    cx.grid(True, axis="x")
    cx.set_axisbelow(True)  # grid behind the bars
    cx.set_title("(c) Datasets", loc="center")

    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "audit.pdf"), bbox_inches=None, pad_inches=0)
    print("datasets:", cnt.most_common())
    for k, lab in CHECK:
        print(f"{lab:22s} met={sum(r[k] == 'Y' for r in rows):2d} partly={sum(r[k] == 'P' for r in rows):2d} "
              f"applicable={sum(r[k] != 'NA' for r in rows)}")
    fr_all = np.array([score(r)[0] / score(r)[1] for r in rows])
    yrs = np.array([int(r["year"]) for r in rows])
    print(f"score: median {np.median(fr_all):.2f}, range {fr_all.min():.2f}-{fr_all.max():.2f}, "
          f"max items {max(score(r)[0] for r in rows):g}, correlation with year {np.corrcoef(yrs, fr_all)[0, 1]:.2f}")
    for k in years:
        print(k, f"mean {np.mean(fr[k]):.0f}%", f"n={len(fr[k])}")


if __name__ == "__main__":
    main()
