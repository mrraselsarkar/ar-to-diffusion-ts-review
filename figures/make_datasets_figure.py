"""Datasets used by the 28 appraised studies (supplementary/audit.csv). Run from project root.
Writes supplementary/dataset_counts.csv, figures/datasets.pdf and figures/datasets.png."""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prisma" / "code"))
import paper_style as ps  # noqa: E402
ps.apply(base=8)

# Entries that contain a comma inside one name are protected before splitting.
PROTECT = {"Proprietary mobile traffic, 11 cities": "Proprietary mobile traffic"}
# Normalization map (lower case raw name -> group).
NORM = {"ett": "ETT", "etth": "ETT", "etth1": "ETT", "ettm1": "ETT", "ettm2": "ETT",
        "ett (short subsets)": "ETT", "ecl": "Electricity", "electricity": "Electricity",
        "kdd-cup": "KDD Cup", "kddcup": "KDD Cup", "navier--stokes": "Navier-Stokes",
        "equity and crypto price bars": "Equity and crypto prices",
        "era5 global weather": "ERA5", "pde data": "PDE data"}
TYPES = ["Autoregressive", "Hybrid", "Full-window", "LM diffusion", "Direct"]
TCOL = {"Autoregressive": ps.BLUE, "Hybrid": ps.EXTRA[0], "Full-window": ps.RED,
        "LM diffusion": ps.EXTRA[2], "Direct": ps.GRAY}
TLAB = {"Autoregressive": "Autoregressive", "Hybrid": "Hybrid", "Full-window": "Full-window",
        "LM diffusion": "Language-model or masked diffusion", "Direct": "Direct"}

rows = list(csv.DictReader(open("supplementary/audit.csv", encoding="utf-8")))
used = defaultdict(set)          # dataset -> set of study keys
by_study, seen_map = {}, {}
for r in rows:
    raw = r["data"]
    for k, v in PROTECT.items():
        raw = raw.replace(k, v)
    names = set()
    for item in (s.strip() for s in raw.split(",")):
        g = NORM.get(item.lower(), item)
        seen_map[item] = g
        names.add(g)
    by_study[r["key"]] = (r["type"], names)
    for g in names:
        used[g].add(r["key"])
type_of = {r["key"]: r["type"] for r in rows}

print("Normalization map (raw name -> group):")
for k in sorted(seen_map):
    if k != seen_map[k]:
        print(f"  {k!r} -> {seen_map[k]!r}")
print("Unchanged names:", ", ".join(sorted(k for k in seen_map if k == seen_map[k])))

with open("supplementary/dataset_counts.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["dataset", "studies", "by_type"])
    for g, ks in sorted(used.items(), key=lambda t: (-len(t[1]), t[0])):
        c = Counter(type_of[k] for k in ks)
        w.writerow([g, len(ks), "; ".join(f"{t} {c[t]}" for t in TYPES if c[t])])

n = len(rows)
cnt = {g: len(k) for g, k in used.items()}
once = sum(1 for v in cnt.values() if v == 1)
print(f"studies = {n}; distinct datasets = {len(cnt)}; used by exactly one study = {once}")
top = sorted(((g, v) for g, v in cnt.items() if v >= 3), key=lambda t: (-t[1], t[0]))
print("used by >= 3 studies:", top)
common = [g for g, _ in top[:5]]
share = sum(1 for k, (t, s) in by_study.items() if s & set(common))
n_per = {k: len(s) for k, (t, s) in by_study.items()}
print(f"five most common = {common}; studies using at least one = {share}")
vals = sorted(n_per.values())
print(f"datasets per study: median = {np.median(vals)}, min = {vals[0]}, max = {vals[-1]}")
bins = [(1, 1, "1"), (2, 3, "2-3"), (4, 5, "4-5"), (6, 7, "6-7"), (8, 99, "8 or more")]
for lo, hi, lab in bins:
    print(f"  {lab}: {sum(1 for v in vals if lo <= v <= hi)} studies")
none_common = [k for k, (t, s) in by_study.items() if not (s & set(common))]
print("studies using none of the five:", [(k, type_of[k]) for k in none_common])
one = sorted(g for g, v in cnt.items() if v == 1)
print("datasets used once:", len(one))
for t in TYPES:
    ks = [k for k in n_per if type_of[k] == t]
    if ks:
        print(f"  {t}: {len(ks)} studies, median datasets {np.median([n_per[k] for k in ks])}")

# ------------------------------------------------------------ figure
types = [t for t in TYPES if any(type_of[k] == t for k in type_of)]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.10, 2.6), gridspec_kw={"width_ratios": [1, 1]})
dbins = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 99, "11 or more")]
dv = [sum(1 for v in cnt.values() if lo <= v <= hi) for lo, hi, _ in dbins]
print("datasets by number of studies using them:", dict(zip([l for _, _, l in dbins], dv)))
a.bar(np.arange(len(dbins)), dv, color="#333333", linewidth=0, zorder=3)
a.set_xticks(np.arange(len(dbins))); a.set_xticklabels([l for _, _, l in dbins])
a.set_xlabel("Number of studies using a dataset"); a.set_ylabel("Number of datasets")
a.set_ylim(0, max(dv) + 2)
ps.panel_title(a, 0, "Use of the datasets")

lab = [l for _, _, l in bins]
left = np.zeros(len(bins))
for t in types:
    v = np.array([sum(1 for k in n_per if type_of[k] == t and lo <= n_per[k] <= hi)
                  for lo, hi, _ in bins])
    b.bar(np.arange(len(bins)), v, bottom=left, color=TCOL[t], linewidth=0, zorder=3)
    left += v
b.set_xticks(np.arange(len(bins))); b.set_xticklabels(lab)
b.set_xlabel("Datasets per study"); b.set_ylabel("Number of studies")
b.set_yticks(range(0, int(left.max()) + 2, 2)); b.set_ylim(0, left.max() + 1)
ps.panel_title(b, 1, "Datasets per study")
h = [plt.Rectangle((0, 0), 1, 1, color=TCOL[t], linewidth=0) for t in types]; l = [TLAB[t] for t in types]
fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.27, wspace=0.22)
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=len(h), frameon=False,
           handlelength=1.2, columnspacing=1.3, handletextpad=0.5)
ps.save(fig, "figures/datasets")
