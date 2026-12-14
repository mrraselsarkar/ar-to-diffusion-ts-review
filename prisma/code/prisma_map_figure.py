"""Systematic-map figure: primary studies by year, pretrained subset, application domain.
Reads prisma/results/prisma_summary.json. Run from the project root."""
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps  # noqa: E402  (figure style helper, copied next to this script)
ps.apply(base=8)

S = json.load(open("prisma/results/prisma_summary.json"))
G, D = S["map_primary_group_by_year"], S["primary_domain_by_family"]
years = [str(y) for y in range(2021, 2027)]
assert all(G[g]["2020"] == 0 for g in G), "2020 not empty"

def ser(*gs): return [sum(G[g][y] for g in gs) for y in years]
df = ser("diffusion_one", "diffusion_pre", "flow_one", "flow_pre")
fm, llm = ser("foundation"), ser("llm")
pre = ser("diffusion_pre", "flow_pre")
dom = ["general", "energy", "weather_climate", "finance_economics", "traffic_mobility", "health", "other"]
dom_lab = ["General", "Energy", "Weather and climate", "Finance and economics",
           "Traffic and mobility", "Health", "Other"]
dfd = {d: D["diffusion"][d] + D["flow"][d] for d in dom}

assert sum(df) == 417 and df[0] == 2 and df[-1] == 235
assert sum(pre) == 12 and pre[3:] == [3, 2, 7] and sum(pre[:3]) == 0
assert sum(fm) == 656 and sum(llm) == 589
assert sum(dfd.values()) == 417 and dfd["weather_climate"] == 92
assert D["diffusion"]["weather_climate"] == 83 and D["flow"]["weather_climate"] == 9
print("query_date", S["query_date"])
print("diffusion or flow", sum(df), dict(zip(years, df)))
print("pretrained", sum(pre), dict(zip(years, pre)))
print("foundation", sum(fm), "llm", sum(llm))
print("domain sum", sum(dfd.values()), "weather_climate", dfd["weather_climate"])

names = ["Diffusion or flow", "Foundation model", "Adapted language model"]
cols = [ps.RED, ps.BLUE, ps.LIGHT_BLUE]
fig = plt.figure(figsize=(6.30, 4.4))
gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], hspace=0.55, wspace=0.22, left=0.075, right=0.995, top=0.95, bottom=0.20)
a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
ps.grouped_bars(a, years, dict(zip(names, [df, fm, llm])), colors=cols, rotate=0)
ps.panel_title(a, 0, "Primary studies per year"); a.set_ylabel("Studies")
ps.grouped_bars(b, years, {names[0]: pre}, colors=[ps.RED], hatches=[ps.HATCHES[0]], rotate=0)
ps.panel_title(b, 1, "Pretrained diffusion or flow"); b.set_ylabel("Studies")
b.set_yticks(range(0, max(pre) + 1, 1 if max(pre) < 10 else 2))
share = lambda v: [100 * v[d] / sum(v.values()) for d in dom]
ps.grouped_bars(c, dom_lab, dict(zip(names, [share(dfd), share(D["foundation"]), share(D["llm"])])),
                colors=cols)
ps.panel_title(c, 2, "Application domain"); c.set_ylabel("Share of studies (%)")
for ax in (a, b, c):  # headroom so no bar touches the top of the frame
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
ps.bottom_legend(fig, [a], y=0.055)
ps.save(fig, "figures/prisma_map")
