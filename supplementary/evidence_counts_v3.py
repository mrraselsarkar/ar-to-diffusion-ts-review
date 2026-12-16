"""Cell counts behind the point and probabilistic classes of the evidence matrix (Table 7).

A cell is a dataset (or a benchmark aggregate) times a metric, at the headline level (the average over horizons
where a paper reports one). The model wins a cell when its printed value is the best, or tied for best, among the
comparators listed for that row; a tie is a cell where it equals the best comparator. The foundation-model split
repeats the count against the pretrained direct or autoregressive foundation models among the comparators only
(Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai, Timer, Time-MoE, TiRex, Toto, Lag-Llama, TimeGPT, Sundial,
Kronos); cells without such a comparator are left out of the split.

Input: the text of each model's own paper, read from a folder of PDFs (default: papers_text/ next to this script,
or the folder given as the first argument). The papers are copyrighted, so the folder is not part of the repository.
Save each PDF in the folder under the name below; its text is extracted with PyMuPDF (2.2) on the first run, one
'=====PAGE n' marker per page, into <name>.txt. The line offsets used for Diffusion-LLM assume this extraction.

    sundial.pdf   https://arxiv.org/abs/2502.00816v4         kit.pdf      https://arxiv.org/abs/2609.34507v1
    timedit.pdf   https://arxiv.org/abs/2409.02322v2         diffllm.pdf  https://arxiv.org/abs/2606.23391v1
    utsd_v1.pdf   https://arxiv.org/abs/2412.03068v1         leaf.pdf     https://aclanthology.org/2025.findings-emnlp.58/
    aurora.pdf    https://arxiv.org/abs/2509.22295v6
    uomo.pdf      https://arxiv.org/abs/2410.15322v4

GenCast has no counted cells; its classes come from the percentages its paper reports (evidence_matrix_v3.csv).
Output: results_v3/evidence_counts.json.
CPU only: comparisons of a few hundred printed numbers, no resampling.   Run:  python evidence_counts_v3.py [folder]
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "papers_text")
NUM = r"-?\d*\.?\d+(?:[eE][+-]?\d+)?"


def read(name):
    path = os.path.join(PDF, name)
    if not os.path.exists(path):
        if not os.path.exists(path[:-4] + ".pdf"):
            raise SystemExit(f"{path[:-4]}.pdf is missing: save the paper there (names and links at the top of this script)")
        import pymupdf
        doc = pymupdf.open(path[:-4] + ".pdf")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(f"\n=====PAGE {i + 1}\n" + p.get_text() for i, p in enumerate(doc)))
    return open(path, encoding="utf-8", errors="replace").read()


def flat(name):
    return read(name).replace("\n", " ")


def fl(tok):
    return None if tok in ("-", "/", "−") else float(tok.replace("−", "-"))


class Tally:
    """Collects cells: value of the model, dict of comparator values, lower-is-better flag, label."""

    def __init__(self, fm):
        self.fm, self.cells = set(fm), []

    def add(self, label, mine, comps, lower=True):
        comps = {k: v for k, v in comps.items() if v is not None}
        self.cells.append((label, mine, comps, lower))

    def result(self):
        def best(mine, vals, lower):
            if not vals:
                return None
            b = min(vals) if lower else max(vals)
            return "win" if (mine < b if lower else mine > b) else ("tie" if mine == b else "loss")
        out = {"cells": len(self.cells), "win": 0, "tie": 0, "loss": 0, "fm_cells": 0, "fm_win": 0, "fm_tie": 0, "fm_loss": 0,
               "lost_cells": [], "tied_cells": []}
        for label, mine, comps, lower in self.cells:
            r = best(mine, list(comps.values()), lower)
            out[r] += 1
            if r == "loss":
                out["lost_cells"].append(label)
            if r == "tie":
                out["tied_cells"].append(label)
            fm = [v for k, v in comps.items() if k in self.fm]
            rf = best(mine, fm, lower)
            if rf:
                out["fm_cells"] += 1
                out["fm_" + rf] += 1
        out["best_or_tied"] = out["win"] + out["tie"]
        out["fm_best_or_tied"] = out["fm_win"] + out["fm_tie"]
        return out


def sundial_point():
    t = flat("sundial.txt")
    s = t.index("ETTm1 0.354")
    seg = t[s:t.index("1st Count", s)]
    parts = re.split(r"(ETTm2|ETTh1|ETTh2|ECL|Weather)", seg)
    names = ["ETTm1"] + parts[1::2]
    vals = [parts[0].replace("ETTm1", "")] + parts[2::2]
    models = ["SundialS", "SundialB", "SundialL", "Time-MoE-B", "Time-MoE-L", "Time-MoE-U", "Timer-XL", "Moirai-B", "Moirai-L",
              "Chronos-B", "Chronos-L", "TimesFM"]
    fm = [m for m in models if not m.startswith("Sundial")]
    T = Tally(fm)
    for n, v in zip(names, vals):
        x = [fl(a) for a in v.split()]
        for j, met in enumerate(("MSE", "MAE")):
            row = {m: x[2 * i + j] for i, m in enumerate(models)}
            T.add(f"{n} {met}", row["SundialB"], {k: v for k, v in row.items() if not k.startswith("Sundial")})
    # GIFT-Eval aggregate (Table 2, page 6) and FEV aggregate (Fig. 4, page 7, bar labels read by eye)
    T.add("GIFT-Eval MASE", 0.673, {"TimesFM": 0.680, "Chronos": 0.786, "Moirai": 0.809, "PatchTST": 0.762, "iTransformer": 0.802,
                                    "TabPFN": 0.748, "N-BEATS": 0.842, "DeepAR": 1.206})
    T.add("FEV MASE", 0.834, {"Chronos": 0.832, "Moirai": 0.907, "PatchTST": 0.810, "N-BEATS": 0.835, "DeepAR": 0.843, "DLinear": 0.894})
    best_size = 0
    for n, v in zip(names, vals):
        x = [fl(a) for a in v.split()]
        for j in range(2):
            mine = min(x[0 + j], x[2 + j], x[4 + j])
            others = [x[2 * i + j] for i in range(3, 12) if x[2 * i + j] is not None]
            best_size += mine <= min(others)
    return T.result(), {"best_of_three_sizes_wins_on_tslib_cells": best_size, "size_used": "Sundial Base"}


def sundial_prob():
    T = Tally(["TimesFM", "Chronos", "Moirai", "TabPFN"])
    T.add("GIFT-Eval CRPS", 0.472, {"TimesFM": 0.465, "Chronos": 0.551, "Moirai": 0.515, "PatchTST": 0.496, "iTransformer": 0.524,
                                    "TabPFN": 0.480, "N-BEATS": 0.689, "DeepAR": 0.721})
    T.add("FEV WQL", 0.694, {"Chronos": 0.662, "Moirai": 0.696, "PatchTST": 0.684, "N-BEATS": 0.681, "TFT": 0.639, "DeepAR": 0.733})
    return T.result()


def timedit():
    t = flat("timedit.txt")
    s = t.index("ETTh1 (MSE) 96")
    seg = t[s:t.index("Table 2: Forecasting", s)]
    models = ["TimeDiT", "Moirai-S", "Moirai-B", "Moirai-L", "iTransformer", "TimesNet", "PatchTST", "Crossformer", "TiDE", "DLinear",
              "SCINet", "FEDformer"]
    fm = ["Moirai-S", "Moirai-B", "Moirai-L"]
    A, H = Tally(fm), Tally(fm)
    for blk in re.finditer(r"(ETTh\d) \((MSE|MAE)\)(.*?)(?=ETTh\d \((?:MSE|MAE)\)|$)", seg):
        ds, met, body = blk.groups()
        for hz, nums in re.findall(r"(96|192|336|720|Avg\.)((?:\s" + NUM + "){12})", body):
            x = [float(a) for a in nums.split()]
            row = dict(zip(models, x))
            cmp_ = {k: v for k, v in row.items() if k != "TimeDiT"}
            (A if hz == "Avg." else H).add(f"{ds} {met} {hz}", row["TimeDiT"], cmp_)
    return A.result(), H.result()


def timedit_prob():
    models = ["TimeDiT", "TEMPO", "Moirai-S", "Moirai-B", "Moirai-L", "Lag-Llama", "TimeMixer", "TimeLLM", "Timer"]
    data = {"Solar": "0.424 0.581 0.884 0.948 1.042 0.690 0.999 0.997 0.101", "Electricity": "0.030 0.081 0.079 0.072 0.039 0.065 0.302 0.303 0.301",
            "Traffic": "0.351 0.147 0.215 0.191 0.111 0.275 0.403 0.368 0.384", "Taxi": "0.392 0.400 0.463 0.428 0.597 0.620 0.785 0.782 0.788",
            "Exchange": "0.019 0.030 0.007 0.012 0.011 0.024 0.079 0.076 0.072"}
    T = Tally(["Moirai-S", "Moirai-B", "Moirai-L", "Lag-Llama", "Timer"])
    for d, v in data.items():
        row = dict(zip(models, [float(a) for a in v.split()]))
        T.add(f"{d} CRPS-sum", row["TimeDiT"], {k: x for k, x in row.items() if k != "TimeDiT"})
    return T.result()


def utsd():
    t = flat("utsd_v1.txt")
    # Table 2, across-domain columns: Ours, Moirai, UniTime, GPT4TS (MSE, MAE each), Avg rows of the seven datasets
    seg = t[t.index("Table 2: Comparison of the performance"):t.index("Table 3: Comparison")]
    T2 = Tally(["Moirai"])
    names = re.findall(r"(ETTm1|ETTm2|ETTh1|ETTh2|Electricity|Traffic|Weather)\s+96", seg)
    avgs = re.findall(r"Avg((?:\s" + NUM + "){24})", seg)
    for n, a in zip(names, avgs):
        x = [float(v) for v in a.split()][:8]
        for j, met in enumerate(("MSE", "MAE")):
            T2.add(f"{n} {met}", x[j], {"Moirai": x[2 + j], "UniTime": x[4 + j], "GPT4TS": x[6 + j]})
    # Table 3, zero-shot transfers: Ours, TimeLLM, LLMTime, GPT4TS, DLinear, PatchTST, TimesNet, FEDformer, Autoformer, Informer
    seg3 = t[t.index("ETTm2→ETTm1"):t.index("UTSD DiffusionTS CSDI")]
    T3 = Tally([])
    comp = ["TimeLLM", "LLMTime", "GPT4TS", "DLinear", "PatchTST", "TimesNet", "FEDformer", "Autoformer", "Informer"]
    for m in re.finditer(r"(ETT\w+→ETT\w+)((?:\s" + NUM + "){20})", seg3):
        x = [float(v) for v in m.group(2).split()]
        for j, met in enumerate(("MSE", "MAE")):
            T3.add(f"{m.group(1)} {met}", x[j], {c: x[2 + 2 * i + j] for i, c in enumerate(comp)})
    return T2.result(), T3.result()


def aurora():
    L = [l.strip() for l in read("aurora.txt").split("\n")]

    def block(a, b, names):
        out, cur = {}, None
        for l in L[a:b]:
            if l in names:
                cur = l
                out[cur] = []
            elif cur and l:
                out[cur].append(l)
        return {k: re.findall(r"-|/|" + NUM, " ".join(v)) for k, v in out.items()}
    t2 = block(955, 1110, ["ETT (Avg)", "Weather", "Electricity", "Traffic", "Solar", "PEMS08", "Wind"])
    t3 = block(1190, 1330, ["ETT (Avg)", "Weather", "Electricity", "Traffic", "Exchange", "ILI"])
    m2 = ["Aurora", "Sundial", "ROSE", "Timer", "TimesFM", "Chronos", "Time-MoE", "UniTS", "Moirai", "TTM"]
    m3 = ["Aurora", "Sundial", "Chronos", "Moirai", "Lag-Llama", "TSDiff", "CSDI", "TimeGrad", "GRU-MAF"]
    P = Tally(m2[1:])
    for d, v in t2.items():
        x = [fl(a) for a in v[:20]]
        for j, met in enumerate(("MSE", "MAE")):
            P.add(f"{d} {met}", x[j], {m: x[2 * i + j] for i, m in enumerate(m2) if i})
    Q = Tally(["Sundial", "Chronos", "Moirai", "Lag-Llama"])
    for d, v in t3.items():
        x = [fl(a) for a in v[:18]]
        for j, met in enumerate(("CRPS", "NMAE")):
            Q.add(f"{d} {met}", x[j], {m: x[2 * i + j] for i, m in enumerate(m3) if i})
    return P.result(), Q.result()


def uomo():
    L = [l.strip() for l in read("uomo.txt").split("\n")]

    def table(a, b):
        s = next(i for i, l in enumerate(L) if l.startswith(a))
        e = next(i for i, l in enumerate(L) if i > s and l.startswith(b))
        rows, cur = {}, None
        for l in L[s + 3:e]:
            if re.fullmatch(r"[0-9.]+%?", l):
                if cur:
                    rows[cur].append(l)
            elif l not in ("RMSE", "MAE"):
                cur = l
                rows.setdefault(cur, [])
        return {k: [float(x) for x in v] for k, v in rows.items() if len(v) == 14 and not v[0].endswith("%")}
    T = Tally(["TimeGPT", "Lagllama"])
    for tab, (a, b) in (("short", ("Table 1: Performance", "Table 2")), ("long", ("Table 2: Performance", "Table 3"))):
        rows = table(a, b)
        mine = rows.pop("UoMo (our)")
        for j in range(14):
            T.add(f"{tab} col{j // 2} {'RMSE' if j % 2 == 0 else 'MAE'}", mine[j], {k: v[j] for k, v in rows.items()})
    return T.result()


def kit():
    t = flat("kit.txt")
    T = Tally(["Kronos-base", "Kronos-base-FT", "Sundial", "Chronos-Bolt", "Chronos-2", "TimesFM 2.5", "TimesFM 3"])
    for tab, a, b in (("return", "Table 1: Return", "Table 2"), ("volatility", "Table 2: Volatility", "Figure")):
        s = t.index(a)
        e = t.index(b, s + 10)
        seg = t[s:e].replace("−", "-")
        rows = {}
        for m in re.finditer(r"(KiT|Kronos-base-FT|Kronos-base|Sundial|Chronos-Bolt extended|Chronos-2|TimesFM 2\.5|TimesFM 3|GARCH|"
                             r"Historical \w+ bootstrap|TimeGrad adapted|Diffusion-TS adapted|TSFlow adapted)((?:\s" + NUM + "){8})", seg):
            rows[m.group(1)] = [float(x) for x in m.group(2).split()]
        mine = rows.pop("KiT")
        for j, res in enumerate(["1m", "5m", "15m", "30m", "1h", "2h", "1d"]):
            comps = {("Chronos-Bolt" if k.startswith("Chronos-Bolt") else k): v[j] for k, v in rows.items()}
            T.add(f"{tab} {res}", mine[j], comps, lower=False)
    return T.result()


def diffllm():
    L = [l.strip() for l in read("diffllm.txt").split("\n")][705:800]
    rows, cur = {}, None
    for l in L:
        m = re.fullmatch(r"(" + NUM + r") (" + NUM + ")", l)
        if m and cur:
            rows[cur].append((float(m.group(1)), float(m.group(2))))
        elif re.match(r"[A-Za-z]", l) and not l.startswith(("MSE", "ETT", "Weather", "ECL", "Method")):
            cur = re.sub(r" \[\d+\]", "", l)
            rows[cur] = []
    mine = rows["Diffusion-LLM (Ours)"]
    keep = ["LDM4TS", "GPT4TS", "DLinear", "PatchTST", "TimesNet"]
    T = Tally([])
    for d, n in enumerate(["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL"]):
        for j, met in enumerate(("MSE", "MAE")):
            T.add(f"{n} {met}", mine[d][j], {k: rows[k][d][j] for k in keep})
    return T.result()


def leaf():
    t = flat("leaf.txt")
    num = NUM
    T = Tally(["TimesFM"])

    def block(a, b, n):
        seg = t[t.index(a):t.index(b, t.index(a))]
        pat = r"([A-Za-z][A-Za-z0-9 ()=._]*?)\s((?:" + num + r"\s){" + str(n - 1) + "}" + num + r")(?=\s[A-Za-z]|\s*$)"
        return [(k.strip(), [float(x) for x in v.split()]) for k, v in re.findall(pat, seg)
                if not k.strip().startswith("MSAE") and not k.strip().endswith("1.0000")]
    for k, v in block("Table 1: MAE on the Darts", "MSAE (AM)", 10):
        if k.endswith("Dataset"):
            T.add(f"Darts {k}", v[9], dict(zip(["GP", "ARIMA", "TCN", "N-BEATS", "N-HiTS", "PatchTST", "LLMTime", "TimesFM"], v[1:9])))
    for k, v in block("Table 2: MAE for Monash", "Table 3", 10):
        if k.endswith("bitcoin"):
            k = "bitcoin"
        if not k.startswith("MSAE"):
            T.add(f"Monash {k}", v[9], dict(zip(["ETS", "ARIMA", "DeepAR", "N-BEATS", "WaveNet", "PatchTST", "LLMTime", "TimesFM"], v[1:9])))
    s = t.index("Table 3: MAE for Informer")
    for m in re.finditer(r"(ETT\w+ \(h=\d+\))((?:\s\d\.\d+){8})", t[s:s + 4000]):
        x = [float(a) for a in m.group(2).split()]
        T.add(f"Informer {m.group(1)}", x[7], dict(zip(["PatchTST-sup", "FEDFormer", "AutoFormer", "Informer", "LLMTime", "PatchTST-zs", "TimesFM"], x[:7])))
    return T.result()


def main():
    sp, sp_extra = sundial_point()
    ta, th = timedit()
    u2, u3 = utsd()
    ap, aq = aurora()
    res = {
        "Sundial": {"point": sp, "prob": sundial_prob(), "note": sp_extra},
        "TimeDiT": {"point": ta, "point_horizon_cells": th, "prob": timedit_prob()},
        "UTSD": {"point_across_domain": u2, "point_zero_shot": u3},
        "Aurora": {"point": ap, "prob": aq},
        "UoMo": {"point": uomo()},
        "KiT": {"point": kit()},
        "Diffusion-LLM": {"point": diffllm()},
        "LEAF": {"point": leaf()},
        "rule": "cell = dataset x metric (average over horizons); best or tied for best among listed comparators; fm_* counts only the pretrained foundation-model comparators",
    }
    os.makedirs(os.path.join(HERE, "results_v3"), exist_ok=True)
    with open(os.path.join(HERE, "results_v3", "evidence_counts.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, dict) and "cells" in vv:
                    print(f"{k:14s} {kk:22s} cells={vv['cells']:3d} win={vv['win']:3d} tie={vv['tie']:2d} loss={vv['loss']:3d} | fm cells={vv['fm_cells']:3d} win={vv['fm_win']:3d} tie={vv['fm_tie']:2d} loss={vv['fm_loss']:3d}")


if __name__ == "__main__":
    main()
