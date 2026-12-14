"""Trend of the checklist score with publication year (R2.4) and strict counts of the checklist items (R2.3).

Device use: the percentile bootstrap of Pearson's r over the 28 studies (B = 10,000, all indices drawn at once
from a seeded torch.Generator on the CUDA GPU, one batched tensor operation) runs on the GPU. Reading audit.csv,
the score tables (28 rows), Fisher's interval and Spearman's test (scipy) stay on the CPU because they involve
fewer than 10^5 numbers.

Checklist score of a study (Appendix B): items C1 to C9 = crps, joint, calib, naive, direct, prob_ar, seeds,
cost (steps and time), leak; Y = 1, P = 0.5, N = 0; NA items are dropped from the denominator.

Sensitivity versions:
 (a) without C5 (direct) and C9 (leak), items that early studies could not meet;
 (b1) without studies whose note says forecasting is secondary or the paper is a generation paper
      (regular expression NOTE_B1), (b2) additionally without domain studies of finance and proprietary
      mobile data (NOTE_B2);
 (c) strict C6: studies from 2024 on need ar_fm = Y (a pretrained autoregressive foundation model), earlier ones
     need prob_ar = Y;
 (d) (a) and (b1) and (c) together.

Run:  python audit_trend_v2.py   (writes results_v2/trend.json, strict_checklist.csv, trend_table.tex)
"""
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, pearsonr, spearmanr

from audit_common_v2 import OUT, VALUE, cost, load
from gpu_v2 import DEVICE, env_info

T0 = time.time()
SEED, B = 20262, 10000
CHECK = [("C1", "crps"), ("C2", "joint"), ("C3", "calib"), ("C4", "naive"), ("C5", "direct"),
         ("C6", "prob_ar"), ("C7", "seeds"), ("C8", "cost"), ("C9", "leak")]
NOTE_B1 = r"secondary to|Generation paper|Spatiotemporal physics|ECMWF"        # CSDI, Diffusion-TS, DYffusion, GenCast
NOTE_B2 = NOTE_B1 + r"|rank correlation|Proprietary"                          # adds KiT


def prepare(df):
    d = df.copy()
    d["cost"] = d.apply(cost, axis=1)
    d["year"] = d["year"].astype(int)
    d["strict_c6"] = np.where(d["year"] >= 2024, d["ar_fm"], d["prob_ar"])
    return d


def score(d, items, strict_c6=False):
    out = []
    for _, r in d.iterrows():
        vals = []
        for c, col in CHECK:
            if c not in items:
                continue
            v = r["strict_c6"] if (c == "C6" and strict_c6) else r[col]
            if v in VALUE:
                vals.append(VALUE[v])
        out.append(sum(vals) / len(vals))
    return np.array(out)


def trend(years, s):
    n = len(s)
    r, p = pearsonr(years, s)
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    lo, hi = math.tanh(z - norm.ppf(0.975) * se), math.tanh(z + norm.ppf(0.975) * se)
    rho, prho = spearmanr(years, s)
    yr = {int(y): {"n": int((years == y).sum()), "mean_pct": float(100 * s[years == y].mean())}
          for y in sorted(set(years))}
    # percentile bootstrap of r over studies on the GPU
    g = torch.Generator(device=DEVICE)
    g.manual_seed(SEED)
    X = torch.tensor(years, dtype=torch.float64, device=DEVICE)
    Y = torch.tensor(s, dtype=torch.float64, device=DEVICE)
    idx = torch.randint(0, n, (B, n), generator=g, device=DEVICE)
    xb, yb = X[idx], Y[idx]
    xc, yc = xb - xb.mean(1, keepdim=True), yb - yb.mean(1, keepdim=True)
    rb = (xc * yc).sum(1) / torch.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    ok = torch.isfinite(rb)
    qs = torch.quantile(rb[ok], torch.tensor([0.025, 0.975], dtype=torch.float64, device=DEVICE)).cpu().numpy()
    # least-squares slope in points of score per year (CPU, 28 numbers)
    slope = float(np.polyfit(years, 100 * s, 1)[0])
    return {"n": n, "pearson_r": float(r), "pearson_p": float(p), "fisher_ci95": [lo, hi],
            "bootstrap_ci95": [float(qs[0]), float(qs[1])], "spearman_rho": float(rho), "spearman_p": float(prho),
            "slope_pct_points_per_year": slope,
            "median_pct": float(100 * np.median(s)), "min_pct": float(100 * s.min()),
            "max_pct": float(100 * s.max()), "yearly": yr}


def main():
    first, _ = load()
    d = prepare(first)
    allc = [c for c, _ in CHECK]
    years = d["year"].to_numpy(float)
    res = {}
    res["as_coded"] = trend(years, score(d, allc))
    res["as_coded"]["max_items_met"] = float(max(
        sum(VALUE[r[col]] for c, col in CHECK if r[col] in VALUE) for _, r in d.iterrows()))
    res["a_without_C5_C9"] = trend(years, score(d, [c for c in allc if c not in ("C5", "C9")]))
    m1 = ~d["note"].str.contains(NOTE_B1, regex=True)
    m2 = ~d["note"].str.contains(NOTE_B2, regex=True)
    res["b1_forecasting_first"] = trend(years[m1], score(d[m1], allc))
    res["b1_forecasting_first"]["removed"] = list(d.loc[~m1, "model"])
    res["b2_forecasting_first_and_not_domain"] = trend(years[m2], score(d[m2], allc))
    res["b2_forecasting_first_and_not_domain"]["removed"] = list(d.loc[~m2, "model"])
    res["c_strict_C6"] = trend(years, score(d, allc, strict_c6=True))
    items_a = [c for c in allc if c not in ("C5", "C9")]
    res["d_a_b1_c_together"] = trend(years[m1], score(d[m1], items_a, strict_c6=True))
    res["rules"] = {"NOTE_B1": NOTE_B1, "NOTE_B2": NOTE_B2,
                    "strict_C6": "year >= 2024: ar_fm; earlier: prob_ar"}

    # strict counts of the checklist items -----------------------------------------------------------
    def met(col):
        return int((d[col] == "Y").sum()), int((d[col] == "P").sum())
    rows = []
    for c, col in CHECK:
        y, p = met(col)
        den = int((d[col] != "NA").sum())
        rows.append({"item": c, "coded_column": col, "coded_met": y, "coded_partly": p, "applicable": den})
    sc = d["strict_c6"]
    strict_y, strict_p = int((sc == "Y").sum()), int((sc == "P").sum())
    old = d[d["year"] < 2024]
    new = d[d["year"] >= 2024]
    res["strict_C6"] = {"met": strict_y, "partly": strict_p,
                        "from_2023_or_earlier": {"n": len(old), "prob_ar_Y": int((old["prob_ar"] == "Y").sum())},
                        "from_2024": {"n": len(new), "ar_fm_Y": int((new["ar_fm"] == "Y").sum()),
                                      "prob_ar_Y_but_no_ar_fm": int(((new["prob_ar"] == "Y") & (new["ar_fm"] != "Y")).sum())},
                        "coded_met": int((d["prob_ar"] == "Y").sum())}
    for r in rows:
        if r["item"] == "C6":
            r["strict_met"], r["strict_partly"] = strict_y, strict_p
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "strict_checklist.csv"), index=False)
    res["checklist_rows"] = rows
    res["cannot_be_made_strict_from_csv"] = {
        "C1": "estimator of the CRPS and the number of samples were not coded",
        "C3": "the audit accepted any interval coverage, PICP, QICE, PIT or rank histogram; the number of levels was not coded",
        "C5": "NLinear and RLinear were accepted besides PatchTST and DLinear; the CSV does not say which one",
        "C7": "any spread over seeds was accepted; intervals for differences between models were not coded",
        "C8": "steps and wall-clock time were coded; the number of samples and of sequential calls were not",
        "C2": "joint score: coding matches the wording (0 studies)", "C4": "coding matches the wording",
        "C9": "coding matches the wording for the 11 applicable studies; 'tested' versus 'stated' was not separated"}
    res["environment"] = env_info(T0)
    with open(os.path.join(OUT, "trend.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: (v if k in ("strict_C6",) else
                          {kk: vv for kk, vv in v.items() if kk != "yearly"} if isinstance(v, dict) and "pearson_r" in v else None)
                      for k, v in res.items() if k not in ("rules", "checklist_rows", "cannot_be_made_strict_from_csv", "environment")}, indent=1))
    print("yearly as coded:", res["as_coded"]["yearly"])
    for k in ("a_without_C5_C9", "b1_forecasting_first", "c_strict_C6"):
        print(k, {y: (v["n"], round(v["mean_pct"])) for y, v in res[k]["yearly"].items()})
    print(pd.DataFrame(rows).to_string())
    print(env_info(T0))


if __name__ == "__main__":
    main()
