"""Interval statistics for the appraisal of 28 studies.

Writes results_v3/appraisal_stats.json with
 (1) Wilson 95% intervals for the headline proportions (counts read from audit.csv through audit_common_v2,
     plus 21/28 from method.tex and the leakage and 2024 counts from results_v2/counts.json),
 (2) the minimal detectable Pearson correlation for n = 28 (two-sided alpha 0.05, power 0.80, Fisher z),
 (3) the correlation of the year with a score built from the items that do not depend on the year
     (C1 crps, C3 calib, C7 seeds), with Fisher and percentile-bootstrap 95% intervals.

Device use: the percentile bootstrap (B = 10,000, all indices drawn at once from a seeded torch.Generator on the
CUDA GPU) runs on the GPU. Wilson intervals, the power formula and the Fisher interval are closed-form statistics
on 28 rows and stay on the CPU.

Run:  python appraisal_stats_v3.py
"""
import json
import math
import os
import time

import numpy as np
import torch
from scipy.stats import norm, pearsonr, spearmanr

from audit_common_v2 import VALUE, load
from gpu_v2 import DEVICE, env_info

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v3")
SEED, B = 20263, 10000


def wilson(k, n, conf=0.95):
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    os.makedirs(OUT, exist_ok=True)
    first, _ = load()
    d = first.copy()
    d["year"] = d["year"].astype(int)
    n = len(d)
    y = lambda col, sub=None: int(((d if sub is None else sub)[col] == "Y").sum())  # noqa: E731
    late = d[d["year"] >= 2024]
    crps_any = int(((d["crps"] == "Y") | (d["crps_sum"] == "Y")).sum())
    none_prob = int(((d["crps"] != "Y") & (d["crps_sum"] != "Y") & (d["joint"] != "Y") & (d["calib"] != "Y")).sum())
    counts = json.load(open(os.path.join(HERE, "results_v2", "counts.json"), encoding="utf-8"))["counts_as_coded"]
    leak_app = int((d["leak"] != "NA").sum())
    items = [
        ("appraised studies found in the map (method.tex)", 21, 28),
        ("joint proper score (C2)", y("joint"), n),
        ("calibration measure (C3)", y("calib"), n),
        ("CRPS or CRPS-sum reported", crps_any, n),
        ("direct baseline PatchTST/DLinear (C5)", y("direct"), n),
        ("naive baseline (C4)", y("naive"), n),
        ("autoregressive foundation model baseline, from 2024", y("ar_fm", late), len(late)),
        ("leakage addressed, applicable studies (C9)", y("leak"), leak_app),
        ("no probabilistic score or calibration, as counted in results_v2", counts["no_probabilistic_score_or_calibration"], n),
        ("wall-clock time reported", y("runtime"), n),
        ("sampling steps reported", y("steps"), n),
        ("seeds or spread over seeds (C7)", y("seeds"), n),
    ]
    res = {"proportions": []}
    for name, k, m in items:
        lo, hi = wilson(k, m)
        res["proportions"].append({"item": name, "k": k, "n": m, "pct": 100 * k / m,
                                   "wilson95_pct": [100 * lo, 100 * hi]})
    # the 12-study variant of 'no probabilistic score' (Aurora reports CRPS on part of its datasets)
    lo, hi = wilson(12, n)
    res["proportions"].append({"item": "no probabilistic score in full (12th study: Aurora, partial CRPS)", "k": 12,
                               "n": n, "pct": 100 * 12 / n, "wilson95_pct": [100 * lo, 100 * hi]})
    res["checks"] = {"crps_or_crps_sum_matches_counts_json": crps_any == counts["crps_or_crps_sum"],
                     "none_prob_from_csv_Y_only": none_prob}

    # minimal detectable correlation, two-sided alpha = 0.05, power = 0.80 (Fisher z)
    za, zb = norm.ppf(0.975), norm.ppf(0.80)
    r_min = math.tanh((za + zb) / math.sqrt(n - 3))
    res["minimal_detectable_r"] = {"n": n, "alpha": 0.05, "power": 0.80, "r": r_min,
                                   "formula": "tanh((z_0.975 + z_0.80)/sqrt(n-3))"}

    # year-independent score: C1 crps, C3 calib, C7 seeds
    cols = ["crps", "calib", "seeds"]
    s = np.array([np.mean([VALUE[r[c]] for c in cols if r[c] in VALUE]) for _, r in d.iterrows()])
    yrs = d["year"].to_numpy(float)
    r, p = pearsonr(yrs, s)
    se = 1 / math.sqrt(n - 3)
    fz = [math.tanh(math.atanh(r) - za * se), math.tanh(math.atanh(r) + za * se)]
    rho, prho = spearmanr(yrs, s)
    g = torch.Generator(device=DEVICE)
    g.manual_seed(SEED)
    X = torch.tensor(yrs, dtype=torch.float64, device=DEVICE)
    Y = torch.tensor(s, dtype=torch.float64, device=DEVICE)
    idx = torch.randint(0, n, (B, n), generator=g, device=DEVICE)
    xb, yb = X[idx], Y[idx]
    xc, yc = xb - xb.mean(1, keepdim=True), yb - yb.mean(1, keepdim=True)
    rb = (xc * yc).sum(1) / torch.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    ok = torch.isfinite(rb)
    q = torch.quantile(rb[ok], torch.tensor([0.025, 0.975], dtype=torch.float64, device=DEVICE)).cpu().numpy()
    res["year_independent_score"] = {
        "items": "C1 (crps), C3 (calib), C7 (seeds); Y=1, P=0.5, N=0, mean over the three",
        "n": n, "pearson_r": float(r), "pearson_p": float(p), "fisher_ci95": fz,
        "bootstrap_ci95": [float(q[0]), float(q[1])], "bootstrap_B": B, "bootstrap_valid": int(ok.sum()),
        "spearman_rho": float(rho), "spearman_p": float(prho),
        "slope_pct_points_per_year": float(np.polyfit(yrs, 100 * s, 1)[0]),
        "mean_pct_by_year": {int(a): float(100 * s[yrs == a].mean()) for a in sorted(set(yrs))}}
    res["environment"] = env_info(T0)
    with open(os.path.join(OUT, "appraisal_stats.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
