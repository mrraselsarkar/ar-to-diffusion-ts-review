"""Reliability of the audit coding (R2.1, R2.10): disagreement log, sign test, agreement and Cohen's kappa
with a cluster bootstrap over the eight double-coded studies, sensitivity of every quoted count to the second
coding, and an attempt to reproduce the draw of the eight studies from seed 2026.

Device use: the bootstrap (B = 10,000 resamples of the eight studies, all indices drawn at once from a seeded
torch.Generator on the GPU and evaluated as one batched tensor operation) runs on the CUDA GPU; reading the two
CSV files, the exact sign test, the 28-row count tables and the small seed-reproduction trials (8 of 28 rows)
stay on the CPU because they involve fewer than 10^5 numbers.

Run:  python audit_reliability_v2.py      (writes results_v2/reliability.json, disagreements.csv,
                                           per_item_agreement.csv, sensitivity.csv)
"""
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from audit_common_v2 import ITEMS, OUT, RANK, counts, load, replaced
from gpu_v2 import DEVICE, env_info

T0 = time.time()
SEED, B = 20261, 10000
CATS = ["N", "P", "Y"]


def kappa_np(a, b):
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum(np.mean([x == c for x in a]) * np.mean([y == c for y in b]) for c in CATS)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def confusion(first, second, models):
    """Per study 3x3 confusion matrix (first coding in rows, second in columns) over comparable items."""
    M = np.zeros((len(models), 3, 3))
    f, s = first.set_index("model"), second.set_index("model")
    for i, m in enumerate(models):
        for it in ITEMS:
            u, v = f.loc[m, it], s.loc[m, it]
            if u == "NA" or v == "NA":
                continue
            M[i, CATS.index(u), CATS.index(v)] += 1
    return M


def kappa_from_conf(C):
    """Batched Cohen's kappa from confusion matrices C (..., 3, 3); NaN when chance agreement is 1."""
    n = C.sum((-1, -2))
    po = C.diagonal(dim1=-2, dim2=-1).sum(-1) / n
    pe = (C.sum(-1) * C.sum(-2)).sum(-1) / n ** 2
    return po, (po - pe) / (1 - pe)


def seed_trials(first, target):
    rows = list(first["model"])
    tset = set(target)
    res = []

    def check(name, idx):
        got = [rows[i] for i in idx]
        res.append({"variant": name, "drawn": got, "same_set": set(got) == tset, "n_overlap": len(set(got) & tset)})

    def variants(order_name, rows_idx):
        n = len(rows_idx)
        for k in (8,):
            check(f"{order_name}: RandomState(2026).choice({n}, 8, replace=False)",
                  [rows_idx[i] for i in np.random.RandomState(2026).choice(n, 8, replace=False)])
            check(f"{order_name}: default_rng(2026).choice({n}, 8, replace=False)",
                  [rows_idx[i] for i in np.random.default_rng(2026).choice(n, 8, replace=False)])
            check(f"{order_name}: RandomState(2026).permutation({n})[:8]",
                  [rows_idx[i] for i in np.random.RandomState(2026).permutation(n)[:8]])
            check(f"{order_name}: default_rng(2026).permutation({n})[:8]",
                  [rows_idx[i] for i in np.random.default_rng(2026).permutation(n)[:8]])
            rs = np.random.RandomState(2026)
            check(f"{order_name}: RandomState(2026).choice({n}, 8, replace=True) unique",
                  list(dict.fromkeys(rows_idx[i] for i in rs.choice(n, 8))))
            import random
            random.seed(2026)
            check(f"{order_name}: random.seed(2026); random.sample(range({n}), 8)",
                  [rows_idx[i] for i in random.sample(range(n), 8)])
    allidx = list(range(len(rows)))
    variants("csv order (28 rows)", allidx)
    by_name = sorted(allidx, key=lambda i: rows[i].lower())
    variants("alphabetical by model", by_name)
    by_year = sorted(allidx, key=lambda i: (first.loc[i, "year"], rows[i]))
    variants("sorted by year then model", by_year)
    # without the 21 models of Table 1 only the 7 baseline studies (not a draw of the eight) are excluded: try the
    # 26 rows with year ordering of the figure (the older figure script used 26 studies)
    first26 = [i for i in allidx if rows[i] not in ("Aurora", "UTSD")]
    variants("csv order without UTSD and Aurora (26 rows)", first26)
    return res


def main():
    first, second = load()
    models = list(second["model"])
    f, s = first.set_index("model"), second.set_index("model")

    # (i) disagreement list --------------------------------------------------------------------
    note = first.set_index("model")["note"]
    dis = []
    for m, it in itertools.product(models, ITEMS):
        u, v = f.loc[m, it], s.loc[m, it]
        if u != v:
            more = "first" if RANK[u] > RANK[v] else "second"
            dis.append({"study": m, "item": it, "first_code": u, "second_code": v, "more_generous": more,
                        "first_coding_note": note[m]})
    dis_df = pd.DataFrame(dis)
    dis_df.to_csv(os.path.join(OUT, "disagreements.csv"), index=False)

    # (ii) exact two-sided sign test -------------------------------------------------------------
    n_first = int((dis_df["more_generous"] == "first").sum())
    n_second = int((dis_df["more_generous"] == "second").sum())
    sign = binomtest(n_first, n_first + n_second, 0.5, alternative="two-sided")
    use_p = {"first": int(sum(f.loc[m, it] == "P" for m in models for it in ITEMS)),
             "second": int(sum(s.loc[m, it] == "P" for m in models for it in ITEMS))}

    # (iii) agreement and kappa --------------------------------------------------------------------
    a_all, b_all, per = [], [], []
    for it in ITEMS:
        xa, xb = [], []
        for m in models:
            u, v = f.loc[m, it], s.loc[m, it]
            if u == "NA" or v == "NA":
                continue
            xa.append(u)
            xb.append(v)
        a_all += xa
        b_all += xb
        varies = len(set(xa)) > 1 and len(set(xb)) > 1
        per.append({"item": it, "n": len(xa), "agree": sum(x == y for x, y in zip(xa, xb)),
                    "agreement_pct": 100 * float(np.mean([x == y for x, y in zip(xa, xb)])) if xa else None,
                    "both_codings_vary": varies, "kappa": kappa_np(xa, xb) if varies else None,
                    "first_codes": "".join(sorted(set(xa))), "second_codes": "".join(sorted(set(xb)))})
    per_df = pd.DataFrame(per)
    per_df.to_csv(os.path.join(OUT, "per_item_agreement.csv"), index=False)
    n_items, n_agree = len(a_all), sum(x == y for x, y in zip(a_all, b_all))
    kap = kappa_np(a_all, b_all)

    # (iv) cluster bootstrap over the eight studies on the GPU --------------------------------------
    C = torch.tensor(confusion(first, second, models), dtype=torch.float64, device=DEVICE)       # (8, 3, 3)
    g = torch.Generator(device=DEVICE)
    g.manual_seed(SEED)
    idx = torch.randint(0, len(models), (B, len(models)), generator=g, device=DEVICE)             # all at once
    Cb = C[idx].sum(1)                                                                             # (B, 3, 3)
    po_b, k_b = kappa_from_conf(Cb)
    po0, k0 = kappa_from_conf(C.sum(0))
    ok = torch.isfinite(k_b)
    q = torch.tensor([0.025, 0.975], dtype=torch.float64, device=DEVICE)
    ci_po = torch.quantile(po_b, q).cpu().numpy() * 100
    ci_k = torch.quantile(k_b[ok], q).cpu().numpy()
    boot = {"B": B, "seed": SEED, "resampling_unit": "study (8 clusters)",
            "agreement_pct": 100 * float(po0), "agreement_ci95_pct": [float(ci_po[0]), float(ci_po[1])],
            "agreement_boot_mean_pct": 100 * float(po_b.mean()),
            "kappa": float(k0), "kappa_ci95": [float(ci_k[0]), float(ci_k[1])],
            "kappa_undefined_resamples": int((~ok).sum()), "kappa_boot_mean": float(k_b[ok].mean())}
    per_study = [{"study": m, "items": int(C[i].sum()), "agree": int(C[i].diagonal().sum())}
                 for i, m in enumerate(models)]

    # (v) sensitivity of the counts ------------------------------------------------------------------
    rep = replaced(first, second)
    c1p, c2p = counts(first, True), counts(rep, True)
    c1n, c2n = counts(first, False), counts(rep, False)
    LABEL = [("point_metric", "Point metric"), ("crps", "CRPS"), ("crps_sum", "CRPS-sum"),
             ("crps_or_crps_sum", "CRPS or CRPS-sum"), ("joint", "Joint score"), ("calibration", "Calibration"),
             ("direct_baseline", "Direct baseline"), ("naive_baseline", "Naive baseline"),
             ("ar_fm_baseline", "AR foundation model baseline"), ("prob_ar_baseline", "Probabilistic AR baseline"),
             ("wall_clock_time", "Wall-clock time"), ("sampling_steps", "Sampling steps"), ("seeds", "Seeds"),
             ("leakage_addressed", "Leakage addressed")]
    sens = []
    for key, lab in LABEL:
        part = key.replace("_baseline", "").replace("_time", "").replace("_metric", "")
        pk = {"point_metric": "point_partial"}.get(key)
        def ypart(c, k=key):
            base = k.split("_or_")[0]
            return c.get({"crps": "crps_partial", "calibration": "calibration_partial",
                          "direct_baseline": "direct_partial", "naive_baseline": "naive_partial",
                          "ar_fm_baseline": "ar_fm_partial", "prob_ar_baseline": "prob_ar_partial",
                          "wall_clock_time": "wall_clock_partial", "sampling_steps": "sampling_steps_partial",
                          "seeds": "seeds_partial", "leakage_addressed": "leakage_partial"}.get(k, "none_"), 0)
        sens.append({"count": lab, "key": key, "first_Y": c1n[key], "first_Y_plus_P": c1p[key] + ypart(c1p),
                     "second_Y": c2n[key], "second_Y_plus_P": c2p[key] + ypart(c2p)})
    # point metric partial, CRPS-sum partial and joint partial are computed directly
    fd, rd = first, rep
    for row in sens:
        k = {"point_metric": "point", "crps_sum": "crps_sum", "joint": "joint"}.get(row["key"])
        if k:
            row["first_Y_plus_P"] = int(fd[k].isin(["Y", "P"]).sum())
            row["second_Y_plus_P"] = int(rd[k].isin(["Y", "P"]).sum())
        if row["key"] == "crps_or_crps_sum":
            row["first_Y_plus_P"] = int(((fd["crps"] != "N") | (fd["crps_sum"] != "N")).sum())
            row["second_Y_plus_P"] = int(((rd["crps"] != "N") | (rd["crps_sum"] != "N")).sum())
    sens.append({"count": "No probabilistic score or calibration",
                 "key": "no_probabilistic_score_or_calibration",
                 "first_Y": c1n["no_probabilistic_score_or_calibration"],
                 "first_Y_plus_P": c1p["no_probabilistic_score_or_calibration"],
                 "second_Y": c2n["no_probabilistic_score_or_calibration"],
                 "second_Y_plus_P": c2p["no_probabilistic_score_or_calibration"]})
    sens.append({"count": "AR foundation model baseline, studies from 2024 (of 20)", "key": "ar_fm_from_2024",
                 "first_Y": c1n["ar_fm_from_2024"], "first_Y_plus_P": c1n["ar_fm_from_2024"] + int(((first["year"].astype(int) >= 2024) & (first["ar_fm"] == "P")).sum()),
                 "second_Y": c2n["ar_fm_from_2024"], "second_Y_plus_P": c2n["ar_fm_from_2024"] + int(((rep["year"].astype(int) >= 2024) & (rep["ar_fm"] == "P")).sum())})
    sens.append({"count": "Leakage-applicable studies (denominator)", "key": "leakage_applicable",
                 "first_Y": c1p["leakage_applicable"], "first_Y_plus_P": c1p["leakage_applicable"],
                 "second_Y": c2p["leakage_applicable"], "second_Y_plus_P": c2p["leakage_applicable"]})
    sens_df = pd.DataFrame(sens)
    sens_df["delta_Y"] = sens_df["second_Y"] - sens_df["first_Y"]
    sens_df["delta_Y_plus_P"] = sens_df["second_Y_plus_P"] - sens_df["first_Y_plus_P"]
    sens_df.to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)

    # (vi) seed reproduction ------------------------------------------------------------------------
    trials = seed_trials(first, models)
    reproduced = [t for t in trials if t["same_set"]]

    res = {"studies_double_coded": models, "n_items_compared": n_items, "n_agree": int(n_agree),
           "agreement_pct": 100 * n_agree / n_items, "kappa": kap,
           "disagreements": len(dis_df), "disagreements_first_more_generous": n_first,
           "disagreements_second_more_generous": n_second,
           "sign_test_two_sided_exact_p": float(sign.pvalue), "P_codes_used": use_p,
           "bootstrap": boot, "per_study_agreement": per_study,
           "per_item": per_df.to_dict(orient="records"),
           "seed_2026_reproduction": {"target_set": models, "variants_tried": len(trials),
                                      "reproduced": [t["variant"] for t in reproduced],
                                      "best_overlap": max(t["n_overlap"] for t in trials),
                                      "trials": trials},
           "environment": env_info(T0)}
    with open(os.path.join(OUT, "reliability.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"agreement {n_agree}/{n_items} = {100 * n_agree / n_items:.1f}%, kappa {kap:.3f}")
    print(f"bootstrap agreement CI {boot['agreement_ci95_pct']}, kappa CI {boot['kappa_ci95']}, "
          f"undefined {boot['kappa_undefined_resamples']}")
    print(f"disagreements {len(dis_df)}: first more generous {n_first}, second {n_second}; sign p {sign.pvalue:.4f}; P used {use_p}")
    print(per_df.to_string())
    print(sens_df.to_string())
    print("seed reproduction:", reproduced if reproduced else f"none of {len(trials)} variants; best overlap "
          f"{max(t['n_overlap'] for t in trials)} of 8")
    print(env_info(T0))


if __name__ == "__main__":
    main()
