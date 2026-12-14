"""Shared definitions of the v2 audit scripts: item lists, coding values, checklist mapping.

Reading of the CSV files (pandas) and small counts stay on the CPU; the scripts that bootstrap
import gpu_v2 and run the resampling on the GPU.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v2")
ITEMS = ["point", "crps", "crps_sum", "joint", "calib", "direct", "ar_fm", "prob_ar", "naive", "runtime",
         "steps", "seeds", "leak"]
RANK = {"N": 0, "P": 1, "Y": 2}          # generosity of a code
VALUE = {"Y": 1.0, "P": 0.5, "N": 0.0}


def load():
    first = pd.read_csv(os.path.join(HERE, "audit.csv"), keep_default_na=False)
    second = pd.read_csv(os.path.join(HERE, "audit_second_coder.csv"), keep_default_na=False)
    os.makedirs(OUT, exist_ok=True)
    return first, second


def replaced(first, second):
    """audit.csv with the eight double-coded studies taken from the second coding."""
    r = first.set_index("model").copy()
    s = second.set_index("model")
    for m in s.index:
        for it in ITEMS:
            r.loc[m, it] = s.loc[m, it]
    return r.reset_index()


def with_p(df, p_as_reported):
    """Copy where P counts as reported (kept as P to be summed as Y or P) or is treated as not reported."""
    d = df.copy()
    if not p_as_reported:
        for it in ITEMS:
            d[it] = d[it].replace({"P": "N"})
    return d


def cost(r):
    a, b = r["steps"], r["runtime"]
    if a == "Y" and b == "Y":
        return "Y"
    if "Y" in (a, b) or "P" in (a, b):
        return "P"
    return "N"


def counts(df, p_as_reported=True):
    """Every audit count quoted in the manuscript for a data frame of 28 studies (or a modified copy)."""
    d = df.copy()
    if not p_as_reported:
        for it in ITEMS:
            d[it] = d[it].replace({"P": "N"})
    n = len(d)
    y = lambda it: int((d[it] == "Y").sum())          # noqa: E731
    pp = lambda it: int((d[it] == "P").sum())         # noqa: E731
    since24 = d[d["year"].astype(int) >= 2024]
    leak_app = int((d["leak"] != "NA").sum())
    none = int(((d["crps"] == "N") & (d["crps_sum"] == "N") & (d["joint"] == "N") & (d["calib"] == "N")).sum())
    out = {
        "n_studies": n,
        "point_metric": y("point"), "crps": y("crps"), "crps_partial": pp("crps"), "crps_sum": y("crps_sum"),
        "crps_or_crps_sum": int(((d["crps"] == "Y") | (d["crps_sum"] == "Y")).sum()),
        "joint": y("joint"),
        "joint_if_crps_sum_counted": int(((d["joint"] == "Y") | (d["crps_sum"] == "Y")).sum()),
        "joint_if_crps_sum_incl_partial_counted": int(((d["joint"] == "Y") | d["crps_sum"].isin(["Y", "P"])).sum()),
        "calibration": y("calib"), "calibration_partial": pp("calib"),
        "direct_baseline": y("direct"), "direct_partial": pp("direct"),
        "naive_baseline": y("naive"), "naive_partial": pp("naive"),
        "ar_fm_baseline": y("ar_fm"), "ar_fm_partial": pp("ar_fm"),
        "n_from_2024": len(since24), "ar_fm_from_2024": int((since24["ar_fm"] == "Y").sum()),
        "direct_from_2024": int((since24["direct"] == "Y").sum()),
        "prob_ar_baseline": y("prob_ar"), "prob_ar_partial": pp("prob_ar"),
        "wall_clock_time": y("runtime"), "wall_clock_partial": pp("runtime"),
        "sampling_steps": y("steps"), "sampling_steps_partial": pp("steps"),
        "seeds": y("seeds"), "seeds_partial": pp("seeds"),
        "leakage_applicable": leak_app, "leakage_addressed": y("leak"), "leakage_partial": pp("leak"),
        "no_probabilistic_score_or_calibration": none,
    }
    c = d.apply(cost, axis=1)
    out["cost_both"] = int((c == "Y").sum())
    out["cost_one_or_partial"] = int((c == "P").sum())
    return out
