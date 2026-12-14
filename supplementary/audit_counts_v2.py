"""One command that regenerates every audit count quoted in the manuscript (R2.9): results_v2/counts.json.

Runs audit_reliability_v2.py and audit_trend_v2.py first (both need the CUDA GPU, see their docstrings) and then
tabulates counts from audit.csv. Reading CSV files and counting 28 rows stay on the CPU; the GPU work is the
bootstrap in the two scripts above.

Run:  python audit_counts_v2.py
"""
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter

from audit_common_v2 import HERE, OUT, VALUE, counts, load
from gpu_v2 import env_info

T0 = time.time()


def run(script):
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, cwd=HERE,
                   stdout=subprocess.DEVNULL)


def main():
    run("audit_reliability_v2.py")
    run("audit_trend_v2.py")
    first, second = load()
    c = counts(first, True)
    tr = json.load(open(os.path.join(OUT, "trend.json"), encoding="utf-8"))
    rel = json.load(open(os.path.join(OUT, "reliability.json"), encoding="utf-8"))
    sys.path.insert(0, HERE)
    from make_audit_figure import datasets
    cnt = Counter(d for x in first["data"] for d in datasets(x))
    health = [m for m, x in zip(first["model"], first["data"]) if re.search(r"PTB-XL|MIMIC|ILI|mobile", x)]
    since = first[first["year"] >= 2024]
    out = {
        "counts_as_coded": c,
        "studies_by_year": {str(y): int(n) for y, n in first["year"].value_counts().sort_index().items()},
        "studies_from_2024": len(since),
        "type_counts": first["type"].value_counts().to_dict(),
        "checklist_met_by": tr["checklist_rows"],
        "checklist_score": {k: tr["as_coded"][k] for k in ("median_pct", "min_pct", "max_pct", "max_items_met",
                                                          "pearson_r", "fisher_ci95", "spearman_rho",
                                                          "spearman_p")},
        "yearly_mean_score": tr["as_coded"]["yearly"],
        "dataset_counts_top": dict(cnt.most_common(8)),
        "health_care_or_communication_studies": {"n": len(health), "studies": health},
        "wall_clock_training_time_only_in_notes": [m for m, n in zip(first["model"], first["note"])
                                                   if "training time only" in n],
        "reliability": {k: rel[k] for k in ("n_items_compared", "n_agree", "agreement_pct", "kappa",
                                            "disagreements", "disagreements_first_more_generous",
                                            "disagreements_second_more_generous", "sign_test_two_sided_exact_p")},
        "reliability_bootstrap": rel["bootstrap"],
        "strict_C6": tr["strict_C6"],
        "environment": env_info(T0),
    }
    with open(os.path.join(OUT, "counts.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["counts_as_coded"], indent=1))
    print(out["dataset_counts_top"], out["health_care_or_communication_studies"],
          out["wall_clock_training_time_only_in_notes"], out["studies_by_year"])


if __name__ == "__main__":
    main()
