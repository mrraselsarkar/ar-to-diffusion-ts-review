"""Study-level test of the direction of the disagreements between the two codings (R2.11).

Direction of a study: the sign of (items on which the first coding was more generous minus items on which the
second coding was) among its disagreements. A study with both directions is classified by the sign of its net
count; a study with a zero net count is dropped from the sign test (none occurs here, and the script reports
the number dropped). Tests:
 (a) exact two-sided sign test over studies (binomial, p = 0.5);
 (b) exact permutation test that flips the direction of whole studies: all 2^k sign assignments are enumerated
     for the statistic S = sum over studies of the signed number of disagreements (item weighted), and for
     S = signed study count; p is the share of assignments with |S| >= |S_obs|.
Device use: the 2^k enumeration is a batched tensor operation on the CUDA GPU; reading the CSV stays on the CPU.
Run: python audit_direction_v2.py   (reads results_v2/disagreements.csv, writes results_v2/direction.json)
"""
import itertools
import json
import os
import time

import pandas as pd
import torch
from scipy.stats import binomtest

from audit_common_v2 import OUT
from gpu_v2 import DEVICE, env_info

T0 = time.time()
torch.manual_seed(2026)
torch.cuda.manual_seed_all(2026)

d = pd.read_csv(os.path.join(OUT, "disagreements.csv"))
d["sgn"] = d["more_generous"].map({"first": 1, "second": -1})
net = d.groupby("study", sort=False)["sgn"].agg(net="sum", n="count",
                                                  n_first=lambda x: int((x > 0).sum()),
                                                  n_second=lambda x: int((x < 0).sum()))
mixed = net[(net.n_first > 0) & (net.n_second > 0)]
dropped = net[net.net == 0]
use = net[net.net != 0].copy()
use["dir"] = (use.net > 0).astype(int) * 2 - 1
k = len(use)
k_first = int((use.dir > 0).sum())
sign = binomtest(k_first, k, 0.5, alternative="two-sided")

masks = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=k)), dtype=torch.float64, device=DEVICE)  # (2^k, k)
w_items = torch.tensor(use["n"].values * use["dir"].values, dtype=torch.float64, device=DEVICE)          # signed item counts
w_study = torch.tensor(use["dir"].values, dtype=torch.float64, device=DEVICE)
res = {}
for name, w in (("items_weighted", w_items), ("study_count", w_study)):
    obs = float(w.sum())
    perm = (masks * w.abs()).sum(1)
    p = float((perm.abs() >= abs(obs) - 1e-12).double().mean())
    res[name] = {"observed_statistic": obs, "n_assignments": int(masks.shape[0]),
                 "n_as_extreme": int((perm.abs() >= abs(obs) - 1e-12).sum()), "p_two_sided": p}

out = {"studies_with_disagreement": k + len(dropped), "studies_used": k,
       "studies_first_more_generous": k_first, "studies_second_more_generous": k - k_first,
       "studies_mixed_direction": list(mixed.index), "studies_dropped_zero_net": list(dropped.index),
       "per_study": {s: {"disagreements": int(r.n), "first_more_generous": r.n_first,
                         "second_more_generous": r.n_second} for s, r in net.iterrows()},
       "study_level_sign_test_exact_two_sided_p": float(sign.pvalue),
       "study_level_sign_test_fraction": f"{2 * sum(__import__('math').comb(k, j) for j in range(0, min(k_first, k - k_first) + 1))}/{2 ** k}",
       "item_level_sign_test_exact_two_sided_p": float(binomtest(int((d.sgn > 0).sum()), len(d), 0.5).pvalue),
       "item_level": {"first": int((d.sgn > 0).sum()), "second": int((d.sgn < 0).sum())},
       "permutation_flip_whole_studies": res, "environment": env_info(T0)}
with open(os.path.join(OUT, "direction.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, default=int)
print(json.dumps(out, indent=1, default=int))
