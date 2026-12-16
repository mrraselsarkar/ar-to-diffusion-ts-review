"""Classify the duplicate removals of the search, reading prisma/data/ alone.

For every removed duplicate, prisma_screening_input.json gives the removed id and the kept id; the type of each
record comes from prisma_search_records.json. A pair counts as 'preprint merged with its published version' when the
removed record is a preprint (type 'preprint') and the kept one is not, or the reverse.
Pure counting on 47 pairs: CPU only (no resampling).  Writes results_v3/duplicates.json.
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "prisma", "data")
recs = {r["id"]: r for r in json.load(open(os.path.join(P, "prisma_search_records.json"), encoding="utf-8"))["records"]}
inp = json.load(open(os.path.join(P, "prisma_screening_input.json"), encoding="utf-8"))
dups = inp["removed"]["duplicate"]
pairs = collections.Counter()
same_doi = 0
for d in dups:
    a, b = recs[d["id"]], recs[d["kept"]]
    pairs[(a["type"], b["type"])] += 1
    if a.get("doi") and a.get("doi") == b.get("doi"):
        same_doi += 1
pre_pub = sum(v for (a, b), v in pairs.items() if (a == "preprint") != (b == "preprint"))
out = {"removed_duplicates": len(dups), "by_type_removed_kept": {f"{a} -> {b}": v for (a, b), v in pairs.items()},
       "preprint_with_published_version": pre_pub, "removed_preprint_kept_nonpreprint":
       sum(v for (a, b), v in pairs.items() if a == "preprint" and b != "preprint"),
       "both_preprint": pairs[("preprint", "preprint")], "neither_preprint": sum(v for (a, b), v in pairs.items() if a != "preprint" and b != "preprint"),
       "pairs_sharing_doi": same_doi,
       "note": "type is the record's document type in the search export; a preprint is a record of type preprint"}
os.makedirs(os.path.join(HERE, "results_v3"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results_v3", "duplicates.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
