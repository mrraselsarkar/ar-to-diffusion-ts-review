"""Merge the screening decisions and count everything for the PRISMA flow diagram, the map table and the text.

Inputs
  prisma/data/prisma_screening_input.json      records left for screening (prisma_prepare.py)
  prisma/screen_out/b??_p??.jsonl              decisions of the ten screening runs (protocol: prisma/protocol)
  prisma/screen_out/v_p??.jsonl                blind second screening of a random sample of 300 records
  prisma/private/abstracts.json                abstracts filled from Semantic Scholar and Crossref (not released);
                                               without it, prisma/data/abstract_sources.json gives the source of
                                               each record's abstract (index, Semantic Scholar, Crossref or none)
  main.bbl, references.bib                     works cited in the review
  prisma/data/cited_eligibility.json           eligibility of each cited work under the rule of the map
Outputs
  prisma/data/prisma_screening_decisions.json  one row per screened record, with decision, reason and codes
  prisma/results/prisma_summary.json           every count used in Fig. 1, Section 2 and Table 1

Usage: python -I prisma/code/prisma_analyse.py
"""
import collections, json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, RES, OUT = ROOT / "prisma" / "data", ROOT / "prisma" / "results", ROOT / "prisma" / "screen_out"
YEARS = list(range(2020, 2027))


def load(pattern):
    rows = {}
    for f in sorted(OUT.glob(pattern)):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                rows["https://openalex.org/" + d["id"].strip()] = d
    return rows


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def norm_title(t):
    t = re.sub(r"\\[a-zA-Z]+|[{}]", "", t or "")
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def title_key(t):
    """Title without spaces and punctuation, so that 'DiffusionTransformers' matches 'Diffusion Transformers'."""
    return norm_title(t).replace(" ", "")


DATA_RX = re.compile(r"\bforecast|time[ -]series", re.I)
METHOD_RX = re.compile(r"diffusion|score-based|denois|flow matching|rectified flow|foundation model|pre-?trained|"
                       r"zero-shot|language models?\b|\bllms?\b", re.I)


def title_has_terms(t):
    """Approximate check of the title query on a cited title (both term groups present)."""
    t = re.sub(r"[{}]", "", t or "")
    return bool(DATA_RX.search(t)) and bool(METHOD_RX.search(t))


def group(x):
    """Row of the map table for a primary study."""
    if x["family"] in ("diffusion", "flow"):
        return f"{x['family']}_{'pre' if x['pretrained'] else 'one'}"
    return x["family"]


def main():
    inp = json.loads((DATA / "prisma_screening_input.json").read_text(encoding="utf-8"))
    recs, summ = inp["records"], inp["summary"]
    priv = ROOT / "prisma" / "private" / "abstracts.json"
    if priv.exists():
        extra = json.loads(priv.read_text(encoding="utf-8"))

        def source(r):
            return "index" if r["abstract"] else ((extra.get(r["id"]) or {}).get("source") or "none")
    else:  # public release: the abstracts are withheld, their sources are not
        srcmap = json.loads((DATA / "abstract_sources.json").read_text(encoding="utf-8"))

        def source(r):
            return srcmap[r["id"]]
    dec = load("b??_p??.jsonl")
    ids = {r["id"] for r in recs}
    missing, unknown = ids - set(dec), set(dec) - ids
    if missing or unknown:
        sys.exit(f"decisions missing for {len(missing)} records, unknown ids {len(unknown)}")
    rows = []
    for r in recs:
        d = dec[r["id"]]
        src = source(r)
        rows.append({**{k: r[k] for k in ("id", "doi", "title", "year", "type", "library", "venue", "cited_by")},
                     "abstract_source": src, **{k: d[k] for k in
                     ("decision", "reason", "kind", "family", "pretrained", "domain", "note")}})
    (DATA / "prisma_screening_decisions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")

    inc = [x for x in rows if x["decision"] == "include"]
    prim = [x for x in inc if x["kind"] == "primary"]
    rev = [x for x in inc if x["kind"] == "review"]
    S = dict(summ)
    S["abstract_source"] = dict(collections.Counter(x["abstract_source"] for x in rows))
    S["screened_without_abstract_final"] = S["abstract_source"].get("none", 0)
    S["excluded"] = len(rows) - len(inc)
    S["excluded_by_reason"] = dict(collections.Counter(x["reason"] for x in rows if x["decision"] == "exclude"))
    S["included"], S["included_primary"], S["included_reviews"] = len(inc), len(prim), len(rev)
    S["included_by_library"] = dict(collections.Counter(x["library"] for x in inc).most_common())
    S["primary_by_group"] = dict(collections.Counter(group(x) for x in prim))
    S["primary_by_family"] = dict(collections.Counter(x["family"] for x in prim))
    S["primary_with_abstract"] = sum(1 for x in prim if x["abstract_source"] != "none")
    table = {g: {str(y): 0 for y in YEARS} for g in
             ("diffusion_one", "diffusion_pre", "flow_one", "flow_pre", "foundation", "llm")}
    for x in prim:
        table[group(x)][str(x["year"])] += 1
    S["map_primary_group_by_year"] = table
    S["map_reviews_by_year"] = {str(y): sum(1 for x in rev if x["year"] == y) for y in YEARS}
    S["map_primary_by_year"] = {str(y): sum(1 for x in prim if x["year"] == y) for y in YEARS}
    S["reviews_by_family"] = dict(collections.Counter(x["family"] for x in rev))
    S["primary_domain_by_family"] = {f: dict(collections.Counter(x["domain"] for x in prim if x["family"] == f)
                                             .most_common()) for f in ("diffusion", "flow", "foundation", "llm")}
    S["primary_domain"] = dict(collections.Counter(x["domain"] for x in prim).most_common())
    S["pretrained_diffusion_flow_ids"] = sorted(x["id"].rsplit("/", 1)[-1] for x in prim
                                                if x["family"] in ("diffusion", "flow") and x["pretrained"])

    # blind second screening of the random sample
    val = load("v_p??.jsonl")
    a, b, fa, fb = [], [], [], []
    for i, v in val.items():
        a.append(dec[i]["decision"]); b.append(v["decision"])
        if dec[i]["decision"] == v["decision"] == "include":
            fa.append(dec[i]["family"]); fb.append(v["family"])
    agree = sum(x == y for x, y in zip(a, b))
    fagree = sum(x == y for x, y in zip(fa, fb))
    S["validation"] = {"n": len(a), "decision_agreement": agree, "decision_pct": round(100 * agree / len(a), 1),
                       "decision_wilson95": wilson(agree, len(a)), "decision_kappa": round(kappa(a, b), 2),
                       "both_include": len(fa), "family_agreement": fagree,
                       "family_pct": round(100 * fagree / len(fa), 1), "family_kappa": round(kappa(fa, fb), 2),
                       "first_include": a.count("include"), "second_include": b.count("include")}

    # works cited in the review: in the map, screened but excluded, or found by other methods
    bbl = (ROOT / "main.bbl").read_text(encoding="utf-8")
    cited = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
    bib = (ROOT / "references.bib").read_text(encoding="utf-8")
    meta = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib, re.S):
        etype, key, body = m.group(1).lower(), m.group(2), m.group(3)
        dm = re.search(r"\bdoi\s*=\s*[{\"]([^}\"]+)", body, re.I)
        tm = re.search(r"\btitle\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body, re.I)
        web = etype == "misc" and re.search(r"blog post|model card|github\.com", body, re.I)
        meta[key] = {"doi": dm.group(1).strip().lower() if dm else None,
                     "title": title_key(tm.group(1)) if tm else "",
                     "raw_title": tm.group(1) if tm else "",
                     "other": "model_cards_blogs_code" if web else "citation_searching"}

    def strip(d):
        return (d or "").lower().replace("https://doi.org/", "")
    by_doi = {strip(x["doi"]): x for x in rows if x.get("doi")}
    by_title = {}
    for x in rows:
        by_title.setdefault(title_key(x["title"]), x)

    def find(k):
        m = meta.get(k, {})
        return by_doi.get(m.get("doi")) or (by_title.get(m.get("title")) if m.get("title") else None)
    in_map, screened_out = [], []
    for k in cited:
        x = find(k)
        if x and x["decision"] == "include":
            in_map.append(k)
        elif x:
            screened_out.append(k)
    S["references_cited"] = len(cited)
    S["references_in_map"] = len(in_map)
    S["references_in_map_keys"] = in_map
    S["references_screened_excluded_keys"] = screened_out
    S["references_other_methods"] = len(cited) - len(in_map)
    S["references_other_methods_split"] = dict(collections.Counter(meta.get(k, {}).get("other", "citation_searching")
                                                                   for k in cited if k not in in_map))
    # relative recall: cited works that meet the eligibility rule of the map
    elig_path = DATA / "cited_eligibility.json"
    if elig_path.exists():
        E = json.loads(elig_path.read_text(encoding="utf-8"))["works"]
        eligible = [k for k in cited if E.get(k, {}).get("eligible")]
        found = [k for k in eligible if k in in_map]
        missed = [k for k in eligible if k not in in_map]
        wide = eligible + [k for k in cited if E.get(k, {}).get("borderline")]
        wide_found = [k for k in wide if k in in_map]
        S["recall"] = {"eligible": len(eligible), "found": len(found), "pct": round(100 * len(found) / len(eligible), 1),
                       "wilson95": wilson(len(found), len(eligible)),
                       "missed": missed,
                       "missed_title_without_terms": [k for k in missed if not title_has_terms(meta[k]["raw_title"])],
                       "missed_title_with_terms": [k for k in missed if title_has_terms(meta[k]["raw_title"])],
                       "missed_screened_excluded": [k for k in eligible if k in screened_out],
                       "in_map_not_judged_eligible": [k for k in in_map if not E.get(k, {}).get("eligible")],
                       "with_borderline": {"eligible": len(wide), "found": len(wide_found),
                                           "pct": round(100 * len(wide_found) / len(wide), 1),
                                           "wilson95": wilson(len(wide_found), len(wide))}}
    # overlap of the appraisal sample (supplementary/audit.csv) with the map
    import csv
    keys = [r["key"] for r in csv.DictReader((ROOT / "supplementary" / "audit.csv").open(encoding="utf-8"))]
    S["appraisal_n"] = len(keys)
    S["appraisal_in_map"] = sum(1 for k in keys if k in in_map)
    S["appraisal_not_in_map_keys"] = [k for k in keys if k not in in_map]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "prisma_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    show = {k: v for k, v in S.items() if not k.endswith("_keys") and k not in ("query_filter",)}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
