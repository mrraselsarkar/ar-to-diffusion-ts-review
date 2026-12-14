"""Systematic search for the PRISMA 2020 flow diagram (Fig. 1).

Queries the OpenAlex index once for every record from 2020 to 2026 whose title names forecasting or time
series together with a term for diffusion, flow matching, foundation models, pretraining or language models.
All document types are kept here and filtered in prisma_prepare.py. OpenAlex indexes the libraries of
Elsevier, Springer Nature, IEEE, ACM, Wiley, MDPI, Taylor & Francis and other publishers together with
repositories such as arXiv, so the records are later grouped by publisher library. The raw records and the
query are saved as released data. The paper names the source "an open index of scholarly works".

Usage: python -I prisma_search.py -> prisma/data/prisma_search_records.json
"""
import datetime, json, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "prisma" / "data" / "prisma_search_records.json"
UA = {"User-Agent": "generic-research-client/1.0"}
DATA_TERMS = '(forecast OR forecasting OR forecasts OR forecaster OR "time series" OR "time-series")'
METHOD_TERMS = ('(diffusion OR "score-based" OR denoising OR "flow matching" OR "rectified flow" OR '
                '"foundation model" OR "foundation models" OR pretrained OR "pre-trained" OR "zero-shot" OR '
                '"language model" OR "language models" OR LLM OR LLMs)')
QUERY = f"title.search:{DATA_TERMS} AND {METHOD_TERMS},publication_year:2020-2026"
SELECT = ("id,doi,title,publication_year,publication_date,type,language,primary_location,"
          "abstract_inverted_index,cited_by_count,is_retracted")


def get(params, tries=8):
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params, safe=":,|()\"*")
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return json.load(r), url
        except urllib.error.HTTPError as e:
            body = e.read()[:300]
            if e.code in (401, 429, 500, 502, 503):
                wait = int(e.headers.get("Retry-After") or 0) or 5 * (k + 1)
                print(f"HTTP {e.code}, waiting {wait} s: {body!r}")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("the index kept refusing the request")


def main():
    # basic paging (page=1, 2, ...), allowed without a key up to 10,000 results; every id must arrive once
    records, page, first_url, total = [], 1, None, None
    while total is None or len(records) < total:
        d, url = get({"filter": QUERY, "select": SELECT, "per-page": 200, "page": page,
                      "sort": "publication_date:asc"})
        first_url = first_url or url
        total = d["meta"]["count"]
        if not d["results"]:
            break
        records += d["results"]
        print(len(records), "of", total)
        page += 1
        time.sleep(3)
    ids = [r["id"] for r in records]
    print("unique ids:", len(set(ids)), "of", len(ids))
    assert len(set(ids)) == len(ids), "an id arrived twice; rerun the search"
    OUT.write_text(json.dumps({
        "query_filter": QUERY, "query_url_first_page": first_url,
        "query_date": datetime.date.today().isoformat(), "user_agent": UA["User-Agent"],
        "n_records": len(records), "records": records}, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT, len(records))


if __name__ == "__main__":
    main()
