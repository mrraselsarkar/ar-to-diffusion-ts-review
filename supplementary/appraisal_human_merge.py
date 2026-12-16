"""Merge the two independent appraisal workbooks, measure agreement and settle disagreements by consensus.

Step 1  python supplementary/appraisal_human_merge.py A.xlsx B.xlsx
        Checks that both workbooks are complete, reports the agreement and Cohen's kappa per item and over all
        items (the two results against the direct and the autoregressive foundation model baselines are reported
        apart, over the studies that both coders compared), and writes Appraisal_Consensus.xlsx (next to A.xlsx) with every code, pretrained flag and dataset
        list that needs a joint decision, and the notes of both coders.
Step 2  python supplementary/appraisal_human_merge.py A.xlsx B.xlsx --consensus Appraisal_Consensus.xlsx
        After both coders have filled the Final columns of the consensus workbook, writes
          supplementary/audit_human.csv                 the consensus coding, in the format of audit.csv
          supplementary/results_v2/human_coding.json    agreement, kappa and the comparison with the earlier
                                                        coding made with the assistance of a language model
Options --out DIR writes every output to DIR instead (for tests); --interim reports agreement on the studies that
        both coders have finished and writes nothing.
Small bookkeeping on 28 rows: runs on the CPU. Needs openpyxl.
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ITEMS = ["point", "crps", "crps_sum", "joint", "calib", "direct", "ar_fm", "prob_ar", "naive", "runtime", "steps",
         "seeds"]
NAMES = {"point": "Point metric", "crps": "CRPS", "crps_sum": "CRPS-sum", "joint": "Joint score",
         "calib": "Calibration", "direct": "Direct baseline", "ar_fm": "AR foundation model baseline",
         "prob_ar": "Probabilistic AR baseline", "naive": "Naive baseline", "runtime": "Wall-clock time",
         "steps": "Sampling steps", "seeds": "Seeds", "leak": "Leakage addressed",
         "pretrained": "Pretrains or builds on a pretrained model",
         "out_direct": "Result against the direct baseline",
         "out_arfm": "Result against the AR foundation model baseline"}
OUTCOMES = {"out_direct": "direct", "out_arfm": "ar_fm"}    # result column -> its baseline item
RESULTS = {"better": "Better", "mixed": "Mixed", "worse": "Worse", "not compared": "Not compared"}
FIRST = 8                                   # column H holds the first item
PRE, LEAK = FIRST + 12, FIRST + 13
OUT = {"out_direct": FIRST + 14, "out_arfm": FIRST + 15}
DATA, NOTE = FIRST + 16, FIRST + 17


def norm(v):
    return re.sub(r"\s+", " ", str(v)).strip() if v is not None else ""


def result(v):
    return RESULTS.get(norm(v).lower(), norm(v))


def read(path):
    ws = load_workbook(path, data_only=True)["Studies"]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        codes = {it: norm(r[FIRST - 1 + i]).upper() for i, it in enumerate(ITEMS)}
        pre = norm(r[PRE - 1]).capitalize()
        rows.append({"model": norm(r[1]), "key": norm(r[3]), "codes": codes, "pretrained": pre,
                     "leak": norm(r[LEAK - 1]).upper(), "data": norm(r[DATA - 1]), "note": norm(r[NOTE - 1]),
                     "out": {o: result(r[c - 1]) for o, c in OUT.items()}})
    return rows


def problems(row):
    p = [NAMES[it] for it, c in row["codes"].items() if c not in ("Y", "P", "N")]
    if row["pretrained"] not in ("Yes", "No"):
        p.append(NAMES["pretrained"])
    elif row["pretrained"] == "Yes" and row["leak"] not in ("Y", "P", "N"):
        p.append(NAMES["leak"] + " (Y, P or N for a pretrained study)")
    elif row["pretrained"] == "No" and row["leak"] != "NA":
        p.append(NAMES["leak"] + " (NA for a study that does not pretrain)")
    for o, base in OUTCOMES.items():
        v, b = row["out"][o], row["codes"][base]
        if v not in RESULTS.values():
            p.append(NAMES[o])
        elif b == "N" and v != "Not compared":
            p.append(NAMES[o] + " (Not compared, because the baseline item is N)")
        elif b in ("Y", "P") and v == "Not compared":
            p.append(NAMES[o] + " (Better, Mixed or Worse, because the baseline item is Y or P)")
    if not row["data"]:
        p.append("Datasets")
    return p


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def pairs(A, B, which):
    """Code pairs per item: the 12 items over all studies, leakage where both coders say the study pretrains."""
    out = collections.OrderedDict()
    for it in ITEMS:
        out[it] = [(a["codes"][it], b["codes"][it]) for a, b in which]
    out["leak"] = [(a["leak"], b["leak"]) for a, b in which if a["pretrained"] == b["pretrained"] == "Yes"]
    return out


def agreement(P):
    per = {}
    for it, pr in P.items():
        a, b = [x for x, _ in pr], [y for _, y in pr]
        k = kappa(a, b)
        per[it] = {"n": len(pr), "agree": sum(x == y for x, y in pr),
                   "pct": round(100 * sum(x == y for x, y in pr) / len(pr), 1) if pr else None,
                   "kappa": None if k is None else round(k, 3)}
    allp = [p for pr in P.values() for p in pr]
    k = kappa([x for x, _ in allp], [y for _, y in allp])
    overall = {"n": len(allp), "agree": sum(x == y for x, y in allp),
               "pct": round(100 * sum(x == y for x, y in allp) / len(allp), 1), "kappa": round(k, 3)}
    return per, overall


def outcome_agreement(which):
    """Agreement on the two results, over the studies that both coders compared with that baseline."""
    res = {}
    for o in OUTCOMES:
        pr = [(a["out"][o], b["out"][o]) for a, b in which
              if "Not compared" not in (a["out"][o], b["out"][o])]
        k = kappa([x for x, _ in pr], [y for _, y in pr])
        res[o] = {"n": len(pr), "agree": sum(x == y for x, y in pr),
                  "pct": round(100 * sum(x == y for x, y in pr) / len(pr), 1) if pr else None,
                  "kappa": None if k is None else round(k, 3)}
    return res


def dataset_set(s):
    return sorted({re.sub(r"\s+", " ", x).strip().lower() for x in re.split(r"[;,]", s) if x.strip()})


def report(per, overall, pre_agree, n, outs):
    print(f"\nAgreement over {overall['n']} codes: {overall['agree']} ({overall['pct']}%), Cohen's kappa "
          f"{overall['kappa']}")
    print(f"Pretrained flag: {pre_agree} of {n} studies agree")
    for it, d in list(per.items()) + list(outs.items()):
        print(f"  {NAMES[it]:48s} {d['agree']:>2}/{d['n']:<2}  {d['pct']}%  kappa {d['kappa']}")


def header(ws, cols, widths):
    ws.append(cols)
    for j, w in enumerate(widths, start=1):
        c = ws.cell(row=1, column=j)
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="DDE7F2")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[c.column_letter].width = w


def listval(ws, rng, opts):
    dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True, showErrorMessage=True)
    ws.add_data_validation(dv)
    dv.add(rng)


def write_consensus(A, B, path):
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    for i, t in enumerate([
            "Consensus workbook of the appraisal coding",
            "Both coders meet, reread the paper where needed and agree on every Final entry.",
            "Codes: pick the Final code (Y, P, N; NA for leakage of a study that does not pretrain; Better, Mixed, "
            "Worse or Not compared for the two results).",
            "Datasets: write the agreed list of datasets of the forecasting experiments, separated by commas.",
            "Notes: write the agreed short note of each study, or 'none'. Notes print in the table of the paper.",
            "Then run step 2 of appraisal_human_merge.py with --consensus and this file."], start=1):
        ins.cell(row=i, column=1, value=t).font = Font(bold=(i == 1))
    ins.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Codes")
    header(ws, ["Model", "Citation key", "Item", "Coder A", "Coder B", "Note A", "Note B", "Final", "Reason"],
           [14, 22, 30, 9, 9, 40, 40, 9, 40])
    for a, b in zip(A, B):
        diffs = [it for it in ITEMS if a["codes"][it] != b["codes"][it]]
        if a["pretrained"] != b["pretrained"]:
            diffs.append("pretrained")
        if a["leak"] != b["leak"]:
            diffs.append("leak")
        diffs += [o for o in OUTCOMES if a["out"][o] != b["out"][o]]

        def val(r, it):
            return (r["pretrained"] if it == "pretrained" else r["leak"] if it == "leak"
                    else r["out"][it] if it in OUTCOMES else r["codes"][it])
        for it in diffs:
            va, vb = val(a, it), val(b, it)
            ws.append([a["model"], a["key"], NAMES[it], va, vb, a["note"], b["note"], None, None])
    last = ws.max_row
    if last > 1:
        listval(ws, f"H2:H{last}", ["Y", "P", "N", "NA", "Yes", "No"] + list(RESULTS.values()))
    ws.freeze_panes = "H2"

    wd = wb.create_sheet("Datasets")
    header(wd, ["Model", "Citation key", "Coder A", "Coder B", "Final"], [14, 22, 50, 50, 50])
    for a, b in zip(A, B):
        if dataset_set(a["data"]) != dataset_set(b["data"]):
            wd.append([a["model"], a["key"], a["data"], b["data"], None])

    wn = wb.create_sheet("Notes")
    header(wn, ["Model", "Citation key", "Note A", "Note B", "Final"], [14, 22, 50, 50, 50])
    for a, b in zip(A, B):
        same = a["note"] == b["note"]
        wn.append([a["model"], a["key"], a["note"], b["note"], (a["note"] or "none") if same else None])
    for w in (ws, wd, wn):
        for row in w.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)
    return last - 1


def read_consensus(path):
    wb = load_workbook(path, data_only=True)
    codes, data, notes, missing = {}, {}, {}, []
    for r in wb["Codes"].iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        f = norm(r[7])
        f = (f.capitalize() if f.lower() in ("yes", "no") else RESULTS[f.lower()] if f.lower() in RESULTS
             else f.upper())
        if not f:
            missing.append(f"Codes: {r[0]} / {r[2]}")
        codes[(norm(r[1]), r[2])] = f
    for r in wb["Datasets"].iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        if not norm(r[4]):
            missing.append(f"Datasets: {r[0]}")
        data[norm(r[1])] = norm(r[4])
    for r in wb["Notes"].iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        if not norm(r[4]):
            missing.append(f"Notes: {r[0]}")
        notes[norm(r[1])] = "" if norm(r[4]).lower() == "none" else norm(r[4])
    return codes, data, notes, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--consensus")
    ap.add_argument("--out")
    ap.add_argument("--interim", action="store_true")
    args = ap.parse_args()
    A, B = read(args.a), read(args.b)
    if [r["key"] for r in A] != [r["key"] for r in B]:
        sys.exit("The two workbooks list different studies or a different order; use the files as written.")

    if args.interim:
        done = [(a, b) for a, b in zip(A, B) if not problems(a) and not problems(b)]
        print(f"{len(done)} of {len(A)} studies finished by both coders")
        if done:
            per, overall = agreement(pairs(A, B, done))
            report(per, overall, sum(a["pretrained"] == b["pretrained"] for a, b in done), len(done),
                   outcome_agreement(done))
        return

    bad = [(w, r["model"], problems(r)) for w, rows in (("A", A), ("B", B)) for r in rows if problems(r)]
    if bad:
        for w, m, p in bad[:40]:
            print(f"coder {w}, {m}: missing or invalid {', '.join(p)}")
        sys.exit(f"{len(bad)} incomplete rows; finish both workbooks first (or use --interim).")

    both = list(zip(A, B))
    per, overall = agreement(pairs(A, B, both))
    pre_agree = sum(a["pretrained"] == b["pretrained"] for a, b in both)
    outs = outcome_agreement(both)
    report(per, overall, pre_agree, len(A), outs)
    out = Path(args.out) if args.out else None

    if not args.consensus:
        path = (out or Path(args.a).resolve().parent) / "Appraisal_Consensus.xlsx"
        if path.exists():
            sys.exit(f"{path} exists already; move it away first so a filled consensus workbook is never overwritten.")
        path.parent.mkdir(parents=True, exist_ok=True)
        n = write_consensus(A, B, path)
        print(f"\nwritten {path} ({n} codes to settle)")
        return

    codes, data, notes, missing = read_consensus(args.consensus)
    if missing:
        for m in missing[:40]:
            print("Final missing:", m)
        sys.exit(f"{len(missing)} Final entries are empty; fill them first.")
    with open(HERE / "audit.csv", encoding="utf-8", newline="") as fh:
        assisted = {r["key"]: r for r in csv.DictReader(fh)}
    final = []
    for a, b in both:
        k = a["key"]
        row = {"key": k, "model": a["model"], "year": assisted[k]["year"], "type": assisted[k]["type"]}
        pre = codes.get((k, NAMES["pretrained"]), a["pretrained"])
        row["data"] = data.get(k, a["data"])
        for it in ITEMS:
            row[it] = codes.get((k, NAMES[it]), a["codes"][it])
        leak = codes.get((k, NAMES["leak"]), a["leak"])
        row["leak"] = "NA" if pre == "No" else leak
        if pre == "Yes" and row["leak"] not in ("Y", "P", "N"):
            sys.exit(f"{a['model']}: the study pretrains, so leakage needs Y, P or N, not {row['leak']!r}.")
        row["note"] = notes.get(k, a["note"])
        for o, base in OUTCOMES.items():
            row[o] = codes.get((k, NAMES[o]), a["out"][o])
            if (row[base] == "N") != (row[o] == "Not compared"):
                sys.exit(f"{a['model']}: {NAMES[o]} is {row[o]!r} but the baseline item is {row[base]!r}; "
                         f"settle the two together.")
        final.append(row)

    # the columns of audit.csv first, then the two results
    cols = ["key", "model", "year", "type", "data"] + ITEMS + ["leak", "note"] + list(OUTCOMES)
    csv_path = (out or HERE) / "audit_human.csv"
    json_path = (out or HERE / "results_v2") / "human_coding.json"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(final)

    # check: the earlier coding made with the assistance of a language model against the human consensus
    chk = collections.OrderedDict()
    for it in ITEMS + ["leak"]:
        pr = [(assisted[r["key"]][it], r[it]) for r in final if not (it == "leak" and "NA" in (assisted[r["key"]][it], r[it]))]
        k = kappa([x for x, _ in pr], [y for _, y in pr])
        chk[it] = {"n": len(pr), "agree": sum(x == y for x, y in pr), "kappa": None if k is None else round(k, 3)}
    allp = [(assisted[r["key"]][it], r[it]) for r in final for it in ITEMS + ["leak"]
            if not (it == "leak" and "NA" in (assisted[r["key"]][it], r[it]))]
    k = kappa([x for x, _ in allp], [y for _, y in allp])
    res = {"studies": len(final), "coders": 2,
           "agreement_between_coders": {"overall": overall, "per_item": per,
                                        "pretrained_flag_agree": pre_agree, "results": outs},
           "codes_settled_by_consensus": len(codes),
           "assisted_coding_vs_consensus": {"n": len(allp), "agree": sum(x == y for x, y in allp),
                                            "pct": round(100 * sum(x == y for x, y in allp) / len(allp), 1),
                                            "kappa": round(k, 3), "per_item": chk},
           "counts_consensus": {it: {c: sum(r[it] == c for r in final) for c in ("Y", "P", "N", "NA")
                                     if sum(r[it] == c for r in final)} for it in ITEMS + ["leak"]},
           "results_consensus": {o: dict(collections.Counter(r[o] for r in final)) for o in OUTCOMES}}
    json_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwritten {csv_path}\nwritten {json_path}")
    print(f"Earlier assisted coding against the consensus: {res['assisted_coding_vs_consensus']['agree']} of "
          f"{len(allp)} codes ({res['assisted_coding_vs_consensus']['pct']}%), kappa {res['assisted_coding_vs_consensus']['kappa']}")


if __name__ == "__main__":
    main()
