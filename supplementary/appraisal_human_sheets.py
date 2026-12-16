"""Write the two coding workbooks for the independent appraisal of the 28 studies by two authors.

Both workbooks hold the same 28 studies in the same order and nothing about the earlier coding
(audit.csv, made with the assistance of a language model), so each coder judges every study alone.
The item definitions follow the protocol of Appendix A of the paper.

Usage: python supplementary/appraisal_human_sheets.py [out_dir]
       (default out_dir: Appraisal_Two_Authors/ in the project root; needs openpyxl)
Small bookkeeping on 28 rows: runs on the CPU.
"""
import csv
import re
import sys
import urllib.parse
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Appraisal_Two_Authors"

# (column key of audit.csv, header in the workbook, definition)
ITEMS = [
    ("point", "Point metric", "A point-error metric such as the MSE, MAE or RMSE."),
    ("crps", "CRPS", "The continuous ranked probability score (CRPS) of individual series or steps, including its "
                     "quantile-loss approximation (for example the weighted quantile loss). Not the CRPS-sum."),
    ("crps_sum", "CRPS-sum", "The CRPS of the sum over variables (CRPS-sum)."),
    ("joint", "Joint score", "A proper score for the joint forecast across the horizon or across variables, such as "
                             "the energy score or the variogram score. The CRPS-sum and the CRPS of spatial or other "
                             "aggregates do NOT count as a joint score."),
    ("calib", "Calibration", "A measure of calibration: interval coverage (PICP, QICE or the coverage of central "
                             "intervals), a PIT or rank histogram, a reliability diagram or a spread-skill ratio."),
    ("direct", "Direct baseline", "PatchTST, DLinear, NLinear or RLinear among the baselines."),
    ("ar_fm", "AR foundation model baseline", "A pretrained autoregressive foundation model among the baselines, "
                                              "for example Chronos, Lag-Llama, TimesFM, Timer or Time-MoE."),
    ("prob_ar", "Probabilistic AR baseline", "A probabilistic autoregressive model among the baselines, for example "
                                             "DeepAR, TimeGrad, GP-copula or Transformer-MAF."),
    ("naive", "Naive baseline", "A naive, seasonal naive or climatological forecast among the baselines."),
    ("runtime", "Wall-clock time", "Wall-clock training or sampling time of the model."),
    ("steps", "Sampling steps", "The number of sampling (denoising or integration) steps used at test time."),
    ("seeds", "Seeds", "Results over several training runs, with standard deviations or error bars."),
]
LEAK = ("leak", "Leakage addressed",
        "For a study that pretrains a model or builds on a pretrained time series or language model: whether the "
        "overlap between the pretraining data and the test data is addressed (for example by excluding test series "
        "from pretraining or by testing on data published later). NA when the study neither pretrains nor builds on "
        "a pretrained model.")
OUTCOME_DEF = ("How the proposed model did against the stronger of the baselines of this kind, in the main results "
               "tables (or in the appendix table where the baseline appears there alone), on the main probabilistic "
               "score if the paper reports one and on the main point metric otherwise. Better: better in more than two "
               "thirds of the results (datasets and horizons); Worse: worse in more than two thirds; Mixed: anything in "
               "between; Not compared: no baseline of this kind (exactly when the baseline item is coded N). Write the "
               "metric used in the Note.")
OUTCOMES = [("out_direct", "Result against the direct baseline", OUTCOME_DEF),
            ("out_arfm", "Result against the AR foundation model baseline", OUTCOME_DEF)]
CODES = ["Y", "P", "N"]
YESNO = ["Yes", "No"]
RESULTS = ["Better", "Mixed", "Worse", "Not compared"]

HEAD = (["No.", "Model", "Year", "Citation key", "Title", "Venue", "Link"]
        + [h for _, h, _ in ITEMS]
        + ["Pretrains or builds on a pretrained model", LEAK[1]] + [h for _, h, _ in OUTCOMES]
        + ["Datasets of the forecasting experiments", "Note"])
WIDTH = [5, 14, 6, 22, 48, 30, 14] + [10] * len(ITEMS) + [14, 11, 14, 14, 40, 50]
FIRST_ITEM_COL = 8                       # column H
PRE_COL = FIRST_ITEM_COL + len(ITEMS)    # pretrained flag
LEAK_COL = PRE_COL + 1
OUT_COL = LEAK_COL + 1                   # first of the two result columns
LAST_CODED_COL = OUT_COL + len(OUTCOMES) - 1


def col(j):
    from openpyxl.utils import get_column_letter
    return get_column_letter(j)


def bib_fields():
    """Very small BibTeX reader: key -> dict of fields (braces kept balanced)."""
    text = (ROOT / "references.bib").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", text):
        i, depth = text.index("{", m.start()), 0
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                break
        body, fields, pos = text[m.end():j], {}, 0
        for f in re.finditer(r"(\w+)\s*=\s*\{", body):
            if f.start() < pos:
                continue
            k, d = f.end() - 1, 0
            for e in range(k, len(body)):
                d += {"{": 1, "}": -1}.get(body[e], 0)
                if d == 0:
                    break
            fields[f.group(1).lower()] = body[k + 1:e]
            pos = e
        out[m.group(1)] = fields
    return out


def plain(s):
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s or "")
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s).replace("{", "").replace("}", "").replace("--", "-")
    return re.sub(r"\s+", " ", s).strip()


def link(f, title):
    if f.get("doi"):
        return "https://doi.org/" + f["doi"]
    m = re.search(r"https?://[^\s}]+", f.get("url", "") + " " + f.get("howpublished", "") + " " + f.get("note", ""))
    if m:
        return m.group(0)
    m = re.search(r"arXiv:?\s*([\d.]+v?\d*)", f.get("note", "") + f.get("howpublished", ""))
    if m:
        return "https://arxiv.org/abs/" + m.group(1)
    return "https://scholar.google.com/scholar?q=" + urllib.parse.quote(plain(title))


INSTRUCTIONS = [
    ("Appraisal coding workbook of coder {who}", True),
    ("", False),
    ("Purpose: independent coding of how 28 diffusion and flow forecasting studies were evaluated, for the review "
     "of autoregressive and diffusion foundation models for time series forecasting.", False),
    ("", False),
    ("How to code", True),
    ("1. Work alone. Do not look at the workbook of the other coder, at the earlier coding of the review (audit.csv, "
     "Table 7 of the manuscript) or at any language-model output until both workbooks are complete.", False),
    ("2. Open each study with the Link on the sheet Studies. Read its experiments section, its main results tables "
     "and its appendix or supplement. Where a paper contains several experiments, code its forecasting experiments.",
     False),
    ("3. For every item pick a code from the list, following the sheet Items:", False),
    ("   Y  reported in the paper or its appendix for the forecasting evaluation;", False),
    ("   P  partly reported: for part of the evaluation alone, for example in an appendix table alone, for the "
     "proposed model alone or for some datasets alone;", False),
    ("   N  not found in the paper or its appendix. A mention in released code alone does not count.", False),
    ("4. Pick Yes or No for 'Pretrains or builds on a pretrained model'. For Yes code 'Leakage addressed' with Y, P "
     "or N; for No pick NA.", False),
    ("5. For the two Result columns compare the proposed model with the stronger direct baseline and with the "
     "stronger autoregressive foundation model baseline (Better, Mixed, Worse or Not compared), as the sheet Items "
     "defines. Pick Not compared exactly when the baseline item is coded N.", False),
    ("6. List the datasets of the forecasting experiments, separated by commas, with the names used in the paper.",
     False),
    ("7. Use the Note for anything a P code or an unusual case needs (for example 'CRPS-sum alone; steps in the "
     "appendix') and for the metric behind the two results. Keep notes short.", False),
    ("8. Leave the other columns and the order of the rows unchanged. Save the file under its own name.", False),
    ("9. Disagreements between the two coders go to a consensus meeting (appraisal_human_merge.py).", False),
    ("", False),
    ("Progress", True),
]


def items_rows():
    rows = [("Items and codes", True),
            ("Codes: Y reported; P partly reported (part of the evaluation alone, for example an appendix table "
             "alone, the proposed model alone or some datasets alone); N not found. Code the paper and its appendix "
             "or supplement; released code alone does not count.", False), ("", False)]
    for _, h, d in ITEMS + [LEAK] + OUTCOMES:
        rows.append((f"{h}: {d}", False))
    rows += [("", False),
             ("Pretrains or builds on a pretrained model: Yes when the study pretrains its model on many datasets "
              "or builds on a pretrained time series or language model; No when it trains on each dataset alone.",
              False)]
    return rows


def text_sheet(ws, rows, width=150):
    ws.column_dimensions["A"].width = width
    for i, (txt, bold) in enumerate(rows, start=1):
        c = ws.cell(row=i, column=1, value=txt)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if bold:
            c.font = Font(bold=True, size=12)


def build(who, studies):
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    rows = [(t.format(who=who), b) for t, b in INSTRUCTIONS]
    text_sheet(ins, rows)
    n, last = len(studies), len(studies) + 1
    first, final = col(FIRST_ITEM_COL), col(LAST_CODED_COL)
    ins.cell(row=len(rows) + 1, column=1,
             value=f'=COUNTA(Studies!{first}2:{final}{last})&" of {n * (LAST_CODED_COL - FIRST_ITEM_COL + 1)} cells coded"')

    text_sheet(wb.create_sheet("Items"), items_rows())

    ws = wb.create_sheet("Studies")
    ws.append(HEAD)
    fill = PatternFill("solid", fgColor="DDE7F2")
    for j, w in enumerate(WIDTH, start=1):
        ws.column_dimensions[col(j)].width = w
        c = ws.cell(row=1, column=j)
        c.font, c.fill = Font(bold=True), fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[1].height = 45
    for i, s in enumerate(studies, start=1):
        ws.append([i, s["model"], int(s["year"]), s["key"], s["title"], s["venue"], "open"]
                  + [None] * (len(HEAD) - 7))
        r = i + 1
        ws.cell(row=r, column=7).hyperlink = s["link"]
        ws.cell(row=r, column=7).font = Font(color="1F4E99", underline="single")
        for j in range(1, len(HEAD) + 1):
            ws.cell(row=r, column=j).alignment = Alignment(wrap_text=j in (5, 6, len(HEAD) - 1, len(HEAD)),
                                                           vertical="top")
    for rng, opts in ((f"{col(FIRST_ITEM_COL)}2:{col(PRE_COL - 1)}{last}", CODES),
                      (f"{col(PRE_COL)}2:{col(PRE_COL)}{last}", YESNO),
                      (f"{col(LEAK_COL)}2:{col(LEAK_COL)}{last}", CODES + ["NA"]),
                      (f"{col(OUT_COL)}2:{col(LAST_CODED_COL)}{last}", RESULTS)):
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Choose one entry of the drop-down list.")
        ws.add_data_validation(dv)
        dv.add(rng)
    ws.freeze_panes = f"{col(FIRST_ITEM_COL)}2"
    wb.active = wb.index(ws)
    return wb


def main():
    bib = bib_fields()
    studies = []
    with open(HERE / "audit.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            f = bib[r["key"]]
            venue = f.get("journal") or f.get("booktitle") or ("Preprint" if "arxiv" in (f.get("howpublished", "") + f.get("note", "")).lower() else plain(f.get("howpublished", "")))
            studies.append({"key": r["key"], "model": r["model"], "year": r["year"], "title": plain(f.get("title", "")),
                            "venue": plain(venue), "link": link(f, f.get("title", ""))})
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"Appraisal_Coder_{w}.xlsx" for w in ("A", "B")]
    for p in paths:
        if p.exists():
            sys.exit(f"{p} exists already; move it away first so a filled workbook is never overwritten.")
    for w, p in zip(("A", "B"), paths):
        build(w, studies).save(p)
        print("written", p)
    print(f"{len(studies)} studies, {len(ITEMS) + 1} items and {len(OUTCOMES)} results each, plus the pretrained "
          f"flag and the datasets")


if __name__ == "__main__":
    main()
