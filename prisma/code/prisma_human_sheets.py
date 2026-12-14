"""Write the two screening workbooks for independent title-and-abstract screening by two authors.

Both workbooks hold the same records in the same order and nothing about any earlier screening decision,
so each reviewer judges every record alone. The abstracts come from the search records and from the cache of
abstracts filled from Semantic Scholar and Crossref. Many abstracts are copyrighted: keep the workbooks among
the authors and out of the public release.

Usage: python -I prisma/code/prisma_human_sheets.py prisma/private/abstracts.json [out_dir]
       (default out_dir: Screening_Two_Authors/ in the project root; needs openpyxl)
"""
import json, re, sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "prisma" / "data"
extra = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "Screening_Two_Authors"

DECISIONS = ["Include", "Exclude", "Unsure"]
REASONS = ["Not a study", "No time series forecast", "Other forecast target", "Other model type"]
KINDS = ["Primary study", "Review"]
FAMILIES = ["Diffusion", "Flow matching", "Foundation model", "Language model"]
PRETRAINED = ["Yes", "No"]
DOMAINS = ["Energy", "Weather and climate", "Traffic and mobility", "Finance and economics", "Health", "General",
           "Other"]
NO_ABSTRACT = "[No abstract available. Judge on the title.]"

HEAD = ["No.", "Record ID", "Year", "Document type", "Venue", "Publisher library", "DOI", "Title", "Abstract",
        "Decision", "Exclusion reason", "Study kind", "Model family", "Pretrained on many datasets", "Domain", "Note"]
WIDTH = [6, 13, 6, 14, 24, 16, 14, 50, 90, 11, 22, 13, 16, 12, 18, 25]

INSTRUCTIONS = [
    ("Screening workbook of reviewer {who}", True),
    ("", False),
    ("Purpose: independent title-and-abstract screening of the systematic search of the review of autoregressive, diffusion and foundation models for time series forecasting.", False),
    ("Records: {n:,} records left after the removal of ineligible document types, non-English records and duplicates.", False),
    ("", False),
    ("How to screen", True),
    ("1. Work alone. Do not look at the workbook of the other reviewer until both are complete.", False),
    ("2. Read the title and the abstract on the sheet Records. Judge the record against the sheet Criteria.", False),
    ("3. Pick the Decision from the list: Include, Exclude or Unsure.", False),
    ("4. For Exclude, pick the first Exclusion reason that applies (order as on the sheet Criteria).", False),
    ("5. For Include, pick the Study kind, the Model family and the Domain. For a diffusion or flow model, also pick", False),
    ("   whether it is pretrained on many datasets (Yes) or trained per dataset (No).", False),
    ("6. Records without an abstract are judged on the title. Use Unsure when the title is not enough.", False),
    ("7. Unsure records and disagreements go to a consensus meeting of both reviewers.", False),
    ("8. Leave the other columns and the order of the rows unchanged. Save the file under its own name.", False),
    ("", False),
    ("Progress", True),
]


XML_BAD = re.compile("[^\u0009\u000a\u000d -퟿-�\U00010000-\U0010ffff]")


def clean(s):
    """Drop characters that XML 1.0 forbids (control characters, lone surrogates, U+FFFE and U+FFFF)."""
    return XML_BAD.sub("", ILLEGAL_CHARACTERS_RE.sub("", s or ""))


def criteria_rows():
    return [
        ("Include a record when both conditions hold", True),
        ("1. It reports a study: original research, a conference paper, a book chapter, a preprint or a review.", False),
        ("2. It forecasts a numerical time series ahead in time, or reviews such work, with at least one of these model types:", False),
        ("   (a) a diffusion model in the machine-learning sense: denoising diffusion, score-based, latent, discrete or masked diffusion, or a diffusion output head;", False),
        ("   (b) flow matching, rectified flow or stochastic interpolants;", False),
        ("   (c) a time series foundation model, pretrained on many series or datasets and applied zero-shot or with light fine-tuning (Chronos, TimesFM, Moirai, Lag-Llama, Timer, Time-MoE, Sundial, TimeGPT), including benchmarks and applications of such models;", False),
        ("   (d) a pretrained language model that is prompted, adapted or fine-tuned to forecast numerical series (LLMTime, Time-LLM, GPT4TS).", False),
        ("   Any domain counts, including gridded weather fields. Univariate, multivariate and spatiotemporal series count. Probabilistic and point forecasts count.", False),
        ("When a record is ambiguous but most likely reports such a forecast with one of the model types, include it.", False),
        ("", False),
        ("Exclude a record otherwise, with the first reason that applies", True),
        ("Not a study: editorial, call for papers, proceedings front matter, a bare abstract, a table of contents, a dataset or software description alone, a protocol.", False),
        ("No time series forecast: imputation alone, synthetic series generation alone, anomaly detection, classification, representation learning without forecasting, physical or chemical diffusion, diffusion of innovations or Bass models, information diffusion in social networks, diffusion MRI, image or text generation.", False),
        ("Other forecast target: trajectories or motion of pedestrians, vehicles or bodies; video frames; future events or questions answered by a language model; text, molecules, images, protein structures.", False),
        ("Other model type: a numerical series is forecast with none of the types (a) to (d). Examples: GAN, VAE or normalizing-flow forecasters; networks trained on one dataset; transfer from one source dataset; wavelet denoising before another forecaster; graph diffusion convolution (DCRNN); language models that build text features alone.", False),
        ("", False),
        ("Codes of an included record", True),
        ("Study kind: Review for a review, survey, tutorial or position paper; otherwise Primary study.", False),
        ("Model family: the first that applies of Diffusion (a), Flow matching (b), Foundation model (c) and Language model (d). A diffusion language model counts as Diffusion; a foundation model with a flow head (Sundial) counts as Flow matching.", False),
        ("Pretrained on many datasets: for Diffusion and Flow matching alone. Yes for a diffusion or flow model pretrained on many datasets, domains or series for zero-shot or few-shot use; No when trained per dataset or task.", False),
        ("Domain: the main application. General means several domains or standard benchmarks such as ETT, Electricity, Traffic and Weather.", False),
    ]


def text_sheet(ws, rows, width=150):
    ws.column_dimensions["A"].width = width
    for i, (txt, bold) in enumerate(rows, start=1):
        c = ws.cell(row=i, column=1, value=txt)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if bold:
            c.font = Font(bold=True, size=12)


def build(who, recs):
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    rows = [(t.format(who=who, n=len(recs)), b) for t, b in INSTRUCTIONS]
    text_sheet(ins, rows)
    last = len(recs) + 1
    r = len(rows) + 1
    ins.cell(row=r, column=1, value=f'=COUNTA(Records!J2:J{last})&" of {len(recs):,} records have a decision"')
    ins.cell(row=r + 1, column=1, value=f'=COUNTIF(Records!J2:J{last},"Include")&" included, "&COUNTIF(Records!J2:J{last},"Exclude")&" excluded, "&COUNTIF(Records!J2:J{last},"Unsure")&" unsure"')

    cri = wb.create_sheet("Criteria")
    text_sheet(cri, criteria_rows())

    ws = wb.create_sheet("Records")
    ws.append(HEAD)
    fill = PatternFill("solid", fgColor="DDE7F2")
    for j, w in enumerate(WIDTH, start=1):
        col = ws.cell(row=1, column=j).column_letter
        ws.column_dimensions[col].width = w
        ws.cell(row=1, column=j).font = Font(bold=True)
        ws.cell(row=1, column=j).fill = fill
    for i, rec in enumerate(recs, start=1):
        ws.append([i, rec["rid"], rec["year"], rec["type"], clean(rec["venue"]), rec["library"],
                   rec["doi"], clean(rec["title"]), clean(rec["abstract"]), None, None, None, None, None, None, None])
        row = i + 1
        if rec["doi"]:
            ws.cell(row=row, column=7).hyperlink = "https://doi.org/" + rec["doi"]
            ws.cell(row=row, column=7).font = Font(color="1F4E99", underline="single")
        for j in (5, 8, 9, 16):
            ws.cell(row=row, column=j).alignment = Alignment(wrap_text=True, vertical="top")
        for j in (1, 2, 3, 4, 6, 7, 10, 11, 12, 13, 14, 15):
            ws.cell(row=row, column=j).alignment = Alignment(vertical="top")
    for col, items in (("J", DECISIONS), ("K", REASONS), ("L", KINDS), ("M", FAMILIES), ("N", PRETRAINED),
                       ("O", DOMAINS)):
        dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Choose one entry of the drop-down list.")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    ws.freeze_panes = "J2"
    ws.auto_filter.ref = f"A1:P{last}"
    wb.active = wb.index(ws)
    return wb


def main():
    inp = json.loads((SRC / "prisma_screening_input.json").read_text(encoding="utf-8"))["records"]
    recs = []
    for r in inp:
        ab = r.get("abstract") or (extra.get(r["id"]) or {}).get("abstract") or ""
        recs.append({"rid": r["id"].rsplit("/", 1)[-1], "year": r["year"], "type": r["type"],
                     "venue": r.get("venue") or "", "library": r["library"],
                     "doi": clean(r.get("doi") or "").replace("https://doi.org/", ""),
                     "title": r["title"] or "", "abstract": ab.strip() or NO_ABSTRACT})
    OUT.mkdir(parents=True, exist_ok=True)
    for who in ("A", "B"):
        p = OUT / f"Screening_Reviewer_{who}.xlsx"
        if p.exists():
            sys.exit(f"{p} exists already; move it away first so a filled workbook is never overwritten.")
    for who in ("A", "B"):
        p = OUT / f"Screening_Reviewer_{who}.xlsx"
        build(who, recs).save(p)
        print("written", p)
    n_abs = sum(r["abstract"] != NO_ABSTRACT for r in recs)
    print(f"{len(recs)} records, {n_abs} with an abstract, {len(recs) - n_abs} title alone")


if __name__ == "__main__":
    main()
