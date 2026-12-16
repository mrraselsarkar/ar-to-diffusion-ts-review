# From autoregressive to diffusion foundation models for time series forecasting

Code and data for the review paper

> Md Rasel Sarkar, Md Meftahul Ferdaus, Tarun Kumar Biswas and Sreenatha Anavatti. *From autoregressive to diffusion foundation
> models for time series forecasting.* Manuscript under review, 2026.

The repository holds the systematic search and screening behind the PRISMA 2020 flow diagram and the
systematic map (Section 2), the evidence matrix of nine pretrained diffusion and flow models (Section 6.1,
Table 7), the appraisal of 28 diffusion and flow forecasting studies (Section 6.2 and Appendix A) and the
scripts that draw the data figures.

## Contents

| Path | What it holds |
|---|---|
| `prisma/code/` | Search, preparation, abstract filling, screening batches, checks, analysis, PRISMA figure, map table and figure, two-reviewer workbooks |
| `prisma/protocol/screening_protocol.md` | Written screening protocol: inclusion and exclusion criteria, codes |
| `prisma/data/prisma_search_records.json` | All records returned by the title search (metadata, without abstracts) |
| `prisma/data/prisma_screening_input.json` | Records left for screening after the removals (without abstracts) |
| `prisma/data/prisma_screening_decisions.json` | Decision, exclusion reason and codes for every screened record |
| `prisma/data/abstract_sources.json` | Source of each record's abstract (index, Semantic Scholar, Crossref or none) |
| `prisma/data/cited_eligibility.json` | Eligibility of every cited work under the rule of the map (relative-recall check) |
| `prisma/screen_out/` | Screening output of the ten batches (`b??_p??`) and of the blind second pass on 300 records (`v_p??`) |
| `prisma/results/prisma_summary.json` | Every count of Fig. 2, Fig. 3, Table 2 and Section 2 |
| `supplementary/` | Appraisal coding (`audit.csv`, `audit_second_coder.csv`), analysis scripts, results (`results_v2/`, `results_v3/`) and generated tables |
| `supplementary/evidence_matrix_v3.csv` | Evidence matrix of Table 7: for each of the nine models, the benchmark, metrics, comparators, the page of its own paper behind each class and the cell counts |
| `supplementary/results_v3/` | Cell counts of the evidence matrix, Wilson intervals and the year analysis of the appraisal, and the classes of the 47 removed duplicates |
| `supplementary/appraisal_human_sheets.py`, `appraisal_human_merge.py` | Workbooks for coding the 28 studies by two authors, and their merge with agreement, kappa and a consensus sheet |
| `supplementary/PRISMA_2020_checklist.pdf` | PRISMA 2020 checklist of the review, with the part of the paper that reports each item (supplementary material, outside the paper) |
| `supplementary/dataset_counts.csv` | Datasets used by the 28 appraised studies and the number of studies using each (Fig. 10) |
| `supplementary/survey_table_evidence.md` | Evidence for every cell of Table 1, the comparison with earlier surveys |
| `figures/` | Figure generators (`make_primer.py`, `make_calls_figure.py`, `make_datasets_figure.py`), the figure sources (TikZ and PDF) and the PNG images of the 11 figures that the paper includes |
| `figures/export_png.py` | Writes the PNG image of every figure at 600 dpi from the TikZ sources and the matplotlib PDFs |
| `references.bib`, `main.bbl` | Works cited in the paper, read by the relative-recall check |

## Search and screening

The search ran on 14 December 2026 through the public API of OpenAlex, an open index of scholarly works.
It searched the titles of records published from 2020 to 2026; `prisma_search_records.json` stores the
query and the URL of its first page. Each record is grouped under the library of its publisher.

A large language model screened all 3,467 records against the written protocol in ten batches, and a
blind second pass covered a random sample of 300 records. The paper reports the agreement of the two
passes and the limits of this check. `prisma_human_sheets.py` and `prisma_human_merge.py` prepare and
merge workbooks for screening by two human reviewers. `appraisal_human_sheets.py` and
`appraisal_human_merge.py` do the same for the appraisal of the 28 studies: each coder codes the 13 items
and the result against the two baselines, blind to `audit.csv`, and the merge writes the consensus coding
as `audit_human.csv`.

**Abstracts are not included.** Their publishers hold the copyright. The abstract text and the OpenAlex
abstract index were removed from the released records and replaced by flags (`has_abstract`,
`has_index_abstract`). Rerunning `prisma_search.py`, `prisma_prepare.py` and `prisma_abstracts.py`
retrieves them again from the public services into `prisma/private/`, which is not part of the repository.

## Reproducing the numbers

Python 3.12 with the packages in `requirements.txt`. Run the commands from the repository root.

```bash
python -I prisma/code/prisma_analyse.py      # counts -> prisma/results/prisma_summary.json
python -I prisma/code/prisma_figure.py       # Fig. 2, PRISMA 2020 flow diagram (TikZ)
python -I prisma/code/prisma_table.py        # Table 2, systematic map
python prisma/code/prisma_map_figure.py      # Fig. 3, systematic map by year and domain
python figures/make_calls_figure.py          # Fig. 8, network calls against the horizon
python figures/make_primer.py                # Fig. 4 (TikZ)
python figures/make_datasets_figure.py       # Fig. 10, datasets of the 28 studies
cd supplementary
python make_audit_figure.py                  # Fig. 9, evaluation practice in 28 studies
python make_audit_table.py                   # Table 8
python evidence_counts_v3.py                 # cell counts -> results_v3/evidence_counts.json (needs the papers, see below)
python make_evidence_csv_v3.py               # evidence_matrix_v3.csv
python make_evidence_table_v3.py             # Table 7, evidence matrix
python appraisal_stats_v3.py                 # Wilson intervals and year analysis -> results_v3/appraisal_stats.json
python duplicates_v3.py                      # duplicate classes -> results_v3/duplicates.json
python audit_agreement.py                    # agreement between the two codings
cd ..
python figures/export_png.py                 # PNG images of all 11 figures, 600 dpi
```

`export_png.py` runs last, because the figure scripts also write 300 dpi PNG previews under the
same names. It needs pdflatex with the newtx fonts and TikZ, and it gives the images included in
the Elsevier version of the paper.

`prisma_analyse.py` runs on the released data alone and reproduces `prisma_summary.json` exactly.
The scripts ending in `_v2.py` in `supplementary/` recompute the counts, reliability, trend and
dependence check in `results_v2/`; `gpu_v2.py` and `dependence_check_v2.py` need a CUDA build of PyTorch.
The scripts ending in `_v3.py` write `results_v3/`. `appraisal_stats_v3.py` runs its bootstrap on a CUDA GPU.
`evidence_counts_v3.py` reads the eight papers whose tables it counts. These papers are copyrighted and not
included: save each PDF in `supplementary/papers_text/` under the name listed at the top of the script, which
also gives the link and the arXiv version used. The script extracts the text with PyMuPDF on its first run.

## License

Code: MIT License (see `LICENSE`). Search metadata come from OpenAlex (CC0). The screening decisions,
the appraisal coding and the results may be reused with citation of the paper (see `CITATION.cff`).
