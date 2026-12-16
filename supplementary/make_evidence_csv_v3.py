"""Writes evidence_matrix_v3.csv: one hand extraction per model from its own paper (fetched December 2026).

Every number in quote_or_numbers was read from the PDF text of the cited source at the cited location; nothing is
computed. CPU only: no numerical work. Run:  python make_evidence_csv_v3.py
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["model", "key", "benchmark", "metrics", "comparators", "result_class", "point_class", "prob_class", "run_by", "source_url", "location",
        "quote_or_numbers"]
ROWS = [
 ["Sundial", "liu2025sundial",
  "TSLib long-term sets (ETT, ECL, Weather, zero-shot); GIFT-Eval (23 datasets); FEV leaderboard (27 datasets)",
  "MSE, MAE; MASE, CRPS; MASE, WQL",
  "Time-MoE, Timer-XL, Moirai, Chronos, TimesFM; on GIFT-Eval also PatchTST, iTransformer, TabPFN, N-BEATS, DeepAR",
  "better on most", "better on most", "worse", "Developers", "https://arxiv.org/abs/2502.00816", "Tables 1 and 2, page 6; Fig. 4, page 7",
  "GIFT-Eval MASE 0.673 (Sundial) vs 0.680 (TimesFM), 0.786 (Chronos), 0.809 (Moirai), 0.762 (PatchTST); CRPS 0.472 vs 0.465 (TimesFM), 0.551 (Chronos), 0.515 (Moirai), 0.496 (PatchTST); rank 9.062 vs 8.237 (TimesFM). Text: 'Sundial attains the first place in MASE and second place in CRPS'. FEV (Fig. 4, page 7, bar labels): relative WQL 0.694 (Sundial) vs 0.662 (Chronos), 0.684 (PatchTST), 0.696 (Moirai), 0.639 (TFT); relative MASE 0.834 vs 0.832 (Chronos), 0.810 (PatchTST), 0.907 (Moirai); text: 'ranked as the second zero-shot pre-trained models after Chronos'. Cells: point 7 of 8 (TSLib 6 datasets and GIFT-Eval MASE best; FEV MASE not); probabilistic 0 of 2 (GIFT-Eval CRPS and FEV WQL). TSLib: 'consistently outperforms other advanced time series foundation models' (average MSE reduction 7.57% vs Time-MoE)."],
 ["TimeDiT", "cao2024timedit",
  "Long-term ETT sets (zero-shot, horizons 96 to 720); CRPS-sum on Solar, Electricity, Traffic, Taxi, Exchange",
  "MSE, MAE; CRPS-sum",
  "Moirai (small, base, large), PatchTST, DLinear, iTransformer, TimesNet, Lag-Llama, Timer, TEMPO",
  "mixed", "better on all", "mixed", "Developers", "https://arxiv.org/abs/2409.02322", "Table 1, page 7; Table 2, page 7; text of Section 4.1, page 8",
  "Text: 'superior MSE and MAE compared to all baselines' on the long-term sets. Zero-shot CRPS-sum, TimeDiT vs Moirai-Large vs Timer: Solar 0.424 vs 1.042 vs 0.101; Electricity 0.030 vs 0.039 vs 0.301; Traffic 0.351 vs 0.111 vs 0.384; Taxi 0.392 vs 0.597 vs 0.788; Exchange 0.019 vs 0.011 vs 0.072. Best zero-shot value on 2 of 5 datasets (probabilistic: mixed). Point class from the text statement; cells not rechecked. Pretrained on the Chronos corpus."],
 ["UTSD", "ma2024utsd",
  "Cross-domain pretraining on a mixture of datasets and zero-shot transfer between ETT sets; probabilistic comparison on Electricity and Traffic",
  "MSE, MAE; quartile MSE and stability",
  "Moirai, UniTime, GPT4TS, TimeLLM, LLMTime, PatchTST, DLinear, TimesNet; CSDI, TimeGrad and Diffusion-TS for the probabilistic task",
  "better on most", "better on most", "not reported", "Developers", "https://arxiv.org/abs/2412.03068v1", "Tables 2 and 3, pages 8 and 9; Section 4.2",
  "Cross-domain: average MSE reduced by 14.2% vs Moirai, 20.1% vs UniTime, 27.6% vs GPT4TS (ETTm1 average MSE 0.361 vs 0.448 for Moirai). Zero-shot Table 3: UTSD lower MSE than TimeLLM in 5 of 7 transfers (ETTm1 to ETTm2 0.283 vs 0.268 and ETTh1 to ETTm2 0.301 vs 0.273 favor TimeLLM). No Chronos or TimesFM comparison. Probabilistic task: quartile MSE and stability against CSDI, TimeGrad and Diffusion-TS, no CRPS (class: not reported). Version 1 of the preprint; later versions carry another title."],
 ["Aurora", "wu2026aurora",
  "Zero-shot: TSFM-Bench (ETT, Weather and others), ProbTS, TimeMMD (multimodal); short-term EPF and TFB univariate",
  "MSE, MAE; CRPS, NMAE; MASE, msMAPE",
  "Sundial, Chronos, TimesFM, Moirai, Time-MoE, Timer, ROSE, VisionTS, TTM, Lag-Llama; PatchTST and iTransformer (supervised); CSDI, TSDiff, TimeGrad",
  "better on most", "better on most", "better on most", "Developers", "https://arxiv.org/abs/2509.22295", "Tables 2 and 3, page 9; Section 4.3 and Fig. 4",
  "TSFM-Bench ETT average MSE 0.331 (Aurora) vs 0.335 (Sundial), 0.415 (TimesFM), 0.442 (Chronos), 0.382 (Moirai). TSFM-Bench (Table 2): lowest MSE on 6 of 7 dataset averages (Electricity 0.178 vs 0.169 for Sundial lost), lowest MAE on 5 of 7. ProbTS CRPS (Table 3, page 9): best or tied on 5 of 6 dataset averages (ETT 0.231 vs 0.231 Sundial tie; Weather 0.070 vs 0.087; Electricity 0.085 vs 0.081 Sundial lost; Traffic 0.220 vs 0.269 Chronos; Exchange 0.044 vs 0.044 Chronos tie; ILI 0.147 vs 0.148 Sundial). Text: average MSE reduction of 15.1% vs Time-MoE and 22.9% vs ROSE; CRPS reduction of 21.5% vs CSDI and 38.3% vs Moirai; 'outperforms most-advanced Foundation Models such as Sundial and VisionTS in most evaluations' (short-term)."],
 ["UoMo", "chai2024uomo",
  "Nine mobile-traffic datasets from several cities; short-term, long-term, generation, zero-shot and few-shot tasks",
  "RMSE, MAE; JSD",
  "Lag-Llama, TimeGPT, PatchTST, UniST, Time-LLM, TEMPO, CSDI, ARIMA, HA, Open-Diff",
  "better on all", "better on all", "not reported", "Developers", "https://arxiv.org/abs/2410.15322", "Tables 1 to 4, pages 6 and 7; Sections 4.2 and 4.3",
  "Short-term: average RMSE improved by 17.80% and MAE by 27.85% across 7 datasets. Long-term: 'UoMo consistently achieves the best performance' (RMSE 18.93%, MAE 18.57%). Zero-shot on two unseen cities against Open-Diff, TimeGPT, Lag-Llama and UniST: 'UoMo still demonstrates the best performance'. Class taken from these statements; each table cell was not rechecked. Generation task reports JSD; no CRPS (probabilistic: not reported)."],
 ["KiT", "zhang2026kit",
  "Candlestick data of three markets at seven resolutions (1 minute to 1 day); test window 1 January to 10 April 2026",
  "RankIC and IC of return and of volatility",
  "Sundial, Chronos-Bolt, Chronos-2, TimesFM 2.5, TimesFM 3, Kronos, GARCH, TimeGrad, Diffusion-TS, TSFlow",
  "better on all", "better on all", "not reported", "Developers", "https://arxiv.org/abs/2609.34507", "Tables 1 and 2, page 7; Section 4.2, page 8",
  "Return: mean RankIC 0.0571 (KiT) vs 0.0521 (Kronos-base-FT), 0.0209 (Sundial), 0.0111 (TimesFM 3), 0.0054 (Chronos-2); KiT best at each of the 7 resolutions in Table 1. Volatility: mean RankIC 0.6600 vs 0.5281 (Sundial); text: 'leads at every resolution'. No CRPS or other probabilistic score (probabilistic: not reported)."],
 ["GenCast", "price2025gencast",
  "Global weather, 1,320 variable, lead-time and level combinations; test year 2019",
  "CRPS, ensemble-mean RMSE, rank histograms, extreme-event and cyclone skill",
  "ECMWF ensemble ENS (operational numerical weather prediction); GraphCast-Perturbed",
  "better on most", "better on most", "better on most", "Developers", "https://arxiv.org/abs/2312.15796", "Abstract, page 1; Section 5.1 and Fig. 3, page 6",
  "'greater skill than ENS on 97.4% of 1320 targets' (arXiv version; the Nature version cited in the manuscript states 97.2%, not fetched); better CRPS than GraphCast-Perturbed on 99.6% of targets (arXiv page 6). Nature abstract (Crossref record of the Nature article, DOI 10.1038/s41586-024-08252-9, abstract field): 'greater skill than ENS on 97.2% of 1,320 targets'; the Nature page itself needed a login and was not fetched. Ensemble-mean RMSE (arXiv, Section 5): 'as good or better than ENS's on 96% of targets' (point: better on most). No time series foundation model among the comparators."],
 ["Diffusion-LLM", "ghosh2026diffllm",
  "Six long-term sets: ETTh1, ETTh2, ETTm1, ETTm2, Weather, ECL; ultra-long horizons 1024 and 2048; few-shot",
  "MSE, MAE",
  "TimeLLM (main), GPT4TS, LDM4TS, PatchTST, DLinear, TimesNet",
  "worse", "worse", "not reported", "Developers", "https://arxiv.org/abs/2606.23391", "Table 1, page 7; Table 3, page 8",
  "Table 3 average MSE, Diffusion-LLM vs PatchTST: ETTh1 0.427 vs 0.413; ETTh2 0.387 vs 0.330; ETTm1 0.376 vs 0.351; ETTm2 0.334 vs 0.255; Weather 0.304 vs 0.225; ECL 0.200 vs 0.161 (PatchTST lower on all six, so 0 of 6 cells; DLinear lower on 5 of 6). No probabilistic score. Against TimeLLM: 'outperforms TimeLLM on 4/6 datasets in the ultra-long-term setting'. Caption of Table 3: 'competitive with general long forecasting methods'."],
 ["LEAF", "pei2025leaf",
  "Darts collection, Monash archive (14 collections), Informer ETT sets (horizons 96 and 192); zero-shot with pretrained LLaDA-base",
  "Scaled MAE (arithmetic and geometric mean); MAE",
  "TimesFM, LLMTime, PatchTST (zero-shot and supervised), N-BEATS, ARIMA, ETS, DeepAR",
  "mixed", "mixed", "not reported", "Developers", "https://aclanthology.org/2025.findings-emnlp.58/", "Tables 1 to 3, pages 5 to 7; Fig. 2, page 5",
  "Darts scaled MAE (arithmetic mean): LEAF 0.67, TimesFM 0.68, LLMTime 0.68, PatchTST 0.74, ARIMA 0.60 (supervised). Monash: LEAF 0.84, TimesFM 0.87, N-BEATS 0.80 (supervised), zero-shot PatchTST 2.49. Informer, MAE at h=96 and h=192: ETTh1 LEAF 0.41 and 0.61 vs zero-shot PatchTST 0.39 and 0.50; ETTh2 0.32 and 0.59 vs 0.37 and 0.59. Text: 'state-of-the-art or near state-of-the-art results among zero-shot approaches'. Point class: best zero-shot value on Darts and Monash aggregates and on 3 of the 7 Informer cells logged, so some cells but not more than half. One forecast per series, no probabilistic score (probabilistic: not reported)."],
]
# ---- classes from cell counts (evidence_counts_v3.py -> results_v3/evidence_counts.json) -----------------
import json

COUNTS = json.load(open(os.path.join(HERE, "results_v3", "evidence_counts.json"), encoding="utf-8"))
EXTRA = ["point_label", "prob_label", "point_cells", "point_best_or_tied", "point_ties", "prob_cells", "prob_best_or_tied",
         "prob_ties", "fm_point", "fm_prob", "count_basis"]
CAT = {"better on all": "Better on all", "better on most": "Better on most", "mixed": "Mixed", "worse": "Worse"}


def cls(b, n):
    return "better on all" if b == n else "better on most" if 2 * b > n else "mixed" if b > 0 else "worse"


def merge(*rs):
    keys = ("cells", "best_or_tied", "tie", "fm_cells", "fm_best_or_tied")
    return {k: sum(r[k] for r in rs) for k in keys}


def label(r):
    c = cls(r["best_or_tied"], r["cells"])
    tie = (f", {r['tie']} tie" + ("s" if r['tie'] > 1 else "")) if r["tie"] else ""
    return c, f"{CAT[c]} ({r['best_or_tied']}/{r['cells']}{tie})", r


def fm_text(r):
    return f"{r['fm_best_or_tied']}/{r['fm_cells']}" if r["fm_cells"] else "none"


C = COUNTS
spec = {  # model -> (point result dict or None, prob result dict or None, basis)
    "Sundial": (C["Sundial"]["point"], C["Sundial"]["prob"], "Sundial Base; 6 TSLib datasets x MSE and MAE, GIFT-Eval MASE, FEV MASE; GIFT-Eval CRPS and FEV WQL"),
    "TimeDiT": (C["TimeDiT"]["point"], C["TimeDiT"]["prob"], "ETTh1 and ETTh2 x MSE and MAE at the horizon average (horizon cells: 11 of 16); zero-shot CRPS-sum on 5 datasets"),
    "UTSD": (merge(C["UTSD"]["point_across_domain"], C["UTSD"]["point_zero_shot"]), None, "7 datasets x MSE and MAE across-domain (10/14; 12/14 against Moirai) plus 7 zero-shot transfers x MSE and MAE (10/14; no foundation model compared)"),
    "Aurora": (C["Aurora"]["point"], C["Aurora"]["prob"], "TSFM-Bench: 7 datasets x MSE and MAE; ProbTS: 6 datasets x CRPS and NMAE"),
    "UoMo": (C["UoMo"]["point"], None, "7 datasets x RMSE and MAE in the short-term and the long-term table"),
    "KiT": (C["KiT"]["point"], None, "7 resolutions x RankIC in the return table and in the volatility table"),
    "Diffusion-LLM": (C["Diffusion-LLM"]["point"], None, "6 datasets x MSE and MAE, Table 3 (against LDM4TS, GPT4TS, DLinear, PatchTST, TimesNet)"),
    "LEAF": (C["LEAF"]["point"], None, "Darts 8 datasets, Monash 14, Informer 8 cells; MAE; naive forecast excluded"),
}
rows_out = []
for r in ROWS:
    r = list(r)
    d = dict(zip(COLS, r))
    m = d["model"]
    out = {}
    if m == "GenCast":
        pc, pl = "better on most", "Better on most (96% of 1,320 targets)\u2020"
        qc, ql = "better on most", "Better on most (97.2% of 1,320 targets)\u2020"
        out = dict(point_cells="", point_best_or_tied="", point_ties="", prob_cells="", prob_best_or_tied="", prob_ties="",
                   fm_point="none", fm_prob="none", count_basis="paper's scorecard statements (ensemble-mean RMSE as good or better than ENS on 96% of targets; CRPS better on 97.2% of 1,320 targets in the Nature abstract); no table allows a count")
    else:
        pr, qr, basis = spec[m]
        pc, pl, _ = label(pr)
        if qr:
            qc, ql, _ = label(qr)
        else:
            qc, ql = "not reported", "Not reported"
        out = dict(point_cells=pr["cells"], point_best_or_tied=pr["best_or_tied"], point_ties=pr["tie"],
                   prob_cells=qr["cells"] if qr else "", prob_best_or_tied=qr["best_or_tied"] if qr else "",
                   prob_ties=qr["tie"] if qr else "", fm_point="", fm_prob=fm_text(qr) if qr else "none", count_basis=basis)
        if m == "UTSD":
            out["fm_point"] = fm_text(C["UTSD"]["point_across_domain"])
        else:
            out["fm_point"] = fm_text(pr)
    d["point_class"], d["prob_class"] = pc, qc
    d.update(out)
    d["point_label"], d["prob_label"] = pl.replace("\\u2020", "\u2020"), ql.replace("\\u2020", "\u2020")
    rows_out.append(d)

with open(os.path.join(HERE, "evidence_matrix_v3.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLS + EXTRA)
    w.writeheader()
    w.writerows(rows_out)
print(len(rows_out), "rows written")
for d in rows_out:
    print(d["model"], "|", d["point_label"], "|", d["prob_label"], "| fm", d["fm_point"], d["fm_prob"])
