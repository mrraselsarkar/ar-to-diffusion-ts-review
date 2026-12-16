"""Table 7 of the main text (appraisal of diffusion forecasting studies) from audit.csv.

Writes audit_table.tex next to this file and prints the counts quoted in
Section 6.2 of the main text. Y = present, P = partly present (see note), N = absent.
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = [("point", "Point"), ("crps", "CRPS"), ("crps_sum", "CRPS-sum"), ("joint", "Joint"),
         ("calib", "Calib."), ("direct", "Direct"), ("ar_fm", "AR FM"), ("prob_ar", "Prob.\\ AR"),
         ("naive", "Naive"), ("runtime", "Time"), ("steps", "Steps"), ("seeds", "Seeds"),
         ("leak", "Leak.")]
TYPES = ["Hybrid", "Full-window", "LM diffusion"]
TYPE_NAME = {"Hybrid": "Hybrid: autoregressive over time, diffusion or flow at each step (incl.\\ lead-time noise)",
             "Full-window": "Full-window diffusion or flow",
             "LM diffusion": "Language-model diffusion"}
MARK = {"Y": r"\checkmark", "P": r"(\checkmark)", "N": "--", "NA": ""}


NOTE_FIXES = [
    ('CRPS-sum only; steps', 'CRPS-sum as the sole score; steps'),
    ('marginal CRPS and MSE only in the supplement', 'marginal CRPS and MSE in the supplement alone'),
    ('compared only with diffusion models and ensembles', 'compared solely with diffusion models and ensembles'),
    ('PatchTST only in appendix point-metric tables; training time only', 'PatchTST in appendix point-metric tables alone; training time as the sole cost'),
    ('Point metrics only for forecasting', 'Point metrics for forecasting and no other metric'),
    ('Point metrics only, on the mean', 'Point metrics solely, on the mean'),
    ('std only in secondary tables', 'standard deviations confined to secondary tables'),
    ('Scored by rank correlation (IC) and backtests', 'Scored by rank correlation and backtests'),
    ('Point metrics only; std for own model only', 'Point metrics solely; standard deviations for the proposed model and for no other'),
    ('Compared only with diffusion models; QICE', 'Compared with diffusion models exclusively; QICE'),
    ('distribution-distance metrics only', 'distribution-distance metrics and nothing else'),
    ('CRPS only on the ProbTS datasets', 'CRPS on the ProbTS datasets exclusively'),
    ('Diffusion used only as a training regularizer', 'Diffusion used solely as a training regularizer'),
    ('Horizon-averaged MSE and MAE only', 'Horizon-averaged MSE and MAE and no other metric'),
]


def fix_note(s):
    for o, n in NOTE_FIXES:
        s = s.replace(o, n)
    return s


def main():
    with open(os.path.join(HERE, "audit.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        missing = [k for k, _ in ITEMS if r[k] not in MARK]
        assert not missing, (r["model"], missing)
    n = len(rows)
    cols = "@{}>{\\raggedright\\arraybackslash}p{2.1cm} c >{\\raggedright\\arraybackslash}p{5.6cm} " + \
           ">{\\centering\\arraybackslash}p{0.48cm}" * len(ITEMS) + " >{\\raggedright\\arraybackslash}p{7.3cm}@{}"
    head = ("Study & Year & Data & " + " & ".join(r"\rotatebox{90}{" + h + "}" for _, h in ITEMS)
            + r" & Note \\")
    L = [r"\begin{landscape}", r"\setlength{\LTcapwidth}{\textwidth}", r"\fontsize{7}{8.2}\selectfont", r"\setlength{\tabcolsep}{2.5pt}",
         r"\renewcommand{\arraystretch}{1.0}",
         r"\begin{longtable}{" + cols + "}",
         r"\caption{\textbf{Appraisal of " + str(n) + r" diffusion and flow forecasting studies.} "
         r"\checkmark: reported in the paper or its appendix. "
         r"(\checkmark): partly reported, see the note. --: not found. "
         r"Point: a point-error metric such as the MSE or MAE. CRPS: the CRPS of individual series or steps. "
         r"CRPS-sum: the CRPS of the sum over variables. Joint: a proper score for the joint forecast, such as "
         r"the energy or variogram score. Calib.: the prediction interval coverage probability (PICP) or quantile interval coverage error (QICE), a probability integral transform (PIT) or rank histogram or a "
         r"spread--skill ratio. Direct: PatchTST, DLinear, NLinear or RLinear among the baselines. AR FM: a "
         r"pretrained autoregressive (AR) foundation model among the baselines. Prob.\ AR: a probabilistic AR baseline such as "
         r"DeepAR or TimeGrad. Naive: a naive, seasonal naive or climatological forecast. Time: wall-clock "
         r"training or sampling time. Steps: the number of sampling steps. Seeds: results over several training "
         r"runs. Leak.: for studies that pretrain a model or build on a pretrained one, whether the overlap "
         r"between pretraining and test data is addressed (blank otherwise). "
         r"Dataset abbreviations: ETT: electricity transformer temperature data\cite{zhou2021informer}; "
         r"ECL: electricity consumption of 321 clients\cite{zhou2021informer}; "
         r"ILI: weekly influenza-like illness counts\cite{wu2021autoformer}; "
         r"PEMS08: traffic flow from the California PeMS sensors; "
         r"NorPool: hourly energy production in European countries\cite{shen2023timediff}; "
         r"Caiso: hourly electricity load in California\cite{shen2023timediff}; "
         r"ERA5: a global atmospheric reanalysis; EPF: electricity price forecasting data; "
         r"TFB: a benchmark of forecasting methods\cite{qiu2024tfb}; "
         r"FEV: the forecast evaluation leaderboard of the Chronos study\cite{ansari2024chronos}, "
         r"a relative of fev-bench\cite{shchur2026fevbench}. "
         r"Appendix~\ref{snote:audit} describes the protocol.}",
         r"\label{tab:audit}\\",
         r"\toprule", head, r"\midrule", r"\endfirsthead",
         r"\multicolumn{" + str(len(ITEMS) + 4) + r"}{@{}l}{\textit{Table~\ref{tab:audit} continued}}\\",
         r"\toprule", head, r"\midrule", r"\endhead",
         r"\bottomrule", r"\endfoot"]
    for t in TYPES:
        sel = sorted((r for r in rows if r["type"] == t), key=lambda r: (r["year"], r["model"]))
        L.append(r"\multicolumn{" + str(len(ITEMS) + 4) + r"}{@{}l}{\textit{" + TYPE_NAME[t] + r"}}\\")
        for r in sel:
            cells = [f"{r['model']}\\cite{{{r['key']}}}", r["year"], r["data"]]
            cells += [MARK[r[k]] for k, _ in ITEMS]
            cells.append(fix_note(r["note"]))
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace")
    tot = [str(sum(r[k] == "Y" for r in rows)) for k, _ in ITEMS]
    L += [r"\midrule",
          r"\multicolumn{3}{@{}l}{Studies with the item (of " + str(n) + r"; Leak.: of " + str(sum(r["leak"] != "NA" for r in rows)) + r")} & " + " & ".join(tot) + r" & \\",
          r"\end{longtable}", r"\end{landscape}"]
    with open(os.path.join(HERE, "audit_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    # counts quoted in the text
    print(f"studies: {n}")
    for k, h in ITEMS:
        y = [r["model"] for r in rows if r[k] == "Y"]
        p = [r["model"] for r in rows if r[k] == "P"]
        print(f"{h:10s} Y={len(y):2d} P={len(p)}  {', '.join(y)}" + (f"  | partial: {', '.join(p)}" if p else ""))
    prob = [r["model"] for r in rows if "Y" in (r["crps"], r["crps_sum"])]
    print(f"any CRPS or CRPS-sum: {len(prob)}")
    pts_only = [r["model"] for r in rows if r["crps"] == r["crps_sum"] == r["joint"] == r["calib"] == "N"]
    print(f"no probabilistic score or calibration at all: {len(pts_only)}: {', '.join(pts_only)}")
    # PatchTST and DLinear appeared in 2023, so only later studies could include them
    since24 = [r for r in rows if int(r["year"]) >= 2024]
    print(f"direct baseline among studies from 2024 on: "
          f"{sum(r['direct'] == 'Y' for r in since24)}/{len(since24)}")
    print(f"AR FM baseline among studies from 2024 on: "
          f"{sum(r['ar_fm'] == 'Y' for r in since24)}/{len(since24)}")


if __name__ == "__main__":
    main()
