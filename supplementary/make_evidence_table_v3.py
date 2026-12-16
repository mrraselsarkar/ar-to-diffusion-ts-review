"""Evidence matrix of Section 6.1 (Table 7): writes evidence_table.tex from evidence_matrix_v3.csv.

Only booktabs, tabularx and array commands are used, so the table compiles in both document classes.
CPU only: text formatting of nine rows, no numerical work.  Run:  python make_evidence_table_v3.py
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = {"better on all", "better on most", "mixed", "worse"}
PROB_CLASSES = CLASSES | {"not reported"}


# Shortened display text for the table; the full strings stay in evidence_matrix_v3.csv (benchmark, metrics, comparators).
SHORT = {
    "Sundial": ("TSLib long-term sets; GIFT-Eval; FEV", "MSE, MAE, MASE, CRPS, WQL",
                "Time-MoE, Timer-XL, Moirai, Chronos, TimesFM, PatchTST, iTransformer"),
    "TimeDiT": ("Long-term ETT sets; CRPS-sum on five datasets", "MSE, MAE, CRPS-sum",
                "Moirai, PatchTST, DLinear, iTransformer, TimesNet, Lag-Llama, Timer, TEMPO"),
    "UTSD": ("Cross-domain mixture; zero-shot ETT transfer; probabilistic on Electricity and Traffic", "MSE, MAE, quartile MSE",
             "Moirai, UniTime, GPT4TS, TimeLLM, PatchTST, DLinear; CSDI, TimeGrad, Diffusion-TS (probabilistic)"),
    "Aurora": ("TSFM-Bench; ProbTS; TimeMMD; short-term EPF and TFB", "MSE, MAE, CRPS, NMAE, MASE",
               "Sundial, Chronos, TimesFM, Moirai, Time-MoE, Timer, Lag-Llama; CSDI, TSDiff, TimeGrad"),
    "UoMo": ("Nine mobile-traffic datasets; short-term, long-term, zero-shot and few-shot tasks", "RMSE, MAE, JSD",
             "Lag-Llama, TimeGPT, PatchTST, UniST, Time-LLM, TEMPO, CSDI"),
    "KiT": ("Candlestick data of three markets at seven resolutions; test window to 10 April 2026", "RankIC of return and volatility",
            "Sundial, Chronos-Bolt, Chronos-2, TimesFM 2.5 and 3, Kronos, GARCH, Diffusion-TS"),
    "GenCast": ("Global weather; 1,320 variable and lead-time combinations; test year 2019", "CRPS, RMSE, rank histograms, cyclone skill",
                "ECMWF ensemble (ENS); GraphCast-Perturbed"),
    "Diffusion-LLM": ("Six long-term sets; ultra-long horizons; few-shot", "MSE, MAE",
                      "TimeLLM, GPT4TS, LDM4TS, PatchTST, DLinear, TimesNet"),
    "LEAF": ("Darts, Monash and Informer ETT collections; zero-shot", "Scaled MAE, MAE",
             "TimesFM, LLMTime, PatchTST, N-BEATS, ARIMA, ETS, DeepAR"),
}


def esc(s):
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def main():
    with open(os.path.join(HERE, "evidence_matrix_v3.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert r["point_class"] in CLASSES and r["prob_class"] in PROB_CLASSES, r["model"]
        assert r["source_url"] and r["location"] and r["quote_or_numbers"], r["model"]
        assert r["run_by"].lower().startswith("developer"), "the caption states that every comparison was developer-run"
    n = len(rows)
    ragged = r">{\raggedright\arraybackslash}"
    cols = ("@{}" + ragged + "p{1.7cm} " + ragged + "X " + ragged + "p{1.85cm} " + ragged + "X "
            + ragged + "p{1.8cm} " + ragged + "p{1.8cm} " + ragged + "p{1.35cm}@{}")
    note = (r"Note: Each row gives the comparison in the paper that introduced the model, read from its own tables. "
            r"A cell is a dataset and metric at the headline level. "
            r"The count gives the cells with the best value or a tie for best against the comparators listed, out of all cells. "
            r"Better on all means the best value in every cell and better on most in more than half of them. Mixed means in some but half or fewer, and worse means in none. "
            r"Not reported means that no proper probabilistic score such as the CRPS was given. "
            r"The last column gives the same count against pretrained direct or autoregressive foundation models among the comparators, "
            r"as point and probabilistic counts, and none where no such model was compared. "
            r"For UTSD, the zero-shot transfer cells are excluded from the last column. "
            r"\textsuperscript{\dag}Rests on the percentage of targets stated by the authors, because no table allows a count. "
            r"All comparisons were run by the developers of each model and none by an independent benchmark. "
            r"MSE: mean squared error; MAE: mean absolute error; CRPS: continuous ranked probability score; MASE: mean absolute scaled error; "
            r"WQL: weighted quantile loss; RMSE: root mean squared error; JSD: Jensen--Shannon divergence; "
            r"RankIC: rank correlation between forecast and outcome; ETT: electricity transformer data; ECL: electricity consumption load.")
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.08}", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{\textbf{Headline comparisons reported for diffusion and flow models pretrained on many datasets or built for one domain.} "
         r"Each class carries the count of cells won. "
         r"The last column counts comparisons against pretrained foundation models.}",
         r"\label{tab:evidence}",
         r"\begin{tabularx}{\textwidth}{" + cols + "}",
         r"\toprule",
         r"Model & Benchmark & Metrics & Strongest comparators reported & Point result & Probabilistic result & Foundation models compared \\",
         r"\midrule"]
    for r in rows:
        if r["fm_point"] == "none" and r["fm_prob"] == "none":
            fm = "None"
        else:
            parts = []
            if r["fm_point"] and r["fm_point"] != "none":
                parts.append("point " + r["fm_point"])
            if r["fm_prob"] and r["fm_prob"] != "none":
                parts.append("prob. " + r["fm_prob"])
            fm = "; ".join(parts)
        pl = esc(r["point_label"]).replace("\u2020", r"\textsuperscript{\dag}")
        ql = esc(r["prob_label"]).replace("\u2020", r"\textsuperscript{\dag}")
        L.append(" & ".join([f"{esc(r['model'])}\\\\\\cite{{{r['key']}}}", esc(SHORT[r["model"]][0]), esc(SHORT[r["model"]][1]),
                             esc(SHORT[r["model"]][2]), pl, ql, fm]) + r" \\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\par\vspace{2pt}", r"{\scriptsize\raggedright " + note + r"\par}", r"\end{table}"]
    with open(os.path.join(HERE, "evidence_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    counts = {c: (sum(r["point_class"] == c for r in rows), sum(r["prob_class"] == c for r in rows)) for c in sorted(PROB_CLASSES)}
    print(n, "rows", counts)


if __name__ == "__main__":
    main()
