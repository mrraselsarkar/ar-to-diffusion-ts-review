"""Agreement between the audit (audit.csv) and a second coding of eight studies (audit_second_coder.csv).

Sampling of the eight studies: numpy.random.default_rng(2026).choice(28, 8, replace=False) over the row order of
audit.csv reproduces the eight studies of audit_second_coder.csv exactly (checked by `draw_second_coder_sample`).

The statistics (percent agreement, Cohen's kappa overall and per item, 95% percentile intervals from a cluster
bootstrap over the eight studies on the GPU, the disagreement log, the sign test and the sensitivity of the
counts) are computed by audit_reliability_v2.py into results_v2/. This script (CPU: file input and output only)
turns them into the agreement table of Section 6.2 and the tables of Appendix A:

    audit_agreement_table.tex     per-item agreement and kappa with intervals
    audit_disagreement_table.tex  the nine disagreements
    audit_sensitivity_table.tex   counts under the first and the second coding
    audit_strict_table.tex        checklist items as coded and under the checklist wording

Run:  python audit_reliability_v2.py && python audit_trend_v2.py && python audit_agreement.py
"""

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_v2")


def words(n):
    """Numbers below 10 as words, as the paper's style asks."""
    return ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][n] if 0 <= n < 10 else str(n)


def times(n):
    return {1: "once", 2: "twice"}.get(n, f"{words(n)} times")
NAMES = {"point": "Point metric", "crps": "CRPS", "crps_sum": "CRPS-sum", "joint": "Joint score",
         "calib": "Calibration", "direct": "Direct baseline", "ar_fm": "Autoregressive foundation model",
         "prob_ar": "Probabilistic autoregressive baseline", "naive": "Naive baseline", "runtime": "Wall-clock time",
         "steps": "Sampling steps", "seeds": "Seeds", "leak": "Leakage"}


def draw_second_coder_sample(models, seed=2026, k=8):
    """The draw of the double-coded studies: row order of audit.csv, default_rng(seed), no replacement."""
    idx = np.random.default_rng(seed).choice(len(models), k, replace=False)
    return [models[i] for i in idx]


def write(name, lines):
    with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    first = pd.read_csv(os.path.join(HERE, "audit.csv"), keep_default_na=False)
    second = pd.read_csv(os.path.join(HERE, "audit_second_coder.csv"), keep_default_na=False)
    drawn = draw_second_coder_sample(list(first["model"]))
    assert set(drawn) == set(second["model"]), (drawn, list(second["model"]))
    rel = json.load(open(os.path.join(RES, "reliability.json"), encoding="utf-8"))
    dr = json.load(open(os.path.join(RES, "direction.json"), encoding="utf-8"))
    tr = json.load(open(os.path.join(RES, "trend.json"), encoding="utf-8"))
    bt = rel["bootstrap"]
    f1 = lambda x: f"{x:.1f}"     # noqa: E731
    f2 = lambda x: f"{x:.2f}"     # noqa: E731

    # ---- agreement per item (main text, Section 6.2) ------------------------------------------------------------
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.1}",
         r"\caption{\textbf{Agreement between two codings of the appraisal.} Eight studies drawn "
         r"at random were coded a second time without access to the first coding. Both codings were assisted by "
         r"a large language model. Agreement is the share of items with the same code (reported, partly reported "
         r"or not found); inapplicable items are excluded. Cohen's $\kappa$ is given where both codings "
         r"vary within the item. The intervals are 95\% percentile intervals from "
         + f"{bt['B']:,}".replace(",", r"{,}") + r" resamples of the eight studies.}",
         r"\label{tab:agree}",
         r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
         r"Item & Items compared & Agreement (\%) & Cohen's $\kappa$ \\", r"\midrule"]
    for r in rel["per_item"]:
        k = "--" if r["kappa"] is None or r["kappa"] != r["kappa"] else f2(r["kappa"])
        L.append(f"{NAMES[r['item']]} & {r['n']} & {int(r['agreement_pct'] + 0.5)} & {k} \\\\")
    L += [r"\midrule",
          f"All items & {rel['n_items_compared']} & {f1(bt['agreement_pct'])} [{f1(bt['agreement_ci95_pct'][0])}, "
          f"{f1(bt['agreement_ci95_pct'][1])}] & {f2(bt['kappa'])} [{f2(bt['kappa_ci95'][0])}, "
          f"{f2(bt['kappa_ci95'][1])}] \\\\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("audit_agreement_table.tex", L)

    # ---- disagreement log (Appendix A) ---------------------------------------------------------------
    dis = pd.read_csv(os.path.join(RES, "disagreements.csv"))
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.1}",
         r"\caption{\textbf{Disagreements between the two codings.} Y: reported. P: partly reported. N: not "
         r"found. The first coding was the more generous in "
         f"{words(rel['disagreements_first_more_generous'])} of the {words(rel['disagreements'])} cases (exact "
         f"two-sided sign test, $p$ = {rel['sign_test_two_sided_exact_p']:.3f}). Over all "
         f"{rel['n_items_compared']} comparable items of the {words(len(rel['studies_double_coded']))} studies (not "
         f"the {words(rel['disagreements'])} rows listed here), the second coding used P "
         f"{times(rel['P_codes_used']['second'])} and the first coding {times(rel['P_codes_used']['first'])}. "
         f"The first coding was the more generous in {words(dr['studies_first_more_generous'])} of the "
         f"{words(dr['studies_with_disagreement'])} studies with a disagreement (exact two-sided sign test over "
         f"studies, $p$ = {dr['study_level_sign_test_exact_two_sided_p']:.2f}). "
         r"Locations of the evidence in the papers were not recorded for the second coding.}",
         r"\label{stab:auditdisagree}",
         r"\begin{tabular}{@{}l l c c l@{}}", r"\toprule",
         r"Study & Item & First & Second & More generous \\", r"\midrule"]
    for _, r in dis.iterrows():
        L.append(f"{r['study']} & {NAMES[r['item']]} & {r['first_code']} & {r['second_code']} & "
                 f"{r['more_generous']} coding \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("audit_disagreement_table.tex", L)

    # ---- Table B4: sensitivity of the counts ------------------------------------------------------
    sens = pd.read_csv(os.path.join(RES, "sensitivity.csv"))
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.1}",
         r"\caption{\textbf{Sensitivity of the appraisal counts to the second coding.} Counts of "
         r"studies out of 28 under the first coding, and under the first coding with the eight double-coded "
         r"studies replaced by their second coding. Partly reported items were counted as not reported (P not "
         r"counted) or as reported (P counted). The studies with no probabilistic score or calibration measure "
         r"are fewer when partly reported items count as reported. AR: autoregressive.}",
         r"\label{stab:auditsens}",
         r"\begin{tabular}{@{}l rr rr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{First coding} & \multicolumn{2}{c}{Eight replaced} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Count & P not counted & P counted & P not counted & P counted \\", r"\midrule"]
    for _, r in sens.iterrows():
        if r["key"] == "leakage_applicable":
            continue
        lab = r["count"]
        if r["key"] == "leakage_addressed":
            lab = r"Leakage addressed (of 11)"
        L.append(f"{lab} & {r['first_Y']} & {r['first_Y_plus_P']} & {r['second_Y']} & {r['second_Y_plus_P']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("audit_sensitivity_table.tex", L)

    # ---- Table B5: coded versus strict --------------------------------------------------------------
    rows = {r["item"]: r for r in tr["checklist_rows"]}
    s6 = tr["strict_C6"]

    def met(c):
        r = rows[c]
        s = f"{r['coded_met']}"
        if r["coded_partly"]:
            s += f" ({r['coded_partly']})"
        return s + (f" of {r['applicable']}" if c == "C9" else "")
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.1}",
         r"\caption{\textbf{Checklist items as coded and under the checklist wording.} "
         r"Counts are studies that met the item (partly met in parentheses). The strict "
         r"count follows the wording of the checklist where the coding file allows it; otherwise the item would need "
         r"recoding from the papers. AR: autoregressive. FM: foundation model.}",
         r"\label{stab:auditstrict}",
         r"\begin{tabularx}{\textwidth}{@{}l >{\raggedright\arraybackslash}p{4.6cm} r >{\raggedright\arraybackslash}X@{}}",
         r"\toprule", r"Item & Coded as & Met as coded & Strict reading \\", r"\midrule",
         rf"C1 & CRPS or quantile loss of individual series; estimator and sample count not coded & {met('C1')} & "
         r"Not recoded; at most the coded count, because the estimator and the number of samples are not in the data \\",
         rf"C2 & Proper score of the joint forecast & {met('C2')} & {met('C2')}; stays 0 under any stricter reading \\",
         rf"C3 & Any interval coverage (PICP or QICE), a PIT or rank histogram or a spread--skill ratio & {met('C3')} & "
         r"Not recoded; at most the coded count, because the number of levels is not in the data \\",
         rf"C4 & Naive, seasonal naive or climatological forecast & {met('C4')} & At most {met('C4')}; whether the forecast was probabilistic was not coded \\",
         rf"C5 & PatchTST, DLinear, NLinear or RLinear & {met('C5')} & "
         r"Not recoded; at most the coded count, because NLinear and RLinear are not separated from PatchTST and DLinear \\",
         rf"C6 & Any probabilistic AR baseline such as DeepAR or TimeGrad & {met('C6')} & "
         rf"{s6['met']}: a pretrained AR FM for the {s6['from_2024']['n']} studies from 2024 "
         rf"({s6['from_2024']['ar_fm_Y']} met) and a probabilistic AR baseline for the {s6['from_2023_or_earlier']['n']} "
         rf"earlier ones ({s6['from_2023_or_earlier']['prob_ar_Y']} met) \\",
         rf"C7 & Any spread over several seeds & {met('C7')} & "
         r"Not recoded; at most the coded count, because intervals for differences between models are not in the data \\",
         rf"C8 & Sampling steps and wall-clock time both reported & {met('C8')} & "
         r"Not recoded; at most the coded count, because the number of samples and of sequential calls are not in the data \\",
         rf"C9 & Overlap of pretraining and test data addressed, 11 studies & {met('C9')} & "
         r"At most {0}; testing was not separated from stating that data were excluded \\".format(met('C9')),
         r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    write("audit_strict_table.tex", L)
    print("drawn:", drawn)
    print("wrote 4 tables")


if __name__ == "__main__":
    main()
