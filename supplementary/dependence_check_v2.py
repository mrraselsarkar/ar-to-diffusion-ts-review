"""Synthetic check of the dependence measure rho_model - rho_obs (R3.12).

Definitions follow the companion study's sections/framework.tex (Eqs. rhomodel, rhoobs, pit):
  rho_model: mean over windows and steps h of the Spearman correlation between steps h and h+1 across the S sample
             paths of a window;
  rho_obs:   mean over h of the Spearman correlation between the randomized PIT values of steps h and h+1 across
             the N windows, with u = (#{paths < y} + V) / (S + 1), V ~ U(0,1).
Setup: H = 24, S = 100 paths, N in {150, 300} windows, 1,000 replications per cell. Truth in window w: level mu_w
plus a stationary unit-variance Gaussian AR(1) error with coefficient phi_true. The forecast is centred on mu_w
and has an AR(1) copula with phi_model. Scenarios: (a) calibrated; (b) marginal scale 0.5 and 0.25 of the true
spread; (c) shared level error b_w ~ N(0, s_b^2), s_b in {0.5, 1}, added to the truth at every step and absent from
the forecast; (d) wrong copula, phi_model = phi_true - 0.2 and - 0.4 with calibrated marginals.
Device use: all simulation and ranking run on the CUDA GPU in float32 (ranks and correlations are exact enough for
24 x 100 values); only the JSON and LaTeX output stay on the CPU.
Run: python dependence_check_v2.py  (writes results_v2/dependence_check.json, dependence_check_table.tex)
"""
import json
import os
import time

import torch

from gpu_v2 import DEVICE, env_info

T0 = time.time()
SEED = 20262
H, S, REPS, CHUNK = 24, 100, 1000, 50
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v2")
os.makedirs(OUT, exist_ok=True)
G = torch.Generator(device=DEVICE)
G.manual_seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def ar1(shape_prefix, phi):
    """Stationary unit-variance Gaussian AR(1) along the last dimension (length H)."""
    z = torch.randn(*shape_prefix, H, device=DEVICE, generator=G)
    e = torch.empty_like(z)
    e[..., 0] = z[..., 0]
    c = (1 - phi ** 2) ** 0.5
    for h in range(1, H):
        e[..., h] = phi * e[..., h - 1] + c * z[..., h]
    return e


def rank(x, dim):
    return torch.argsort(torch.argsort(x, dim=dim), dim=dim).float()


def adj_corr(r, dim_h):
    """Pearson correlation of adjacent steps of rank tensors along the dimension that holds the sample (last)."""
    r = r - r.mean(-1, keepdim=True)
    a, b = r[..., :-1, :], r[..., 1:, :]
    return (a * b).sum(-1) / ((a * a).sum(-1).sqrt() * (b * b).sum(-1).sqrt())


def one_chunk(n_rep, N, phi_t, phi_m, scale, s_b):
    mu = 3 * torch.randn(n_rep, N, 1, device=DEVICE, generator=G)
    truth = mu + ar1((n_rep, N), phi_t)                                       # (R, N, H)
    if s_b > 0:
        truth = truth + s_b * torch.randn(n_rep, N, 1, device=DEVICE, generator=G)
    paths = mu.unsqueeze(2) + scale * ar1((n_rep, N, S), phi_m)               # (R, N, S, H)
    # rho_model: rank over the S paths for each step, correlate adjacent steps
    rp = rank(paths.permute(0, 1, 3, 2), -1)                                   # (R, N, H, S)
    rho_model = adj_corr(rp, None).mean((-1, -2))                              # mean over h and windows
    # randomized PIT
    cnt = (paths < truth.unsqueeze(2)).sum(2).float()                          # (R, N, H)
    u = (cnt + torch.rand(cnt.shape, device=DEVICE, generator=G)) / (S + 1)
    ru = rank(u.permute(0, 2, 1), -1)                                          # (R, H, N): rank across windows
    rho_obs = adj_corr(ru, None).mean(-1)
    return rho_model, rho_obs


def cell(N, phi_t, phi_m, scale, s_b):
    rm, ro = [], []
    for _ in range(REPS // CHUNK):
        a, b = one_chunk(CHUNK, N, phi_t, phi_m, scale, s_b)
        rm.append(a)
        ro.append(b)
    rm, ro = torch.cat(rm), torch.cat(ro)
    d = rm - ro
    q = torch.quantile(d, torch.tensor([0.025, 0.975], device=DEVICE))
    return {"N": N, "phi_true": phi_t, "phi_model": phi_m, "scale": scale, "level_sd": s_b, "reps": REPS,
            "rho_model_mean": float(rm.mean()), "rho_obs_mean": float(ro.mean()),
            "diff_mean": float(d.mean()), "diff_q025": float(q[0]), "diff_q975": float(q[1]),
            "diff_sd": float(d.std()), "rho_obs_sd": float(ro.std()), "rho_model_sd": float(rm.std())}


SCEN = [("Calibrated", lambda p: (p, 1.0, 0.0)),
        ("Spread 0.5 of true", lambda p: (p, 0.5, 0.0)),
        ("Spread 0.25 of true", lambda p: (p, 0.25, 0.0)),
        ("Level error sd 0.5", lambda p: (p, 1.0, 0.5)),
        ("Level error sd 1", lambda p: (p, 1.0, 1.0)),
        ("Copula phi - 0.2", lambda p: (p - 0.2, 1.0, 0.0)),
        ("Copula phi - 0.4", lambda p: (p - 0.4, 1.0, 0.0))]
PHIS = [0.3, 0.6, 0.9]

if __name__ == "__main__":
    print("device", torch.cuda.get_device_name(), "param check tensor device:", torch.zeros(1, device=DEVICE).device)
    cells = []
    for N in (150, 300):
        for name, f in SCEN:
            for p in PHIS:
                pm, sc, sb = f(p)
                c = cell(N, p, pm, sc, sb)
                c["scenario"] = name
                cells.append(c)
                print(f"N={N} {name:22s} phi={p}: diff {c['diff_mean']:+.4f} [{c['diff_q025']:+.4f}, {c['diff_q975']:+.4f}] "
                      f"rho_obs {c['rho_obs_mean']:.3f} sd {c['rho_obs_sd']:.4f}", flush=True)
    res = {"setup": {"H": H, "S": S, "reps": REPS, "seed": SEED, "windows": [150, 300],
                     "pit": "randomized, (count + V)/(S+1)", "wrong_copula": "phi_model = phi_true - delta"},
           "cells": cells, "environment": env_info(T0)}
    with open(os.path.join(OUT, "dependence_check.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)

    def get(N, name, p):
        return next(c for c in cells if c["N"] == N and c["scenario"] == name and c["phi_true"] == p)

    def fmt(c):
        return f"{c['diff_mean']:+.3f} ({c['diff_q025']:+.3f}, {c['diff_q975']:+.3f})".replace("-", "$-$").replace("+", "$+$")
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.1}",
         r"\caption{\textbf{Synthetic check of the dependence measure.} Mean of $\rho_{\mathrm{model}} - \rho_{\mathrm{obs}}$ with its 2.5\% and 97.5\% quantiles over 1{,}000 replications. Each window had 24 steps and 100 sample paths. The truth was a level per window plus a Gaussian AR(1) error with coefficient $\phi$, and the forecast paths had an AR(1) copula with the same coefficient unless stated. Spread: scale of the forecast marginals relative to the true spread. Level error: a shared shift of the truth in each window with the stated standard deviation, absent from the forecast. Copula: forecast coefficient lower than $\phi$ by the stated amount. SD: standard deviation. The last two rows give the standard deviation of $\rho_{\mathrm{obs}}$ under the calibrated forecast.}",
         r"\label{tab:depcheck}", r"\begin{tabular}{@{}l c c c@{}}", r"\toprule",
         r"Forecast (300 windows) & $\phi$ = 0.3 & $\phi$ = 0.6 & $\phi$ = 0.9 \\", r"\midrule"]
    SHOW = {"Level error sd 0.5": "Level error SD 0.5", "Level error sd 1": "Level error SD 1",
            "Copula phi - 0.2": r"Copula $\phi - 0.2$", "Copula phi - 0.4": r"Copula $\phi - 0.4$"}
    for name, _ in SCEN:
        L.append(SHOW.get(name, name) + " & " + " & ".join(fmt(get(300, name, p)) for p in PHIS) + r" \\")
    L.append(r"\midrule")
    L.append("Calibrated, 150 windows & " + " & ".join(fmt(get(150, "Calibrated", p)) for p in PHIS) + r" \\")
    for N in (150, 300):
        L.append(f"SD of $\\rho_{{\\mathrm{{obs}}}}$, {N} windows & " +
                 " & ".join(f"{get(N, 'Calibrated', p)['rho_obs_sd']:.3f}" for p in PHIS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(HERE, "dependence_check_table.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(env_info(T0))
