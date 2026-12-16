"""Write figures/primer.tex: a schematic of how autoregressive and diffusion
forecasters are trained and how they generate a forecast.

The curves are illustrative (a noisy sine with fixed seeds), not model output.

Layout: the picture is drawn at the final text width (natural width about 15.9 cm, below the
16.0 cm text width, so no scaling is needed), all text is black scriptsize (8 pt at the 11 pt document size,
Computer Modern like the body text) and holds no sentences; the explanations are in the caption.
Run from any folder:  python make_primer.py
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "primer.tex")

# ---------------------------------------------------------------- data
NH, H = 14, 8                       # history and horizon lengths in the sketches
N = NH + H
idx = np.arange(N)
base = 0.36 * np.sin(2 * np.pi * idx / 8.0 + 0.3) + 0.012 * idx - 0.08
true = base + 0.03 * np.random.default_rng(7).standard_normal(N)
hist, fut = true[:NH], true[NH:]


def sample_path(seed, scale=0.07):
    r = np.random.default_rng(seed)
    return base[NH:] + np.cumsum(r.normal(0, scale, H)) + r.normal(0, 0.02, H)


def noise(seed):
    return np.clip(0.36 * np.random.default_rng(seed).standard_normal(H), -0.62, 0.62)


ar_paths = [sample_path(s) for s in (11, 12, 13)]
df_paths = [sample_path(s) for s in (21, 22, 23)]
eps, eps_train = noise(31), noise(32)

# ---------------------------------------------------------------- geometry (cm)
W, HT, DX, PAD = 1.95, 1.25, 0.083, 0.1      # panel width and height, step spacing, left padding
ORIG = PAD + (NH - 0.5) * DX                 # forecast origin inside a panel


def px(x0, j):
    return x0 + PAD + j * DX


def py(y0, v):
    return y0 + 0.62 + 0.85 * float(np.clip(v, -0.68, 0.68))


def c(x, y):
    return f"({x:.3f},{y:.3f})"


def line(pts, style):
    return rf"\draw[{style}] " + " -- ".join(c(x, y) for x, y in pts) + ";"


def dots(pts, color, r=0.026):
    return "\n".join(rf"\fill[{color}] {c(x, y)} circle ({r});" for x, y in pts)


def frame(x0, y0):
    return "\n".join([
        rf"\draw[black!22, fill=white, rounded corners=1pt] {c(x0, y0)} rectangle {c(x0 + W, y0 + HT)};",
        rf"\draw[black!40, densely dotted] {c(x0 + ORIG, y0 + 0.05)} -- {c(x0 + ORIG, y0 + HT - 0.05)};",
    ])


def history(x0, y0):
    pts = [(px(x0, j), py(y0, v)) for j, v in enumerate(hist)]
    return line(pts, "black!80, line width=0.7pt")


def window(x0, y0, vals, style, dotcolor, upto=None):
    """Future values joined to the last history point."""
    vals = vals if upto is None else vals[:upto]
    pts = [(px(x0, NH - 1), py(y0, hist[-1]))] + [(px(x0, NH + j), py(y0, v)) for j, v in enumerate(vals)]
    return line(pts, style) + "\n" + dots(pts[1:], dotcolor)


def band(x0, y0, xa, xb, color):
    return rf"\fill[{color}] {c(xa, y0 + 0.03)} rectangle {c(xb, y0 + HT - 0.03)};"


def bell(x0, y0, j, mean, sd=0.09, width=0.3):
    u = np.linspace(-3 * sd, 3 * sd, 31)
    xs = px(x0, j) + width * np.exp(-u ** 2 / (2 * sd ** 2))
    pts = [(px(x0, j), py(y0, mean + u[0]))] + [(x, py(y0, mean + v)) for x, v in zip(xs, u)] + \
          [(px(x0, j), py(y0, mean + u[-1]))]
    return rf"\filldraw[tAR!60, fill=tAR!18, line width=0.4pt] " + " -- ".join(c(x, y) for x, y in pts) + " -- cycle;"


def label(x, y, text, anchor="south"):
    return rf"\node[lab, anchor={anchor}] at {c(x, y)} {{{text}}};"


def arrow(xa, xb, y, above="", below=""):
    s = rf"\draw[arr] {c(xa, y)} -- {c(xb, y)}"
    if above:
        s += rf" node[midway, above=0.5pt, lab] {{{above}}}"
    if below:
        s += rf" node[midway, below=0.5pt, lab] {{{below}}}"
    return s + ";"


def note(x, y, width, text):
    return rf"\node[note, text width={width:.2f}cm, anchor=north west] at {c(x, y)} {{{text}}};"


L = []
add = L.append

# ---------------------------------------------------------------- layout
XF = [8.25, 11.05, 13.85]               # forecasting panels
XSPLIT = 7.95
ROWS = {"a": 0.0, "b": -2.85}        # top of each row
TRUE = "black!45, line width=0.6pt"
GEN_AR = "tAR, line width=0.8pt"
GEN_DF = "tFWd, line width=0.8pt"

add(r"\node[colhead] at (3.85,0.42) {Training};")
add(r"\node[colhead] at (12.0,0.42) {Forecasting};")
add(r"\draw[black!15] (0,0.22) -- (15.8,0.22);")
add(r"\draw[black!15, dashed] (7.95,-0.4) -- (7.95,-2.65);")
add(r"\draw[black!15, dashed] (7.95,-3.2) -- (7.95,-5.45);")

# ---------------------------------------------------------------- (a) autoregressive
top = ROWS["a"]
y0 = top - 1.95
add(r"\node[rowhead] at " + c(0, top - 0.12) +
    r" {(a) Autoregressive};")

# training: sketch + teacher-forcing diagram
add(frame(0.0, y0)); add(history(0.0, y0)); add(window(0.0, y0, fut, TRUE, "black!45"))
add(label(W / 2, y0 + HT + 0.02, "true future"))
add(arrow(W + 0.05, 2.55, y0 + HT / 2))
xs = [3.0, 4.05, 5.1, 6.15, 7.2]
ins = [r"$x$\sbs{1{:}t}", r"$y$\sbs{1}", r"$y$\sbs{2}", r"$\cdots$", r"$y$\sbs{H{-}1}"]
outs = [r"$p(y$\sbs{1}$)$", r"$p(y$\sbs{2}$)$", r"$p(y$\sbs{3}$)$", r"$\cdots$", r"$p(y$\sbs{H}$)$"]
yo, yn, yi = y0 + HT - 0.05, y0 + HT / 2, y0 + 0.05
add(rf"\node[netbox=tAR, minimum width=4.9cm] (arnet) at ({(xs[0] + xs[-1]) / 2:.3f},{yn:.3f}) "
    r"{causal network};")
for x, a, b in zip(xs, ins, outs):
    dotted = "draw=none, fill=none" if a == r"$\cdots$" else ""
    add(rf"\node[tok, {dotted}] (i) at ({x:.3f},{yi:.3f}) {{{a}}};")
    add(rf"\node[tok, fill=tAR!10, {dotted}] (o) at ({x:.3f},{yo:.3f}) {{{b}}};")
    if a != r"$\cdots$":
        add(rf"\draw[arr] (i.north) -- (i.north |- arnet.south);")
        add(rf"\draw[arr] (o.south |- arnet.north) -- (o.south);")

# forecasting: three steps of the loop
steps = [(1, r"step 1"), (2, r"step 2"), (H, r"step $H$")]
p = ar_paths[0]
for (h, text), x0 in zip(steps, XF):
    add(frame(x0, y0))
    if h < H:
        add(band(x0, y0, px(x0, NH + h - 1) - 0.05, px(x0, NH + h - 1) + 0.33, "tAR!8"))
        add(bell(x0, y0, NH + h - 1, p[h - 1] + 0.05))
    else:
        for q in ar_paths[1:]:
            add(window(x0, y0, q, "tAR!35, line width=0.45pt", "tAR!35", ))
    add(history(x0, y0))
    add(window(x0, y0, p, GEN_AR, "tAR", upto=h))
    add(label(x0 + W / 2, y0 + HT + 0.02, text))
add(arrow(XF[0] + W + 0.05, XF[1] - 0.05, y0 + HT / 2))
add(arrow(XF[1] + W + 0.05, XF[2] - 0.05, y0 + HT / 2, above=r"$\cdots$"))

# ---------------------------------------------------------------- (b) diffusion
top = ROWS["b"]
y0 = top - 1.95
add(r"\node[rowhead] at " + c(0, top - 0.12) +
    r" {(b) Diffusion};")

# training: clean window -> noisy window -> denoiser
abar = 0.5
noisy = np.sqrt(abar) * fut + np.sqrt(1 - abar) * eps_train
add(frame(0.0, y0)); add(history(0.0, y0)); add(window(0.0, y0, fut, TRUE, "black!45"))
add(label(W / 2, y0 + HT + 0.02, r"true future"))
add(arrow(W + 0.05, 2.8, y0 + HT / 2, above=r"$+\epsilon$"))
x1 = 2.85
add(frame(x1, y0))
add(band(x1, y0, x1 + ORIG, x1 + W - 0.04, "tFW!10"))
add(history(x1, y0)); add(window(x1, y0, noisy, GEN_DF, "tFWd"))
add(label(x1 + W / 2, y0 + HT + 0.02, r"noisy, level $k$"))
add(arrow(x1 + W + 0.05, 5.3, y0 + HT / 2))
add(rf"\node[netbox=tFW, minimum width=2.3cm, minimum height=0.6cm] at "
    rf"(6.45,{y0 + HT / 2:.3f}) {{denoiser $\epsilon$\sbs{{\theta}}}};")

# forecasting: noise -> partly denoised -> sample path
q = df_paths[0]
mid = np.sqrt(0.55) * q + np.sqrt(0.45) * eps
stages = [(eps, r"$k = K$"), (mid, r"$k = K/2$"), (q, r"$k = 0$")]
for (vals, text), x0 in zip(stages, XF):
    add(frame(x0, y0))
    add(band(x0, y0, x0 + ORIG, x0 + W - 0.04, "tFW!10"))
    if vals is q:
        for r_ in df_paths[1:]:
            add(window(x0, y0, r_, "tFW!45, line width=0.45pt", "tFW!45"))
    add(history(x0, y0))
    add(window(x0, y0, vals, GEN_DF, "tFWd"))
    add(label(x0 + W / 2, y0 + HT + 0.02, text))
add(arrow(XF[0] + W + 0.05, XF[1] - 0.05, y0 + HT / 2))
add(arrow(XF[1] + W + 0.05, XF[2] - 0.05, y0 + HT / 2, above=r"$\cdots$"))

HEAD = r"""% Figure: how autoregressive and diffusion forecasters are trained and how they forecast.
% Generated by make_primer.py; the curves are illustrative, not model output.
% Drawn at the text width: natural width below 16 cm, one text size (\scriptsize = 8 pt), black text.
\definecolor{tAR}{HTML}{1F77B4}%
\definecolor{tFW}{HTML}{D62728}%
\colorlet{tFWd}{tFW!65!black}%
% subscripts set at 7 pt: the math subscript of an 8 pt text would be 6 pt
\providecommand{\sbs}[1]{\raisebox{-0.25em}{\fontsize{7}{8}\selectfont $#1$}}%
\begin{tikzpicture}[
    x=1cm, y=1cm, font=\scriptsize, text=black,
    nohyph/.style={execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
    colhead/.style={inner sep=1pt},
    rowhead/.style={anchor=west, inner sep=0pt},
    lab/.style={inner sep=1pt},
    tok/.style={draw=black!35, rounded corners=1pt, inner sep=1pt,
                minimum width=0.95cm, minimum height=0.36cm, fill=white},
    netbox/.style={draw=#1, fill=#1!13, thick, rounded corners=3pt, align=center,
                   inner sep=2pt, minimum height=0.42cm, nohyph},
    arr/.style={-{Latex[length=1.4mm]}, black!60, line width=0.6pt, text=black}]
"""
with open(OUT, "w", encoding="utf-8") as f:
    f.write(HEAD + "\n".join(L) + "\n\\end{tikzpicture}%\n")
print("wrote", OUT)
