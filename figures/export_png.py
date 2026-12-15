"""Export every figure of the manuscript as a PNG image at 600 dpi. Run from the project root:

    python figures/export_png.py

TikZ figures (figures/<name>.tex) are compiled one by one with the preamble of the main.tex in
the current folder plus the tikz package, so fonts, sizes and colors match the class of that
version. Without a main.tex, as in the public code repository, a built-in preamble with the
11 pt sizes and Times fonts of the Elsevier version is used.

Each TikZ figure is shipped out on a page of its own size with a 2 pt margin, so no line at the
edge is clipped. The image is then cropped to the drawn content plus 2 pixels, so it is no
wider than the drawing and fits the text width. Matplotlib figures (figures/<name>.pdf, written
by the make_*.py scripts) are rendered from their PDF as they are. Every PNG carries its
resolution (pHYs), so \\includegraphics prints it at its natural size.

Run this script again after any change to a figure source or after rerunning a make_*.py script.
Needs pdflatex on the PATH (with the newtx fonts and TikZ), NumPy and PyMuPDF.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pymupdf

DPI = 600
TIKZ = ["timeline", "prisma_tikz", "primer", "tokens", "taxonomy", "plane", "conversion"]
PNG_NAME = {"prisma_tikz": "prisma_flow"}   # name of the image in the manuscript
MATPLOTLIB = ["prisma_map", "calls", "audit", "datasets"]

# Used when there is no main.tex: the font sizes and fonts of the Elsevier version.
FALLBACK_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage{microtype}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{graphicx}
\usepackage{xcolor}
"""

root = Path.cwd()
if not (root / "figures").is_dir():
    sys.exit("run from the project root (the folder that holds figures/)")

main = root / "main.tex"
if main.exists():
    preamble = main.read_text(encoding="utf-8").split(r"\begin{document}")[0]
else:
    preamble = FALLBACK_PREAMBLE
# The manuscript includes images alone; the figure sources still need TikZ.
preamble += "\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,positioning,calc,shapes.geometric}\n"

BODY = r"""\begin{document}
\newsavebox\figbox
\sbox\figbox{\input{figures/%s}}
\pdfpagewidth=\dimexpr\wd\figbox+4pt\relax
\pdfpageheight=\dimexpr\ht\figbox+\dp\figbox+4pt\relax
\pdfhorigin=2pt \pdfvorigin=2pt \hoffset=0pt \voffset=0pt
\shipout\hbox{\usebox\figbox}
\end{document}
"""


def to_png(pdf: Path, png: Path, crop: bool = False) -> None:
    doc = pymupdf.open(pdf)
    if doc.page_count != 1:
        sys.exit(f"{pdf}: expected one page, found {doc.page_count}")
    pix = doc[0].get_pixmap(dpi=DPI, alpha=False)
    if crop:  # keep the drawn content and a 2-pixel white border
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        ys, xs = np.where((a < 250).any(axis=2))
        y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, pix.height)
        x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, pix.width)
        a = np.ascontiguousarray(a[y0:y1, x0:x1])
        pix = pymupdf.Pixmap(pymupdf.csRGB, int(x1 - x0), int(y1 - y0), a.tobytes(), False)
    pix.set_dpi(DPI, DPI)
    pix.save(png)
    w_cm, h_cm = pix.width / DPI * 2.54, pix.height / DPI * 2.54
    print(f"{png.relative_to(root)}: {pix.width} x {pix.height} px, {w_cm:.1f} x {h_cm:.1f} cm")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for name in TIKZ:
        tex = tmp / f"fig_{name}.tex"
        tex.write_text(preamble + BODY % name, encoding="utf-8")
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                              f"-output-directory={tmp}", str(tex)],
                             cwd=root, capture_output=True, text=True, errors="replace")
        log = (tmp / f"fig_{name}.log").read_text(encoding="utf-8", errors="replace")
        if run.returncode != 0 or re.search(r"^! ", log, re.M):
            shutil.copy(tmp / f"fig_{name}.log", root / "figures" / f"export_{name}.log")
            sys.exit(f"{name}: pdflatex failed, see figures/export_{name}.log")
        to_png(tmp / f"fig_{name}.pdf", root / "figures" / f"{PNG_NAME.get(name, name)}.png",
               crop=True)
for name in MATPLOTLIB:
    to_png(root / "figures" / f"{name}.pdf", root / "figures" / f"{name}.png")
