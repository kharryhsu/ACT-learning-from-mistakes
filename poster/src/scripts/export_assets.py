#!/usr/bin/env python3
"""Export standalone tightly cropped SVG and 300 DPI PNG assets for Figma, Canva, or PowerPoint."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = ROOT / "src" / "tex"
TAB_DIR = ROOT / ".build" / "tables"
SVG_DIR = ROOT / "exports" / "svg"
PNG_DIR = ROOT / "exports" / "png"

PREAMBLE = r"""%!TEX TS-program = xelatex
\RequirePackage{fix-cm}
\PassOptionsToPackage{table}{xcolor}
\documentclass[10pt]{article}
\usepackage[paperwidth=520mm, paperheight=400mm, margin=10mm]{geometry}
\usepackage{fontspec}
\setmainfont{Noto Sans}[
    BoldFont = Noto Sans Bold,
    ItalicFont = Noto Sans Italic,
    BoldItalicFont = Noto Sans Bold Italic
]
\setsansfont{Noto Sans}[
    BoldFont = Noto Sans Bold,
    ItalicFont = Noto Sans Italic,
    BoldItalicFont = Noto Sans Bold Italic
]
\setmonofont{DejaVu Sans Mono}[Scale=0.88]
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath, amssymb}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta, positioning, shapes.geometric, calc}
\usepackage{qrcode}
\pagestyle{empty}
\setlength{\parindent}{0pt}

% Structural tones
\definecolor{cNavy}{HTML}{13294B}
\definecolor{cSlate}{HTML}{334155}
\definecolor{cInk}{HTML}{111827}
\definecolor{muted}{HTML}{526071}
\definecolor{cSoft}{HTML}{F7F9FC}
\definecolor{cRowTint}{HTML}{F1F5F9}
\definecolor{cBorder}{HTML}{D6DFE9}
% Dedicated budget-unit accent (distinct from all 5 methods)
\definecolor{cUnit}{HTML}{5B4B8A}
% 5 exclusive method colors
\definecolor{cBase}{HTML}{64748B}
\definecolor{cMoreDemos}{HTML}{1F8A70}
\definecolor{cUniform}{HTML}{D48806}
\definecolor{cDisagree}{HTML}{2B5EA7}
\definecolor{cRisk}{HTML}{C0392B}
\color{cInk}
"""


def compile_snippet(name: str, body: str, width_mm: int = 390) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tex_path = tmp_dir / f"{name}.tex"
        tex_src = (
            PREAMBLE
            + f"\\input{{{TAB_DIR / 'poster_vars.tex'}}}\n"
            + "\\begin{document}\n"
            + f"\\begin{{minipage}}{{{width_mm}mm}}\n"
            + body
            + "\n\\end{minipage}\n\\end{document}\n"
        )
        tex_path.write_text(tex_src, encoding="utf-8")

        subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", str(tex_path)],
            cwd=tmp_dir,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        raw_pdf = tmp_dir / f"{name}.pdf"
        cropped_pdf = tmp_dir / f"{name}_crop.pdf"
        subprocess.run(
            ["pdfcrop", "--margins", "6", str(raw_pdf), str(cropped_pdf)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        svg_out = SVG_DIR / f"{name}.svg"
        png_prefix = PNG_DIR / name
        subprocess.run(["pdftocairo", "-svg", str(cropped_pdf), str(svg_out)], check=True)
        subprocess.run(
            ["pdftocairo", "-png", "-r", "300", "-singlefile", str(cropped_pdf), str(png_prefix)],
            check=True,
        )
        print(f"[OK] Exported {name} (.svg, 300-DPI .png)")


def main() -> None:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)

    items = [
        ("fig_pipeline", f"\\input{{{TEX_DIR / 'fig_pipeline.tex'}}}", 400),
        ("tab_methods", f"\\input{{{TAB_DIR / 'tab_methods.tex'}}}", 390),
        ("tab_frames_summary", f"\\input{{{TAB_DIR / 'tab_frames_summary.tex'}}}", 370),
        ("tab_budget_cuts", f"\\input{{{TAB_DIR / 'tab_budget_cuts.tex'}}}", 370),
        (
            "qr_github",
            r"{\centering\qrcode[height=60mm]{\PosterQrUrl}\\[2mm]{\fontsize{20}{24}\selectfont\bfseries\color{cNavy}\PosterQrLabel}\par}",
            80,
        ),
    ]

    for name, body, width_mm in items:
        compile_snippet(name, body, width_mm=width_mm)


if __name__ == "__main__":
    main()
