#!/usr/bin/env python3
"""Generate LaTeX macros and booktabs tables from poster/data/results.json into poster/.build/tables/.

Uses identical canonical method order across every table and chart:
Base ACT -> More Demos -> Uniform -> Disagreement -> Risk (MLP).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "results.json"
TAB_DIR = ROOT / ".build" / "tables"

CANONICAL_ROWS = [
    ("base", "Base ACT", "cBase"),
    ("moredemos", "More Demos (ref)", "cMoreDemos"),
    ("uniform", "Uniform", "cUniform"),
    ("disagreement", "Disagreement", "cDisagree"),
    ("risk", "Risk (MLP)", "cRisk"),
]


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("_", "\\_")
    )


def fmt_p(p: float | None, bold_sig: bool = True) -> str:
    if p is None:
        return "--"
    if p < 0.0001:
        s = "$<$ 0.0001"
        return f"\\textbf{{{s}}}" if bold_sig else s
    s = f"{p:.4f}"
    if bold_sig and p < 0.05:
        return f"\\textbf{{{s}}}"
    return s


def format_ranked(val: int | None, rank: int | None, suffix: str = "\\%") -> str:
    if val is None:
        return r"\textcolor{muted}{\textit{Not run}}"
    text = f"{val}{suffix}"
    if rank == 1:
        return f"\\textbf{{{text}}}"
    if rank == 2:
        return f"\\underline{{{text}}}"
    return text


def assign_ranks(values: dict[str, int | None], higher_better: bool = True) -> dict[str, int | None]:
    valid = [(k, v) for k, v in values.items() if v is not None]
    if not valid:
        return {k: None for k in values}
    ordered = sorted(set(v for _, v in valid), reverse=higher_better)
    rank_of = {v: i + 1 for i, v in enumerate(ordered)}
    return {k: (rank_of[v] if v is not None else None) for k, v in values.items()}


def write_poster_vars(data: dict) -> None:
    meta = data["meta"]
    logo_macro = (
        f"\\newcommand{{\\PosterLogoPath}}{{{meta['logo_path']}}}"
        if meta.get("logo_path")
        else "\\newcommand{\\PosterLogoPath}{}"
    )
    content = "\n".join(
        [
            "% Auto-generated from poster/data/results.json (do not edit manually)",
            f"\\newcommand{{\\PosterGroupId}}{{{tex_escape(meta['group_id'])}}}",
            f"\\newcommand{{\\PosterTitle}}{{{tex_escape(meta['title']).replace('? ', '?\\\\')}}}",
            f"\\newcommand{{\\PosterAuthors}}{{{tex_escape(meta['authors'])}}}",
            f"\\newcommand{{\\PosterAffiliation}}{{{tex_escape(meta['affiliation'])}}}",
            f"\\newcommand{{\\PosterCourse}}{{{tex_escape(meta['course'])}}}",
            f"\\newcommand{{\\PosterQrUrl}}{{{meta['qr_url']}}}",
            f"\\newcommand{{\\PosterQrLabel}}{{{tex_escape(meta['qr_label'])}}}",
            logo_macro,
        ]
    ) + "\n"
    (TAB_DIR / "poster_vars.tex").write_text(content, encoding="utf-8")


def write_methods_table() -> None:
    """Clean checkmark/dash comparison table in canonical method order (Slide 13 DOs)."""
    content = r"""% Auto-generated method comparison table (canonical order, explicit check/dash columns)
{\fontsize{23.5}{29}\selectfont
\renewcommand{\arraystretch}{1.20}
\setlength{\tabcolsep}{9.5pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Method} & \textbf{Trigger Signal} & \textbf{Needs Training?} & \textbf{ACT Internals?} & \textbf{Targeted?} \\
\midrule
\textcolor{cMoreDemos}{\textbf{More Demos}} (ref) & Offline from $t = 0$ & -- & -- & -- \\
\textcolor{cUniform}{\textbf{Uniform}} (random) & $u \sim \text{Unif}[0, L_{\text{ACT}})$ & -- & -- & -- \\
\textcolor{cDisagree}{\textbf{Disagreement}} (STAC) & Chunk variance $s_t > \theta$ ($K$) & -- & \checkmark & \checkmark \\
\textcolor{cRisk}{\textbf{Risk MLP}} (SAFE) & Failure prob $p_t > \theta$ ($K$) & \checkmark & \checkmark & \checkmark \\
\bottomrule
\end{tabular}
}
"""
    (TAB_DIR / "tab_methods.tex").write_text(content, encoding="utf-8")


def write_frames_summary_table(data: dict) -> None:
    """Booktabs summary for RQ2 in identical 5-method canonical order for both tasks."""
    cb = data["tasks"]["click_bell"]["eval"]
    bf = data["tasks"]["place_burger_fries"]["eval"]

    def task_succ_map(ev: dict) -> dict[str, int | None]:
        out: dict[str, int | None] = {}
        for m, _, _ in CANONICAL_ROWS:
            if m == "base":
                out[m] = ev["base"]["success"]
            else:
                rec = ev["frames"].get(m)
                out[m] = rec["success"] if rec else None
        return out

    cb_ranks = assign_ranks(task_succ_map(cb), higher_better=True)
    bf_ranks = assign_ranks(task_succ_map(bf), higher_better=True)

    lines = [
        "% Auto-generated RQ2 frames-unit summary table (canonical 5-row order, bold 1st, underline 2nd)",
        r"{\fontsize{22}{26.5}\selectfont",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{8.5pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Method (Frames Unit)} & \textbf{Success $\uparrow$} & \textbf{Net $\uparrow$} & \textbf{Fix / Brk $\downarrow$} & \textbf{McNemar $p$ $\downarrow$} \\",
        r"\midrule",
    ]

    for task_label, ev, ranks, low_brk in [
        (r"\texttt{click\_bell}", cb, cb_ranks, 0),
        (r"\texttt{burger\_fries}", bf, bf_ranks, 5),
    ]:
        for idx, (m, label, col) in enumerate(CANONICAL_ROWS):
            task_cell = f"\\multirow{{5}}{{*}}{{\\textbf{{{task_label}}}}}" if idx == 0 else ""
            if m == "base":
                rec = ev["base"]
                row = (
                    f"{task_cell} & "
                    f"\\cellcolor{{cRowTint}}\\textcolor{{{col}}}{{\\textbf{{{label}}}}} & "
                    f"\\cellcolor{{cRowTint}}{format_ranked(rec['success'], ranks[m])} & "
                    f"\\cellcolor{{cRowTint}}-- & \\cellcolor{{cRowTint}}-- & \\cellcolor{{cRowTint}}-- \\\\"
                )
            else:
                rec = ev["frames"].get(m)
                if rec is None or rec.get("success") is None:
                    row = (
                        f"{task_cell} & \\textcolor{{{col}}}{{\\textbf{{{label}}}}} & "
                        r"\textcolor{muted}{\textit{Paused}} & -- & -- & -- \\"
                    )
                else:
                    net = rec["success"] - ev["base"]["success"]
                    brk_str = f"\\textbf{{{rec['broke']}}}" if rec["broke"] <= low_brk else str(rec["broke"])
                    p_str = fmt_p(rec["p_vs_base"], bold_sig=True)
                    row = (
                        f"{task_cell} & \\textcolor{{{col}}}{{\\textbf{{{label}}}}} & "
                        f"{format_ranked(rec['success'], ranks[m])} & $+{net}$ & $+{rec['fixed']}$ / {brk_str} & {p_str} \\\\"
                    )
            lines.append(row)
        if task_label == r"\texttt{click\_bell}":
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"}"])
    (TAB_DIR / "tab_frames_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_budget_cuts_table(data: dict) -> None:
    """Booktabs budget-unit decomposition table for place_burger_fries."""
    bf = data["tasks"]["place_burger_fries"]
    units = [("frames", "Frames"), ("takeovers", "Takeovers"), ("rollouts", "Rollouts")]
    methods = [
        ("uniform", "Uniform", "cUniform"),
        ("disagreement", "Disagreement", "cDisagree"),
        ("risk", "Risk (MLP)", "cRisk"),
    ]
    show_partial = data.get("display", {}).get("show_partial_takeovers", True)

    lines = [
        "% Auto-generated RQ1 budget-unit decomposition table (place_burger_fries)",
        r"{\fontsize{22.5}{27.5}\selectfont",
        r"\renewcommand{\arraystretch}{1.13}",
        r"\setlength{\tabcolsep}{8.5pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"\textbf{Unit} & \textbf{Method} & \textbf{Success $\uparrow$} & \textbf{Frames} & \textbf{Takeovers} & \textbf{Rollouts} \\",
        r"\midrule",
    ]

    for u_idx, (u_key, u_label) in enumerate(units):
        scores = {m: bf["eval"][u_key][m]["success"] for m, _, _ in methods}
        ranks = assign_ranks(scores, higher_better=True) if all(v is not None for v in scores.values()) else {m: None for m, _, _ in methods}

        for m_idx, (m_key, m_label, col) in enumerate(methods):
            unit_cell = f"\\multirow{{3}}{{*}}{{\\textcolor{{cUnit}}{{\\textbf{{{u_label}}}}}}}" if m_idx == 0 else ""
            ev = bf["eval"][u_key][m_key]
            cut = bf["cuts"][u_key][m_key]

            if ev["success"] is not None:
                succ_cell = format_ranked(ev["success"], ranks[m_key])
            elif show_partial and ev.get("partial"):
                p = ev["partial"]
                pct = 100.0 * p["success"] / p["n"]
                succ_cell = f"\\textcolor{{cUniform}}{{\\textit{{{pct:.1f}\\%* ({p['success']}/{p['n']})}}}}"
            else:
                succ_cell = r"\textcolor{muted}{\textit{Pending}}"

            f_cell = str(cut["frames"]) if cut["frames"] is not None else r"\textcolor{muted}{--}"
            t_cell = str(cut["takeovers"]) if cut["takeovers"] is not None else r"\textcolor{muted}{--}"
            r_cell = str(cut["rollouts"]) if cut["rollouts"] is not None else r"\textcolor{muted}{--}"

            lines.append(f"{unit_cell} & \\textcolor{{{col}}}{{\\textbf{{{m_label}}}}} & {succ_cell} & {f_cell} & {t_cell} & {r_cell} \\\\")

        if u_idx < len(units) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"}"])
    (TAB_DIR / "tab_budget_cuts.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    write_poster_vars(data)
    write_methods_table()
    write_frames_summary_table(data)
    write_budget_cuts_table(data)
    print(f"[OK] Generated LaTeX macros and booktabs tables in {TAB_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
