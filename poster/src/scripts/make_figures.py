#!/usr/bin/env python3
"""Generate 1:1 physical-scale vector PDF/SVG/PNG figures for the A0 portrait poster.

Strict color discipline:
- The 5 method colors are reserved exclusively for the 5 methods.
- Non-method elements (tasks, paired fixed/broke bars) use neutral navy/slate tones.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "results.json"
BUILD_FIG_DIR = ROOT / ".build" / "figures"
ASSET_DIR = ROOT / "assets"
SVG_DIR = ROOT / "exports" / "svg"
PNG_DIR = ROOT / "exports" / "png"

MM_TO_IN = 1.0 / 25.4

# Exclusive method colors + neutral structural tones (zero cross-concept color reuse)
COLORS = {
    "navy": "#13294B",
    "slate": "#334155",
    "unit": "#5B4B8A",
    "ink": "#111827",
    "muted": "#526071",
    "grid": "#E5EAF0",
    "spine": "#94A3B8",
    # 5 exclusive method colors
    "base": "#64748B",
    "moredemos": "#1F8A70",
    "uniform": "#D48806",
    "disagreement": "#2B5EA7",
    "risk": "#C0392B",
    # Neutral encoding for Paired Fixed (+) vs Broke (-) (no green/red method clash)
    "fixed_fill": "#1E3A5F",
    "broke_fill": "#E2E8F0",
    "broke_edge": "#475569",
}

CANONICAL_METHODS = ["base", "moredemos", "uniform", "disagreement", "risk"]

METHOD_LABELS = {
    "base": "Base\nACT",
    "moredemos": "More\nDemos",
    "uniform": "Uniform",
    "disagreement": "Disagree-\nment",
    "risk": "Risk\n(MLP)",
}


def setup_mpl() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans", "DejaVu Sans", "Liberation Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": COLORS["spine"],
            "axes.linewidth": 1.15,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save figure as PDF (LaTeX .build), outlined SVG (Figma/Canva), and 300 DPI PNG."""
    pdf_out = BUILD_FIG_DIR / f"{stem}.pdf"
    svg_out = SVG_DIR / f"{stem}.svg"
    png_out = PNG_DIR / f"{stem}.png"
    fig.savefig(pdf_out)
    fig.savefig(svg_out)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)
    print(f"[OK] Wrote {stem} (.pdf, .svg, 300-DPI .png)")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return (lower_err, upper_err) in percentage points for 95% Wilson CI."""
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    pct = p * 100.0
    return pct - lo, hi - pct


def p_stars(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def draw_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, label: str) -> None:
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=COLORS["navy"], lw=1.7, clip_on=False)
    ax.text(
        (x1 + x2) / 2.0,
        y + 1.8,
        label,
        ha="center",
        va="bottom",
        fontsize=17.5,
        fontweight="bold",
        color=COLORS["navy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0F5FA", edgecolor="#C5D5E8", lw=1.1),
    )


def make_frames_comparison(data: dict) -> None:
    """Figure 1: RQ2 side-by-side frames-unit comparison with identical x-positions."""
    fig = plt.figure(figsize=(370 * MM_TO_IN, 178 * MM_TO_IN))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[2.32, 1.05],
        width_ratios=[1.0, 1.0],
        wspace=0.13,
        hspace=0.11,
        left=0.075,
        right=0.985,
        top=0.855,
        bottom=0.115,
    )

    specs = [
        ("click_bell", "Task 1: click_bell (Short Horizon)"),
        ("place_burger_fries", "Task 2: place_burger_fries (Multi-Stage)"),
    ]

    xs = np.arange(len(CANONICAL_METHODS))

    for col, (task_key, title) in enumerate(specs):
        task = data["tasks"][task_key]
        ax_top = fig.add_subplot(gs[0, col])
        ax_bot = fig.add_subplot(gs[1, col], sharex=ax_top)

        ax_top.set_axisbelow(True)
        ax_top.yaxis.grid(True, linestyle="--", linewidth=1.0, color=COLORS["grid"])
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

        ax_bot.set_axisbelow(True)
        ax_bot.yaxis.grid(True, linestyle="--", linewidth=0.9, color=COLORS["grid"])
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.axhline(0, color="#334155", linewidth=1.4, zorder=3)

        base_rec = task["eval"]["base"]
        base_y = base_rec["success"]
        ax_top.axhline(base_y, color=COLORS["base"], linestyle=":", linewidth=1.8, zorder=2)

        for idx, m in enumerate(CANONICAL_METHODS):
            rec = base_rec if m == "base" else task["eval"]["frames"].get(m)

            if rec is None or rec.get("success") is None:
                ax_top.bar(
                    idx,
                    30,
                    width=0.60,
                    color="#F1F5F9",
                    edgecolor="#CBD5E1",
                    linestyle="--",
                    linewidth=1.5,
                    zorder=3,
                )
                ax_top.text(
                    idx,
                    15,
                    "Not run\n(paused)",
                    ha="center",
                    va="center",
                    fontsize=14.5,
                    style="italic",
                    color=COLORS["muted"],
                    zorder=4,
                )
                ax_bot.text(
                    idx,
                    0,
                    "N/A",
                    ha="center",
                    va="center",
                    fontsize=15.5,
                    style="italic",
                    color=COLORS["muted"],
                    bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="none"),
                    zorder=5,
                )
                continue

            val = rec["success"]
            lo, hi = wilson_ci(val, rec["n"])
            ax_top.bar(
                idx,
                val,
                width=0.62,
                color=COLORS[m],
                edgecolor="white",
                linewidth=1.3,
                zorder=3,
            )
            ax_top.errorbar(
                idx,
                val,
                yerr=[[lo], [hi]],
                fmt="none",
                ecolor="#1E293B",
                elinewidth=1.75,
                capsize=5.0,
                capthick=1.75,
                zorder=4,
            )
            ax_top.text(
                idx,
                val - 7.5,
                f"{val}%",
                ha="center",
                va="top",
                fontsize=21.5,
                fontweight="bold",
                color="white",
                zorder=5,
            )

            if m == "base":
                ax_bot.text(
                    idx,
                    0,
                    "Base\n(ref)",
                    ha="center",
                    va="center",
                    fontsize=15.5,
                    color=COLORS["muted"],
                    fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="none"),
                    zorder=5,
                )
            else:
                st = p_stars(rec["p_vs_base"])
                st_color = COLORS["navy"] if st != "n.s." else COLORS["muted"]
                ax_top.text(
                    idx,
                    val + hi + 1.8,
                    st,
                    ha="center",
                    va="bottom",
                    fontsize=18.5 if st != "n.s." else 16.5,
                    fontweight="bold" if st != "n.s." else "normal",
                    color=st_color,
                    zorder=5,
                )
                f_val, b_val = rec["fixed"], rec["broke"]
                # Neutral navy solid (+) vs hatched light slate (-) avoids colliding with Teal/Red methods
                ax_bot.bar(
                    idx,
                    f_val,
                    width=0.50,
                    color=COLORS["fixed_fill"],
                    edgecolor=COLORS["navy"],
                    linewidth=1.1,
                    zorder=3,
                )
                ax_bot.bar(
                    idx,
                    -b_val,
                    width=0.50,
                    color=COLORS["broke_fill"],
                    edgecolor=COLORS["broke_edge"],
                    linewidth=1.2,
                    hatch="///",
                    zorder=3,
                )
                ax_bot.text(idx, f_val + 1.8, f"+{f_val}", ha="center", va="bottom", fontsize=18, fontweight="bold", color=COLORS["navy"])
                b_label = "0" if b_val == 0 else f"−{b_val}"
                b_y = -2.5 if b_val == 0 else -b_val - 2.0
                b_col = COLORS["navy"] if b_val == 0 else COLORS["broke_edge"]
                ax_bot.text(idx, b_y, b_label, ha="center", va="top", fontsize=18, fontweight="bold", color=b_col)

        if task_key == "click_bell":
            draw_bracket(ax_top, 1.0, 2.0, 117.5, 2.5, "+11 pts (p = 0.003 **)")
            ax_top.set_ylim(0, 136)
        else:
            draw_bracket(ax_top, 2.0, 4.0, 97.5, 2.5, "+13 pts (p = 0.035 *)")
            ax_top.set_ylim(0, 118)

        ax_top.set_yticks([0, 20, 40, 60, 80, 100])
        ax_top.tick_params(axis="y", labelsize=18.5)
        ax_top.tick_params(axis="x", labelbottom=False, length=0)
        ax_top.set_title(title, fontsize=20.5, fontweight="bold", color=COLORS["navy"], pad=11)
        if col == 0:
            ax_top.set_ylabel("Test Success (%)", fontsize=20.5, fontweight="bold", labelpad=8)

        ax_bot.set_ylim(-23, 38)
        ax_bot.set_yticks([-15, 0, 15, 30])
        ax_bot.set_yticklabels(["−15", "0", "+15", "+30"], fontsize=17.5)
        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels([METHOD_LABELS[m] for m in CANONICAL_METHODS], fontsize=18.5, fontweight="bold")
        if col == 0:
            ax_bot.set_ylabel("Paired Seeds", fontsize=19, fontweight="bold", labelpad=8)

    handles = [
        mpatches.Patch(facecolor=COLORS["fixed_fill"], edgecolor=COLORS["navy"], lw=1.1, label="Fixed (+)"),
        mpatches.Patch(facecolor=COLORS["broke_fill"], edgecolor=COLORS["broke_edge"], lw=1.2, hatch="///", label="Broke (−)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.992),
        ncol=2,
        frameon=False,
        fontsize=18,
        handlelength=1.35,
        columnspacing=1.0,
    )
    fig.text(
        0.075,
        0.968,
        "Fixed method order  |  95% Wilson CI  |  McNemar vs Base: * p<.05, ** p<.01, *** p<.001",
        fontsize=16.5,
        color=COLORS["muted"],
        va="center",
    )

    save_figure(fig, "fig_frames_comparison")


def make_budget_units(data: dict) -> None:
    """Figure 2: RQ1 place_burger_fries 3 methods x 3 budget units."""
    fig, ax = plt.subplots(figsize=(370 * MM_TO_IN, 154 * MM_TO_IN))
    fig.subplots_adjust(left=0.092, right=0.985, top=0.835, bottom=0.235)

    task = data["tasks"]["place_burger_fries"]
    units = [
        ("frames", "Frames\n(Teleop Time)"),
        ("takeovers", "Takeovers\n(Interruptions)"),
        ("rollouts", "Rollouts\n(Robot Time)"),
    ]
    methods = ["uniform", "disagreement", "risk"]
    show_partial = data.get("display", {}).get("show_partial_takeovers", True)

    group_x = np.arange(len(units)) * 1.32
    bar_w = 0.31
    offsets = [-bar_w, 0.0, bar_w]

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=1.0, color=COLORS["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    base_y = task["eval"]["base"]["success"]
    md_y = task["eval"]["frames"]["moredemos"]["success"]
    ax.axhline(base_y, color=COLORS["base"], linestyle=":", linewidth=1.9, zorder=2)
    ax.axhline(md_y, color=COLORS["moredemos"], linestyle="--", linewidth=1.9, zorder=2)

    right_edge = group_x[-1] + 0.56
    ax.text(right_edge, base_y + 1.2, f"Base ACT ({base_y}%)", ha="right", va="bottom", fontsize=17, fontweight="bold", color=COLORS["base"])
    ax.text(right_edge, md_y + 1.2, f"More Demos, Frames ({md_y}%)", ha="right", va="bottom", fontsize=17, fontweight="bold", color=COLORS["moredemos"])

    any_pending = False
    completed_centers: dict[str, list[tuple[float, float]]] = {m: [] for m in methods}

    for u_idx, (u_key, _) in enumerate(units):
        unit_eval = task["eval"][u_key]
        done_scores = [(m, unit_eval[m]["success"]) for m in methods if unit_eval[m]["success"] is not None]
        rank_map: dict[str, int] = {}
        if len(done_scores) == len(methods):
            sorted_scores = sorted(done_scores, key=lambda kv: kv[1], reverse=True)
            for r_i, (m_k, _) in enumerate(sorted_scores, start=1):
                rank_map[m_k] = r_i

        for m_idx, m in enumerate(methods):
            x = group_x[u_idx] + offsets[m_idx]
            rec = unit_eval[m]
            succ = rec.get("success")
            partial = rec.get("partial")

            if succ is not None:
                lo, hi = wilson_ci(succ, rec["n"])
                ax.bar(x, succ, width=bar_w * 0.88, color=COLORS[m], edgecolor="white", lw=1.3, zorder=3)
                ax.errorbar(x, succ, yerr=[[lo], [hi]], fmt="none", ecolor="#1E293B", elinewidth=1.75, capsize=5.0, capthick=1.75, zorder=4)
                ax.text(x, succ - 7.5, f"{succ}%", ha="center", va="top", fontsize=21, fontweight="bold", color="white", zorder=5)
                if m in rank_map:
                    ax.text(
                        x,
                        succ + hi + 2.2,
                        f"#{rank_map[m]}",
                        ha="center",
                        va="bottom",
                        fontsize=17.5,
                        fontweight="bold",
                        color=COLORS[m],
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=COLORS[m], lw=1.3),
                    )
                completed_centers[m].append((x, succ))
            elif show_partial and partial is not None:
                any_pending = True
                pct = 100.0 * partial["success"] / partial["n"]
                ax.bar(
                    x,
                    pct,
                    width=bar_w * 0.88,
                    color=COLORS[m],
                    alpha=0.22,
                    edgecolor=COLORS[m],
                    linestyle="--",
                    linewidth=2.0,
                    hatch="//",
                    zorder=3,
                )
                ax.text(
                    x,
                    pct + 2.5,
                    f"{pct:.1f}%*\n({partial['success']}/{partial['n']})",
                    ha="center",
                    va="bottom",
                    fontsize=16.5,
                    fontweight="bold",
                    color="#9A6104",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#E6B85C", lw=1.2),
                )
            else:
                any_pending = True
                ax.bar(
                    x,
                    44,
                    width=bar_w * 0.88,
                    color=COLORS[m],
                    alpha=0.07,
                    edgecolor=COLORS[m],
                    linestyle="--",
                    linewidth=1.5,
                    zorder=3,
                )
                ax.text(
                    x,
                    22,
                    "Pending\n(100)",
                    ha="center",
                    va="center",
                    fontsize=15.5,
                    fontweight="bold",
                    color=COLORS["muted"],
                )

    for m in methods:
        pts = completed_centers[m]
        if len(pts) >= 2:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[m], lw=2.2, alpha=0.55, linestyle="-", zorder=4)

    ax.set_xlim(group_x[0] - 0.54, group_x[-1] + 0.58)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=18.5)
    ax.set_xticks(group_x)
    ax.set_xticklabels([u[1] for u in units], fontsize=19.5, fontweight="bold", color=COLORS["unit"])
    ax.set_ylabel("Test Success (%)", fontsize=20.5, fontweight="bold", labelpad=8)

    handles = [
        mpatches.Patch(color=COLORS["uniform"], label="Uniform (Random)"),
        mpatches.Patch(color=COLORS["disagreement"], label="Disagreement (STAC-style)"),
        mpatches.Patch(color=COLORS["risk"], label="Risk MLP (SAFE-style)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.21),
        ncol=3,
        frameon=False,
        fontsize=19,
        handlelength=1.4,
        columnspacing=1.2,
    )

    if any_pending:
        fig.text(
            0.092,
            0.015,
            "*Partial run (33/42 seeds); full 100-seed takeovers and rollouts evaluations in progress.",
            fontsize=15.5,
            style="italic",
            color=COLORS["muted"],
            va="bottom",
        )

    save_figure(fig, "fig_budget_units")


def make_mechanism_diagnostics(data: dict) -> None:
    """Figure 3: Rollout efficiency gap & Set-T gate firing timing on click_bell."""
    fig = plt.figure(figsize=(428 * MM_TO_IN, 120 * MM_TO_IN))
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.05, 1.15],
        wspace=0.38,
        left=0.115,
        right=0.985,
        top=0.825,
        bottom=0.21,
    )

    cb = data["tasks"]["click_bell"]

    ax1 = fig.add_subplot(gs[0, 0])
    m_keys = ["moredemos", "uniform", "disagreement"]
    m_names = ["More Demos", "Uniform", "Disagreement"]
    rollouts = [cb["cuts"]["frames"][k]["rollouts"] for k in m_keys]
    takeovers = [cb["cuts"]["frames"][k]["takeovers"] for k in m_keys]
    ys = np.arange(len(m_keys))

    ax1.set_axisbelow(True)
    ax1.xaxis.grid(True, linestyle="--", linewidth=0.9, color=COLORS["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars = ax1.barh(ys, rollouts, height=0.54, color=[COLORS[k] for k in m_keys], edgecolor="white", lw=1.3, zorder=3)
    for bar, r, t in zip(bars, rollouts, takeovers):
        if r >= 120:
            ax1.text(
                r - 8,
                bar.get_y() + bar.get_height() / 2.0,
                f"{r} rollouts",
                va="center",
                ha="right",
                fontsize=18.5,
                fontweight="bold",
                color="white",
            )
            ax1.text(
                r + 6,
                bar.get_y() + bar.get_height() / 2.0,
                f"({t} takeovers)",
                va="center",
                ha="left",
                fontsize=17,
                fontweight="bold",
                color=COLORS["disagreement"],
            )
        else:
            ax1.text(
                r + 6,
                bar.get_y() + bar.get_height() / 2.0,
                f"{r} ({t} takeovers)",
                va="center",
                ha="left",
                fontsize=17,
                fontweight="bold",
                color=COLORS["ink"],
            )

    ax1.annotate(
        "7.7× more rollouts\n(rare, late triggers)",
        xy=(198, 1.72),
        xytext=(244, 0.55),
        fontsize=15.5,
        fontweight="bold",
        color=COLORS["navy"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0F5FA", edgecolor="#C5D5E8", lw=1.2),
        arrowprops=dict(arrowstyle="->", color=COLORS["navy"], lw=1.8, connectionstyle="arc3,rad=0.15"),
    )

    ax1.set_xlim(0, 330)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(m_names, fontsize=18.5, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=17)
    ax1.set_xlabel("Rollouts to Collect F = 1,542 Frames", fontsize=18.5, fontweight="bold", labelpad=6)
    ax1.set_title("(a) Rollout Cost at Equal Frames", fontsize=20.5, fontweight="bold", color=COLORS["navy"], pad=10)

    ax2 = fig.add_subplot(gs[0, 1])
    g_risk = cb["gates"]["risk"]
    g_dis = cb["gates"]["disagreement"]
    l_act = cb["l_act"]

    ax2.set_axisbelow(True)
    ax2.xaxis.grid(True, linestyle="--", linewidth=0.9, color=COLORS["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.axvline(l_act, color=COLORS["base"], linestyle="--", linewidth=1.9, zorder=2)
    ax2.text(l_act + 1.5, 1.62, f"Median ACT\nlen = {int(l_act)}", fontsize=15.5, fontweight="bold", color=COLORS["base"], va="top", ha="left")

    y_pos = [1.0, 0.0]
    steps = [g_risk["median_step"], g_dis["median_step"]]
    cols = [COLORS["risk"], COLORS["disagreement"]]
    labels = ["Risk Gate\n(θ=0.51, K=19)", "Disagreement\n(θ=1.05, K=20)"]
    notes = [
        f"Step {g_risk['median_step']} (min K=19) · Caught {g_risk['t_caught']}/{g_risk['t_fail']} (96.8%)\nFA 4.3% · Held-out AUC 0.88–0.91",
        f"Step {g_dis['median_step']} · Caught {g_dis['t_caught']}/{g_dis['t_fail']} (93.5%)\nFA 1.4% (training-free)",
    ]

    for y, st, col, note in zip(y_pos, steps, cols, notes):
        ax2.hlines(y, 0, st, color=col, linewidth=8.0, alpha=0.88, zorder=3)
        ax2.scatter([st], [y], color=col, s=260, edgecolor="white", linewidth=2.2, zorder=4)
        ax2.annotate(
            "",
            xy=(66, y),
            xytext=(st + 1.5, y),
            arrowprops=dict(arrowstyle="->", color=col, lw=2.1, ls=":"),
            zorder=3,
        )
        ax2.text(
            1.2,
            y - 0.16,
            note,
            fontsize=15.5,
            fontweight="bold",
            color=col,
            va="top",
            ha="left",
            linespacing=1.18,
        )

    ax2.text(34, 1.12, "Longer takeover\n$\\rightarrow$ more frames/takeover", fontsize=15, color=COLORS["risk"], style="italic", ha="center", va="bottom")

    ax2.set_xlim(0, 73)
    ax2.set_ylim(-0.72, 1.72)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=18, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=17)
    ax2.set_xlabel("Median Trigger Step on Set-T Failures (click_bell)", fontsize=18.5, fontweight="bold", labelpad=6)
    ax2.set_title("(b) Trigger Timing: Risk vs. Disagreement", fontsize=20.5, fontweight="bold", color=COLORS["navy"], pad=10)

    save_figure(fig, "fig_mechanism_diagnostics")


def _draw_task_placeholder(ax: plt.Axes, task_key: str) -> None:
    """Clean neutral schematic until real RoboTwin PNGs are placed in poster/assets/."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    table = mpatches.FancyBboxPatch((0.25, 0.22), 9.5, 4.76, boxstyle="round,pad=0.12", facecolor="#F4F7FA", edgecolor="#BCC7D6", linestyle="--", linewidth=1.4)
    ax.add_patch(table)

    # Neutral monochrome schematic tones so task drawings never reuse method colors
    if task_key == "click_bell":
        bell_base = mpatches.FancyBboxPatch((4.0, 1.3), 2.0, 0.45, boxstyle="round,pad=0.05", facecolor="#334155", edgecolor="none")
        bell_dome = mpatches.Wedge((5.0, 1.75), 0.82, 0, 180, facecolor="#94A3B8", edgecolor="#334155", lw=1.5)
        bell_btn = mpatches.Rectangle((4.82, 2.55), 0.36, 0.24, facecolor="#CBD5E1", edgecolor="#334155", lw=1.2)
        ax.add_patch(bell_base)
        ax.add_patch(bell_dome)
        ax.add_patch(bell_btn)
        ax.plot([2.0, 3.6, 4.7], [4.2, 3.55, 3.0], color=COLORS["navy"], lw=4.5, solid_capstyle="round")
        ax.scatter([4.7], [3.0], color=COLORS["navy"], s=95, zorder=5)
        ax.annotate("", xy=(4.95, 2.8), xytext=(4.65, 3.15), arrowprops=dict(arrowstyle="->", color=COLORS["slate"], lw=2.1))
        ax.text(7.55, 3.55, "Left-side pose\ncoverage gap", fontsize=14.5, fontweight="bold", color=COLORS["navy"], ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=1.1))
    else:
        tray = mpatches.FancyBboxPatch((3.6, 1.15), 2.8, 1.55, boxstyle="round,pad=0.1", facecolor="#DCE3EC", edgecolor="#475569", lw=1.4)
        burger = mpatches.Circle((2.1, 2.0), 0.56, facecolor="#94A3B8", edgecolor="#334155", lw=1.4)
        fries = mpatches.FancyBboxPatch((7.45, 1.42), 0.9, 1.08, boxstyle="round,pad=0.08", facecolor="#64748B", edgecolor="#1E293B", lw=1.4)
        ax.add_patch(tray)
        ax.add_patch(burger)
        ax.add_patch(fries)
        ax.text(5.0, 1.92, "TRAY", fontsize=13.5, fontweight="bold", color="#334155", ha="center", va="center")
        ax.text(2.1, 1.02, "Burger", fontsize=13.5, fontweight="bold", color="#334155", ha="center")
        ax.text(7.9, 1.02, "Fries", fontsize=13.5, fontweight="bold", color="#334155", ha="center")
        ax.annotate("", xy=(4.35, 2.15), xytext=(2.4, 2.7), arrowprops=dict(arrowstyle="->", color=COLORS["navy"], lw=2.3, connectionstyle="arc3,rad=-0.28"))
        ax.annotate("", xy=(5.65, 2.15), xytext=(7.6, 2.7), arrowprops=dict(arrowstyle="->", color=COLORS["navy"], lw=2.3, connectionstyle="arc3,rad=0.28"))
        ax.text(5.0, 3.9, "Dual-arm grasp $\\rightarrow$ place", fontsize=14.5, fontweight="bold", color=COLORS["navy"], ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", lw=1.1))

    ax.text(
        5.0,
        0.54,
        f"[RoboTwin head_camera frame: {task_key}]",
        fontsize=12.8,
        style="italic",
        color=COLORS["muted"],
        ha="center",
        va="center",
    )


def make_tasks_qualitative(data: dict) -> None:
    """Figure 4: Qualitative RoboTwin task comparison (neutral navy headers)."""
    fig = plt.figure(figsize=(347 * MM_TO_IN, 83 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, wspace=0.08, left=0.01, right=0.99, top=0.81, bottom=0.21)

    tasks_meta = [
        ("click_bell", "Task 1: click_bell", "~50–65 steps · Single-stage · Initial coverage gap"),
        ("place_burger_fries", "Task 2: place_burger_fries", "~225 steps · Dual-object · Mid-episode drift"),
    ]

    for idx, (t_key, title, subtitle) in enumerate(tasks_meta):
        ax = fig.add_subplot(gs[0, idx])
        img_path = ASSET_DIR / f"{t_key}.png"
        if img_path.exists():
            im = Image.open(img_path)
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(COLORS["navy"])
                sp.set_linewidth(1.8)
        else:
            _draw_task_placeholder(ax, t_key)

        ax.set_title(title, fontsize=19.5, fontweight="bold", color=COLORS["navy"], pad=6)
        ax.text(
            0.5,
            -0.09,
            subtitle,
            transform=ax.transAxes,
            fontsize=15.5,
            fontweight="bold",
            color=COLORS["ink"],
            ha="center",
            va="top",
        )

    save_figure(fig, "fig_tasks_qualitative")


def main() -> None:
    BUILD_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_frames_comparison(data)
    make_budget_units(data)
    make_mechanism_diagnostics(data)
    make_tasks_qualitative(data)


if __name__ == "__main__":
    main()
