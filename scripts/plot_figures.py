#!/usr/bin/env python3
"""Regenerate paper figures (Fig 2, Fig 3, Fig 4, SFig 1) from scripts/source_data/*.csv.

Outputs are written to scripts/output/{pdf,svg,png}.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = SCRIPT_DIR / "source_data"
OUT_DIR = SCRIPT_DIR / "output"
SINGLE_COLUMN_WIDTH_IN = 3.30

OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
BLACK = "#222222"
MID_GRAY = "#737373"
LIGHT_GRAY = "#B8B8B8"
PALE_GRAY = "#F2F2F2"
PALE_ORANGE = "#FFF1D6"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "STIXGeneral",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 7.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.2,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": True,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }
)


def save_figure(fig: mpl.figure.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def add_panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=BLACK,
        clip_on=False,
    )


def build_fig2() -> None:
    """Figure 2: correct-seat-count distribution on held-out Werewolf."""
    df = pd.read_csv(SOURCE_DIR / "Fig2_correct_seat_distribution.csv")
    methods = [
        "CABAL (full)",
        "Self-consistency (SC-CoT)",
        "CSP4SDG (adapted)",
        "Language, no quota",
    ]
    counts = (
        df.groupby(["method", "correct_seats"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=methods, columns=range(10), fill_value=0)
    )
    percentages = counts / 1_100 * 100

    styles = {
        "CABAL (full)": dict(label="CABAL", color=BLUE, marker="o", linestyle="-", linewidth=1.8, markersize=3.7, zorder=5),
        "Self-consistency (SC-CoT)": dict(label="SC-CoT", color=SKY, marker="s", linestyle="--", linewidth=1.35, markersize=3.4, zorder=4),
        "CSP4SDG (adapted)": dict(label="CSP4SDG", color=MID_GRAY, marker="^", linestyle=":", linewidth=1.45, markersize=3.7, zorder=3),
        "Language, no quota": dict(label="Language, no quota", color=VERMILION, marker="D", linestyle="-.", linewidth=1.45, markersize=3.3, zorder=6),
    }

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH_IN, 2.55))
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.18, top=0.78)

    ax.axvspan(7.72, 8.28, color=PALE_ORANGE, zorder=0)
    for method in methods:
        ax.plot(np.arange(10), percentages.loc[method].to_numpy(), **styles[method])

    no_quota_8 = float(percentages.loc["Language, no quota", 8])
    ax.annotate(
        "Quota fingerprint:\n8/9 only without quota",
        xy=(8, no_quota_8),
        xytext=(4.6, 29.5),
        fontsize=7.0,
        color=VERMILION,
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "-|>", "color": MID_GRAY, "lw": 0.8, "shrinkA": 1, "shrinkB": 3},
    )

    ax.set_xlim(-0.25, 9.25)
    ax.set_ylim(0, 41.5)
    ax.set_xticks(range(10))
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Correctly inferred seats (out of 9)")
    ax.set_ylabel("Games (%)")
    ax.axhline(0, color=BLACK, linewidth=0.7)
    ax.legend(
        ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 1.015),
        columnspacing=1.1, handlelength=2.5, handletextpad=0.45, borderaxespad=0,
    )
    ax.text(0.985, 0.975, "Held-out Werewolf · $n=1{,}100$", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.0, color=MID_GRAY)
    save_figure(fig, "Fig2_correct_seat_distribution")


def build_fig3() -> None:
    """Figure 3: RIA, exact-match, and legality effects of ablations."""
    df = pd.read_csv(SOURCE_DIR / "Fig3_ablation_components.csv")
    display_order = [
        "No language audit",
        "Language + quota only",
        "Language, no quota",
        "Edge shuffle",
        "No semantic channel",
        "CABAL (full)",
    ]
    agg = df.drop_duplicates("method").set_index("method").reindex(display_order)

    y = np.arange(len(display_order))
    ria_delta = agg["aggregate_delta_RIA_pp"].to_numpy(dtype=float)
    ria_low = agg["RIA_CI_low_pp"].to_numpy(dtype=float)
    ria_high = agg["RIA_CI_high_pp"].to_numpy(dtype=float)
    exact_delta = agg["aggregate_delta_Exact_pp"].to_numpy(dtype=float)
    exact_low = agg["Exact_bootstrap_CI_low_pp"].to_numpy(dtype=float)
    exact_high = agg["Exact_bootstrap_CI_high_pp"].to_numpy(dtype=float)
    legal = agg["aggregate_Legal_percent"].to_numpy(dtype=float)

    row_colors = [VERMILION, SKY, ORANGE, PURPLE, GREEN, BLUE]
    row_hatches = ["////", "", "\\\\\\", "xx", "..", ""]

    fig, axes = plt.subplots(
        1, 3, figsize=(7.00, 3.15), sharey=True,
        gridspec_kw={"width_ratios": [1.13, 1.13, 0.85], "wspace": 0.16},
    )
    fig.subplots_adjust(left=0.235, right=0.988, bottom=0.25, top=0.82)

    no_quota_y = display_order.index("Language, no quota")
    for ax in axes:
        ax.axhspan(no_quota_y - 0.48, no_quota_y + 0.48, color=PALE_ORANGE, zorder=0)
        ax.axhline(len(display_order) - 1.5, color="#D8D8D8", lw=0.65, zorder=0)

    ax = axes[0]
    bars_a = ax.barh(y, ria_delta, height=0.58,
                     color=[mpl.colors.to_rgba(c, 0.72) for c in row_colors],
                     edgecolor=row_colors, linewidth=0.8, zorder=2)
    for bar, hatch in zip(bars_a, row_hatches):
        bar.set_hatch(hatch)
    ax.errorbar(ria_delta, y, xerr=np.vstack([ria_delta - ria_low, ria_high - ria_delta]),
                fmt="none", ecolor=BLACK, elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=4)
    for i, method in enumerate(display_order[:-1]):
        p = float(agg.loc[method, "Holm_p_RIA"])
        mark = "***" if p < 0.001 else "n.s."
        ax.text(ria_high[i] + 0.45, y[i], mark, ha="left", va="center",
                fontsize=7.0, color=BLACK if p < 0.05 else MID_GRAY)
    ax.axvline(0, color=BLACK, linewidth=0.75)
    ax.set_xlim(-0.3, 19.8)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("Full − variant RIA (pp)")
    ax.set_title("RIA loss", loc="left", fontweight="bold")
    add_panel_label(ax, "(a)")

    ax = axes[1]
    bars_b = ax.barh(y, exact_delta, height=0.58,
                     color=[mpl.colors.to_rgba(c, 0.72) for c in row_colors],
                     edgecolor=row_colors, linewidth=0.8, zorder=2)
    for bar, hatch in zip(bars_b, row_hatches):
        bar.set_hatch(hatch)
    ax.errorbar(exact_delta, y, xerr=np.vstack([exact_delta - exact_low, exact_high - exact_delta]),
                fmt="none", ecolor=BLACK, elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=4)
    ax.axvline(0, color=BLACK, linewidth=0.75)
    ax.set_xlim(-2.4, 21.0)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Full − variant Exact (pp)")
    ax.set_title("Whole-world loss", loc="left", fontweight="bold")
    add_panel_label(ax, "(b)")

    ax = axes[2]
    bars_c = ax.barh(y, legal, height=0.58,
                     color=[mpl.colors.to_rgba(c, 0.72) for c in row_colors],
                     edgecolor=row_colors, linewidth=0.8, zorder=2)
    for bar, hatch in zip(bars_c, row_hatches):
        bar.set_hatch(hatch)
    for i, value in enumerate(legal):
        x_pos = value - 3.0 if value > 70 else value + 3.0
        ha = "right" if value > 70 else "left"
        color = "white" if value > 70 else VERMILION
        ax.text(x_pos, y[i], f"{value:.2f}" if i == no_quota_y else f"{value:.1f}",
                ha=ha, va="center", fontsize=7.0,
                fontweight="bold" if i == no_quota_y else "normal", color=color, zorder=5)
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Legal assignments (%)")
    ax.set_title("Joint validity", loc="left", fontweight="bold")
    add_panel_label(ax, "(c)")

    axes[0].set_yticks(y, labels=display_order)
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0, labelleft=False)

    fig.text(0.61, 0.105,
             "Removing quota: +0.60 pp RIA vs. language + quota, but −8.45 pp Exact and only 17.55% legal.",
             ha="center", va="center", fontsize=7.0, color=VERMILION)
    fig.text(0.235, 0.025,
             "95% CIs are unadjusted; significance symbols use Holm-adjusted paired permutation tests\n"
             "(*** $p<.001$; n.s. $p=.0996$). Exact: paired bootstrap (10,000 resamples); 6/7 variants shown; duplicate full omitted.",
             ha="left", va="bottom", fontsize=7.0, color=MID_GRAY)
    save_figure(fig, "Fig3_ablation_components")


def build_fig4() -> None:
    """Figure 4: Mafia metric-dependent ranks and paired differences."""
    df = pd.read_csv(SOURCE_DIR / "Fig4_mafia_rank_inversion.csv")
    methods = [
        "CABAL", "Self-consistency (SC-CoT)", "CoT", "ReAct",
        "LLM-Global", "CSP4SDG (adapted)", "LaBToM (adapted)", "BIRD (adapted)",
    ]
    comparator_order = [
        "LLM-Global", "BIRD (adapted)", "ReAct", "Self-consistency (SC-CoT)",
        "CoT", "CSP4SDG (adapted)", "LaBToM (adapted)",
    ]
    short = {
        "CABAL": "CABAL", "Self-consistency (SC-CoT)": "SC-CoT", "CoT": "CoT",
        "ReAct": "ReAct", "LLM-Global": "LLM-Global", "CSP4SDG (adapted)": "CSP4SDG",
        "LaBToM (adapted)": "LaBToM", "BIRD (adapted)": "BIRD",
    }
    agg = df.drop_duplicates("method").set_index("method").reindex(methods)

    fig = plt.figure(figsize=(7.00, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.47, 1.04, 1.08],
                          left=0.09, right=0.988, bottom=0.19, top=0.77, wspace=0.34)
    ax_rank = fig.add_subplot(gs[0, 0])
    ax_ria = fig.add_subplot(gs[0, 1])
    ax_exact = fig.add_subplot(gs[0, 2], sharey=ax_ria)

    highlight = {"CABAL": (BLUE, 2.1, 5), "CoT": (ORANGE, 1.5, 4)}
    for method in methods:
        left_y = int(agg.loc[method, "RIA_rank"])
        right_y = int(agg.loc[method, "Exact_rank"])
        color, lw, z = highlight.get(method, (LIGHT_GRAY, 0.95, 2))
        ax_rank.plot([0, 1], [left_y, right_y], color=color, lw=lw, zorder=z)
        ax_rank.scatter([0, 1], [left_y, right_y], s=24 if method == "CABAL" else 15,
                        marker="o" if method != "CoT" else "s",
                        facecolor=color if method in highlight else "white",
                        edgecolor=color if method in highlight else MID_GRAY,
                        linewidth=0.8, zorder=z + 1)
        left_weight = "bold" if method == "CABAL" else "normal"
        ax_rank.text(-0.055, left_y, short[method], ha="right", va="center",
                     fontsize=7.0, fontweight=left_weight,
                     color=color if method in highlight else BLACK)
        if method == "BIRD (adapted)":
            xytext = (1.055, right_y - 0.17)
        elif method == "Self-consistency (SC-CoT)":
            xytext = (1.055, right_y + 0.17)
        else:
            xytext = (1.055, right_y)
        ax_rank.annotate(
            short[method], xy=(1, right_y), xytext=xytext, ha="left", va="center",
            fontsize=7.0, fontweight=left_weight,
            color=color if method in highlight else BLACK,
            arrowprops={"arrowstyle": "-", "color": LIGHT_GRAY, "lw": 0.55, "shrinkA": 1, "shrinkB": 2}
            if method in {"BIRD (adapted)", "Self-consistency (SC-CoT)"} else None,
        )

    ax_rank.set_xlim(-0.68, 1.63)
    ax_rank.set_ylim(8.55, 0.45)
    ax_rank.set_xticks([0, 1], labels=["RIA rank", "Exact rank"])
    ax_rank.set_yticks(range(1, 9))
    ax_rank.set_ylabel("Rank within Mafia-UCB (1 = best)")
    ax_rank.tick_params(axis="x", length=0, pad=5)
    ax_rank.spines["left"].set_visible(False)
    ax_rank.spines["bottom"].set_visible(False)
    ax_rank.tick_params(axis="y", length=0)
    ax_rank.set_title("Metric-dependent ordering", loc="left", fontweight="bold")
    add_panel_label(ax_rank, "(a)")
    ax_rank.text(1.48, 7.0, "tie", ha="left", va="center", color=MID_GRAY, fontsize=7.0)

    y = np.arange(len(comparator_order))
    ria_delta = agg.loc[comparator_order, "aggregate_delta_RIA_pp"].to_numpy(dtype=float)
    ria_low = agg.loc[comparator_order, "RIA_CI_low_pp"].to_numpy(dtype=float)
    ria_high = agg.loc[comparator_order, "RIA_CI_high_pp"].to_numpy(dtype=float)
    ria_sig = agg.loc[comparator_order, "Holm_p_RIA"].to_numpy(dtype=float) < 0.05

    for i in range(len(y)):
        if i % 2 == 0:
            ax_ria.axhspan(i - 0.47, i + 0.47, color=PALE_GRAY, zorder=0)
        color = BLUE if ria_sig[i] else MID_GRAY
        ax_ria.hlines(y[i], ria_low[i], ria_high[i], color=color, lw=1.15, zorder=2)
        ax_ria.plot([ria_low[i], ria_high[i]], [y[i], y[i]], "|", color=color, markersize=5, markeredgewidth=0.8, zorder=3)
        ax_ria.scatter(ria_delta[i], y[i], s=25, marker="o",
                       facecolor=color if ria_sig[i] else "white", edgecolor=color, linewidth=0.9, zorder=4)
    ax_ria.axvline(0, color=BLACK, lw=0.75, zorder=1)
    ax_ria.set_xlim(-6.8, 12.8)
    ax_ria.set_xticks([-5, 0, 5, 10])
    ax_ria.set_xlabel("CABAL − method RIA (pp)")
    ax_ria.set_yticks(y, labels=[short[m] for m in comparator_order])
    ax_ria.set_ylim(len(y) - 0.5, -0.5)
    ax_ria.set_title("Paired RIA difference", loc="left", fontweight="bold")
    add_panel_label(ax_ria, "(b)")
    llm_idx = comparator_order.index("LLM-Global")
    ax_ria.text(ria_high[llm_idx] + 0.35, llm_idx, "$p_{\\mathrm{Holm}}=.008$",
                ha="left", va="center", fontsize=7.0, color=BLUE)

    exact_values = agg.loc[comparator_order, "aggregate_delta_Exact_pp"].to_numpy(dtype=float)
    exact_low = agg.loc[comparator_order, "Exact_bootstrap_CI_low_pp"].to_numpy(dtype=float)
    exact_high = agg.loc[comparator_order, "Exact_bootstrap_CI_high_pp"].to_numpy(dtype=float)
    exact_supported = (exact_low > 0) | (exact_high < 0)
    for i in range(len(y)):
        if i % 2 == 0:
            ax_exact.axhspan(i - 0.47, i + 0.47, color=PALE_GRAY, zorder=0)
        color = ORANGE if exact_supported[i] else MID_GRAY
        ax_exact.hlines(y[i], exact_low[i], exact_high[i], color=color, lw=1.15, zorder=2)
        ax_exact.plot([exact_low[i], exact_high[i]], [y[i], y[i]], "|", color=color, markersize=5, markeredgewidth=0.8, zorder=3)
        ax_exact.scatter(exact_values[i], y[i], s=25, marker="s",
                         facecolor=color if exact_supported[i] else "white", edgecolor=color, linewidth=0.9, zorder=4)
    ax_exact.axvline(0, color=BLACK, lw=0.75, zorder=1)
    ax_exact.set_xlim(-25.5, 46.5)
    ax_exact.set_xticks([-20, 0, 20, 40])
    ax_exact.set_xlabel("CABAL − method Exact (pp)")
    ax_exact.tick_params(axis="y", length=0, labelleft=False)
    ax_exact.set_title("Paired whole-world difference", loc="left", fontweight="bold")
    add_panel_label(ax_exact, "(c)")
    secondary = ax_exact.secondary_xaxis("top", functions=(lambda pp: pp * 44 / 100, lambda games: games * 100 / 44))
    secondary.set_xticks([-10, 0, 10, 20])
    secondary.set_xlabel("Game difference (1 game = 2.27 pp)", labelpad=2)
    secondary.tick_params(labelsize=7.0, pad=1.5, length=2.4)

    fig.text(0.09, 0.03,
             "Mafia-UCB, $n=44$; paired game-level differences (CABAL − method). "
             "RIA: reported unadjusted 95% CIs;\nonly LLM-Global is Holm-significant. "
             "Exact: descriptive paired bootstrap CIs (10,000 resamples); open markers cross zero.",
             ha="left", va="bottom", fontsize=7.0, color=MID_GRAY)
    save_figure(fig, "Fig4_mafia_rank_inversion")


def build_sfig1() -> None:
    """Supplementary Figure 1: aggregate development-set weight sweep."""
    sweep = pd.read_csv(SOURCE_DIR / "SFig1_weight_sweep.csv").sort_values("weight")
    x = sweep["weight"].to_numpy(dtype=float)
    ria_delta = sweep["RIA_delta_pp_from_weight_0"].to_numpy(dtype=float)
    macro_delta = sweep["MacroF1_delta_pp_from_weight_0"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH_IN, 2.60))
    fig.subplots_adjust(left=0.16, right=0.965, bottom=0.31, top=0.78)

    ax.plot(x, ria_delta, color=BLUE, marker="o", linestyle="-", linewidth=1.55, markersize=3.5, label="RIA", zorder=3)
    ax.plot(x, macro_delta, color=ORANGE, marker="s", linestyle="--", linewidth=1.45, markersize=3.4, label="Macro-F1", zorder=3)
    ax.axvline(1.0, color=MID_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax.scatter([1.0], [macro_delta[-1]], marker="*", s=70, facecolor=ORANGE, edgecolor=BLACK, linewidth=0.45, zorder=5)
    ax.annotate("selected", xy=(1.0, macro_delta[-1]), xytext=(0.78, 1.10),
                ha="left", va="center", fontsize=7.0, color=BLACK,
                arrowprops={"arrowstyle": "-|>", "color": MID_GRAY, "lw": 0.7, "shrinkA": 1, "shrinkB": 3})

    ax.set_xlim(-0.035, 1.065)
    ax.set_ylim(-0.04, 1.18)
    ax.set_xticks([0, 0.1, 0.2, 0.25, 1 / 3, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", ".1", ".2", ".25", "⅓", ".5", ".75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Relational-correction weight")
    ax.set_ylabel("Gain over weight 0 (pp)")
    ax.axhline(0, color=BLACK, linewidth=0.7)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.02), ncol=2,
              handlelength=2.4, columnspacing=1.2, borderaxespad=0)
    ax.text(1.0, 1.04, "Development sweep · $n=600$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.0, color=MID_GRAY)
    fig.text(0.16, 0.035,
             "Aggregate across seeds 42/43/44.\n"
             "Seed-level values were not retained; accordingly,\nno uncertainty band is inferred.",
             ha="left", va="bottom", fontsize=7.0, color=MID_GRAY)
    save_figure(fig, "SFig1_weight_sweep")


def main() -> None:
    build_fig2()
    build_fig3()
    build_fig4()
    build_sfig1()
    print(f"Generated four figure bundles in: {OUT_DIR}")


if __name__ == "__main__":
    main()
