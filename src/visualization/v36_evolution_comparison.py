"""Participation dynamics and conditional drift for the finite-firm reserve game."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd

from .industry_figures import COLORS, POLICIES, SYMBOLS, calendar_axis, export, paper_style


PANEL_TAGS = ("a", "b", "c", "d")
STARTS = (
    ("none", "期初 0 家", "-", "o"),
    ("two", "期初 2 家", "--", "s"),
    ("all_potential", "期初 5 家", ":", "^"),
)


def _trajectory(starts, dest):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.25), sharex=True, sharey=True, layout="constrained")
    for seq, (ax, pol) in enumerate(zip(axes.flat, POLICIES)):
        data = starts[starts.policy == pol]
        calendar_axis(ax, sorted(data.year.unique()))
        ax.set_title(f"({PANEL_TAGS[seq]}) {pol}")
        for start, _, ls, marker in reversed(STARTS):
            df = data[data.start == start].sort_values("year")
            ax.plot(df.year, df.signed_share_mean, linestyle=ls, marker=marker,
                    markevery=[0, 1, 2], markersize=3.5, lw=1.25, color=COLORS[pol],
                    markerfacecolor="white", markeredgewidth=.8)
        ax.set_ylim(-.014, .76)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
        if seq < 2:
            ax.set_xlabel("")
        if seq % 2 == 0:
            ax.set_ylabel("签约项目比例")
    legend = [Line2D([0], [0], color="#454545", lw=1.25, ls=ls, marker=marker,
                     markerfacecolor="white", markersize=3.5, label=label)
              for _, label, ls, marker in STARTS]
    fig.legend(handles=legend, loc="outside lower center", ncol=3)
    export(fig, dest, "fig09_initial_declarations")


def _drift(drift, dest):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.1), sharex=True, sharey=True, layout="constrained")
    for seq, (ax, pol) in enumerate(zip(axes.flat, POLICIES)):
        panel = drift[drift.policy == pol].sort_values("initial_signed")
        data = panel.groupby("initial_signed").drift_share.agg(["mean", "min", "max"]) * 100
        color = COLORS[pol]
        ax.axhline(0, ls=":", lw=.8, color="#555555")
        ax.vlines(data.index, data["min"], data["max"], color=color, lw=2.0, alpha=.7)
        ax.scatter(panel.initial_signed, panel.drift_share * 100,
                   marker=".", color=color, alpha=.4, s=10, linewidths=0)
        ax.plot(data.index, data["mean"], marker=SYMBOLS[pol], ls="--", color=color,
                markerfacecolor="white", markersize=4.0, markeredgewidth=.85)
        ax.set_title(f"({PANEL_TAGS[seq]}) {pol}")
        ax.set_xlim(-.2, float(data.index.max())+.2)
        ax.set_xticks(data.index)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if seq % 2 == 0:
            ax.set_ylabel("评审后占比变化（百分点）")
        if seq >= 2:
            ax.set_xlabel("期初签约声明项目数（七家存量厂）")
    export(fig, dest, "fig10_conditional_contract_drift")


def figure_evolution_comparison(tables_dir, figures_dir):
    """Build both diagnostics with the rest of the V3.6 figure style."""
    paper_style()
    tables = Path(tables_dir)
    _trajectory(pd.read_csv(tables / "evolution_starts.csv"), figures_dir)
    _drift(pd.read_csv(tables / "evolution_drift.csv"), figures_dir)
