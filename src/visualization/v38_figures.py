"""Paper figures for conditional deliveries during a Hormuz interruption."""
from pathlib import Path
from string import ascii_lowercase

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .industry_figures import calendar_axis, export, paper_style
from .v37_figures import ADAPTIVE, DESIGNS, DESIGN_COLORS, LABELS, MARKERS, design_legend, design_line


WINDOWS = (30, 90)
STAGES = {"frozen": "既有合同", "redesigned": "按预算重订"}
MARKET = "#adb8be"
CERTIFICATE = "#554761"
WAN_TONNES = 10_000


def _title(index, label):
    return f"({ascii_lowercase[index]}) {label}"


def figure_capacity_delivery(summary, dest):
    """Compare window certificate volumes with the two sources of delivered diesel."""
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.8), sharex="col", layout="constrained")
    policies = [LABELS[k] for k in DESIGNS]
    pos = np.arange(len(policies))
    for i, (stage, stage_label) in enumerate(STAGES.items()):
        for j, days in enumerate(WINDOWS):
            ax = axes[i, j]
            panel = summary.loc[(stage, days)].loc[list(DESIGNS)]
            market = panel.market_t.to_numpy() / WAN_TONNES
            contracted = panel.contract_t.to_numpy() / WAN_TONNES
            certified = panel.certified_t.to_numpy() / WAN_TONNES
            ax.barh(pos - .12, market, color=MARKET, height=.39)
            ax.barh(pos - .12, contracted, left=market, color=ADAPTIVE, height=.39)
            ax.hlines(pos + .23, 0., certified, color=CERTIFICATE, linewidth=.85)
            ax.scatter(certified, pos + .23, marker="D", facecolor="white",
                       edgecolor=CERTIFICATE, linewidth=.9, s=16, clip_on=False, zorder=3)
            ax.set(title=_title(2*i + j, f"{stage_label}，{days}天"),
                   yticks=pos, yticklabels=policies, ylim=(pos[-1]+.6, -.55))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
            if i == 1:
                ax.set_xlabel("柴油（万吨／次封锁）")

    for j, days in enumerate(WINDOWS):
        panel = summary.xs(days, level="window_days")
        upper = panel[["certified_t", "total_t"]].max().max() / WAN_TONNES
        axes[0, j].set_xlim(0., 1.06 * upper if upper > 0. else 1.)

    handles = [
        Patch(facecolor=MARKET, label="市场自发交付"),
        Patch(facecolor=ADAPTIVE, label="合同追加交付"),
        Line2D([], [], color=CERTIFICATE, lw=.85, marker="D", mfc="white", ms=4,
               label="核证日能力 × 窗口天数"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.suptitle("各年度若发生一次封锁，核证能力与实际交付的平均水平", fontsize=11)
    export(fig, dest, "fig01_capacity_delivery", version="V3.8")


def figure_extra_coverage(summary, dest):
    """Paired gains relative to S0 and shares of the national diesel shortfall."""
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.35), layout="constrained")
    for j, days in enumerate(WINDOWS):
        gain_ax, cover_ax = axes[:, j]
        gain_ax.axvline(0., color="#777777", ls=":", lw=.8)
        gap = summary.loc[("frozen", days), "demand_t"].iloc[0] / WAN_TONNES
        for i, stage in enumerate(STAGES):
            offset = (-.15, .15)[i]
            for p, design in enumerate(DESIGNS):
                row = summary.loc[(stage, days, design)]
                color = DESIGN_COLORS[design]
                marker = dict(marker=MARKERS[design], ms=4.5, color=color, mew=.9,
                              mfc="white" if stage == "frozen" else color)
                cover_ax.plot(row.coverage, p + offset, ls="none", **marker)
                if design != "S0":
                    value, lo, hi = row[["extra_vs_S0_t", "extra_vs_S0_lo", "extra_vs_S0_hi"]].to_numpy(float)
                    gain_ax.errorbar(value/WAN_TONNES, p - 1 + offset, ls="none", linewidth=1.,
                                     xerr=np.array([[value-lo], [hi-value]]).clip(0.) / WAN_TONNES,
                                     capsize=2.2, **marker)
        gain_ax.set(title=_title(j, f"{days}天相对 S0 的额外交付"),
                    xlabel="柴油（万吨／次封锁，配对95%区间）",
                    yticks=np.arange(4), yticklabels=[LABELS[k] for k in DESIGNS[1:]],
                    ylim=(3.5, -.5))
        cover_ax.set(title=_title(j+2, f"{days}天，占{gap:,.2f}万吨缺口的比例"),
                     xlabel="实际增供占全国柴油净缺口",
                     yticks=np.arange(5), yticklabels=[LABELS[k] for k in DESIGNS],
                     ylim=(4.5, -.5))
        cover_ax.set_xlim(left=0.)
        cover_ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        for ax in (gain_ax, cover_ax):
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))

    handles = [Line2D([], [], ls="none", marker="o", color="#555", mfc=face, ms=4.5, label=label)
               for face, label in zip(("white", "#555"), STAGES.values())]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    fig.suptitle("各年度若发生一次封锁，政策增供与全国缺口覆盖率", fontsize=11)
    export(fig, dest, "fig02_extra_coverage", version="V3.8")


def figure_annual_delivery(annual, dest):
    """Keep each calendar year's fleet and pre-interruption decisions intact."""
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.45), sharex=True, sharey="col", layout="constrained")
    for i, (stage, stage_label) in enumerate(STAGES.items()):
        for j, days in enumerate(WINDOWS):
            ax = axes[i, j]
            rows = annual[(annual.stage == stage) & (annual.window_days == days)]
            totals = rows.pivot(index="year", columns="design", values="total_t").sort_index()
            # Offset markers so visually coincident series retain distinct symbols.
            for k, design in enumerate(("adaptive", *DESIGNS[:-1])):
                line, = design_line(ax, totals.index, totals[design] / WAN_TONNES, design)
                line.set_markevery((k, len(DESIGNS)))
            calendar_axis(ax, totals.index)
            ax.set(title=_title(2*i + j, f"{stage_label}，{days}天"),
                   ylabel="柴油（万吨／次封锁）")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            if i == 0:
                ax.set_xlabel("")
    for j, days in enumerate(WINDOWS):
        upper = annual.loc[annual.window_days.eq(days), "total_t"].max() / WAN_TONNES
        axes[0, j].set_ylim(0., 1.06 * upper if upper > 0. else 1.)
    design_legend(fig)
    fig.suptitle("若在该年发生一次封锁，行业实际追加交付的柴油", fontsize=11)
    export(fig, dest, "fig03_annual_delivery", version="V3.8")


def plot_v38(tables_dir, figures_dir):
    """Recreate the three V3.8 figures from the archived Monte Carlo summaries."""
    paper_style()
    folder = Path(tables_dir)
    summary = pd.read_csv(folder / "summary.csv").set_index(["stage", "window_days", "design"]).sort_index()
    figure_capacity_delivery(summary, figures_dir)
    figure_extra_coverage(summary, figures_dir)
    figure_annual_delivery(pd.read_csv(folder / "annual.csv"), figures_dir)
