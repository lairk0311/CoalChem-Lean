"""Observed project utilisation and the ordinary-load mechanism for V3.5."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

from .load_style import save


def _observed_utilization(evidence, figures_dir):
    names = {
        "ningmei": "宁煤",
        "yitai_hangjin": "伊泰杭锦旗",
        "luan": "潞安一期",
        "yitai_demo": "伊泰示范线",
    }
    years = ["2020", "2021", "2022"]
    observations = evidence.loc[
        evidence.project_id.isin(names) & evidence.period.isin(years)
        & evidence.metric.eq("年产能利用率") & evidence.unit.eq("%")
    ]
    matrix = observations.pivot(index="project_id", columns="period", values="value_low")
    matrix = matrix.reindex(index=list(names), columns=years)
    if (matrix.isna().any().any() or observations.source_url.nunique() != 1
            or not observations.value_low.eq(observations.value_high).all()):
        raise ValueError("Figure 1 requires twelve reported point values from one disclosure.")

    fig, ax = plt.subplots(figsize=(8.0, 3.65))
    fig.subplots_adjust(left=.105, right=.985, top=.80, bottom=.14)
    positions = np.arange(len(names))
    width = .246
    colors = ["#738891", "#386a98", "#287a65"]
    hatches = ["", "//", ""]
    for i, year in enumerate(years):
        bars = ax.bar(positions + (i - 1) * width, matrix[year], width * .91,
                      label=year + "年", color=colors[i], edgecolor="white",
                      linewidth=.5, hatch=hatches[i], zorder=2)
        labels = [f"{v:g}" for v in matrix[year]]
        ax.bar_label(bars, labels, padding=2, fontsize=7.8,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": .45})
    ax.axhline(100., color="#545d61", lw=1., ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(positions, names.values())
    ax.set_ylabel("年度产能利用率（%）")
    ax.set_ylim(0, 147)
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.25, lw=.65)
    ax.legend(loc="lower left", bbox_to_anchor=(0., 1.015), ncol=3, frameon=False,
              borderaxespad=0., handlelength=1.4, columnspacing=1.55)
    ax.text(1., 1.055, "虚线为公称年产能的100%", ha="right", va="bottom",
            transform=ax.transAxes, fontsize=8.5, color="#434d50")
    save(fig, figures_dir, "fig01_observed_utilization")


def _market_load(projects, paths, figures_dir):
    capacities = projects.set_index("project_id").design_capacity_tpy
    loads = paths.pivot(index=["price_seed", "year"], columns="project_id", values="normal_load")
    if set(loads.columns) != set(capacities.index) or loads.isna().any().any():
        raise ValueError("Figure 2 needs a complete year-by-project ordinary-load panel.")
    industry_load = 100. * loads.dot(capacities.reindex(loads.columns)) / capacities.sum()
    margins = paths.groupby(["price_seed", "year"]).unit_margin_yuan_t.first()
    series = pd.concat([margins.rename("margin"), industry_load.rename("load")], axis=1)
    seeds = series.index.get_level_values("price_seed").unique()
    first = series.loc[min(seeds)].sort_index()
    years = first.index.to_numpy()
    bounds = series.groupby(level="year").quantile([.25, .75]).unstack()

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.0), sharex=True)
    fig.subplots_adjust(left=.125, right=.98, top=.865, bottom=.12, hspace=.39)
    color, shade = "#235b75", "#c6dee2"
    for ax, metric, title, unit in [
        (axes[0], "margin", "(a) 油煤价格对应的单位销售毛利", "元/吨综合产品"),
        (axes[1], "load", "(b) 七家项目按公称产能加权的正常负荷", "负荷（%）"),
    ]:
        ax.fill_between(years, bounds[(metric, .25)], bounds[(metric, .75)],
                        color=shade, step="mid" if metric == "load" else None,
                        label=f"{len(seeds)}条模拟路径的第25至75百分位")
        ax.plot(years, first[metric], color=color, marker="o", mfc="white",
                mew=1.15, ms=4.0, lw=1.7, zorder=3,
                drawstyle="steps-mid" if metric == "load" else "default",
                label=f"固定路径（种子{min(seeds)}）")
        ax.set_title(title, loc="left", fontsize=10.5, pad=5)
        ax.set_ylabel(unit)
        ax.grid(axis="y", color="#8e9c9f", alpha=.26, lw=.65)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2,
               bbox_to_anchor=(.53, .99), frameon=False, handlelength=2.4,
               columnspacing=2.0)
    axes[0].axhline(0, color="#677477", lw=.8, ls="--")
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[1].set_ylim(-7, 109)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    axes[1].set_xlabel("模拟年份")
    if len(years) <= 18:
        axes[1].set_xticks(years)
    else:
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    axes[1].set_xlim(years.min() - .2, years.max() + .2)
    shut = first.index[np.isclose(first.load, 0.)]
    if not shut.empty:
        year = shut[0]
        right = year < np.median(years)
        axes[1].annotate("七家暂时停产", xy=(year, 0.), xycoords="data",
                         xytext=(24 if right else -24, 16), textcoords="offset points",
                         ha="left" if right else "right", color=color, fontsize=8.5,
                         arrowprops={"arrowstyle": "-", "color": color, "lw": .8})
    save(fig, figures_dir, "fig02_market_load")


def plot_context(repo_root, tables_dir, figures_dir):
    """Render figures 1 and 2 from archived source evidence and model tables."""
    root = Path(repo_root)
    evidence = pd.read_csv(root / "experiments/v35/load_evidence.csv", dtype={"period": str})
    projects = pd.read_csv(root / "experiments/v34/projects.csv")
    paths = pd.read_csv(Path(tables_dir) / "load_paths.csv")
    _observed_utilization(evidence, figures_dir)
    _market_load(projects, paths, figures_dir)
