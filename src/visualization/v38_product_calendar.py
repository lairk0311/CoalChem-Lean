"""Plot the annual project roadmap and finished-product supply during a 90-day call."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from .industry_figures import calendar_axis, export, paper_style


def plot_product_calendar(products_dir):
    """Rebuild the paper figure from the annual and July window accounting tables."""
    folder = Path(products_dir)
    annual = pd.read_csv(folder / "annual_capacity.csv")
    windows = pd.read_csv(folder / "window_supply.csv")
    baseline = annual.loc[annual.scenario.eq("baseline")].sort_values("year")
    july = windows.loc[windows.scenario.eq("baseline") & windows.window_days.eq(90)].sort_values("year")
    closing = annual.pivot(index="year", columns="scenario", values="closing_capacity_wan_tpy").sort_index()
    # The year before the projection supplies the seven-project starting point.
    first = baseline.iloc[0]
    closing.loc[int(first.year) - 1] = first.opening_capacity_wan_tpy
    closing = closing.sort_index()

    paper_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.35), layout="constrained")
    blue, pale_blue, supply, residual = "#287ca3", "#c6dfe9", "#318678", "#e6ded5"
    years = closing.index.to_numpy()
    left.fill_between(years, closing.min(axis=1).to_numpy(), closing.max(axis=1).to_numpy(),
                      color=pale_blue, step="post", label="投产情景范围")
    left.step(years, closing["baseline"], where="post", color=blue, marker="o",
              ms=2.4, mfc="white", mew=.7, label="基准投产时间表")
    demand = first.annual_gap_wan_t
    left.axhline(demand, color="#535353", linewidth=1.1, linestyle="--")
    left.text(years[0]+.35, demand+70, f"全国成品油年化缺口  {demand:,.2f}",
              fontsize=8, va="bottom", color="#3b3b3b")
    left.annotate(f"期初 {first.opening_capacity_wan_tpy:,.0f}",
                  (years[0], first.opening_capacity_wan_tpy), xytext=(3, -11),
                  textcoords="offset points", fontsize=8, color=blue)
    left.annotate(f"{closing['baseline'].iloc[-1]:,.0f}",
                  (years[-1], closing["baseline"].iloc[-1]), xytext=(-1, 5),
                  textcoords="offset points", ha="right", fontsize=8.5, color=blue)
    left.set(title="(a) 各年末累计投产的名义产能", ylabel="万吨／年",
             ylim=(0, demand*1.14))
    calendar_axis(left, years)

    years = july.year.to_numpy()
    tonnes = july.supply_wan_t.to_numpy()
    gaps = july.gap_wan_t.to_numpy()
    right.bar(years, tonnes, width=.75, color=supply, label="可供成品油")
    right.bar(years, gaps-tonnes, bottom=tonnes, width=.75, color=residual, label="剩余缺口")
    right.axhline(gaps[0], color="#535353", linewidth=1.1, linestyle="--")
    right.text(years[0]+.05, gaps[0]+gaps[0]*.025, f"90 天全国缺口  {gaps[0]:,.2f}",
               va="bottom", fontsize=8, color="#3b3b3b")
    last = july.iloc[-1]
    right.text(.98, .03, f"远期覆盖 {last.coverage:.1%}", transform=right.transAxes,
               ha="right", va="bottom", color="#134e46", fontsize=8.5,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3})
    right.set(title="(b) 基准投产情景下 7 月起 90 天的满产供给",
              ylabel="万吨／90 天", ylim=(0, np.max(gaps)*1.14))
    calendar_axis(right, years)
    right.set_xlim(years[0]-.6, years[-1]+.6)
    roadmap_lines, roadmap_labels = left.get_legend_handles_labels()
    volumes, volume_labels = right.get_legend_handles_labels()
    fig.legend(roadmap_lines + volumes, roadmap_labels + volume_labels,
               loc="outside lower center", ncol=4)

    for ax in (left, right):
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    export(fig, folder / "figures", "fig01_product_calendar", version="V3.8")
