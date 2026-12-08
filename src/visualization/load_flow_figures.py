"""Show how annual contract balances reflect eligibility and policy incentives."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.visualization.load_style import save


def plot_load_flows(tables_dir, figures_dir):
    """Plot two policy ledgers and the physical circumstances they share."""
    frame = pd.read_csv(Path(tables_dir) / "flow_annual.csv")
    physical = frame[frame.policy == "S0"].sort_values("year")
    years = physical.year.to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(8.3, 6.8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.08, 1.08]})
    fig.subplots_adjust(left=.18, right=.975, top=.94, bottom=.14, hspace=.55)
    ax = axes[0]
    rows = np.vstack([physical.at_full_load, physical.temporarily_idle,
                      physical.eligible_projects, physical.gap_after_market_t / 1e4])
    maximum = np.array([7., 7., 7., physical.demand_t.iloc[0] / 1e4])[:, None]
    cmap = LinearSegmentedColormap.from_list("operating_extent", ["#f0f4f4", "#57858a"])
    ax.imshow(rows / maximum, cmap=cmap, vmin=0, vmax=1, aspect="auto",
              extent=[years[0]-.5, years[-1]+.5, 3.5, -.5])
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            label = f"{value:.2g}" if value > 1e-7 else "0"
            ax.text(years[j], i, label, ha="center", va="center", fontsize=8.4,
                    color="white" if value / maximum[i, 0] > .60 else "#405158")
    ax.set_yticks(range(4), ["常规满负荷（家）", "暂时停车（家）", "可核证项目（家）", "市场后缺口（万吨）"])
    ax.tick_params(axis="both", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"(a)  同一条价格路径上的运行与采购条件（种子 {int(physical.price_seed.iloc[0])}）",
                 loc="left")

    incoming, departures, lapsed, stock = "#267b63", "#bd754b", "#c6ced1", "#303f49"
    ymin = -float((frame.voluntary_exits + frame.credential_lapses).max())
    ymax = float(max(frame.end_signed.max(), frame.voluntary_signings.max()))
    for ax, policy, title in zip(axes[1:], ("S1", "S2"),
                                 ("(b)  S1 按核证能力支付", "(c)  S2 按合同追加交付支付")):
        data = frame[frame.policy == policy].sort_values("year")
        ax.set_title(title, loc="left", pad=4)
        ax.axhline(0, color="#6c7679", lw=.85)
        ax.bar(years, data.voluntary_signings, width=.59, color=incoming)
        ax.bar(years, -data.voluntary_exits, width=.59, color=departures)
        ax.bar(years, -data.credential_lapses, bottom=-data.voluntary_exits, width=.59,
               color=lapsed, edgecolor="#5e6f76", hatch="///", lw=.5)
        ax.plot(years, data.end_signed, color=stock, marker="o", mfc="white", ms=3.7, lw=1.4)
        ax.set_ylim(ymin-0.35, ymax+0.35)
        ax.set_ylabel("流量（次）\n存量（家）", fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="y", alpha=.30)
    axes[-1].set_xticks(years)
    axes[-1].set_xlabel("模拟年份")
    fig.legend(handles=[Patch(facecolor=incoming, label="新签约"),
                        Patch(facecolor=departures, label="主动退约"),
                        Patch(facecolor=lapsed, edgecolor="#5e6f76", hatch="///", label="失证解约"),
                        Line2D([], [], color=stock, marker="o", mfc="white", label="年末签约")],
               loc="lower center", bbox_to_anchor=(.54,.012), ncol=4, frameon=False,
               columnspacing=1.2, handlelength=1.6)
    save(fig, figures_dir, "fig08_contract_flows")
