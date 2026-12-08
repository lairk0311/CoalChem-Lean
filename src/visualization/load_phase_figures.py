"""Chinese conditional phase diagram for seven heterogeneous projects."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from src.visualization.load_style import POLICY_COLORS, save


def plot_phase(tables_dir, figures_dir):
    states = pd.read_csv(Path(tables_dir) / "phase_states.csv")
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9., 3.95))
    fig.subplots_adjust(left=.10, right=.98, top=.83, bottom=.23, wspace=.12)
    markers = ("o", "s", "D", "^")
    offsets = np.linspace(-.225, .225, 4)
    for ax, condition, panel in zip(axes, ("reference", "low_oil"), ("a", "b")):
        frame = states[states.condition.eq(condition)]
        oil = frame.oil_usd_per_bbl.iat[0]
        residual = frame.demand_t.iat[0] - frame.market_delivery_t.iat[0]
        ax.set_title(f"({panel})  油价 {oil:g} 美元/桶，市场增供后尚缺 {residual:,.0f} 吨", loc="left", fontsize=10.3)
        ax.axhline(0, color="#424e53", linestyle="--", linewidth=1.0)
        ax.grid(axis="y", alpha=.28, lw=.65)
        for (policy, color), marker, offset in zip(POLICY_COLORS.items(), markers, offsets):
            for n, group in frame[frame.policy.eq(policy)].groupby("n_signed"):
                x = n + offset
                y = group.net_drift.to_numpy()
                ax.vlines(x, y.min(), y.max(), color=color, lw=1.6, zorder=2)
                ax.scatter(np.full_like(y, x), y, marker=marker, s=17, c=color,
                           edgecolors="white", linewidths=.3, zorder=3)
        ax.set_xticks(range(int(frame.n_signed.max()) + 1))
        ax.set_xlim(-.5, frame.n_signed.max() + .5)
        ax.set_ylim(-.75, .8)
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.set_xlabel("当前签约项目数（家）")
    axes[0].set_ylabel("一次修订的预期签约净变化（家）")
    handles = [Line2D([], [], color=c, ls="", marker=m, markersize=5, label=p)
               for (p, c), m in zip(POLICY_COLORS.items(), markers)]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(.5, .013), columnspacing=2.1)
    save(fig, figures_dir, "fig06_contract_phase")
