"""Paper plots of the long-run signing and delivery paths at fixed contract rates."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.visualization.load_style import POLICY_COLORS, save


def plot_long_horizon(tables_dir, figures_dir):
    folder = Path(tables_dir)
    annual = pd.read_csv(folder / "long_annual.csv")
    example = pd.read_csv(folder / "long_example_path.csv")
    policies = tuple(POLICY_COLORS)
    lines = {"S0": ("-", None), "S1": ("-", "o"), "S2": ("--", "D"), "S12": (":", "^")}
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.0))
    fig.subplots_adjust(left=.085, right=.975, bottom=.15, top=.94, hspace=.55, wspace=.32)
    stock, states, yearly, cumulative = axes.flat
    legend = []
    for index, policy in enumerate(policies):
        sub = annual[annual.policy == policy].sort_values("year")
        t = sub.year.to_numpy()
        linestyle, marker = lines[policy]
        opts = dict(color=POLICY_COLORS[policy], ls=linestyle, lw=1.45, marker=marker,
                    ms=3.6, mfc="white", markevery=(index + 1, 9))
        line, = stock.plot(np.r_[0, t], np.r_[0., sub.contracted_projects], **opts, label=policy)
        legend.append(line)
        yearly.plot(t, sub.conditional_extra_vs_s0_t / 1000, **opts)
        cumulative.plot(np.r_[0, t], np.r_[0., sub.cumulative_expected_extra_vs_s0_t / 10000], **opts)

    n_paths = int(annual.n_paths.iloc[0])
    horizon = int(annual.year.max())
    stock.set_title(f"(a)  {n_paths} 条价格路径的年末签约数", loc="left")
    stock.set_ylabel("期望签约项目数（家）")
    example_values = example.pivot(index="policy", columns="year", values="contracted_projects").loc[list(policies)]
    eligible = example[example.policy == "S0"].set_index("year").loc[example_values.columns, "eligible_projects"]
    data = np.vstack([eligible, example_values])
    cmap = LinearSegmentedColormap.from_list("signed", ["#f2f6f5", "#86b3a7", "#205851"])
    img = states.imshow(data, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0,
                        vmax=max(1., data.max()), extent=(.5, horizon + .5, len(data)-.5, -.5))
    states.set_yticks(range(len(data)), ["有资格", *policies])
    states.axhline(.5, color="white", lw=1.8)
    states.tick_params(axis="y", length=0)
    states.set_title("(b)  单条价格路径的可签与已签状态", loc="left")
    states_bar = fig.colorbar(img, ax=states, fraction=.055, pad=.035)
    states_bar.locator = MaxNLocator(integer=True, nbins=5)
    states_bar.update_ticks()
    states_bar.ax.set_title("家", fontsize=9, pad=4)
    yearly.set_title("(c)  当年如被调用，比 S0 多交多少", loc="left")
    yearly.set_ylabel("新增柴油（千吨／次调用）")
    cumulative.set_title("(d)  按调用概率折算的累计净增供", loc="left")
    cumulative.set_ylabel("累计新增柴油（万吨）")
    last = annual[annual.year == horizon].set_index("policy").cumulative_expected_extra_vs_s0_t
    endpoint_text = f"第 {horizon} 年累计（吨）\n" + "\n".join(
        f"{p}   {last[p]:,.0f}" for p in policies if p != "S0")
    cumulative.text(.035, .96, endpoint_text, transform=cumulative.transAxes, va="top", fontsize=8.3,
                    bbox={"facecolor":"white", "edgecolor":"none", "alpha":.88, "pad":1.5})
    ticks = [0, 15, 30, 45, 60] if horizon == 60 else np.unique(np.linspace(0, horizon, 5).round().astype(int))
    for ax in axes.flat:
        ax.axvline(15.5, color="#6f7779", ls=(0,(2.5,2.5)), lw=.85, zorder=2)
        ax.set_xticks(ticks if ax in (stock, cumulative) else [1, *ticks[1:]])
        ax.set_xlim((.5, horizon + .5) if ax is states else (0, horizon + .5))
        ax.set_xlabel("模拟年份")
        if ax is not states:
            ax.grid(axis="y", alpha=.4, lw=.6)
            ax.set_ylim(bottom=-.05)
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.52,.005),
               handlelength=2.6, columnspacing=1.9)
    save(fig, figures_dir, "fig07_long_horizon")
