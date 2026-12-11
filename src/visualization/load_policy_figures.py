"""Diesel accounting and out-of-sample paired policy comparisons."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.visualization.load_style import POLICY_COLORS, save


SCENARIOS = ((7, 3000), (7, 20000), (30, 3000), (30, 20000))
POLICIES = tuple(POLICY_COLORS)


def _delivery(rows, dest):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.97, top=.92, bottom=.18, wspace=.20, hspace=.50)
    parts = (("market_only_t", "市场自发增供", "#88ada8"),
             ("unsubsidized", "零补贴保有贡献", "#74838a"),
             ("policy_extra_vs_s0_t", "补贴净增供", "#296590"),
             ("shortage_t", "剩余缺口", "#e5eaeb"))
    for label, ax, (days, gap) in zip("abcd", axes.flat, SCENARIOS):
        data = rows[(rows.window_days == days) & (rows.demand_t == gap)].set_index("policy").loc[list(POLICIES)].copy()
        data["unsubsidized"] = data.loc["S0","contract_extra_t"]
        left = np.zeros(len(data))
        for key, _, color in parts:
            width = data[key].to_numpy() * 100 / gap
            ax.barh(POLICIES, width, left=left, color=color, height=.61, edgecolor="white", linewidth=.45)
            left += width
        if not np.allclose(left, 100):
            raise ValueError("Supply and shortage do not add up to the gap.")
        ax.set_title(f"({label})  {days} 天 · 缺口 {gap:,} 吨", loc="left")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", length=0)
    axes[0, 0].invert_yaxis()
    fig.text(.52,.098,"占该情景应急缺口的比例（%）",ha="center")
    fig.legend(handles=[Patch(facecolor=c,label=t) for _,t,c in parts], ncol=4, frameon=False,
               loc="lower center", bbox_to_anchor=(.5,.004), columnspacing=1.3, handlelength=1.2)
    save(fig, dest, "fig03_diesel_accounting")


def _differences(rows, dest):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.65), sharey=True)
    fig.subplots_adjust(left=.19, right=.96, top=.83, bottom=.23, wspace=.25)
    for ax, metric, title, unit in zip(axes, ("certified_tpd", "total_delivery_t"),
                                      ("(a)  签约核证能力差", "(b)  调用时柴油增供差"),
                                      ("S2 减 S1（吨／日）", "S2 减 S1（吨／次）")):
        data = rows[(rows.metric == metric) & (rows.policy == "S2") & (rows.reference == "S1")]
        data = data.set_index(["window_days","demand_t"]).loc[list(SCENARIOS)]
        mean = data.paired_mean.to_numpy()
        lower = data.conditional_ci_95_lower.to_numpy()
        upper = data.conditional_ci_95_upper.to_numpy()
        color = POLICY_COLORS["S2"]
        ax.axvline(0, color="#516367", ls="--", lw=1)
        ax.errorbar(mean, range(4), xerr=np.maximum(0,[mean-lower, upper-mean]), fmt="D",
                    ms=5.5, color=color, ecolor=color, capsize=3.5, lw=1.5)
        ax.grid(axis="x", alpha=.28)
        ax.set_xlabel(unit)
        ax.set_title(title, loc="left")
        ax.set_yticks(range(4), [f"{d} 天 · {q:,} 吨" for d,q in SCENARIOS])
        ax.margins(x=.13, y=.20)
    axes[0].invert_yaxis()
    save(fig, dest, "fig04_paired_contracts")


def plot_policy(tables_dir, figures_dir):
    folder = Path(tables_dir)
    _delivery(pd.read_csv(folder / "policy_summary.csv"), figures_dir)
    _differences(pd.read_csv(folder / "holdout_paired_effects.csv"), figures_dir)
