"""Rebuild the corrected gap, price, policy and calendar figures from repository data.

Run with Python 3, matplotlib, pandas, openpyxl, numpy and a Chinese font
(e.g. Noto Sans CJK SC). Other figures are unaffected.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
BLUE, TEAL, RUST, INK = "#235586", "#187A76", "#A13E25", "#182C40"
PAPER = "#FFFFFF"


def configure():
    fonts = {font.name for font in fontManager.ttflist}
    choices = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC",
               "Microsoft YaHei", "PingFang SC", "SimHei", "WenQuanYi Zen Hei"]
    font = next((name for name in choices if name in fonts), None)
    if not font:
        raise RuntimeError("Please install a Chinese font such as Noto Sans CJK SC.")
    mpl.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 12, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#8494A3", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.unicode_minus": False,
        "grid.color": "#DEE4EB", "grid.linewidth": .7, "legend.frameon": False,
    })
    FIGURES.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=400, facecolor=PAPER)
    plt.close(fig)


def gap(root):
    # The 2025 quantities in run_v313.py are in tonnes. This axis uses 10,000 t.
    imported, domestic, demand, yield_rate = 57773, 21600, 37800, .56
    threshold = 100 * (1 - (demand / yield_rate - domestic) / imported)
    x = np.linspace(0, 40, 401)
    y = np.maximum(0, demand - yield_rate * (imported * (1 - x/100) + domestic))
    check = pd.read_csv(root / "results/v3131/tables/gap_scale.csv").set_index("theta")
    np.testing.assert_allclose(y[[300, 330]], check.loc[[.3, .33], "annual_gap_tonnes"]/1e4)
    periods = pd.read_csv(root / "results/v3131/tables/calendar_periods.csv").set_index("period")
    capacity = periods.loc["T0", "fleet_capacity_t_year"] / 1e4
    fig, ax = plt.subplots(figsize=(4.75, 4.25))
    fig.subplots_adjust(left=.17, right=.965, bottom=.18, top=.965)
    ax.grid(axis="y")
    ax.axvspan(30, 33, color="#FAE5DD", zorder=0)
    ax.fill_between(x, y, color=BLUE, alpha=.08)
    ax.plot(x, y, color=BLUE, lw=2.2, label="年度成品油缺口")
    ax.axhline(capacity, color=TEAL, lw=1.7, ls="--", label=f"在产产能 {capacity:.0f} 万吨/年")
    ax.axvline(threshold, color="#647584", ls=":", lw=1.3)
    ax.annotate(f"临界值 {threshold:.2f}%", (threshold,1670), xytext=(1, 1670),
                va="center", fontsize=11, arrowprops=dict(arrowstyle="->", color=INK))
    for pct, height in ((30, 2920), (33, 4210)):
        q = y[pct*10]
        ax.scatter(pct, q, s=32, facecolor=RUST, zorder=3)
        ax.annotate(f"{pct}% 时为 {q:.0f}", (pct,q), xytext=(1, height),
                    va="center", color=RUST, bbox=dict(fc=PAPER, ec="none", pad=1),
                    arrowprops=dict(arrowstyle="-", color=RUST, lw=1.15))
    ax.set(xlim=(0, 40), ylim=(-100, 6600), yticks=np.arange(0, 6001, 1000),
           xticks=[0, 10, 20, 30, 40], xlabel="原油进口中断率（%）", ylabel="缺口或产能（万吨/年）")
    ax.legend(loc="upper left", fontsize=11, handlelength=1.5, borderaxespad=.15)
    save(fig, "fig13_1_gap_scale.png")


def prices(root):
    sys.path.insert(0, str(root))
    from src.model.v313_price_states import estimate_price_states, STATE_L, THIN_PROFIT
    series = pd.read_csv(root / "experiments/v3141/basket_price_v2.csv",
                         index_col="date", parse_dates=["date"])["basket_yuan_per_t"]
    est = estimate_price_states(3700, 1320, diesel=series)
    months = est.monthly
    is_loss = months.state.to_numpy() == STATE_L
    x = np.arange(len(months))
    fig, (ax, heat) = plt.subplots(2, figsize=(4.75, 4.25), height_ratios=(1.45, 1))
    fig.subplots_adjust(left=.17, right=.965, bottom=.09, top=.90, hspace=.64)
    for m in x[is_loss]:
        ax.axvspan(m-.5, m+.5, color="#FAE5DD", lw=0, zorder=0)
    ax.grid(axis="y")
    ax.plot(x, months.p_net_yuan_per_t, color=BLUE, lw=1.35)
    ax.axhline(est.c_e + est.t_e, color=RUST, ls="--", lw=1.2, label="亏损线 5020")
    ax.axhline(est.c_e + est.t_e + THIN_PROFIT, color=TEAL, ls=":", lw=1.4, label="良好线 5320")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=10,
              borderaxespad=0, columnspacing=1.2, handletextpad=.4, handlelength=2)
    years = np.arange(2014, 2027, 3)
    ticks = [months.index[months.month.dt.year == yr][0] for yr in years]
    ax.set(xticks=ticks, xticklabels=years, xlim=(-1, len(x)), ylim=(2800, 8800),
           yticks=[3000, 5000, 7000], ylabel="净价（元/吨）")
    ax.set_title(f"阴影为亏损月份（占 {is_loss.mean():.2%}）", fontsize=11.5)
    transition = est.monthly_matrix
    heat.imshow(transition, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    heat.set(yticks=[0, 1, 2], yticklabels=["亏损", "微利", "良好"],
             xticks=[0, 1, 2], xticklabels=["亏损", "微利", "良好"])
    heat.tick_params(length=0, labelsize=11)
    heat.set_title("月度转移概率（行对应本月，列对应下月）", fontsize=10.8, pad=3)
    for r, c in np.ndindex(transition.shape):
        p = transition[r, c]
        heat.text(c, r, f"{p:.3f}", va="center", ha="center", fontsize=10.5,
                  color=PAPER if p > .55 else INK)
    save(fig, "fig13_2_price_states.png")


def boundary(root):
    data = pd.read_csv(root / "results/v3141_basket/tables/e4_policy_boundary.csv")
    picks = data.loc[data.groupby(["c_e", "t_e"]).welfare_corrected_yuan.idxmax()]
    grid = picks.pivot(index="c_e", columns="t_e", values="regime").sort_index()
    if not grid.equals(picks.pivot(index="c_e", columns="t_e", values="k_star")):
        raise ValueError("Inconsistent E4 welfare maxima")
    colors = {"S1": "#D8E8F4", "S12": "#A44830"}
    indices = np.vectorize(list(colors).index)(grid.to_numpy())
    fig, ax = plt.subplots(figsize=(5.9, 2.8))
    fig.subplots_adjust(left=.18, right=.985, bottom=.26, top=.98)
    ax.imshow(indices, aspect="auto", cmap=ListedColormap(list(colors.values())),
              vmin=0, vmax=1, origin="lower")
    ax.set(xticks=np.arange(len(grid.columns)), xticklabels=grid.columns.astype(int),
           yticks=np.arange(len(grid.index)), yticklabels=grid.index.astype(int),
           xlabel="有效消费税（元/吨）", ylabel="应急成本（元/吨）")
    ax.set_xticks(np.arange(len(grid.columns) - 1) + .5, minor=True)
    ax.set_yticks(np.arange(len(grid.index) - 1) + .5, minor=True)
    ax.tick_params(which="both", length=0)
    ax.grid(which="minor", color=PAPER, linewidth=1.7)
    for (r, c), value in np.ndenumerate(grid.to_numpy()):
        ax.text(c, r, value, color=PAPER if value == "S12" else INK,
                ha="center", va="center", fontsize=14, fontweight="bold")
    save(fig, "fig14_2_policy_boundary.png")


def calendar(root):
    data = pd.read_csv(root / "results/v3131/tables/calendar_regimes.csv")
    frame = data[data.regime == "S0"].set_index("period").sort_index()
    x = np.arange(len(frame))
    fig, (top, bottom) = plt.subplots(2, figsize=(8, 4.85), sharex=True, height_ratios=(1.55, 1))
    fig.subplots_adjust(left=.13, right=.98, bottom=.135, top=.89, hspace=.16)
    for a, b, color in [("S0", "S2", BLUE), ("S1", "S12", RUST)]:
        for field, label, style in [
            ("mean_capacity_share", "稳态", "-o"),
            ("crisis_year_capacity_share", "危机条件", "--s"),
        ]:
            values = data.pivot(index="period", columns="regime", values=field).loc[frame.index]
            np.testing.assert_allclose(values[a], values[b], atol=1e-9)
            top.plot(x, values[a]*100, style, lw=1.7, ms=5, color=color, label=f"{a}/{b} {label}")
    top.set(ylim=(0, 104), yticks=np.arange(0, 101, 25), ylabel="保障率（%）")
    top.legend(loc="lower center", bbox_to_anchor=(.5, 1.00), fontsize=10, ncol=4,
               handlelength=2, handletextpad=.4, columnspacing=1.5)
    fleet = frame.fleet_capacity_t_year / 1e4
    active = frame.first_year_effective_t_year / 1e4
    bottom.bar(x, active, width=.54, color="#C1D9E3", edgecolor=BLUE, label="首年有效产能")
    bottom.bar(x, fleet - active, width=.54, bottom=active, color=PAPER,
               edgecolor=BLUE, hatch="///", label="爬坡期未达产部分")
    for j, value in enumerate(fleet):
        bottom.text(j, value+25, f"{value:.0f}", va="bottom", ha="center", fontsize=11)
    bottom.set(xticks=x, xticklabels=[f"{t}\n{year}" for t, year in frame.year.items()],
               ylabel="产能（万吨/年）", ylim=(0, 2400), yticks=[0, 1000, 2000])
    bottom.legend(loc="upper left", fontsize=10, handlelength=1.4, borderaxespad=.05)
    for ax in (top, bottom):
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0)
    save(fig, "fig13_11_calendar_path.png")


def excise(root):
    """Contrast S5 with a fixed 1320 yuan/t benchmark in each panel."""
    from src.simulation.v315_excise import Scenario, relief
    df = pd.read_csv(root / "results/v315/equivalences.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.95), sharey=True)
    fig.subplots_adjust(left=.085, right=.978, bottom=.20, top=.865, wspace=.13)
    for ax, cost in zip(axes, (3700, 4700)):
        cell = df[(df.cost == cost) & (df.social_cost == 3700) & (df.design == "S5")]
        sc = Scenario(cost)
        best = cell[cell.match == "benchmark"].iloc[0]
        y0 = best.welfare / 1e8
        t = np.unique(np.r_[np.arange(1321), np.linspace(773, 805, 500)])
        w = np.array([relief(sc, x).welfare for x in t]) / 1e8
        ax.grid(axis="y")
        ax.set(xlim=(0, 1320), ylim=(0, 40), xticks=[0, 300, 600, 900, 1320],
               yticks=[0, 10, 20, 30, 40], xlabel="有效消费税（元/吨）")
        ax.set_title(f"应急成本 {cost} 元/吨", fontsize=13)
        ax.axhline(y0, color=RUST, ls="--", lw=1.6)
        ax.plot(t, w, color=BLUE, lw=2.2)
        ax.text(40, y0 + (1.5 if cost == 3700 else 8.0), f"{best.regime} 基准  {y0:.3f}", color=RUST, va="bottom", fontsize=11)
        if cost == 3700:
            ax.text(670, 13, "S5 普惠减税", color=BLUE)
            for x, y, dx in [(0, w[0], 20), (1320, w[-1], -205)]:
                ax.scatter(x, y, s=28, color=BLUE, clip_on=False, zorder=4)
                ax.text(x+dx, y-5.3, f"{y:.3f}", color=BLUE, fontsize=11)
        else:
            for x, dx in zip(sorted(cell.loc[cell.match == "welfare", "tax"]), (5, 965)):
                ax.scatter(x, y0, s=35, color=RUST, zorder=4)
                ax.annotate(f"{x:.2f}", (x, y0), xytext=(dx, 5 if dx == 5 else 9),
                            arrowprops=dict(arrowstyle="-", color=RUST), color=RUST)
            peak = cell[cell.match == "peak"].iloc[0]
            ax.annotate(f"S5 最高值  {peak.welfare/1e8:.3f}", (peak.tax, peak.welfare/1e8),
                        xytext=(360, 31), color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE))
            ax.fill_between(t, y0, w, where=w >= y0, color=TEAL, alpha=.14)
    axes[0].set_ylabel("年净福利（亿元）")
    save(fig, "fig15_excise.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[1], help="repository root")
    root = parser.parse_args().root.resolve()
    configure()
    gap(root)
    prices(root)
    boundary(root)
    calendar(root)
    excise(root)
