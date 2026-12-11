"""Chinese publication figures for the finite-project annual finished-product economy."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

from .industry_figures import NAMES, calendar_axis, export, paper_style, two_panels
from .v37_figures import ADAPTIVE, DESIGNS, DESIGN_COLORS, LABELS, MARKERS, design_legend
from .industry_figures import STYLES


DAYS = (30, 90)
WAN = 10_000
SHORT = {**NAMES, "ordos_upgrade": "鄂尔多斯升级", "rongsheng": "荣盛一期",
         "shaanxi_times": "陕西时代一期", "hami_reserve": "哈密储备"}
TITLES = (
    ("fig01_prices", "各制度共用的油煤价格"),
    ("fig02_commissioning", "新增项目与累计建成规模"),
    ("fig03_operations", "运行、停产等待与永久退出"),
    ("fig04_kept_projects", "哪些产线因合同继续存续"),
    ("fig05_supply", "各年封锁时实际可供多少成品油"),
    ("fig06_supply_channels", "常规供给与危机增供"),
    ("fig07_paired_gain", "同一价格路径上比无补贴多供多少"),
    ("fig08_project_gains", "哪些项目贡献了政策增供"),
    ("fig09_policy_choice", "政府逐年选择哪种合同"),
    ("fig10_spending", "政策预期支出与年均预算"),
    ("fig11_coverage", "缺口能否补足一半及不利路径的覆盖水平"),
)


def save(fig, folder, number):
    stem, title = TITLES[number - 1]
    fig.suptitle(f"图 {number}　{title}", fontsize=11)
    export(fig, folder, stem, version="V3.8")


def lines(ax, table, metric, scale=1.):
    for i, design in enumerate(DESIGNS):
        df = table[table.design.eq(design)].sort_values("year")
        ax.plot(df.year, df[metric] / scale, color=DESIGN_COLORS[design],
                lw=1.4, ls=STYLES.get(design, "-"), marker=MARKERS[design],
                mfc="white", mew=.8, ms=3.4, markevery=(i, 5))
    calendar_axis(ax, df.year)


def by_window(fig_label, annual, folder, metric, ylabel, scale):
    fig, axes = two_panels(3.35)
    for ax, days in zip(axes, DAYS):
        lines(ax, annual[annual.window_days.eq(days)], metric, scale)
        ax.set(title=f"{days} 天窗口", ylabel=ylabel)
    design_legend(fig)
    save(fig, folder, fig_label)


def price_figure(prices, folder):
    fig, axes = two_panels(3.15)
    df = prices.sort_values("year")
    for ax, variable, title, unit, col in zip(
            axes, ("oil", "coal"), ("大庆原油", "东胜原煤"), ("美元／桶", "元／吨"),
            ("#287ca3", "#bc5828")):
        ax.fill_between(df.year, df[f"{variable}_p10"], df[f"{variable}_p90"],
                        color=col, alpha=.16, lw=0, label="验证路径第 10–90 百分位")
        ax.plot(df.year, df[f"{variable}_mean"], color=col, label="验证路径均值")
        ax.set(title=title, ylabel=f"年度日均价（{unit}）")
        calendar_axis(ax, df.year)
        ax.legend(loc="best")
    save(fig, folder, 1)


def commissioning_figure(calendar, folder):
    fig, axes = two_panels(3.5)
    schedule = calendar.query("scenario == 'baseline'").sort_values("year")
    years = schedule.year.to_numpy()
    axes[0].bar(years, schedule.added_capacity_wan_tpy, color="#287ca3", width=.74)
    axes[0].set(title="当年新投产", ylabel="新增名义产能（万吨／年）")
    calendar_axis(axes[0], years)
    axes[0].set_xlim(years[0]-.55, years[-1]+.55)
    years = np.r_[years[0]-1, years]
    cap = np.r_[schedule.opening_capacity_wan_tpy.iloc[0], schedule.closing_capacity_wan_tpy]
    axes[1].step(years, cap, where="post", marker="o", ms=3, mfc="white", color="#287ca3")
    axes[1].set(title="年末累计建成", ylabel="名义产能（万吨／年）", ylim=(0, cap.max()*1.12))
    axes[1].annotate(f"{cap[-1]:,.0f}", (years[-1], cap[-1]), xytext=(-3, 6),
                     textcoords="offset points", ha="right")
    calendar_axis(axes[1], years)
    save(fig, folder, 2)


def operations_figure(annual, folder):
    fig, axes = two_panels(3.45)
    labels = ("运行", "暂时停产", "已永久退出")
    marks = ("operating_capacity_tpy", "idle_capacity_tpy", "exited_capacity_tpy")
    colors = ("#318678", "#ddbc7a", "#ba6954")
    for ax, design in zip(axes, ("S0", "adaptive")):
        df = annual[(annual.window_days == 90) & (annual.design == design)].sort_values("year")
        bottom = np.zeros(len(df))
        for metric, color in zip(marks, colors):
            amount = df[metric].to_numpy()/WAN
            ax.bar(df.year, amount, bottom=bottom, color=color, width=.8)
            bottom += amount
        ax.set(title=LABELS[design], ylabel="分状态名义产能（万吨／年）")
        calendar_axis(ax, df.year)
        ax.set_xlim(df.year.min()-.6, df.year.max()+.6)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(colors, labels)],
               ncol=3, loc="outside lower center")
    save(fig, folder, 3)


def project_figure(projects, folder, *, retained):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 5.3), layout="constrained", sharey=True)
    ids = list(projects.project_id.drop_duplicates())
    values = []
    subset = projects[projects.design.ne("S0")]
    for days in DAYS:
        group = subset[subset.window_days.eq(days)].groupby(["project_id", "design"])
        if retained:
            data = group.kept_share.sum().unstack()
        else:
            data = group.extra_vs_S0_t.mean().unstack()/1000
        values.append(data.loc[ids, list(DESIGNS[1:])].to_numpy())
    peak = max(np.abs(data).max() for data in values)
    all_zero = peak == 0
    peak = peak if peak > 0 else 1.
    norm = None if retained else TwoSlopeNorm(vmin=-peak, vcenter=0, vmax=peak)
    for ax, days, data in zip(axes, DAYS, values):
        opts = dict(cmap="BuGn", vmin=0, vmax=peak) if retained else dict(cmap="BrBG", norm=norm)
        im = ax.imshow(data, interpolation="nearest", aspect="auto", **opts)
        ax.set(title=f"{days} 天合同", xticks=range(4),
               xticklabels=["S1", "S2", "S12", "动态"], yticks=range(len(ids)),
               yticklabels=[SHORT.get(pid, pid) for pid in ids])
        ax.tick_params(length=0)
        for i, j in np.ndindex(data.shape):
            val = data[i, j]
            color = "white" if abs(val) > .69 * peak else "#333333"
            label = f"{val:.2g}" if 0 < abs(val) < .01 else (f"{val:.2f}" if val else "0")
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=7.2, color=color)
    unit = "15 年累计多存续的路径年（年／路径）" if retained else "年均配对增供（千吨／次封锁）"
    if all_zero:
        fig.supxlabel(f"验证路径中所有项目均为零　·　{unit}", fontsize=8.5)
    else:
        fig.colorbar(im, ax=list(axes), shrink=.75, label=unit, pad=.025)
    save(fig, folder, 4 if retained else 8)


def channels_figure(summary, folder):
    fig, axes = two_panels(3.45)
    for ax, days in zip(axes, DAYS):
        df = summary[summary.window_days.eq(days)].set_index("design").loc[list(DESIGNS)]
        pos = np.arange(len(df))
        normal = df.ordinary_t.to_numpy()/WAN
        market = df.market_t.to_numpy()/WAN
        contracted = df.contract_t.to_numpy()/WAN
        extra = market + contracted
        ax.barh(pos, normal, color="#a8b8bd", height=.6)
        ax.barh(pos, market, left=normal, color="#a5cdb7", height=.6)
        ax.barh(pos, contracted, left=normal+market, color=ADAPTIVE, height=.6)
        for y, (total, boost) in enumerate(zip(normal + extra, extra)):
            ax.annotate(f"+{boost:.1f}", (total, y), xytext=(3, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7.5)
        ax.set(title=f"{days} 天窗口", yticks=pos, yticklabels=[LABELS[x] for x in df.index],
               xlabel="成品油（万吨／次封锁）", xlim=(0, (normal+extra).max()*1.21))
        ax.invert_yaxis()
    fig.legend(handles=[Patch(color="#a8b8bd", label="常规生产"),
                        Patch(color="#a5cdb7", label="市场自发增供"),
                        Patch(color=ADAPTIVE, label="合同增供")], loc="outside lower center", ncol=3)
    save(fig, folder, 6)


def paired_figure(summary, folder):
    fig, axes = two_panels(3.3)
    for ax, days in zip(axes, DAYS):
        df = summary[summary.window_days.eq(days)].set_index("design").loc[list(DESIGNS[1:])]
        ax.axvline(0, color="#888888", lw=.8, ls=":")
        for y, (design, row) in enumerate(df.iterrows()):
            value = row.extra_vs_S0_t
            err = np.array([[value-row.extra_vs_S0_lo], [row.extra_vs_S0_hi-value]]).clip(0.)/WAN
            ax.errorbar(value/WAN, y, xerr=err, capsize=3, marker=MARKERS[design],
                        color=DESIGN_COLORS[design], ms=5, mfc="white", lw=1.2)
        ax.set(title=f"{days} 天窗口", yticks=range(len(df)), yticklabels=[LABELS[k] for k in df.index],
               ylim=(len(df)-.5, -.5), xlabel="配对增供及 95% 区间（万吨／次封锁）")
    save(fig, folder, 7)


def choices_figure(choices, folder):
    fig, axes = two_panels(3.35)
    for ax, days in zip(axes, DAYS):
        df = choices[(choices.window_days == days) & (choices.design == "adaptive")].pivot(
            index="year", columns="policy", values="share")
        bottom = np.zeros(len(df))
        for design in DESIGNS[:-1]:
            share = df[design].to_numpy()
            ax.bar(df.index, share, bottom=bottom, color=DESIGN_COLORS[design],
                   width=.85, edgecolor="white", lw=.32)
            bottom += share
        ax.set(title=f"{days} 天合同", ylabel="年度选约路径占比", ylim=(0, 1.))
        calendar_axis(ax, df.index)
        ax.set_xlim(df.index.min()-.55, df.index.max()+.55)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(handles=[Patch(color=DESIGN_COLORS[x], label=x) for x in DESIGNS[:-1]],
               ncol=4, loc="outside lower center")
    save(fig, folder, 9)


def spending_figure(annual, folder, budget):
    fig, axes = two_panels(3.55)
    for ax, days in zip(axes, DAYS):
        df = annual[annual.window_days.eq(days)]
        lines(ax, df, "expected_spend_yuan", WAN)
        ax.axhline(budget/WAN, color="#887974", linestyle=(0,(3, 3)), linewidth=.8)
        ax.set(title=f"{days} 天合同", ylabel="期望采购支出（万元／年）")
    design_legend(fig)
    save(fig, folder, 10)


def coverage_figure(annual, folder):
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.55), layout="constrained")
    for col, days in enumerate(DAYS):
        panel = annual[annual.window_days.eq(days)]
        for row, (metric, label) in enumerate((("coverage_half_share", "达到半数缺口的路径占比"),
                                                ("coverage_p10", "缺口覆盖率第 10 百分位"))):
            ax = axes[row, col]
            lines(ax, panel, metric)
            ax.set(title=f"{days} 天窗口", ylabel=label)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0, min(1, max(.05, panel[metric].max() * 1.12)))
    design_legend(fig)
    save(fig, folder, 11)


def contact_sheet(folder):
    """Combine downsampled published figures into a single screen preview."""
    tw, th = 900, 540
    canvas = Image.new("RGB", (tw*2, th*((len(TITLES)+1)//2)), "white")
    for i, (stem, _) in enumerate(TITLES):
        with Image.open(folder / f"{stem}.png") as png:
            preview = png.convert("RGB")
        preview.thumbnail((tw-12, th-12), Image.Resampling.LANCZOS)
        x = (i%2)*tw + (tw-preview.width)//2
        y = (i//2)*th + (th-preview.height)//2
        canvas.paste(preview, (x, y))
    indexed = canvas.quantize(colors=256, dither=Image.Dither.NONE)
    indexed.save(folder / "economy_preview.png", optimize=True)


def plot_economy(economy_dir):
    root = Path(economy_dir)
    folder = root / "figures"
    annual = pd.read_csv(root / "annual.csv")
    projects = pd.read_csv(root / "projects.csv")
    summary = pd.read_csv(root / "summary.csv")
    paper_style()
    price_figure(pd.read_csv(root/"prices.csv"), folder)
    calendar = pd.read_csv(Path(__file__).resolve().parents[2] / "results/v38/products/annual_capacity.csv")
    commissioning_figure(calendar, folder)
    operations_figure(annual, folder)
    project_figure(projects, folder, retained=True)
    by_window(5, annual, folder, "total_t", "成品油（万吨／次封锁）", WAN)
    channels_figure(summary, folder)
    paired_figure(summary, folder)
    project_figure(projects, folder, retained=False)
    choices_figure(pd.read_csv(root / "choices.csv"), folder)
    spending_figure(annual, folder, 8_000_000.)
    coverage_figure(annual, folder)
    contact_sheet(folder)

