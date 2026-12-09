"""V3.7 figures rendered from the published holdout summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .industry_figures import (
    COLORS, POLICIES, STYLES, SYMBOLS, calendar_axis, export, paper_style, policy_line, two_panels,
)


DESIGNS = (*POLICIES, "adaptive")
LABELS = {**{policy: policy for policy in POLICIES}, "adaptive": "动态选择"}
ADAPTIVE = "#21785f"
MARKERS = {**SYMBOLS, "adaptive": "P"}
DESIGN_COLORS = {**COLORS, "adaptive": ADAPTIVE}
FLOWS = (
    ("entries", "进入存续", COLORS["S1"], "-", "o"),
    ("first_productions", "新线首次开工", ADAPTIVE, ":", "^"),
    ("closed", "在营项目经济退出", COLORS["S2"], "--", "s"),
    ("retired", "到龄退役", COLORS["S12"], "-.", "D"),
)


def design_line(ax, year, values, design):
    if design == "adaptive":
        return ax.plot(year, values, color=ADAPTIVE, lw=1.9, label=LABELS[design],
                       marker=MARKERS[design], ms=4, markevery=max(1, len(year)//5))
    return policy_line(ax, year, values, design, zorder=2)


def design_legend(fig):
    handles = [
        Line2D([], [], ls=STYLES.get(design, "-"), color=DESIGN_COLORS[design],
               marker=MARKERS[design], lw=1.9 if design == "adaptive" else 1.45,
               ms=4, mfc=ADAPTIVE if design == "adaptive" else "white", mew=.8,
               label=LABELS[design])
        for design in ("adaptive", *POLICIES)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, columnspacing=1.3)


def annual_panel(annual, series):
    return annual.pivot(index="year", columns="design", values=series).sort_index()[list(DESIGNS)]


def plot_table_lines(ax, panel, title, unit):
    for design in DESIGNS:
        design_line(ax, panel.index, panel[design], design)
    calendar_axis(ax, panel.index)
    ax.set(title=title, ylabel=unit)


def figure_policy_selection(choices, trace, dest):
    """Panel summaries and a prespecified path of yearly government decisions."""
    shares = choices.pivot(index="year", columns="policy", values="share").sort_index()[list(POLICIES)]
    example = trace[(trace.path == 0) & (trace.design == "adaptive")].sort_values("year")

    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.25),
                             gridspec_kw={"height_ratios": [1., .88]}, layout="constrained")
    choice, revisions, margins, actions = axes.flat
    heights = np.zeros(len(shares))
    for policy in POLICIES:
        series = shares[policy].to_numpy()
        choice.bar(shares.index, series, bottom=heights, width=.8,
                   color=COLORS[policy], edgecolor="white", lw=.3, alpha=.83)
        heights += series
    choice.set(title="(a) 政府年度制度选择", ylabel="验证路径占比", ylim=(0, 1.0))
    choice.legend(handles=[Patch(facecolor=COLORS[p], alpha=.83, label=p) for p in POLICIES],
                  loc="upper center", bbox_to_anchor=(.5, 1.33),
                  ncol=4, handlelength=1.15, columnspacing=.9)

    switching = choices.groupby("year", sort=True).switched_share.first()
    revisions.plot(switching.index, switching, color=ADAPTIVE, marker="o", ms=3.5,
                   mfc="white", mew=.85, markevery=1)
    revisions.set(title="(b) 政府切换制度的比例", ylabel="验证路径占比",
                  ylim=(0, max(.10, 1.12 * switching.max())))

    margin = example.forecast_margin.to_numpy()
    margins.axhline(0, color="#777777", ls=":", lw=.8)
    margins.plot(example.year, margin, color="#454545", lw=1.35, marker="o",
                 mfc="white", ms=3.2, markevery=3)
    margins.set(title="(c) 路径 0 的年初预测边际", ylabel="元/吨综合产品")
    margins.yaxis.set_major_locator(MaxNLocator(nbins=4))

    positions = {policy: index for index, policy in enumerate(POLICIES)}
    y = example.policy.map(positions)
    actions.step(example.year, y, where="mid", color="#737373", lw=.9)
    for policy, position in positions.items():
        year = example.loc[example.policy == policy, "year"]
        actions.scatter(year, np.full(len(year), position), s=21,
                        color=COLORS[policy], marker=SYMBOLS[policy], zorder=3)
    actions.set(title="(d) 路径 0 当年选定的制度", yticks=list(positions.values()),
                yticklabels=list(positions), ylim=(-.42, 3.42))

    for ax in axes.flat:
        calendar_axis(ax, shares.index)
    for ax in axes[0]:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    for ax in (choice, revisions):
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    revisions.yaxis.set_major_locator(MaxNLocator(nbins=4))
    export(fig, dest, "fig01_policy_selection", version="V3.7")


def figure_project_dynamics(annual, dest):
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.7), layout="constrained")
    stock, signed, flows, stock_diff = axes.flat
    capacity = annual_panel(annual, "capacity_mty") * 100
    plot_table_lines(stock, capacity, "(a) 存续产能", "万吨/年")
    plot_table_lines(signed, annual_panel(annual, "signed_projects"), "(b) 签约保有项目", "项目数")
    stock.set_ylim(bottom=0)
    signed.set_ylim(bottom=0)

    adaptive = annual[annual.design == "adaptive"].sort_values("year")
    for metric, label, color, ls, marker in FLOWS:
        flows.plot(adaptive.year, adaptive[metric], color=color, ls=ls, marker=marker,
                   ms=3.25, mfc="white", label=label)
    calendar_axis(flows, adaptive.year)
    flows.set(title="(c) 动态选择下的进入与退出", ylabel="项目数")
    flows.legend(loc="best", ncol=2, handlelength=1.4, columnspacing=.75, fontsize=8.)
    flows.set_ylim(bottom=-.055)

    diff = capacity.sub(capacity["S0"], axis=0)
    stock_diff.axhline(0, color="#858585", ls=":", lw=.8, zorder=1)
    plot_table_lines(stock_diff, diff, "(d) 相对 S0 的存续产能差", "万吨/年")
    if (np.abs(diff.to_numpy()) < 1e-8).all():
        stock_diff.set_ylim(-1, 1)
    for ax in (stock, signed):
        ax.set_xlabel("")
    design_legend(fig)
    export(fig, dest, "fig02_project_dynamics", version="V3.7")


def interval_point(ax, position, summary, design, scale):
    mean, lo, hi = scale * summary[["mean", "lo", "hi"]].to_numpy(dtype=float)
    ax.errorbar(mean, position, xerr=[[max(0., mean-lo)], [max(0., hi-mean)]],
                color=DESIGN_COLORS[design], marker=MARKERS[design], ms=5.,
                mfc=ADAPTIVE if design == "adaptive" else "white", mew=.95, capsize=2.6)


def figure_emergency_delivery(annual, comparison, dest):
    fig = plt.figure(figsize=(8.3, 5.4), layout="constrained")
    panels = fig.add_gridspec(2, 2, height_ratios=(1.2, 1.))
    yearly = fig.add_subplot(panels[0, 0])
    cumulative = fig.add_subplot(panels[0, 1])
    paired = fig.add_subplot(panels[1, :])

    # One row per design and year represents mean realized tonnes, with zero in
    # path-years without a call. Cumulation is computed by the reporting stage.
    delivered = annual_panel(annual, "total_t")
    extra = annual_panel(annual, "cumulative_extra_vs_S0_t")
    plot_table_lines(yearly, delivered, "(a) 每年实际应急交付", "柴油（吨）")
    adaptive = annual[annual.design.eq("adaptive")].sort_values("year")
    cumulative.fill_between(adaptive.year, adaptive.cumulative_extra_vs_S0_lo / 1000,
                            adaptive.cumulative_extra_vs_S0_hi / 1000,
                            color=ADAPTIVE, alpha=.12, linewidth=0, zorder=1)
    plot_table_lines(cumulative, extra / 1000, "(b) 相对 S0 的累计实物增供", "柴油（千吨）")
    yearly.set_ylim(bottom=0)

    records = comparison[comparison.design.eq("adaptive") & comparison.metric.eq("actual_total_t")]
    records = records.set_index("reference")
    for index, policy in enumerate(POLICIES):
        interval_point(paired, index, records.loc[policy], policy, .001)
    paired.axvline(0, color="#777777", ls=":", lw=.85)
    paired.set(title="(c) 全期实际交付的配对差额", xlabel="动态选择相对固定制度（千吨）",
               yticks=np.arange(len(POLICIES)), yticklabels=POLICIES, ylim=(3.5, -.5))
    paired.xaxis.set_major_locator(MaxNLocator(nbins=7))
    design_legend(fig)
    export(fig, dest, "fig03_emergency_delivery", version="V3.7")


def figure_welfare_budget(comparison, summary, dest):
    fig, (fiscal, welfare) = two_panels(3.25)
    panel = comparison[comparison.reference == "S0"]
    for ax, metric, scale, title, unit in (
        (fiscal, "expected_annual_spend_yuan", 1e-4, "(a) 预期年均采购支出", "万元/年"),
        (welfare, "expected_welfare_npv_yuan", 1e-6, "(b) 相对 S0 的预期福利增量", "百万元，期初现值"),
    ):
        estimates = panel[panel.metric == metric].set_index("design")
        for index, design in enumerate(("adaptive", *POLICIES[1:])):
            interval_point(ax, index, estimates.loc[design], design, scale)
        ax.set(title=title, xlabel=unit, yticks=np.arange(4),
               yticklabels=[LABELS[design] for design in ("adaptive", *POLICIES[1:])], ylim=(3.55, -.55))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    target = summary.loc[summary.design.eq("adaptive"), "budget_target_yuan"].item() / 10000
    fiscal.axvline(target, color="#777777", ls=":", lw=.9, label="校准预算上限")
    fiscal.legend(loc="lower left", handlelength=1.5, fontsize=8.)
    welfare.axvline(0, color="#777777", ls=":", lw=.9)
    export(fig, dest, "fig04_welfare_budget", version="V3.7")


def figure_commissioning(project_annual, schedule_effects, dest):
    """Gross engineering opportunities, new assets' delivery and paired schedule risk."""
    data = project_annual.query("design == 'adaptive'").copy()
    fig = plt.figure(figsize=(8.3, 5.45), layout="constrained")
    panels = fig.add_gridspec(2, 2, height_ratios=(1.25, .92))
    stock = fig.add_subplot(panels[0, 0])
    delivery = fig.add_subplot(panels[0, 1])
    risk = fig.add_subplot(panels[1, :])
    first = int(data.year.min())
    initial = data[(data.year == first) & (data.status == "operating")].design_tpy.sum() / 10000
    for field, label, style, marker, color in (
        ("registered_by_year_end", "当年年底已投产", "-", "o", ADAPTIVE),
        ("registered_by_july_call", "当年7月初已投产", "--", "s", COLORS["S1"]),
    ):
        values = (data.design_tpy * data[field] / 10000).groupby(data.year).sum().loc[:2031]
        stock.step([first - 1, *values.index], [initial, *values], where="post", label=label,
                   color=color, ls=style, marker=marker, ms=3.7, mfc="white")
    stock.set(title="(a) 表列目标兑现时的累计公称产能", xlabel="年份", ylabel="万吨/年",
              xticks=[2026, 2027, 2028, 2029, 2030, 2031], ylim=(700, 2390))
    stock.legend(loc="lower right", fontsize=8.)

    ids = ["yitai_yili", "hami", "yulin_direct", "ordos_upgrade", "rongsheng"]
    labels = ["伊泰伊犁", "国能哈密", "国能榆林", "鄂尔多斯升级", "荣盛一期"]
    totals = data.groupby("project_id")[["market_t", "contract_t"]].sum().loc[ids]
    positions = np.arange(len(ids))
    delivery.barh(positions, totals.market_t, height=.58, color="#788189", label="市场增供")
    delivery.barh(positions, totals.contract_t, left=totals.market_t, height=.58,
                  color=ADAPTIVE, label="合同增供")
    delivery.set(title="(b) 五个新项目的全期实际交付", xlabel="柴油（吨/路径）",
                 yticks=positions, yticklabels=labels, ylim=(len(ids)-.4, -.6))
    delivery.legend(loc="lower right", fontsize=8.)

    cases = ["hami_late", "no_rongsheng", "no_yili_blending"]
    names = ["哈密延至2030年初", "荣盛期内未投产", "伊犁无调和核证"]
    estimates = schedule_effects.query("design == 'adaptive'").set_index("schedule")
    for pos, case in enumerate(cases):
        interval_point(risk, pos, estimates.loc[case], "adaptive", 1.)
    risk.axvline(0, color="#777777", ls=":", lw=.9)
    risk.set(title="(c) 单项条件变化后，动态采购的全期实际交付差额",
             xlabel="相对表列目标兑现（吨/路径，配对95%区间）",
             yticks=range(len(cases)), yticklabels=names, ylim=(2.55, -.55))
    risk.xaxis.set_major_locator(MaxNLocator(nbins=7))
    export(fig, dest, "fig05_commissioning", version="V3.7")


def plot_v37(tables_dir, figures_dir):
    """Rebuild the paper figures without rerunning the experiments."""
    paper_style()
    folder = Path(tables_dir)
    annual = pd.read_csv(folder / "annual.csv")
    figure_policy_selection(pd.read_csv(folder / "choices.csv"),
                            pd.read_csv(folder / "trace.csv"), figures_dir)
    figure_project_dynamics(annual, figures_dir)
    comparison = pd.read_csv(folder / "comparison.csv")
    figure_emergency_delivery(annual, comparison, figures_dir)
    figure_welfare_budget(comparison, pd.read_csv(folder / "summary.csv"), figures_dir)
    figure_commissioning(pd.read_csv(folder / "project_annual.csv"),
                         pd.read_csv(folder / "schedule_effects.csv"), figures_dir)
