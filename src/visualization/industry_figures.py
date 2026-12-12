"""Chinese paper figures for the finite-project economy. Read only published tables."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin


# Reference article Figs. 1–8: boxed axes, inward ticks, thin curves, marked boundaries.
POLICIES = ("S0", "S1", "S2", "S12")
COLORS = {"S0": "#363636", "S1": "#287ca3", "S2": "#bc5828", "S12": "#70558b"}
STYLES = {"S0": "-", "S1": "--", "S2": "-.", "S12": ":"}
SYMBOLS = {"S0": "o", "S1": "s", "S2": "^", "S12": "D"}
NAMES = {"ningmei": "宁煤", "shenhua_erdos": "鄂尔多斯一期", "yitai_hangjin": "伊泰杭锦旗",
         "yk_future": "未来能源", "luan": "潞安一期", "yitai_demo": "伊泰示范",
         "yc_yulin": "延长榆林", "hami": "国能哈密", "yulin_direct": "国能榆林",
         "yitai_yili": "伊泰伊犁"}


def paper_style():
    families = set(font_manager.get_font_names())
    choices = ("Noto Sans CJK SC", "Microsoft YaHei", "Noto Sans SC", "SimHei", "WenQuanYi Zen Hei",
               "Noto Sans CJK JP")  # Some Matplotlib versions see only the first face in the TTC.
    face = next((name for name in choices if name in families), None)
    if face is None:
        raise RuntimeError("Install Noto Sans CJK SC or Microsoft YaHei for the figures.")
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": [face, "DejaVu Sans"], "font.size": 9.5, "axes.labelsize": 9.5,
        "axes.titlesize": 10, "axes.titlepad": 7, "axes.linewidth": .65,
        "axes.edgecolor": "#3e3e3e", "xtick.top": True, "ytick.right": True,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": .65,
        "ytick.major.width": .65, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "legend.frameon": False, "lines.linewidth": 1.45,
        "axes.unicode_minus": False, "axes.grid": False, "svg.fonttype": "path",
        "svg.hashsalt": "CoalChem-V36", "savefig.facecolor": "white",
    })


def export(fig, dest, stem, *, version="V3.6"):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{stem}.svg", metadata={"Date": None, "Title": stem})
    png = dest / f"{stem}.png"
    fig.savefig(png, dpi=600)
    with Image.open(png) as source:
        indexed = source.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Software", f"CoalChem-Lean {version}")
    indexed.save(png, dpi=(600, 600), optimize=True, pnginfo=metadata)
    plt.close(fig)


def two_panels(height=3.3):
    return plt.subplots(1, 2, figsize=(8.0, height), layout="constrained")


def policy_line(ax, xs, ys, policy, **options):
    return ax.plot(xs, ys, color=COLORS[policy], ls=STYLES[policy], label=policy,
                   marker=SYMBOLS[policy], ms=3.2, mfc="white", mew=.8,
                   markevery=max(1, len(xs)//5), **options)


def calendar_axis(ax, years):
    ax.set_xlim(min(years)-.3, max(years)+.3)
    ticks = np.unique(np.r_[np.arange(min(years), max(years), 4), max(years)])
    ax.set_xticks(ticks)
    ax.set_xlabel("年份")


def figure_stock(annual, dest):
    fig, (left, right) = two_panels()
    for policy, panel in annual.groupby("policy", sort=False):
        panel = panel.sort_values("year")
        policy_line(left, panel.year, panel.capacity_mty * 100, policy)
    panel = annual.query("policy == 'S0'").sort_values("year")
    for col, name, color, ls, marker in (
            ("entries", "进入存续名单", "#287ca3", "-", "o"),
            ("closed", "在营项目经济关闭", "#bc5828", "--", "s"),
            ("retired", "到龄退役", "#70558b", "-.", "^"),
            ("first_productions", "新线首次正负荷", "#515151", ":", "x")):
        right.plot(panel.year, panel[col], ls=ls, color=color, marker=marker, ms=3,
                   markevery=1, label=name)
    for ax in (left, right):
        calendar_axis(ax, panel.year)
    left.set(title="(a) 在营项目总产能", ylabel="万吨/年")
    right.set(title="(b) 无补贴时的年度进出", ylabel="项目数（路径均值）")
    left.legend(ncol=2, loc="best")
    right.legend(loc="best", ncol=1)
    export(fig, dest, "fig02_stock_flows")


def figure_effects(effects, scenario, dest):
    base = effects[(effects.scenario == scenario) & (effects.reference == "S0")]
    fig, axes = two_panels(2.9)
    for ax, metric, scale, title, unit in zip(
            axes, ("capacity_mty_years", "total_t"), (100., .001),
            ("(a) 累计多留的产能", "(b) 累计多交的应急柴油"),
            ("产能年（万吨/年 × 年）", "柴油（千吨）")):
        df = base[base.metric == metric].set_index("policy")
        ax.axvline(0, color="#818181", ls=":", lw=.9)
        for i, pol in enumerate(("S1", "S2", "S12")):
            vals = df.loc[pol, ["mean", "lo", "hi"]].astype(float).to_numpy() * scale
            mean, lo, hi = vals
            ax.errorbar(mean, i, xerr=[[max(mean-lo, 0.)], [max(hi-mean, 0.)]],
                        color=COLORS[pol], marker=SYMBOLS[pol], ms=5, capsize=3.5)
        ax.set(yticks=[0, 1, 2], yticklabels=["S1", "S2", "S12"],
               ylim=(2.6, -.6), xlabel=unit, title=title)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    export(fig, dest, "fig05_paired_effects")


def figure_prices(prices, dest):
    fig, axes = two_panels()
    for ax, commodity, label, title, color in zip(
            axes, ("oil", "coal"), ("美元 / 桶", "元 / 吨"),
            ("(a) 大庆原油", "(b) 东胜原煤"), ("#287ca3", "#bc5828")):
        year = prices.year.to_numpy()
        lo = prices[f"{commodity}_mean_p10"].to_numpy()
        hi = prices[f"{commodity}_mean_p90"].to_numpy()
        ax.fill_between(year, lo, hi, color=color, alpha=.12, linewidth=0, label="路径第 10–90 百分位")
        ax.plot(year, prices[f"{commodity}_mean_mean"], color=color, label="各模拟路径的均价")
        ax.plot(year, prices[f"{commodity}_mean_example"], ls="--", lw=1, color="#454545", label="示例路径（第 0 条）")
        calendar_axis(ax, year)
        ax.set(ylabel=f"年度日均价（{label}）", title=title)
        ax.legend(loc="upper left")
    export(fig, dest, "fig01_price_paths")


def figure_trace(trace, dest):
    projects = list(trace.project_id.drop_duplicates())
    years = sorted(trace.year.unique())
    labels = [NAMES.get(pid, pid) for pid in projects]
    shades = ["#ececec", "#8ab5c7", "#276b8a", "#d8b86f", "#9e5744", "#66616a"]
    keys = ["C", "N", "M", "I", "X", "R"]
    palette = ListedColormap(shades)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.25), sharey=True)
    fig.subplots_adjust(left=.12, right=.99, top=.89, bottom=.26, wspace=.10)
    for ax, policy in zip(axes, ("S0", "S12")):
        data = trace[trace.policy == policy].copy()
        data.loc[(data.state == "N") & (data.load == 0), "state"] = "I"
        grid = data.pivot(index="project_id", columns="year", values="state").reindex(index=projects, columns=years)
        if grid.isna().any().any():
            raise ValueError("The example registry must contain every project-year.")
        ax.imshow(np.vectorize(keys.index)(grid.to_numpy()), aspect="auto",
                  interpolation="nearest", cmap=palette, norm=BoundaryNorm(np.arange(-.5, 6.5), 6))
        idx = np.unique(np.r_[np.arange(0, len(years), 5), len(years)-1])
        ax.set(xticks=idx, xticklabels=np.array(years)[idx], yticks=range(len(labels)), yticklabels=labels,
               xlabel="年份", title=f"{policy}　{'无补贴' if policy == 'S0' else '容量与交付组合支付'}")
        ax.tick_params(axis="both", length=0)
        ax.axhline(6.5, color="black", lw=.9)
    names = ["在建", "普通经营", "签约保有", "普通经营暂时停车", "经济关闭或放弃开业", "到龄退役"]
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#555", lw=.35, label=t) for c, t in zip(shades, names)],
               loc="lower center", ncol=3, bbox_to_anchor=(.5, .005))
    export(fig, dest, "fig03_project_history")


def figure_phase(phase, dest):
    fig, (left, right) = two_panels()
    representative = 120.
    handles = []
    for pol in POLICIES:
        data = phase[phase.policy == pol]
        value = data.pivot(index="active_fixed_cost", columns="margin_yuan_t", values="value_over_exit").sort_index().sort_index(axis=1)
        grid = value.to_numpy()
        if np.nanmin(grid) < 0 < np.nanmax(grid):
            left.contour(value.columns.to_numpy(float), value.index.to_numpy(float), grid, levels=[0],
                         colors=[COLORS[pol]], linestyles=[STYLES[pol]], linewidths=1.5)
            handles.append(Line2D([], [], color=COLORS[pol], ls=STYLES[pol], label=pol))
        sample = data[data.active_fixed_cost == representative].sort_values("margin_yuan_t")
        gain = sample.gain_M_minus_N.where(np.isfinite(sample.gain_M_minus_N))
        if "eligible" in sample:
            gain = gain.where(sample.eligible.astype(bool))
        policy_line(right, sample.margin_yuan_t, gain, pol)
    left.set(xlabel="预期单位经营边际（元/吨）", ylabel="年经营固定费（元/单位年产能）",
             title="(a) 保留价值等于关闭净残值")
    left.axhline(representative, color="#888888", lw=.8, ls=":")
    left.text(.04, .10, "基准固定费", transform=left.transAxes, fontsize=8)
    left.text(.05, .84, "关闭", transform=left.transAxes, fontsize=9)
    left.text(.62, .40, "保留", transform=left.transAxes, fontsize=9)
    if handles:
        left.legend(handles=handles, ncol=2, loc="best")
    right.axhline(0, color="#797979", ls=":", lw=.9)
    right.set(xlabel="预期单位经营边际（元/吨）", ylabel="签约收益差（元/单位年产能）",
              title=f"(b) 签约临界线，年经营固定费 {representative:g}")
    right.legend(ncol=2, loc="best")
    export(fig, dest, "fig04_decision_boundaries")


def figure_dynamics(annual, dest):
    fig, (left, right) = two_panels()
    zero = annual[annual.policy == "S0"].set_index("year").sort_index()
    for pol in POLICIES:
        panel = annual[annual.policy == pol].set_index("year").sort_index()
        policy_line(left, panel.index, panel.signed_projects, pol)
        delta = (panel.total_t - zero.total_t).cumsum()/1000
        policy_line(right, panel.index, delta, pol)
    left.set(ylabel="项目数（路径均值）", title="(a) 在营项目中签约保有的家数")
    right.set(ylabel="累计柴油（千吨）", title="(b) 相对 S0 的累计应急增供")
    for ax in (left, right):
        calendar_axis(ax, zero.index)
        ax.legend(ncol=2, loc="best")
    export(fig, dest, "fig06_contract_dynamics")


def policy_intervals(ax, records, labels, title, unit, scale, policies=("S1", "S2", "S12")):
    variants = list(labels)
    offsets = np.linspace(-.2, .2, len(policies))
    ax.axvline(0, color="#777", ls=":", lw=.8)
    for offset, policy in zip(offsets, policies):
        part = records[records.policy == policy].set_index("scenario").loc[variants]
        positions = np.arange(len(variants)) + offset
        mean = part["mean"].to_numpy() * scale
        intervals = np.maximum(np.vstack((mean-part.lo.to_numpy()*scale, part.hi.to_numpy()*scale-mean)), 0)
        ax.errorbar(mean, positions, xerr=intervals, fmt=SYMBOLS[policy], ms=3.4, capsize=1.7,
                    color=COLORS[policy], label=policy, lw=.85, mfc="white", mew=.85)
    ax.set(yticks=range(len(variants)), yticklabels=list(labels.values()),
           ylim=(len(variants)-.45,-.55), xlabel=unit, title=title)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def figure_stress(effects, dest):
    labels = {"central": "主情景", "higher_fixed_costs": "固定费提高",
              "delayed_pipeline": "在建投产推迟", "slow_reversion": "价格回归减慢",
              "largest_outage": "宁煤当次不可用", "pipeline_unqualified": "新线均无柴油资格",
              "lagged_review": "参考上年经营实绩",
              "life_25y": "技术寿命 25 年", "life_35y": "技术寿命 35 年"}
    labels = {key: label for key, label in labels.items() if key in effects.scenario.values}
    fig, axes = two_panels(3.8)
    base = effects[effects.reference == "S0"]
    policy_intervals(axes[0], base[base.metric == "capacity_mty_years"], labels,
                     "(a) 相对 S0 的累计产能年", "产能年（万吨/年 × 年）", 100.)
    policy_intervals(axes[1], base[base.metric == "total_t"], labels,
                     "(b) 相对 S0 的累计交付", "柴油（千吨）", .001)
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.26), ncol=3, handlelength=1.0, columnspacing=.8)
    export(fig, dest, "fig07_sensitivity")


def figure_parameter_audit(matched, dest):
    """Show conditional policy comparisons at the common training expenditure target."""
    labels = {"central": "基准情景", "coal_4": "煤价系数为 4",
              "margin_minus_952": "边际减少 952 元/吨",
              "gap_10k": "柴油缺口 1 万吨", "gap_40k": "柴油缺口 4 万吨"}
    fig, axes = two_panels(3.55)
    to_s0 = matched.rename(columns={"extra_t": "mean", "extra_t_lo": "lo", "extra_t_hi": "hi"})
    to_s1 = matched.rename(columns={"extra_t_vs_s1": "mean",
                                    "extra_t_vs_s1_lo": "lo", "extra_t_vs_s1_hi": "hi"})
    policy_intervals(axes[0], to_s0, labels, "(a) 相对 S0 的累计增供", "柴油（千吨）", .001)
    policy_intervals(axes[1], to_s1, labels, "(b) 相对 S1 的累计交付差", "柴油（千吨）", .001, ("S2", "S12"))
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3,
                  handlelength=1.0, columnspacing=.8)
    export(fig, dest, "fig11_parameter_audit")


def plot_industry(tables_dir, figures_dir):
    from .v36_evolution_comparison import figure_evolution_comparison

    paper_style()
    folder = Path(tables_dir)
    annual = pd.read_csv(folder / "annual.csv")
    effects = pd.read_csv(folder / "effects.csv")
    figure_prices(pd.read_csv(folder / "prices.csv"), figures_dir)
    figure_stock(annual, figures_dir)
    figure_trace(pd.read_csv(folder / "trace.csv"), figures_dir)
    figure_phase(pd.read_csv(folder / "phase.csv"), figures_dir)
    figure_effects(effects, "central", figures_dir)
    figure_dynamics(annual, figures_dir)
    figure_stress(effects, figures_dir)
    figure_exit_stress(pd.read_csv(folder / "audit_locked.csv"), figures_dir)
    figure_parameter_audit(pd.read_csv(folder / "audit_matched.csv"), figures_dir)
    figure_ledger(pd.read_csv(folder / "daily_ledger.csv"), figures_dir)
    figure_evolution_comparison(tables_dir, figures_dir)


def figure_exit_stress(audit, dest):
    fixed = audit.scenario.eq("central") | audit.scenario.str.startswith("fixed_")
    panel = audit[(audit.policy == "S0") & fixed].sort_values("operating_fixed_cost")
    fig, axes = two_panels(3.2)
    for ax, metrics, title in zip(axes, ((("entered", "选择进入存续名单"), ("declined", "竣工放弃经营")),
                                         (("closed", "在营线经济关闭"), ("retired", "到龄退役"))),
                                  ("(a) 三条在建线的开业决定", "(b) 存续项目的退出原因")):
        for (metric, label), color, mark, ls in zip(metrics, ("#287ca3", "#bc5828"), ("o", "^"), ("-", "--")):
            ax.plot(panel.operating_fixed_cost, panel[metric], marker=mark, ms=4, color=color, ls=ls, label=label)
        ax.set(xlabel="年运行固定费（元/单位年产能）", ylabel="全期项目数（路径均值）", title=title)
        ax.set_xticks([120, 400, 800, 1200, 1600])
        ax.legend(loc="best")
    export(fig, dest, "fig08_entry_exit_costs")


def figure_ledger(ledger, dest):
    data = ledger.copy()
    data["day"] = np.arange(1, len(data)+1)
    fig, (left, right) = two_panels()
    daily = data.ordinary_cash_yuan.to_numpy()/1e4
    left.plot(data.day, daily, color="#287ca3", lw=.95)
    left.axhline(0, color="#444", lw=.8)
    left.fill_between(data.day.to_numpy(), daily, 0, where=daily < 0, color="#bc5828", alpha=.3)
    left.set(ylabel="常规经营净现金（万元/日）", title="(a) 逐日结算")
    accu = data.cumulative_cash_yuan.to_numpy()/1e8
    right.plot(data.day, accu, color="#287ca3", label="累计常规经营净现金")
    peak = np.maximum.accumulate(np.r_[0., accu])[1:]
    right.plot(data.day, peak, color="#555", ls="--", lw=.8, label="此前最高值（含期初）")
    right.fill_between(data.day.to_numpy(), accu, peak, color="#bc5828", alpha=.25)
    right.set(ylabel="累计净现金（亿元）", title="(b) 年内回撤与年终结算")
    right.legend(loc="best")
    for ax in (left, right):
        ax.set_xlim(1, len(data))
        ax.set_xlabel("当年第几天")
    export(fig, dest, "figA1_daily_settlement")
