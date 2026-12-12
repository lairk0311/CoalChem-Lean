"""Regenerate all quantitative manuscript figures. Figure 1 is preserved verbatim.

Run from any directory after run_v316.py. Requires a Chinese font such as
Noto Sans CJK SC. PNGs at 400 dpi keep the Overleaf project font-independent.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/v316"
PICS = HERE / "figures"
DARK, GRAY, LINE = "#152E47", "#526779", "#CED9E2"
BLUE, GREEN, RUST, GOLD = "#185D9B", "#08796E", "#AE4322", "#99600B"
COLOUR = {"S0": GRAY, "S1": BLUE, "S2": RUST, "S12": GREEN}
PALE = {"S0": "#e2e6e9", "S1": "#dbeaf8", "S2": "#f8e2d7", "S12": "#d4eee8"}
LABELS = ["S0  无政策", "S1  容量补偿", "S2  按量补贴", "S12  组合"]
HMAP = LinearSegmentedColormap.from_list("gain", ["#993919", "#f1c5ae", "#f8f9f8", "#a7cee8", "#124d7b"])


def configure(temp):
    # Matplotlib usually sees just the first (JP) face in a TTC. Expose the
    # SC face for mainland character forms without redistributing any fonts.
    names = {f.name for f in fontManager.ttflist}
    if "Noto Sans CJK SC" not in names:
        from fontTools.ttLib import TTCollection

        for f in fontManager.ttflist.copy():
            if f.name == "Noto Sans CJK JP" and f.fname.endswith(".ttc"):
                for face in TTCollection(f.fname, lazy=True).fonts:
                    if face["name"].getDebugName(1) == "Noto Sans CJK SC":
                        where = Path(temp) / (Path(f.fname).stem + ".otf")
                        face.save(where)
                        fontManager.addfont(str(where))
                        names.add("Noto Sans CJK SC")
                        break
    font = next(
        (
            x
            for x in (
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "Microsoft YaHei",
                "PingFang SC",
                "SimHei",
                "Noto Sans CJK JP",
            )
            if x in names
        ),
        None,
    )
    if not font:
        raise RuntimeError("Please install fonts-noto-cjk or another Chinese font.")
    mpl.rcParams.update(
        {
            "font.family": [font, "DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "axes.edgecolor": LINE,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "grid.linewidth": 0.65,
            "grid.color": "#dbe3ea",
            "lines.linewidth": 2.0,
            "patch.linewidth": 0.5,
            "axes.linewidth": 0.7,
        }
    )
    PICS.mkdir(exist_ok=True)


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def export(fig, name):
    fig.savefig(PICS / (name + ".png"), facecolor="white", dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def head(ax, title, grid="y"):
    ax.set_title(title, loc="left", pad=10, color=DARK)
    ax.tick_params(length=0, pad=5)
    if grid:
        ax.grid(axis=grid)


def background():
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.9, 2.65),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.38], "wspace": 0.12},
    )
    head(a, "（a）进口中断与年化缺口")
    x = np.linspace(18, 36, 181)
    y = np.maximum(0, 37800 - (57773 * (1 - x / 100) + 21600) * 0.56)
    a.plot(x, y, color=BLUE)
    a.axhline(859, ls="--", lw=1.25, color=GREEN)
    a.text(18.6, 1060, "在产规模 859", fontsize=9, color=GREEN)
    for r in (30, 33):
        v = np.interp(r, x, y)
        a.scatter(r, v, color=RUST, s=25, zorder=3)
        a.annotate(f"{v:.0f}", (r, v), (-7, 4), "data", "offset points", ha="right", color=RUST)
    a.set(
        xticks=[20, 25, 30, 33, 36],
        xlim=(18, 36.5),
        xlabel="进口中断率（%）",
        ylim=(0, 5300),
        ylabel="缺口（万吨/年）",
    )
    head(b, "（b）组合净价与经营毛利零点")
    frame = pd.read_csv(ROOT / "experiments/v3141/basket_price_v2.csv", parse_dates=["date"])
    s = frame.set_index("date").basket_net_yuan_per_t.resample("ME").mean()
    b.axvspan(s.index[0], pd.Timestamp("2022-05-01"), fc="#e9eff5")
    b.plot(s.index, s.values, color=BLUE, lw=1.35)
    b.axhline(5020, color=RUST, lw=1.3, ls="--")
    b.text(pd.Timestamp("2014-08-01"), 8330, "石脑油价格重建期", fontsize=9, color=GRAY)
    b.text(pd.Timestamp("2026-11-25"), 4710, "5020", fontsize=9, color=RUST, ha="right")
    b.set(
        ylabel="组合净价（元/吨）",
        xlabel="年份",
        ylim=(2800, 9000),
        xlim=(pd.Timestamp("2014-03-01"), pd.Timestamp("2027-01-01")),
    )
    b.xaxis.set_major_locator(mdates.YearLocator(3))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    export(fig, "fig02_data")


def comparison():
    df = read("contracts").query("case=='reference' & design=='equal'")
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.9, 2.85), layout="constrained", gridspec_kw={"wspace": 0.13}
    )
    y = np.arange(4)
    head(a, "（a）常态与危机条件保障率", "x")
    a.hlines(y, df.regular * 100, df.crisis * 100, color=LINE, lw=4)
    a.scatter(df.regular * 100, y, color=BLUE, s=40, label="常态", zorder=3)
    a.scatter(df.crisis * 100, y, color=GREEN, marker="D", s=38, label="危机", zorder=3)
    a.set(
        yticks=y,
        yticklabels=LABELS,
        xticks=[0, 25, 50, 75, 100],
        xlim=(-2, 102),
        xlabel="按名义产能加权（%）",
        ylim=(3.45, -1.15),
    )
    a.legend(ncol=2, loc="upper center", borderaxespad=-0.15, handletextpad=0.12)
    head(b, "（b）相对无政策的年净福利增量", "x")
    values = df.gain_yuan / 1e4
    b.axvline(0, color=DARK, lw=0.85)
    b.barh(y, values, color=[COLOUR[k] for k in df.policy], height=0.45)
    for i, val in enumerate(values):
        b.text(
            val + (8 if val >= 0 else -8),
            i,
            f"{val:+.1f}" if i else "0",
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=10,
            color=DARK,
        )
    b.set(
        yticks=y,
        yticklabels=df.policy,
        xticks=[-200, -100, 0, 100],
        xlim=(-320, 190),
        ylim=(3.45, -1.15),
        xlabel="净福利增量（万元/年）",
    )
    b.text(0, -0.82, "三种干预年均预算均为 1150 万元", color=GRAY, ha="center", fontsize=9)
    export(fig, "fig03_comparison")


def mix():
    df = read("mix")
    fig, axes = plt.subplots(1, 3, figsize=(8.15, 2.5), layout="constrained", gridspec_kw={"wspace": 0.08})
    for ax, c, tag, loc in zip(axes, (3700, 4200, 4700), "abc", ((-7, -21), (-8, -26), (5, -25))):
        sub = df.query("cost==@c")
        x, y = 100 * sub.fraction.to_numpy(), sub.gain_yuan.to_numpy() / 1e4
        i = int(y.argmax())
        head(ax, f"（{tag}）成本 {c} 元/吨")
        ax.plot(x[1:-1], y[1:-1], color=GREEN)
        ax.scatter([0, 100], [y[0], y[-1]], s=31, zorder=3, c=[RUST, BLUE])
        ax.scatter(x[i], y[i], s=80, facecolor="none", ec=DARK, zorder=4, lw=1.0)
        ax.annotate(
            f"最高点 {x[i]:.0f}%",
            (x[i], y[i]),
            xytext=loc,
            textcoords="offset points",
            ha="right" if i else "left",
            fontsize=9,
            bbox=dict(fc="white", ec="none", alpha=0.92, pad=0.85),
        )
        ax.set(xticks=[0, 25, 50, 75, 100], xlim=(-5, 105), xlabel="容量份额（%）")
        ax.margins(y=0.1)
        if c == 3700:
            ax.axhline(0, color=GRAY, lw=0.8, ls="--")
            ax.set_ylabel("年净福利增量（万元）")
    export(fig, "fig04_split")


def risk():
    d = read("risk_eta")
    thresholds = read("thresholds").set_index("threshold").value
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.85, 2.7),
        layout="constrained",
        gridspec_kw={"wspace": 0.12, "width_ratios": [1.24, 1]},
    )
    head(a, "（a）动员率与年净福利增量")
    a.axhline(0, color=DARK, lw=0.85)
    a.axvline(60, color=GRAY, ls=":", lw=1.0)
    for den, color, style in zip((6, 15, 30, 60), (GRAY, GREEN, BLUE, RUST), ("--", "-.", "-", ":")):
        z = d.query("p_den==@den")
        a.plot(100 * z.eta, z.gain_yuan / 1e4, label=f"1/{den}", color=color, ls=style)
    a.scatter(
        [60],
        [d.query("p_den==30 & eta==0.60").gain_yuan.iloc[0] / 1e4],
        s=36,
        color=BLUE,
        ec="white",
        zorder=4,
    )
    a.set(
        xticks=[0, 20, 40, 60, 80, 100],
        xlim=(0, 100),
        xlabel="未签约动员率（%）",
        ylabel="S1 相对 S0（万元/年）",
    )
    a.legend(ncol=2, loc="upper right", handlelength=1.7, columnspacing=0.9)
    head(b, "（b）S1 相对 S0 的盈亏平衡点", "x")
    for i, n in enumerate((6, 15, 30, 60)):
        x = thresholds[f"eta_p{n}"] * 100
        col = BLUE if n == 30 else GRAY
        b.hlines(i, 0, x, color="#9fc0dc", lw=3)
        b.scatter(x, i, color=col, zorder=3, s=32)
        b.text(
            x - 3.5 if x > 78 else x + 3.5,
            i - 0.14 if x > 78 else i,
            f"{x:.2f}",
            fontsize=10,
            ha="right" if x > 78 else "left",
            va="bottom" if x > 78 else "center",
            color=col,
        )
    b.set(
        xticks=[0, 25, 50, 75, 100],
        xlim=(0, 101),
        yticks=range(4),
        yticklabels=["1/6", "1/15", "1/30", "1/60"],
        ylim=(3.4, -0.75),
        xlabel="临界动员率（%）",
        ylabel="危机进入强度",
    )
    export(fig, "fig05_risk")


def timing():
    df = read("timing").query("eta==0.60 & p_den==30")
    w = df.pivot(index="steps", columns="days", values="gain_yuan") / 1e4
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.9, 3.0),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.15},
    )
    head(a, "（a）年净福利增量（万元）", None)
    colors = np.arcsinh(w.to_numpy() / 240.0)
    a.imshow(colors, aspect="auto", cmap=HMAP, vmin=-2.2, vmax=2.2)
    for (i, j), v in np.ndenumerate(w.to_numpy()):
        a.text(
            j,
            i,
            f"{v:+.0f}",
            va="center",
            ha="center",
            fontsize=10,
            color="white" if abs(colors[i, j]) > 1.45 else DARK,
        )
    a.add_patch(Rectangle((0.52, 2.52), 0.96, 0.96, ec=DARK, fc="none", lw=1.4))
    a.set(
        xticks=range(4),
        xticklabels=w.columns,
        yticks=range(6),
        yticklabels=w.index,
        xlabel="平均持续期（天）",
        ylabel="年修订频率（次）",
    )
    head(b, "（b）危机条件保障率之差")
    for n, col, label in ((28, GRAY, "28"), (84, BLUE, "84"), (200, GREEN, "200")):
        d = df.query("steps==@n")
        b.plot(
            d.days,
            (d.c1 - d.c0) * 100,
            color=col,
            label=label + " 次/年",
            marker="o",
            ms=5,
            ls={28: "--", 84: "-", 200: "-."}[n],
        )
    b.set(xticks=w.columns, xlabel="平均持续期（天）", ylabel="S1 减 S0（百分点）", ylim=(0, 53))
    b.legend(loc="upper right")
    export(fig, "fig06_timing")


def price_maps():
    df = read("price_cost")
    df = df[df.price.isin([5000, 5496, 5800, 6200, 6500])]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15), layout="constrained", gridspec_kw={"wspace": 0.14})
    for a, method, title in zip(
        axes, ["equal", "locked"], ["（a）各情景分别匹配年均支出", "（b）事先固定参照情景费率"]
    ):
        head(a, title, None)
        z = df[(df.design == method) & (df.policy == "S0")].pivot(
            index="cost", columns="price", values="winner"
        )
        ks = list(COLOUR)
        codes = np.array([[ks.index(x) for x in row] for row in z.values])
        a.imshow(codes, cmap=ListedColormap(list(PALE.values())), vmin=-0.5, vmax=3.5, aspect="auto")
        for (i, j), k in np.ndenumerate(z.values):
            a.text(j, i, k, ha="center", va="center", color=COLOUR[k], weight="bold")
        for j in np.arange(0.5, 4, 1):
            a.axvline(j, color="white", lw=2.0)
            a.axhline(j, color="white", lw=2.0)
        a.set(
            xticks=range(5),
            xticklabels=z.columns.astype(int),
            yticks=range(5),
            yticklabels=z.index,
            xlabel="危机结算净价（元/吨）",
            ylabel="企业应急成本（元/吨）",
        )
    export(fig, "fig07_markets")


def development():
    df = read("calendar")
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.8, 2.75), layout="constrained", gridspec_kw={"wspace": 0.15}
    )
    head(a, "（a）稳态保障率")
    head(b, "（b）S1 相对 S0 的年净福利增量")
    x = np.arange(5)
    for rule, col, lab, sym in (
        ("per_capacity", BLUE, "按产能扩充预算", "o"),
        ("unchanged", GREEN, "维持原预算", "s"),
    ):
        d = df[df.rule == rule]
        a.plot(x, 100 * d.r1, c=col, marker=sym, ms=5, label=lab)
        b.plot(x, d.gain_yuan / 1e4, c=col, marker=sym, ms=5)
    a.plot(x, 100 * d.r0, c=GRAY, ls=":", marker="^", ms=5, label="S0")
    for ax in (a, b):
        ax.set(xticks=x, xticklabels=d.period.to_list(), xlabel="投产阶段", xlim=(-0.15, 4.15))
    a.set(ylabel="保障率（%）", ylim=(0, 85))
    b.set(ylabel="年净福利增量（万元）", ylim=(0, 475))
    b.legend(a.lines[:2], ["按产能扩充预算", "维持原预算"], loc="upper left", handlelength=1.5)
    a.text(3.3, 15.8, "S0", color=GRAY, ha="center")
    export(fig, "fig08_calendar")


def regret():
    z = read("margin_regret")
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.9, 2.9),
        layout="constrained",
        gridspec_kw={"wspace": 0.14, "width_ratios": [1.15, 1]},
    )
    head(a, "（a）粗网格方案的遗漏区间")
    head(b, "（b）加密后方案的福利损失")
    m = read("locked_regret").query("parts == 100 & policy == 'S12'")
    sample = m.price - m.cost - 1320
    a.plot(z.margin, z.pairs_regret_yuan / 1e4, color=RUST, lw=1.8)
    a.scatter(sample, m.regret_yuan / 1e4, s=24, color=DARK, zorder=3, label="原价格与成本组合")
    a.axvline(-425, ymax=0.89, c=RUST, ls=":", lw=0.9)
    a.annotate(
        "毛利 −425",
        xy=(-425, 5615),
        xytext=(-330, 4700),
        fontsize=9,
        color=RUST,
        arrowprops={"arrowstyle": "-", "color": RUST, "lw": 0.8},
    )
    a.set(ylim=(-220, 6400), xlim=(-700, 100), xticks=[-600, -400, -200, 0])
    a.legend(loc="center right", fontsize=9, handletextpad=0.2)
    b.plot(z.margin, z.step1_regret_yuan / 1e4, c=BLUE)
    b.set(ylim=(-12, 370), xlim=(-1020, 1480), xticks=[-1000, -500, 0, 500, 1000, 1480])
    for ax in (a, b):
        ax.set(xlabel="未补贴交付毛利（元/吨）", ylabel="年福利损失（万元）")
    export(fig, "fig09_regret")


def transitions():
    z, d = read("crisis_path"), read("composition")
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.85, 2.85), layout="constrained", gridspec_kw={"wspace": 0.1}
    )
    head(a, "（a）持续处于危机时的签约响应")
    head(b, "（b）长期签约产能份额的累积分布")
    for k, ls in (("S1", "-"), ("S12", "-."), ("S0", "-"), ("S2", ":")):
        f = z[z.policy == k]
        a.plot(f.nominal_days, f.share * 100, c=COLOUR[k], label=k, ls=ls, lw=2.05)
        q = d[d.policy == k].groupby("share").mass.sum().sort_index().cumsum()
        b.step(q.index * 100, q * 100, where="post", c=COLOUR[k], ls=ls, lw=1.8)
    a.set(
        xlim=(0, 181),
        ylim=(0, 104),
        xticks=[0, 30, 60, 90, 120, 150, 180],
        xlabel="按微步折算的天数",
        ylabel="条件保障率（%）",
    )
    a.legend(loc="lower right", ncol=2, columnspacing=0.8, handlelength=2.0)
    b.set(xlim=(-1, 101), ylim=(0, 104), xlabel="签约产能占比（%）", ylabel="累积概率（%）")
    export(fig, "figC1_path")


def beta():
    df = read("robustness").query("variable=='beta'").copy()
    df["level"] = df.level.astype(float)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.85, 2.65), layout="constrained", gridspec_kw={"wspace": 0.16}
    )
    head(a, "（a）响应曲线与项目规模")
    head(b, "（b）选择强度与净福利")
    x = np.linspace(-55, 55, 401)
    for cap, col, ls in [(400, BLUE, "-"), (100, GREEN, "--"), (15, RUST, "-.")]:
        p = 100 / (1 + np.exp(-1e-6 * cap * 1e4 * 0.4 * x))
        a.plot(x, p, c=col, ls=ls, label=str(cap) + " 万吨")
    a.legend(fontsize=9, loc="upper left", handlelength=1.6)
    a.set(xlabel="毛利偏离项目无差异点（元/吨）", ylabel="获选后签约概率（%）")
    b.axhline(0, c=GRAY, lw=0.8, ls="--")
    for k, style in (("S1", "o-"), ("S2", "D:"), ("S12", "s-.")):
        z = df[df.policy == k].sort_values("level")
        b.semilogx(z.level, z.gain_yuan / 1e4, style, ms=4.5, color=COLOUR[k], label=k)
    b.set(xlabel="选择强度（年/元）", ylabel="年净福利增量（万元）", ylim=(-265, 307))
    b.legend(loc="upper left", handlelength=1.5, borderaxespad=0.1)
    export(fig, "figC2_beta")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        configure(tmp)
        for method in (
            background,
            comparison,
            mix,
            risk,
            timing,
            price_maps,
            development,
            regret,
            transitions,
            beta,
        ):
            method()
