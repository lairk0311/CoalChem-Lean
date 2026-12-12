"""Two standalone V3.16 figure sets. All dimensions below are printed points.

Run with --font /path/to/NotoSansSC[wght].ttf. Neither the original figures
nor the model runs are modified. No interpolation of omitted market scenarios.
"""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent / "V3.16"
W = 440
POL = ["S0", "S1", "S2", "S12"]
FIGURES = []
DENS = (6, 15, 30, 60)
NAMES = ("V3151", "Machine")


def register_font(file, tmp):
    # Subset before instancing to avoid a large temporary system font.
    font = TTFont(file, recalcTimestamp=False)
    chars = Path(__file__).read_text(encoding="utf8")
    chars += "".join(chr(n) for n in range(32, 127))
    chars += "−–·×≃≈∆Δβληθαπ⁰¹²³⁴⁵⁶⁷⁸⁹⁻"
    sub = subset.Subsetter()
    sub.populate(text=chars)
    sub.subset(font)
    if "fvar" in font:
        font = instantiateVariableFont(font, {"wght": 400}, inplace=True, updateFontNames=True)
    path = Path(tmp) / "regular.ttf"
    font.recalcTimestamp = False
    font.save(path)
    fm.fontManager.addfont(path)
    return fm.FontProperties(fname=path).get_name()


def configure(style, font):
    global A, PLACE, INK, EDGE, NAVY, TEAL, RUST, GREY, COLORS, P, LW, DIM, WASH
    A = style == "V3151"
    PLACE = HERE / style
    (PLACE / "figures").mkdir(exist_ok=True, parents=True)
    INK = "#182C40" if A else "#111111"
    EDGE = "#8494A3" if A else "#111111"
    DIM = "#4A6279" if A else INK
    WASH = "#EDF1F5"
    NAVY, TEAL, RUST, GREY = (
        ("#235586", "#187A76", "#A13E25", "#707E8F") if A else ("#0072BD", "#7E2F8E", "#D95319", "#5B5B5B")
    )
    COLORS = ["#808080", "#1F77B4", "#2CA02C", "#D62728"] if A else [GREY, NAVY, RUST, TEAL]
    P = dict(zip(POL, COLORS))
    LW = 1.35 if A else 0.78
    latin = next(
        n
        for n in ("Liberation Sans", "Arial", "DejaVu Sans")
        if n in {f.name for f in fm.fontManager.ttflist}
    )
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": [font] if A else [latin, font],
            "font.size": 8.2,
            "mathtext.fontset": "stixsans",
            "axes.unicode_minus": True,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": EDGE,
            "axes.labelsize": 8.5 if A else 8.25,
            "axes.titlesize": 8.7 if A else 8.2,
            "axes.spines.top": not A,
            "axes.spines.right": not A,
            "axes.linewidth": 0.59 if A else 0.48,
            "axes.axisbelow": True,
            "axes.labelpad": 3,
            "axes.titlepad": 4.5 if A else 3.5,
            "xtick.top": not A,
            "ytick.right": not A,
            "grid.color": "#DEE4EB",
            "grid.linewidth": 0.48,
            "legend.fontsize": 7.7,
            "legend.frameon": False,
            "legend.handlelength": 1.75,
            "legend.handletextpad": 0.5,
            "legend.borderpad": 0.15,
            "legend.borderaxespad": 0.55,
            "legend.labelspacing": 0.34,
            "legend.columnspacing": 1.2,
            "lines.linewidth": LW,
            "lines.markersize": 4.2 if A else 3.1,
            "lines.markeredgewidth": 0.75,
            "lines.solid_capstyle": "round",
            "path.simplify": False,
            "pdf.compression": 9,
        }
    )
    for axis in "xy":
        mpl.rcParams.update(
            {
                axis + "tick.direction": "out" if A else "in",
                axis + "tick.color": EDGE,
                axis + "tick.labelcolor": INK,
                axis + "tick.labelsize": 7.7 if A else 7.8,
                axis + "tick.major.size": 2.6 if A else 2.2,
                axis + "tick.major.width": 0.55 if A else 0.45,
                axis + "tick.major.pad": 2.25 if A else 3.1,
            }
        )


def read(name):
    return pd.read_csv(ROOT / "results" / "v316" / (name + ".csv"))


def canvas(h):
    fig = plt.figure(figsize=(W / 72, h / 72), dpi=144, facecolor="white")
    return fig


def box(fig, x, y, w, h, title="", grid=True):
    height = fig.get_figheight() * 72
    ax = fig.add_axes([x / W, y / height, w / W, h / height])
    if title:
        ax.set_title(title)
    if A and grid:
        ax.grid(axis="y")
    return ax


def pair(height, left, right, xl=39, xr=266, w=170, bottom=29, top=18, grid=True):
    fig = canvas(height)
    a, b = (
        box(fig, x, bottom, w, height - top - bottom, name, grid) for x, name in [(xl, left), (xr, right)]
    )
    return fig, a, b


def save(fig, name):
    fig.savefig(
        PLACE / "figures" / (name + ".pdf"),
        metadata={"Title": f"V3.16 / {PLACE.name} / {name}", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    FIGURES.append(name)


def val(n, k=2, sign=False):
    return format(float(n), ("+" if sign else "") + "." + str(k) + "f").replace("-", "−")


def point(ax, tx, ty, x, y, label, c=None, ha="center", size=7.7, head=True, shrink=1.6):
    """Direct labels with short leader lines, in data coordinates."""
    c = (c or INK) if A else INK
    arrow = ("->" if A else "Simple,head_length=.80,head_width=.45,tail_width=.045") if head else "-"
    ax.annotate(
        label,
        (x, y),
        xytext=(tx, ty),
        ha=ha,
        va="center",
        fontsize=size,
        color=c,
        zorder=8,
        linespacing=1.25,
        arrowprops={
            "arrowstyle": arrow,
            "color": c,
            "shrinkA": 1,
            "shrinkB": shrink,
            "mutation_scale": 7.2,
            "lw": 0.65 if A else (0.15 if head else 0.45),
        },
    )


def table_axes(ax, rows, cols, xlabel="", ylabel=""):
    ax.set(
        xticks=np.arange(len(cols)),
        xticklabels=cols,
        yticks=np.arange(len(rows)),
        yticklabels=rows,
        xlim=(-0.5, len(cols) - 0.5),
        ylim=(len(rows) - 0.5, -0.5),
        xlabel=xlabel,
        ylabel=ylabel,
    )
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(not A)
    ax.grid(False)


def data():
    raw = pd.read_csv(ROOT / "experiments/v3141/basket_price_v2.csv", parse_dates=["date"])
    s = raw.set_index("date").basket_net_yuan_per_t.resample("ME").mean()
    prices = s.to_numpy()
    # Months are plotted at mid-month, including the two partial months.
    months = np.asarray(s.index.year + (s.index.month - 0.5) / 12)
    state = np.digitize(prices, [5020, 5320])
    t = np.full((3, 3), 0.5)
    np.add.at(t, (state[:-1], state[1:]), 1)
    t /= t.sum(axis=1)[:, None]
    assert len(s) == 152 and (state == 0).sum() == 52
    assert np.allclose(
        np.linalg.matrix_power(t, 12),
        [[0.4967, 0.0742, 0.4291], [0.3209, 0.0665, 0.6126], [0.2575, 0.0637, 0.6788]],
        atol=5.1e-5,
    )
    if A:
        fig = canvas(212)
        a = box(fig, 40, 29, 162, 171, grid=True)
        b = box(fig, 261, 128, 173, 68, "阴影为亏损月份（占 34.21%）")
        c = box(fig, 261, 20, 173, 52, "月度转移概率（行指本月，列指下月）", grid=False)
        states = ["亏损", "微利", "良好"]
        table_axes(c, states, states)
        for (i, j), n in np.ndenumerate(t):
            c.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=mpl.colormaps["Blues"](n), ec="none"))
            c.text(j, i, val(n, 4), ha="center", va="center", c="white" if n > 0.50 else INK, fontsize=8)
    else:
        fig, a, b = pair(
            181,
            r"(a)  收率 56%，在产产能 859 万吨/年",
            r"(b)  月均组合净价，2014.04–2026.11",
            w=168,
            xl=40,
            xr=265,
        )
    theta = 100 * (1 - (37800 / 0.56 - 21600) / 57773)
    x = np.array([0, theta, 30.0, 33.0, 40.0])
    y = np.maximum(0, 37800 - 0.56 * (21600 + 57773 * (1 - x * 0.01)))
    a.set(
        xlim=(0, 40),
        ylim=(-100, 6600),
        xticks=[0, 10, 20, 30, 40],
        yticks=range(0, 6001, 1000 if A else 1500),
        xlabel="原油进口中断率（%）",
        ylabel="年化缺口（万吨/年）",
    )
    if A:
        a.axvspan(30, 33, fc="#FAE5DD", zorder=0)
        a.fill_between(x, 0, y, color=WASH, zorder=-1)
    a.plot(x, y, color=NAVY, lw=1.6 if A else 0.85, label="年化成品油缺口")
    a.axhline(
        859,
        color=TEAL if A else RUST,
        ls="--" if A else "-",
        lw=1.1 if A else 0.78,
        label="在产产能 859 万吨/年",
    )
    if A:
        a.legend(loc="upper left", fontsize=7.65)
        a.axvline(theta, ymax=0.82, c=DIM, ls=":", lw=0.85)
        point(a, 1.0, 1750, theta, 1750, "临界值 20.55%", ha="left", size=7.4)
    else:
        point(a, 10.9, 1840, theta, 0, "临界值 20.55%")
        point(a, 33.5, 1750, 29, 859, "在产产能")
    for j, pos in [(2, 2950), (3, 4340)]:
        a.plot(x[j], y[j], "o", color=RUST if A else INK, ms=4.0 if A else 2.6)
        point(
            a,
            1.1 if A else 3.2,
            pos if A else pos + 200,
            x[j],
            y[j],
            f"{x[j]:.0f}% 时为 {y[j]:.0f}",
            RUST,
            ha="left",
            head=not A,
            shrink=2,
        )
    b.set(
        xlim=(2014, 2027),
        ylim=(2800, 8860 if A else 9200),
        xticks=[2014, 2017, 2020, 2023, 2026],
        yticks=[3000, 5000, 7000] if A else range(3000, 9001, 1000),
        ylabel="净价（元/吨）",
    )
    b.plot(months, prices, color=NAVY, lw=1.0 if A else 0.72)
    if A:
        changes = np.diff(np.r_[False, state == 0, False].astype(int))
        for k, l in zip(np.where(changes == 1)[0], np.where(changes == -1)[0]):
            b.axvspan(months[k] - 1 / 24, months[l - 1] + 1 / 24, fc="#FAE5DD", ec="none", zorder=-1)
        b.axhline(5020, c=RUST, lw=0.86, ls="--", label="盈亏线 5020")
        b.axhline(5320, c=TEAL, lw=1.0, ls=":", label="良好线 5320")
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.4)
    else:
        b.set_xlabel("年份")
        b.axhline(5020, c=RUST, lw=0.72)
        b.axhline(5320, c=TEAL, lw=0.72)
        point(b, 2024, 3780, 2022.8, 5020, "盈亏线 5020")
        point(b, 2016.7, 7860, 2016.5, 5320, "良好线 5320")
        peak = np.argmax(np.where(months < 2024, prices, -np.inf))
        point(b, 2020.5, 8550, months[peak], prices[peak], "月均净价")
    save(fig, "fig02_data")


def comparison():
    df = read("contracts").query("case=='reference' & design=='equal'").set_index("policy").loc[POL]
    gain = df.gain_yuan.to_numpy() / 1e4
    assert np.array_equal(np.round(gain, 2), [0, 98.63, -230, -78.97])
    x = np.arange(4)
    if A:
        # The three percentages share a common zero and identical vertical scaling.
        fig = canvas(222)
        cover = (0, 114), [0, 25, 50, 75, 100]
        specs = [
            ("常态保障率（%）", df.regular * 100, *cover, 2),
            ("危机条件保障率（%）", df.crisis * 100, *cover, 2),
            ("稳态保障率（%）", df.share * 100, *cover, 2),
            ("危机有效供给（万吨/年）", df.q_c_t / 1e4, (0, 1030), [0, 250, 500, 750, 1000], 1),
            ("年均财政支出（万元）", df.fiscal_yuan / 1e4, (0, 1390), [0, 300, 600, 900, 1200], 0),
            ("净福利增量（万元/年）", gain, (-300, 166), [-200, -100, 0, 100], 2),
        ]
        for i, (title, v, limits, ticks, k) in enumerate(specs):
            ax = box(fig, 24 + 149 * (i % 3), 128 if i < 3 else 17, 112, 77, title)
            ax.bar(x, v, width=0.62, color=COLORS, zorder=3)
            ax.set(xticks=x, xticklabels=POL, xlim=(-0.6, 3.6), yticks=ticks, ylim=limits)
            ax.tick_params(labelsize=7.15, pad=1.7, length=1.7)
            if i == 5:
                ax.axhline(0, lw=0.62, color=INK)
            for j, n in enumerate(v):
                lab = val(n, k, i == 5) if n else "0"
                ax.annotate(
                    lab,
                    (j, n),
                    xytext=(0, 1.3 if n >= 0 else -1.2),
                    ha="center",
                    va="bottom" if n >= 0 else "top",
                    textcoords="offset points",
                    fontsize=6.8 if i == 5 else 7.15,
                    bbox={"fc": "white", "ec": "none", "pad": 0.25},
                )
    else:
        # Each slope connects two *conditional* means for the same policy.
        fig, a, b = pair(
            179,
            "(a)  常态与危机条件保障率",
            "(b)  相对无政策的年净福利增量",
            xl=34,
            xr=263,
            w=169,
            bottom=27,
        )
        a.set(
            xlim=(-0.33, 1.32),
            ylim=(0, 105),
            xticks=[0, 1],
            xticklabels=["常态", "危机"],
            yticks=np.arange(0, 101, 20),
            ylabel="保障率（%）",
        )
        for key, color, sx, sy in [("S1", NAVY, 0.27, 92), ("S12", TEAL, 0.19, 64), ("S0", RUST, 0.58, 31)]:
            v = df.loc[key, ["regular", "crisis"]].to_numpy(dtype=float) * 100
            a.plot([0, 1], v, c=color, marker="o", ms=2.9)
            px = 0.32 if key == "S1" else (0.38 if key == "S12" else 0.53)
            point(a, sx, sy, px, v[0] * (1 - px) + v[1] * px, "S0、S2" if key == "S0" else key)
            for j, num in enumerate(v):
                a.annotate(
                    val(num),
                    (j, num),
                    xytext=(-3 if j == 0 else 3, 0),
                    textcoords="offset points",
                    ha="right" if not j else "left",
                    va="center",
                    fontsize=7.25,
                )
        b.set(
            xticks=x,
            xticklabels=POL,
            xlim=(-0.55, 3.55),
            ylim=(-288, 155),
            yticks=[-250, -200, -150, -100, -50, 0, 50, 100, 150],
            ylabel="净福利增量（万元/年）",
        )
        b.axhline(0, color=INK, lw=0.45)
        for i, v in enumerate(gain):
            b.vlines(i, 0, v, color=COLORS[i], lw=0.95)
            b.plot(i, v, marker="o", color=COLORS[i], ms=4.1)
            b.annotate(
                val(v, 2, True) if i else "0",
                (i, v),
                xytext=(0, 5 if v >= 0 else -5),
                textcoords="offset points",
                va="bottom" if v >= 0 else "top",
                ha="center",
            )
        a.set_xlabel("市场状态")
        b.set_xlabel("政策制度")
    save(fig, "fig03_comparison")


def allocation():
    df = read("mix")
    fig = canvas(151)
    for j, (cost, tar) in enumerate([(3700, 100), (4200, 85), (4700, 0)]):
        t = f"({'abc'[j]})  成本 {cost} 元/吨"
        ax = box(fig, 40 + 146 * j, 29, 103, 104, t)
        q = df[df.cost == cost].sort_values("fraction")
        x = q.fraction.to_numpy() * 100
        y = q.gain_yuan.to_numpy() / 1e4
        i = int(y.argmax())
        assert x[i] == tar and len(q) == 101
        ax.set(xlim=(-6, 106), xticks=[0, 25, 50, 75, 100], xlabel="容量份额（%）")
        if j == 0:
            ax.set(ylim=(-270, 145), yticks=[-200, -100, 0, 100], ylabel="净福利增量（万元/年）")
            ax.axhline(0, color=GREY, lw=0.62, ls=":")
        elif j == 1:
            ax.set(ylim=(-280, 6500), yticks=[0, 1500, 3000, 4500, 6000])
        else:
            ax.set(ylim=(-225, 6020), yticks=range(0, 5001, 1000))
        # The two end contracts use different administration charges.
        ax.plot(x[1:-1], y[1:-1], c=NAVY)
        ax.scatter(
            x[[0, -1]],
            y[[0, -1]],
            s=12 if A else 9,
            c=[P["S2"], P["S1"]] if A else [RUST, RUST],
            linewidths=0,
            zorder=4,
        )
        ax.scatter(
            [x[i]],
            [y[i]],
            s=54 if A else 41,
            facecolors="none",
            edgecolors=INK,
            lw=0.8 if A else 0.62,
            zorder=6,
        )
        tx, ty = [(82, -68), (47, 3800), (38, 5370)][j]
        point(ax, tx, ty, x[i], y[i], f"{tar:.0f}%", shrink=4.3)
    save(fig, "fig04_split")


def risk():
    df = read("risk_eta")
    t = read("thresholds").set_index("threshold").value
    fig, a, b = pair(181, "(a)  S1 相对 S0 的年净福利增量", "(b)  补偿的盈亏平衡点", xl=42, xr=269, w=165)
    a.set(
        xlim=(0, 100),
        xticks=range(0, 101, 20),
        ylim=(-1450, 11600),
        yticks=[-1000, 0, 2500, 5000, 7500, 10000],
        xlabel="未签约动员率（%）",
        ylabel="净福利增量（万元/年）",
    )
    a.axhline(0, color=INK, lw=0.6)
    cols = [GREY, TEAL, NAVY, RUST]
    crit = np.array([t[f"eta_p{n}"] * 100 for n in DENS])
    assert np.array_equal(crit.round(2), [92.69, 81.95, 64.04, 28.23])
    for i, (n, col, ls) in enumerate(zip(DENS, cols, ["--", "-.", "-", (0, (1.2, 1.55))])):
        z = df[df.p_den == n].sort_values("eta")
        a.plot(z.eta * 100, z.gain_yuan / 1e4, color=col, ls=ls if A else "-", label="1/" + str(n))
        a.plot(crit[i], 0, "o", ms=3.7 if A else 2.7, c=col if A else INK, zorder=5)
    b.set(
        xlim=(-0.48, 3.48),
        xticks=range(4),
        xticklabels=[f"1/{d}" for d in DENS],
        ylim=(0, 107),
        yticks=range(0, 101, 20),
        xlabel="危机进入强度（1/年）",
        ylabel="临界动员率（%）",
    )
    if A:
        a.legend(ncol=2, loc="upper right", title="危机进入强度", title_fontsize=7.7)
        b.bar(range(4), crit, width=0.6, color=cols)
        for i, v in enumerate(crit):
            b.text(i, v + 1.5, val(v), ha="center", va="bottom", fontsize=8)
    else:
        a.legend(ncol=2, loc="upper right", title="危机进入强度", title_fontsize=8)
        b.set(
            xlim=(0, 66), xticks=DENS, xticklabels=[str(n) for n in DENS], xlabel="常态平均等待时间（年）"
        )
        b.plot(DENS, crit, "o-", ms=3.4, c=NAVY)
        b.axhline(60, c=RUST, lw=0.78)
        point(b, 15, 40, 19, 60, "参照值 60%")
        for i, v in enumerate(crit):
            b.text(
                DENS[i] + (1 if i in (1, 2) else 0), v + 3.7, val(v), ha="center", va="bottom", fontsize=7.8
            )
    save(fig, "fig05_risk")


def shade(col, intensity):
    return np.ones(3) * (1 - intensity) + intensity * np.asarray(to_rgb(col))


def timing():
    df = read("timing").query("eta==.6 & p_den==30").copy()
    m = df.pivot(index="steps", columns="days", values="gain_yuan") / 1e4
    assert round(m.loc[84, 90], 2) == 98.63
    fig, a, b = pair(
        178, "(a)  净福利增量（万元/年）", "(b)  危机条件保障率之差", xl=37, xr=263, w=169, grid=False
    )
    table_axes(a, m.index, m.columns, "平均持续期（天）", "年修订频率（次/年）")
    # One common magnitude scale. The labels give levels, including signs.
    high = np.arcsinh(np.abs(m.values).max() / 250)
    for (i, j), v in np.ndenumerate(m.values):
        t = np.arcsinh(abs(v) / 250) / high
        ref = m.index[i] == 84 and m.columns[j] == 90
        fg = NAVY if v >= 0 else RUST
        if A:
            fill = shade("#084584" if v >= 0 else "#C44A1B", 0.06 + 0.94 * t)
            txt = "white" if t > 0.61 else "#07182D"
        else:
            fill = shade(fg, 0.045 + 0.22 * t)
            txt = INK
        a.add_patch(
            Rectangle(
                (j - 0.5, i - 0.5), 1, 1, fc=fill, ec="white" if A else "#A0A0A0", lw=0.7 if A else 0.32
            )
        )
        a.text(j, i, val(v, 2, True), c=txt, va="center", ha="center", fontsize=7.8 if ref else 7.5)
        if ref:
            a.add_patch(
                Rectangle(
                    (j - 0.482, i - 0.474),
                    0.964,
                    0.948,
                    ec=INK,
                    fc="none",
                    lw=1.15 if A else 0.92,
                    zorder=5,
                )
            )
    b.set(
        xlim=(12, 384),
        xticks=m.columns,
        ylim=(0, 48),
        yticks=[0, 10, 20, 30, 40],
        xlabel="平均持续期（天）",
        ylabel="S1 减 S0（百分点）",
    )
    if A:
        b.grid(axis="y")
    for n, col, ls, mk in ((28, TEAL, "--", "s"), (84, NAVY, "-", "o"), (200, RUST, "-.", "^")):
        z = df[df.steps == n].sort_values("days")
        diff = (z.c1 - z.c0) * 100
        b.plot(
            z.days,
            diff,
            color=col,
            marker=mk if A else "o",
            ms=4 if A else 2.7,
            ls=ls if A else "-",
            label=f"{n} 次/年",
            mew=0.8,
            mfc="white" if A and n != 84 else col,
        )
        if not A:
            j = {28: 2, 84: 1, 200: 0}[n]
            u, v = {28: (255, 29), 84: (122, 17.2), 200: (57, 3.25)}[n]
            point(b, u, v, z.days.iloc[j], diff.iloc[j], f"{n} 次/年", shrink=2.4, size=7.55)
    if A:
        b.legend(
            loc="upper right", fontsize=7.9, frameon=True, edgecolor="none", facecolor="white", framealpha=1
        )
        point(
            b,
            132,
            16.7,
            90,
            100
            * (df.query("steps==84 & days==90").c1.iloc[0] - df.query("steps==84 & days==90").c0.iloc[0]),
            "12.91",
            NAVY,
            shrink=2.8,
        )
    save(fig, "fig06_timing")


def markets():
    # Equally spaced cells represent a finite set, not continuous price intervals.
    z = read("price_cost")
    z = z[z.price.isin([5000, 5496, 5800, 6200, 6500]) & (z.policy == "S0")]
    fig, a, b = pair(
        181, "(a)  按情景配平年均支出", "(b)  事先固定参照费率", xl=40, xr=264, w=171, grid=False
    )
    for ax, k in ((a, "equal"), (b, "locked")):
        m = z[z.design == k].pivot(index="cost", columns="price", values="winner")
        assert m.shape == (5, 5)
        assert m.loc[4700, 5496] == ("S2" if k == "equal" else "S1")
        table_axes(ax, m.index, m.columns.astype(int), "危机结算净价（元/吨）", "企业应急成本（元/吨）")
        for (i, j), policy in np.ndenumerate(m.values):
            if A:
                fill = shade(P[policy], {"S1": 0.145, "S2": 0.215, "S12": 0.185}[policy])
                c = {"S1": "#145E94", "S2": "#1D6C29", "S12": "#AF231F"}[policy]
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=fill, ec="white", lw=1))
                ax.text(j, i, policy, ha="center", va="center", color=c, fontsize=9.1)
            else:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec="#BDBDBD", lw=0.34))
                symbol = {"S1": "o", "S2": "^", "S12": "s"}[policy]
                ax.plot(j - 0.245, i, symbol, color=P[policy], ms=3.85, mew=0.6)
                ax.text(j - 0.105, i, policy, ha="left", va="center", color=INK, fontsize=7.9)
        # The paired example discussed immediately after the figure.
        ax.add_patch(
            Rectangle((0.525, 3.53), 0.95, 0.94, fc="none", ec=INK, lw=1.05 if A else 0.85, zorder=5)
        )
    save(fig, "fig07_markets")


def calendar():
    df = read("calendar")
    fig, a, b = pair(180, "(a)  稳态保障率", "(b)  S1 相对 S0 的年净福利增量", xl=35, xr=263, w=168)
    x = np.arange(5)
    for i, (key, col, sym, ls, lab) in enumerate(
        (
            ("per_capacity", NAVY, "o", "-", "按产能扩额"),
            ("unchanged", TEAL if A else RUST, "s", "--", "维持原预算"),
        )
    ):
        d = df[df.rule == key].sort_values("period")
        reg = d.r1.to_numpy() * 100
        gain = d.gain_yuan.to_numpy() / 1e4
        for ax, y in [(a, reg), (b, gain)]:
            ax.plot(
                x,
                y,
                c=col,
                marker=sym if A else "o",
                ls=ls if A else "-",
                mfc=col if not i or not A else "white",
                label=lab,
                ms=4 if A else 3.1,
            )
            if A:
                ax.annotate(
                    val(y[-1]),
                    (4, y[-1]),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7.6,
                    c=col,
                )
        if not A:
            ax_x, ax_y = [(1.22, 85), (1.86, 33)][i]
            point(a, ax_x, ax_y, 2, reg[2], lab, shrink=2.2)
            ax_x, ax_y = [(1.09, 347), (2.62, 100)][i]
            point(b, ax_x, ax_y, 2, gain[2], lab, shrink=2.2)
    a.plot(
        x,
        d.r0 * 100,
        c=GREY if A else TEAL,
        ls=":" if A else "-",
        marker="^" if A else "o",
        ms=4 if A else 3.1,
        label="S0",
    )
    for ax in (a, b):
        ax.set(xlim=(-0.17, 4.97 if A else 4.22), xticks=x, xticklabels=d.period, xlabel="投产阶段")
    a.set(ylim=(0, 94), yticks=[0, 20, 40, 60, 80], ylabel="保障率（%）")
    b.set(ylim=(0, 500), yticks=range(0, 501, 100), ylabel="净福利增量（万元/年）")
    if A:
        a.annotate(
            val(d.r0.iloc[-1] * 100),
            (4, d.r0.iloc[-1] * 100),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.6,
            c=DIM,
        )
        a.text(2.4, 16, "S0", color=DIM, ha="center")
        b.legend(loc="upper left")
    else:
        point(a, 0.65, 28, 1, d.r0.iloc[1] * 100, "S0", shrink=2.1)
    save(fig, "fig08_calendar")


def regret():
    z = read("margin_regret").sort_values("margin")
    m = read("locked_regret").query("parts==100 & policy=='S12'")
    sample = m.price - m.cost - 1320
    loss = m.regret_yuan / 1e4
    coarse = z.pairs_regret_yuan / 1e4
    dense = z.step1_regret_yuan / 1e4
    assert z.margin[coarse.idxmax()] == -425 and round(coarse.max(), 2) == 5615.18
    assert round(dense.max(), 2) == 327.31
    assert len(sample) == 25 and np.allclose(pd.Series(coarse.values, index=z.margin).loc[sample], loss)
    fig, a, b = pair(
        171, "(a)  25 组价格与成本配对选出的 S12", "(b)  逐元加密后选出的 S2", xl=40, xr=260, w=169
    )
    a.set(xlim=(-605, -195), ylim=(-340, 6600), xticks=range(-600, -199, 100), yticks=range(0, 6001, 1500))
    b.set(
        xlim=(-1060, 1520),
        ylim=(-15, 380),
        xticks=[-1000, -500, 0, 500, 1000, 1480],
        yticks=[0, 100, 200, 300],
    )
    for ax, values, col in [(a, coarse, RUST), (b, dense, NAVY)]:
        ax.set(xlabel="未补贴交付毛利（元/吨）", ylabel="年福利损失（万元）")
        if A:
            ax.fill_between(z.margin, 0, values, fc=shade(col, 0.105), zorder=0)
        ax.plot(z.margin, values, c=col)
    a.plot(sample, loss, ls="none", marker="o", c=INK, ms=1.85 if A else 1.7, zorder=6)
    a.plot(-425, coarse.max(), "D", color=RUST if A else INK, ms=3.7 if A else 2.7, zorder=5)
    point(a, -419, 3610, -425, coarse.max(), "峰值 5615.18\n毛利 −425", RUST, shrink=2.4)
    point(a, -258, 1820, -320, loss[sample == -320].iloc[0], "原配对", INK, shrink=2.2)
    point(b, 829, 220, z.margin[dense.idxmax()], dense.max(), "最大损失 327.31", NAVY)
    if A:
        b.axhline(0, c=EDGE, lw=0.65)
    save(fig, "fig09_regret")


def paths():
    d, z = read("crisis_path"), read("composition")
    fig, a, b = pair(
        173, "(a)  危机持续时的签约响应", "(b)  长期签约产能份额的累积分布", xl=34, xr=260, w=171
    )
    for frame, var in ((d, "share"), (z, "mass")):
        assert np.allclose(frame[frame.policy == "S0"][var], frame[frame.policy == "S2"][var], atol=1e-10)
    a.set(
        xlim=(-1, 185),
        ylim=(0, 105),
        xticks=range(0, 181, 30),
        yticks=range(0, 101, 20),
        xlabel="危机持续天数（按微步折算）",
        ylabel="条件保障率（%）",
    )
    b.set(
        xlim=(-2, 102),
        ylim=(-2, 105),
        xticks=range(0, 101, 20),
        yticks=range(0, 101, 20),
        xlabel="签约产能占比（%）",
        ylabel="累积概率（%）",
    )
    for key, lab, ls in [("S0", "S0、S2", "--"), ("S12", "S12", "-."), ("S1", "S1", "-")]:
        col = P[key] if key != "S0" else (DIM if A else RUST)
        f = d[d.policy == key]
        q = z[z.policy == key].groupby("share").mass.sum().sort_index().cumsum()
        assert np.isclose(q.iloc[-1], 1) and np.isclose(f.nominal_days.max(), 182.5)
        a.plot(f.nominal_days, f.share * 100, color=col, ls=ls if A else "-", label=lab)
        # Extend to the left and right to show both boundary atoms.
        b.step(
            np.r_[-2, q.index * 100, 102],
            np.r_[0, q.to_numpy() * 100, 100],
            where="post",
            c=col,
            ls="-",
            lw=1.12 if A else 0.78,
        )
        if A:
            g = f[f.step.isin([7, 21])]
            a.plot(
                g.nominal_days, g.share * 100, ls="none", marker="o", ms=2.3, mec=col, mfc="white", mew=0.8
            )
        else:
            tx, ty, n = {"S1": (20, 96, 3), "S12": (9.9, 66.6, 1), "S0": (58, 35, 5)}[key]
            g = f[f.step == n].iloc[0]
            point(a, tx, ty, g.nominal_days, g.share * 100, lab)
            tx, ty, ab = {"S1": (85, 25, 65), "S12": (62, 55, 46), "S0": (26, 62, 18)}[key]
            point(b, tx, ty, ab, q[q.index <= ab / 100].iloc[-1] * 100, lab)
    if A:
        a.legend(loc="lower right", fontsize=8)
        b.axvline(50, ls=":", lw=0.72, c=GREY)
        b.text(52, 5, "50%", c=DIM, fontsize=7.7)
    save(fig, "figC1_path")


def beta():
    df = read("robustness").query("variable=='beta'").copy()
    df["level"] = df.level.astype(float)
    fig, a, b = pair(174, "(a)  项目规模与签约概率", "(b)  选择强度与年净福利增量", xl=33, xr=264, w=166)
    a.set(
        xlim=(-56, 56),
        xticks=[-50, -25, 0, 25, 50],
        ylim=(-3, 103),
        yticks=range(0, 101, 20),
        xlabel="毛利偏离无差异点（元/吨）",
        ylabel="获选后签约概率（%）",
    )
    x = np.linspace(-55, 55, 881)
    for cap, col, ls in [(400, NAVY, "-"), (100, TEAL, "--"), (15, RUST, "-.")]:
        prob = 100 / (1 + np.exp(-1e-6 * cap * 1e4 * 0.4 * x))
        a.plot(x, prob, c=col, ls=ls if A else "-", label=str(cap) + " 万吨")
        if not A:
            tx, ty, u = {400: (-22, 84, 0.5), 100: (-24, 6, -5.3), 15: (-35, 48, -25)}[cap]
            point(a, tx, ty, u, np.interp(u, x, prob), str(cap) + " 万吨")
    a.plot(0, 50, "o", c=INK, ms=3.35 if A else 2.7, zorder=6)
    b.set_xscale("log")
    b.set(
        xlim=(0.8e-7, 1.27e-5),
        ylim=(-265, 287),
        yticks=range(-200, 251, 100),
        xlabel="选择强度（年/元，对数刻度）",
        ylabel="净福利增量（万元/年）",
    )
    b.set_xticks(
        [1e-7, 3e-7, 1e-6, 3e-6, 1e-5],
        [r"$10^{-7}$", r"$3\!\times\!10^{-7}$", r"$10^{-6}$", r"$3\!\times\!10^{-6}$", r"$10^{-5}$"],
    )
    b.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.axhline(0, c=EDGE, lw=0.6)
    for key, ls, sym in [("S1", "-", "o"), ("S12", "-.", "s"), ("S2", ":", "D")]:
        g = df[df.policy == key].sort_values("level")
        b.plot(
            g.level,
            g.gain_yuan / 1e4,
            c=P[key],
            marker=sym if A else "o",
            ms=3.55 if A else 2.95,
            ls=ls if A else "-",
            label=key,
        )
        if not A:
            tx, ty, i = {"S1": (4e-7, 190, 2), "S12": (2.1e-6, 56, 2), "S2": (4.3e-6, -141, 3)}[key]
            point(b, tx, ty, g.level.iloc[i], g.gain_yuan.iloc[i] / 1e4, key, shrink=2.35)
    if A:
        for ax in (a, b):
            ax.legend(loc="upper left", frameon=True, edgecolor="none", facecolor="white", framealpha=1)
    save(fig, "figC2_beta")


def render(style):
    FIGURES.clear()
    for painter in (data, comparison, allocation, risk, timing, markets, calendar, regret, paths, beta):
        painter()
    assert len(set(FIGURES)) == 10
    framework = "fig13_0_framework.png"
    shutil.copyfile(ORIGINAL / "figures" / framework, PLACE / "figures" / framework)
    src = (ORIGINAL / "CoalChem_V316_RKX.tex").read_text(encoding="utf8")
    for f in FIGURES:
        assert src.count(f + ".png") == 1
        src = src.replace(f + ".png", f + ".pdf")
    assert src.count(framework) == 1
    (PLACE / f"CoalChem_V316_{style}.tex").write_text(src, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        family = register_font(args.font, tmp)
        for design in NAMES:
            configure(design, family)
            render(design)
