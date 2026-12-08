"""Plot the two published diesel-security experiments from their archived tables."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


POLICIES = ["S0", "S1", "S2", "S12"]
COLORS = ["#63747b", "#286696", "#a5572b", "#267b63"]


def _size_chart(data, filename):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    fig.subplots_adjust(left=.085, right=.97, top=.83, bottom=.27, wspace=.22)
    rows = np.arange(len(POLICIES))
    for ax, col, divisor, title, unit in (
        (axes[0], "contracted_nameplate_tpy", 85_900, "(a) Capacity under contract", "Share of nameplate capacity (%)"),
        (axes[1], "conditional_delivery_t", 1000, "(b) Expected delivery if called", "Thousand tonnes of diesel per event"),
    ):
        matrix = data.pivot(index="policy", columns="layout", values=col).loc[POLICIES] / divisor
        for row, color, pair in zip(rows, COLORS, matrix.itertuples()):
            ax.plot([pair.equal, pair.actual], [row, row], color=color, lw=2)
            ax.plot(pair.equal, row, "o", color=color, mfc="white", ms=8, mew=1.5)
            ax.plot(pair.actual, row, "D", color=color, ms=5)
        ax.set_title(title, loc="left")
        ax.set_xlabel(unit)
        ax.set_yticks(rows, POLICIES)
        ax.grid(axis="x", alpha=.30)
        ax.margins(x=.12, y=.20)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", mfc="white", color="#36464d", ls="", ms=8, label="Equal sizes"),
               Line2D([], [], marker="D", color="#36464d", ls="", ms=5, label="Observed sizes")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.savefig(filename, metadata={"Date": None, "Title": "Seven projects with identical or observed nameplate capacities"})
    plt.close(fig)


def _delivery_chart(data, filename):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.6, 3.9))
    fig.subplots_adjust(left=.09, right=.97, top=.79, bottom=.23, wspace=.14)
    cmap = LinearSegmentedColormap.from_list("shortfall", ["#edf6f4", "#a9d2c8", "#4d8d8c", "#154b55"])
    for ax, condition, title in zip(axes, ["none", "largest_unavailable"],
                                    ["(a) All contracted plants available", "(b) Largest plant unavailable"]):
        subset = data.loc[data.outage == condition].copy()
        subset["shortage_pct"] = 100 * subset.conditional_shortage_t / subset.demand_t
        matrix = subset.pivot(index="policy", columns=["window_days", "demand_t"], values="shortage_pct")
        matrix = matrix.loc[POLICIES].sort_index(axis=1)
        ax.imshow(matrix, vmin=0, vmax=100, cmap=cmap, aspect="auto")
        for (row, col), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(col, row, f"{value:.1f}%", ha="center", va="center",
                    color="white" if value >= 66 else "#102e35", fontsize=10)
        ax.set_title(title, loc="left")
        ax.set_xticks(np.arange(matrix.shape[1]),
                      [f"{int(days)} d\n{gap / 1000:g} kt" for days, gap in matrix.columns])
        ax.set_yticks(np.arange(len(POLICIES)), POLICIES)
        ax.tick_params(length=0)
        ax.set_xlabel("Response window / diesel demand")
    fig.suptitle("Expected share of emergency demand left unmet", x=.09, ha="left", y=.97, fontsize=13)
    fig.savefig(filename, metadata={"Date": None, "Title": "Expected share of emergency diesel demand left unmet"})
    plt.close(fig)


def plot_capacity_figures(tables_dir, figures_dir):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(Path(tables_dir) / "policy_summary.csv")
    matched = summary[summary.rate_rule.eq("equal_budget")]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11,
                         "axes.titleweight": "semibold", "axes.titlepad": 8,
                         "svg.fonttype": "none", "svg.hashsalt": "coalchem-v34"}):
        _size_chart(matched[matched.experiment.eq("size") & matched.outage.eq("none")],
                    figures_dir / "capacity_concentration.svg")
        _delivery_chart(matched[matched.experiment.eq("delivery")], figures_dir / "diesel_shortfall.svg")
