"""Publication figures for the project-type and dispatch experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


BLUE = "#235e92"
ORANGE = "#ae4d1c"
INK = "#29343c"
GRID = "#e1e5e7"
RATIONED = "#e8efed"


def _limit_branches(ax, h, values, critical, color):
    """Keep the homogeneous case and the exact break-even point isolated."""
    at_zero = h == 0
    at_break = np.isclose(h, critical, atol=1e-13, rtol=1e-12)
    for interval in ((h > 0) & (h < critical) & ~at_break,
                     (h > 0) & (h > critical) & ~at_break):
        ax.plot(h[interval], values[interval], color=color, linewidth=2.0)
    points = at_zero | at_break
    ax.scatter(h[points], values[points], s=26, color=color,
               edgecolors="white", linewidths=0.6, zorder=5)


def _dispersion_figure(table, horizon, output):
    # One policy keeps type sorting legible; the CSV reports all four contracts.
    frame = table.loc[table["policy_id"] == "S2"].sort_values("h")
    h = frame["h"].to_numpy()
    critical = float(frame["h_critical"].iloc[0])
    fig, (gap, shares) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    fig.subplots_adjust(left=0.075, right=0.982, top=0.875, bottom=0.25, wspace=0.24)
    for ax in (gap, shares):
        ax.grid(axis="y", color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.axvline(critical, color="#879397", linestyle=":", linewidth=1, zorder=0)
        ax.set_xlabel("Annual readiness-cost dispersion, $h$")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    gap.set_title("(a)  Emergency shortfall under S2", loc="left")
    gap.set_ylabel("Unserved demand (thousand t/event)")
    gap.set_xlim(-0.025 * max(h), 1.015 * max(h))
    gap.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    gap.text(critical, 0.34, f"  $h^*$ = {critical:.4%}", transform=gap.get_xaxis_transform(),
             color=INK, fontsize=8.5, va="bottom")
    _limit_branches(gap, h, frame["long_run_shortage"].to_numpy() / 1000, critical, INK)
    gap.plot(h, frame["terminal_shortage"] / 1000, color="#677b81", linestyle="--", linewidth=1.6)

    shares.set_title("(b)  Retention near the S2 threshold", loc="left")
    shares.set_ylabel("Share within project type")
    shares.set_ylim(-0.052, 1.075)
    shares.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    # Show the near-threshold region at a readable scale.
    zoom = min(max(h), 2.0 * critical) if critical > 0 else max(h)
    shares.set_xlim(-0.033 * zoom, zoom)
    shares.xaxis.set_major_locator(MaxNLocator(nbins=5))
    shares.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for suffix, color in (("low", BLUE), ("high", ORANGE)):
        _limit_branches(shares, h, frame[f"long_run_retention_{suffix}"].to_numpy(), critical, color)
        shares.plot(h, frame[f"terminal_retention_{suffix}"], color=color,
                    linewidth=1.45, linestyle="--")
    fig.legend(handles=[
        Line2D([], [], lw=2, color=BLUE, label="Lower readiness cost"),
        Line2D([], [], lw=2, color=ORANGE, label="Higher readiness cost"),
        Line2D([], [], lw=1.6, color=INK, ls="-", marker="o", markersize=4, label="Reachable limit"),
        Line2D([], [], lw=1.6, color=INK, ls="--", label=f"Year {horizon:g}")],
        loc="lower center", bbox_to_anchor=(0.52, 0.015), ncol=4, frameon=False,
        fontsize=9, columnspacing=1.5, handlelength=2.1)
    fig.savefig(output, metadata={"Date": None, "Title": "Readiness costs, emergency shortfall and retention"})
    plt.close(fig)


def _dispatch_figure(table, output):
    # Both columns use the same contract, types, demand and starting shares.
    selected = table.loc[table["policy_id"] == "S2"]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.982, top=0.905, bottom=0.17, wspace=0.10, hspace=0.18)
    demand = float(selected["demand_gap_tonnes"].iloc[0])
    low_cost, high_cost = selected.iloc[0][["variable_cost_low", "variable_cost_high"]]
    if low_cost == high_cost:
        merit_title = "Equal variable costs, shared priority"
    else:
        first = "L" if low_cost < high_cost else "H"
        merit_title = f"Lower variable cost first (type {first})"
    for column, (rule, name) in enumerate((
        ("proportional", "(a)  Proportional dispatch"),
        ("merit", f"(b)  {merit_title}"),
    )):
        path = selected.loc[selected["rule"] == rule].sort_values("time_years")
        time = path["time_years"].to_numpy()
        excess = path["available_capacity"].to_numpy() - demand
        orders, retention = axes[:, column]
        orders.set_title(name, loc="left")
        for ax in (orders, retention):
            ax.fill_between(time, 0, 1, where=excess > 0,
                            transform=ax.get_xaxis_transform(), color=RATIONED, zorder=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=0.65)
            ax.margins(x=0)
        for suffix, color, style in (("low", BLUE, "-"), ("high", ORANGE, "--")):
            orders.plot(time, path[f"delivery_{suffix}"] / 1000, color=color, linestyle=style, lw=1.9)
            retention.plot(time, path[f"retention_{suffix}"], color=color, linestyle=style, lw=1.9)
        retention.set_xlabel("Time (years)")
        retention.set_ylim(-0.025, 1.035)
        retention.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        orders.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    largest_delivery = selected[["delivery_low", "delivery_high"]].to_numpy().max() / 1000
    axes[0, 0].set_ylim(-0.03 * demand / 1000, 1.075 * largest_delivery)
    axes[0, 0].set_ylabel("Group delivery (thousand t/event)")
    axes[1, 0].set_ylabel("Share within project type")
    fig.legend(handles=[
        Line2D([], [], color=BLUE, linewidth=1.9, label="L: lower readiness cost"),
        Line2D([], [], color=ORANGE, linewidth=1.9, linestyle="--", label="H: higher readiness cost"),
        Patch(facecolor=RATIONED, edgecolor="#a9bcba", linewidth=0.6,
              label="Available capacity exceeds demand")],
        loc="lower center", bbox_to_anchor=(0.51, 0.023), ncol=3, frameon=False,
        title=f"S2 matched output subsidy   ·   Demand {demand:,.0f} t/event", title_fontsize=9.5,
        fontsize=9, columnspacing=1.5)
    fig.savefig(output, metadata={"Date": None, "Title": "Matched output contract under paired dispatch rules"})
    plt.close(fig)


def plot_heterogeneity_figures(tables_dir, figures_dir):
    """Render both paper figures directly from the released experiment tables."""
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sweep = pd.read_csv(tables_dir / "cost_dispersion.csv")
    dispatch = pd.read_csv(tables_dir / "dispatch_paths.csv")
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5,
        "axes.titleweight": "semibold", "axes.titlepad": 12, "axes.linewidth": 0.75,
        "axes.edgecolor": "#879398", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.labelsize": 9, "ytick.labelsize": 9, "svg.fonttype": "none",
        "svg.hashsalt": "coalchem-project-types-v32",
    }):
        _dispersion_figure(sweep, float(dispatch["time_years"].max()), figures_dir / "cost_dispersion.svg")
        _dispatch_figure(dispatch, figures_dir / "paired_dispatch.svg")
