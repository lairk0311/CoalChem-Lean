"""Figures from the published finite-stock Monte Carlo tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


STYLES = {"S0": ("#465760", ":", "x"), "S1": ("#235e92", "-", "o"),
          "S2": ("#ae4d1c", "--", "^"), "S12": ("#38765c", "-.", "s")}
GRID = "#dde4e6"


def _transition_figure(paths, destination):
    subset = paths.loc[paths.scenario.eq("stress_recovery")]
    ref = subset[subset.policy.eq("S0")].sort_values("year")
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.65), sharex=True)
    fig.subplots_adjust(top=.93, bottom=.16, left=.08, right=.97, wspace=.27, hspace=.30)
    price, active, retained, volume = axes.ravel()
    price.set_title("(a)  Oil and coal price inputs", loc="left")
    active.set_title("(b)  Surviving projects", loc="left")
    retained.set_title("(c)  Projects under emergency contract", loc="left")
    volume.set_title("(d)  Supply if an emergency occurs", loc="left")
    price.plot(ref.year, ref.oil_index, label="Oil", color="#202e34", lw=1.9)
    price.plot(ref.year, ref.coal_index, label="Coal", color="#826a44", lw=1.9, ls="--")
    price.legend(frameon=False, loc="best", ncol=2)
    price.set_ylabel("Price relative to reference")
    active.set_ylabel("Projects")
    retained.set_ylabel("Projects")
    volume.set_ylabel("Thousand t/event")
    for pid, (color, ls, marker) in STYLES.items():
        group = subset[subset.policy.eq(pid)].sort_values("year")
        for ax, values in ((active, group.active), (retained, group.retained),
                           (volume, group.conditional_supply_t / 1000)):
            ax.plot(group.year, values, color=color, linestyle=ls, marker=marker,
                    markevery=(list(STYLES).index(pid), 6), lw=1.65, ms=3.6, mfc="white", label=pid)
    # Commissioning is exogenous and common to the contracts.
    arrivals = ref.loc[ref.commissioned.gt(0), "year"]
    for year in arrivals:
        active.axvline(year, lw=.8, color="#88989e", alpha=.7, zorder=0)
    if not arrivals.empty:
        active.legend(handles=[Line2D([], [], color="#88989e", lw=.8, label="Scheduled commissioning")],
                      loc="lower left", frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.set_axisbelow(True)
        ax.margins(x=.012)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in (active, retained, volume):
        ax.set_ylim(bottom=0)
    for ax in (retained, volume):
        ax.set_xlabel("Simulation year")
    handles, labels = retained.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False)
    fig.savefig(destination, metadata={"Date": None, "Title": "Supply, contracting and survival through the adverse price episode"})
    plt.close(fig)


def _effects_figure(effects, destination):
    labels = {"reference":"Fixed reference prices", "stress_recovery":"Adverse episode + recovery",
              "stochastic":"Stochastic prices", "stochastic_50pct_cost":"Stochastic, 50% cost reference",
              "stochastic_anchored":"Stochastic, anchored expectations"}
    rows = effects[effects.policy.eq("S1") & effects.reference_policy.eq("S2")]
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.7, 3.55))
    fig.subplots_adjust(left=.25, bottom=.24, right=.975, top=.85, wspace=.13)
    for ax, metric, scale, title, xlabel in (
        (axes[0], "surviving_project_years", 1., "(a)  Cumulative survival", "S1 minus S2 (project-years)"),
        (axes[1], "total_realized_delivery_t", 1000., "(b)  Realized emergency delivery", "S1 minus S2 (thousand t, whole horizon)"),
    ):
        data = rows.loc[rows.metric.eq(metric)].set_index("scenario").loc[list(labels)]
        value = data.paired_mean.to_numpy() / scale
        error = np.vstack([value - data.mc_ci95_low.to_numpy()/scale, data.mc_ci95_high.to_numpy()/scale - value])
        ax.axvline(0, color="#69777c", linewidth=1)
        ax.errorbar(value, positions, xerr=np.maximum(0, error), fmt="o", color="#235e92",
                    elinewidth=1.65, capsize=3.5, mfc="white", mew=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID, linewidth=.7)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=.15, y=.21)
    axes[0].set_yticks(positions, list(labels.values()))
    axes[0].invert_yaxis()
    fig.text(.25, .035, "Bars show pointwise 95% Monte Carlo intervals for within-seed policy differences.",
             color="#43545b", fontsize=8.7)
    fig.savefig(destination, metadata={"Date":None, "Title":"Paired S1 minus S2 policy differences"})
    plt.close(fig)


def plot_stock_figures(tables_dir, figures_dir):
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = pd.read_csv(tables_dir/"mean_paths.csv")
    effects = pd.read_csv(tables_dir/"paired_effects.csv")
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":9.5, "axes.titlesize":11,
                         "axes.titleweight":"semibold", "axes.titlepad":9, "axes.linewidth":.7,
                         "axes.edgecolor":"#879398", "svg.fonttype":"none", "svg.hashsalt":"coalchem-stock-v33"}):
        _transition_figure(paths, figures_dir/"stock_transitions.svg")
        _effects_figure(effects, figures_dir/"paired_policy_effects.svg")
