"""Paper figures for the matched-price and original-price experiments."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from src.model.emergency_supply import call_quantity_per_active_project, saturation_threshold


# Color, line pattern and point shape identify the same policy in both panels.
STYLES = {
    "S0": ("#4c5357", ":", "o", "Status quo"),
    "S1": ("#235e92", "-", "s", "Capacity"),
    "S2": ("#b4511f", "--", "^", "Output"),
    "S12": ("#087464", "-.", "D", "Combined"),
}


def _contract_plane(ax, params, policies):
    q_entry = call_quantity_per_active_project(0.0, params)
    q_full = call_quantity_per_active_project(1.0, params)
    capacity = params.reliable_daily_capacity_t_per_day
    call_probability = params.annual_call_probability
    fixed_cost = -params.base_payoff_advantage_yuan_per_year
    unit_margin = params.emergency_unit_margin_yuan_per_tonne
    subsidy_max = max(policy.output_subsidy_rate for policy in policies.values())
    capacity_max = max(policy.capacity_payment_rate for policy in policies.values())

    # Include both nonnegative intercepts, even when no policy sits at an intercept.
    for q in (q_entry, q_full):
        if call_probability * q > 0:
            subsidy_max = max(subsidy_max, fixed_cost / (call_probability * q) - unit_margin)
        if capacity > 0:
            capacity_max = max(capacity_max, (fixed_cost - call_probability * q * unit_margin) / capacity)
    x_max = max(subsidy_max, 1.0) * 1.1
    y_max = max(capacity_max, 1.0) * 1.1
    if capacity > 0:
        subsidy = np.linspace(0, x_max, 320)
        edges = [(q_entry, ":", r"$\Delta\Pi(0^+)=0$"), (q_full, "-", r"$\Delta\Pi(1)=0$")]
        if q_entry == q_full or call_probability == 0:
            edges = [(q_full, "-", r"$\Delta\Pi(0^+)=\Delta\Pi(1)=0$")]
        for q, style, label in edges:
            rate = (fixed_cost - call_probability * q * (unit_margin + subsidy)) / capacity
            in_domain = rate >= 0
            if np.any(in_domain):
                ax.plot(subsidy[in_domain] / 1000, rate[in_domain] / 1000,
                        color="#43494d", linestyle=style, linewidth=1.35, label=label)
        if ax.lines:
            ax.legend(loc="upper right", frameon=False, handlelength=2.5, fontsize=9)
    for key, (color, _, marker, _) in STYLES.items():
        policy = policies[key]
        ax.scatter(policy.output_subsidy_rate / 1000, policy.capacity_payment_rate / 1000,
                   marker=marker, s=42, color=color, edgecolors="white", linewidths=0.7, zorder=5)
    ax.set(xlim=(-0.04 * x_max / 1000, x_max / 1000), ylim=(-0.045 * y_max / 1000, y_max / 1000),
           xlabel="Emergency-output subsidy (thousand CNY/t)",
           ylabel="Annual capacity fee (thousand CNY per t/day)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))


def _plot_dynamics(params, policies, paths, outdir):
    fig, (plane, trajectory) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    fig.subplots_adjust(left=0.074, right=0.979, top=0.875, bottom=0.245, wspace=0.29)
    plane.set_title("(a)  Break-even contract rates", loc="left")
    trajectory.set_title("(b)  Retention under matched contracts", loc="left")
    _contract_plane(plane, params, policies)
    handles = []
    for key, (color, style, marker, label) in STYLES.items():
        path = paths[key]
        terminal_share = path["x"].iloc[-1]
        trajectory.plot(path["time_years"], path["x"], color=color, linestyle=style,
                        linewidth=1.9, zorder=2)
        trajectory.plot(path["time_years"].iloc[-1], terminal_share, linestyle="none",
                        marker=marker, markersize=4.3, color=color, zorder=3)
        handles.append(Line2D([], [], label=f"{key}  {label} ({terminal_share:.1%})",
                              color=color, linestyle=style,
                              marker=marker, markersize=5, linewidth=1.8))
    xc = saturation_threshold(params)
    if 0 < xc < 1:
        trajectory.axhline(xc, color="#82888b", linestyle=(0, (2, 3)), linewidth=1, zorder=0)
        trajectory.text(0.02, xc, f"Demand met at {xc:.1%}", transform=trajectory.get_yaxis_transform(),
                        va="bottom", color="#4f585c", fontsize=8.5)
    trajectory.set(xlabel="Time (years)", ylabel="Share retaining emergency capacity", ylim=(-0.025, 1.025))
    trajectory.yaxis.set_major_formatter(PercentFormatter(1))
    trajectory.margins(x=0.025)
    fig.legend(handles=handles, title=f"Retention at year {params.horizon_years:g}",
               loc="lower center", bbox_to_anchor=(0.5, -0.007),
               ncol=4, frameon=False, handlelength=2.3, columnspacing=1.4)
    fig.savefig(outdir / "contract_dynamics.svg", metadata={"Date": None, "Title": "Contract thresholds and retention paths"})
    plt.close(fig)


def _plot_welfare(params, matched_summary, original_summary, outdir):
    keys = list(STYLES)
    designs = [
        ("Original rates", original_summary.set_index("policy_id").loc[keys], "#71808b", "white"),
        ("Matched rates", matched_summary.set_index("policy_id").loc[keys], "#235e92", "#235e92"),
    ]
    panels = [
        ("annual_welfare_at_long_run_yuan", "(a)  Annual welfare at the long-run share", "Million CNY per year"),
        ("discounted_transition_welfare_yuan", "(b)  Discounted welfare over the transition",
         f"Million CNY over {params.horizon_years:g} years"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    fig.subplots_adjust(left=0.064, right=0.979, top=0.875, bottom=0.24, wspace=0.23)
    rows = np.arange(len(keys))
    for ax, (column, title, xlabel) in zip(axes, panels):
        all_values = np.concatenate([design[1][column].to_numpy() for design in designs]) / 1e6
        lower, upper = min(0.0, min(all_values)), max(0.0, max(all_values))
        width = max(upper - lower, 1.0)
        ax.set_xlim(lower - (0.20 if lower < 0 else 0.025) * width, upper + 0.21 * width)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce1e3", linewidth=0.65)
        for index, (label, frame, edge, face) in enumerate(designs):
            values = frame[column].to_numpy() / 1e6
            y = rows + (index - 0.5) * 0.33
            ax.barh(y, values, height=0.26, edgecolor=edge, facecolor=face, linewidth=1.0, label=label)
            for yy, value in zip(y, values):
                # Two decimal places retain the transition benefit of the S0 path.
                ax.annotate(f"{value:.2f}", (value, yy), xytext=(4 if value >= 0 else -4, 0),
                            textcoords="offset points", ha="left" if value >= 0 else "right",
                            va="center", fontsize=8, color=edge)
        ax.axvline(0.0, color="#586269", linewidth=0.8)
        ax.set(yticks=rows, yticklabels=keys, ylim=(len(rows) - 0.5, -0.5), xlabel=xlabel)
        ax.set_title(title, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=2, frameon=False, columnspacing=2.0)
    fig.savefig(outdir / "policy_welfare.svg", metadata={"Date": None, "Title": "Original and matched policy welfare"})
    plt.close(fig)


def plot_release_figures(params, policies, paths, matched_summary, original_summary, outdir):
    """Render the two vector figures from the same policy runs as the output tables."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.titleweight": "semibold", "axes.titlepad": 11,
                         "axes.linewidth": 0.7, "axes.edgecolor": "#8d959a",
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "svg.fonttype": "none", "svg.hashsalt": "coalchem-contract-v31"}):
        _plot_dynamics(params, policies, paths, outdir)
        _plot_welfare(params, matched_summary, original_summary, outdir)
