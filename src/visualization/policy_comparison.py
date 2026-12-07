from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_policy_comparison(summary: pd.DataFrame, output: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    metrics = [
        ("long_run_retention_share", "Stable retention share", "Share"),
        ("aggregate_emergency_supply_tonnes", "Emergency supply at long-run state", "Tonnes / event"),
        ("gross_support_outlay_yuan", "Gross annual support outlay", "Yuan / year"),
        ("annual_welfare_at_long_run_yuan", "Annual welfare at long-run state", "Yuan / year"),
    ]
    for ax, (column, title, ylabel) in zip(axes.flat, metrics):
        values = summary[column] / (1e6 if "yuan" in column else 1.0)
        ax.bar(summary["policy_id"], values)
        ax.set_title(title)
        ax.set_ylabel("Million yuan / year" if "yuan" in column else ylabel)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Policy-regime comparison (illustrative calibration)", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(capacity_df: pd.DataFrame, subsidy_df: pd.DataFrame, output: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(capacity_df["capacity_payment_yuan_per_t_day_year"],
                 capacity_df["long_run_retention_share"], linewidth=2)
    axes[0].set(xlabel="Capacity payment (yuan per tonne/day-year)",
                ylabel="Long-run retention share", title="S1: capacity-payment sensitivity",
                ylim=(-0.02, 1.02))
    axes[1].plot(subsidy_df["output_subsidy_yuan_per_tonne"],
                 subsidy_df["long_run_retention_share"], linewidth=2)
    axes[1].set(xlabel="Output subsidy (yuan / tonne)",
                ylabel="Long-run retention share", title="S2: output-subsidy sensitivity",
                ylim=(-0.02, 1.02))
    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
