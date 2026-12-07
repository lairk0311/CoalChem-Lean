from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_trajectories(paths: dict[str, pd.DataFrame], output: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for policy_id, df in paths.items():
        ax.plot(df["time_years"], df["x"], label=policy_id, linewidth=2)
    ax.set(xlabel="Time (years)",
           ylabel="Share of projects retaining emergency capacity, x(t)",
           title="Enterprise strategy evolution under four policy regimes",
           ylim=(-0.02, 1.02))
    ax.grid(True, alpha=0.25)
    ax.legend(title="Policy regime")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
