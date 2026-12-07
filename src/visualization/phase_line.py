from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.model.parameters import ModelParams, PolicySpec
from src.model.enterprise_payoffs import payoff_difference
from src.dynamics.replicator import replicator_field
from src.dynamics.equilibrium import find_equilibria


def plot_payoff_differences(params: ModelParams, policies: dict[str, PolicySpec], output: str | Path) -> None:
    xs = np.linspace(0.0, 1.0, 1001)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for pid, policy in policies.items():
        ys = [payoff_difference(float(x), params, policy) / 1e6 for x in xs]
        ax.plot(xs, ys, label=pid, linewidth=2)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set(xlabel="Share retaining emergency capacity, x",
           ylabel="Payoff difference ΔΠ (million yuan / project-year)",
           title="Relative payoff under four policy regimes")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Policy regime")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_phase_lines(params: ModelParams, policies: dict[str, PolicySpec], output: str | Path) -> None:
    xs = np.linspace(0.0, 1.0, 1001)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (pid, policy) in zip(axes.flat, policies.items()):
        ys = [replicator_field(float(x), params, policy) for x in xs]
        ax.plot(xs, ys, linewidth=1.8)
        ax.axhline(0.0, linestyle="--", linewidth=0.9)
        for eq in find_equilibria(params, policy):
            if eq.x is not None:
                ax.axvline(eq.x, linestyle=":", linewidth=1.0)
                ax.scatter([eq.x], [0.0], zorder=3)
            elif eq.interval_start is not None:
                ax.axvspan(eq.interval_start, eq.interval_end, alpha=0.12)
        ax.set_title(pid)
        ax.set_ylabel("dx/dt (per year)")
        ax.grid(True, alpha=0.2)
    for ax in axes[-1, :]:
        ax.set_xlabel("Share retaining emergency capacity, x")
    fig.suptitle("Replicator phase lines and stationary points", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
