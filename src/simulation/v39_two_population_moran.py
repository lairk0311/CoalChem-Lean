"""Two-population finite-population Moran--Fermi extension.

Both populations are finite:
- enterprises revise between import-oil and CTL strategies;
- government/regulatory units revise between support and no-support strategies.

Each population uses the thesis Chapter 6 Fermi-Moran transition rule. The
government population may update less frequently. Payoff differences come
from the two-population payoff matrix, optionally replaced by Bellman
continuation-value matrices under a two-state energy-disruption process.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.model.v39_two_population_game import (
    BellmanPayoffValues,
    TwoPopulationGameParams,
    TwoStateRiskConfig,
    solve_bellman_payoff_values,
)
from src.simulation.v39_moran import transition_probs


@dataclass(frozen=True)
class TwoPopulationMoranConfig:
    enterprise_population: int = 50
    government_population: int = 50
    steps: int = 10_000
    beta_enterprise: float = 0.5
    beta_government: float = 0.5
    government_update_interval: int = 5
    risk_update_interval: int = 100
    initial_x: float = 0.5
    initial_y: float = 0.5
    initial_risk_state: int = 0
    record_every: int = 10
    use_bellman_payoffs: bool = True
    seed: int = 391711

    def __post_init__(self) -> None:
        if self.enterprise_population < 2 or self.government_population < 2:
            raise ValueError("Both finite populations must be at least two.")
        if self.steps < 1 or self.record_every < 1:
            raise ValueError("steps and record_every must be positive.")
        if self.government_update_interval < 1 or self.risk_update_interval < 1:
            raise ValueError("Update intervals must be positive.")
        if self.beta_enterprise < 0 or self.beta_government < 0:
            raise ValueError("Fermi selection intensities must be non-negative.")
        if not 0 <= self.initial_x <= 1 or not 0 <= self.initial_y <= 1:
            raise ValueError("Initial population shares must lie in [0,1].")
        if self.initial_risk_state not in (0, 1):
            raise ValueError("initial_risk_state must be 0 (normal) or 1 (disruption).")


def _draw_moran_update(count: int, population: int, beta: float,
                       payoff_gap: float, rng: np.random.Generator) -> int:
    p_up, p_down, _ = transition_probs(count, population, beta, payoff_gap)
    draw = rng.random()
    if draw < p_up:
        return count + 1
    if draw < p_up + p_down:
        return count - 1
    return count


def simulate_two_population_moran(
    params: TwoPopulationGameParams,
    config: TwoPopulationMoranConfig = TwoPopulationMoranConfig(),
    risk: TwoStateRiskConfig = TwoStateRiskConfig(),
    *, values: BellmanPayoffValues | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Simulate enterprise and government strategy shares as two Moran populations."""
    if config.use_bellman_payoffs and values is None:
        values = solve_bellman_payoff_values(params, risk)
    if config.use_bellman_payoffs and values is None:
        raise ValueError("Bellman payoff values are required when use_bellman_payoffs=True.")

    rng = np.random.default_rng(config.seed if seed is None else seed)
    ne, ng = config.enterprise_population, config.government_population
    i = int(round(config.initial_x * ne))
    j = int(round(config.initial_y * ng))
    risk_state = config.initial_risk_state
    risk_transition = (values.transition if values is not None
                       else solve_bellman_payoff_values(params, risk).transition)

    rows = []

    def matrices_for_state(z):
        if config.use_bellman_payoffs:
            return (values.enterprise_annualized[z, :, :],
                    values.government_annualized[z, :, :])
        return (params.enterprise_payoff_matrix(),
                params.government_payoff_matrix(expected_disruption=True))

    def record(step):
        a, b = matrices_for_state(risk_state)
        x, y = i / ne, j / ng
        delta_e = y * (a[0, 0] - a[1, 0]) + (1 - y) * (a[0, 1] - a[1, 1])
        delta_g = x * (b[0, 0] - b[0, 1]) + (1 - x) * (b[1, 0] - b[1, 1])
        rows.append({
            "step": step, "enterprise_count_import_oil": i,
            "government_count_support": j, "x": x, "y": y,
            "risk_state": risk_state, "enterprise_payoff_gap": delta_e,
            "government_payoff_gap": delta_g,
        })

    record(0)
    for step in range(1, config.steps + 1):
        if step % config.risk_update_interval == 0:
            risk_state = int(rng.choice(2, p=risk_transition[risk_state]))

        a, b = matrices_for_state(risk_state)
        x, y = i / ne, j / ng
        delta_e = y * (a[0, 0] - a[1, 0]) + (1 - y) * (a[0, 1] - a[1, 1])
        delta_g = x * (b[0, 0] - b[0, 1]) + (1 - x) * (b[1, 0] - b[1, 1])

        i = _draw_moran_update(i, ne, config.beta_enterprise, float(delta_e), rng)
        if step % config.government_update_interval == 0:
            # Government revises after observing the enterprise's latest state.
            x_after = i / ne
            y_current = j / ng
            delta_g_after = (
                x_after * (b[0, 0] - b[0, 1])
                + (1.0 - x_after) * (b[1, 0] - b[1, 1])
            )
            j = _draw_moran_update(j, ng, config.beta_government, float(delta_g_after), rng)

        if step % config.record_every == 0 or step == config.steps:
            record(step)

    return pd.DataFrame(rows)


def run_two_population_moran_replicates(
    params: TwoPopulationGameParams,
    config: TwoPopulationMoranConfig = TwoPopulationMoranConfig(),
    risk: TwoStateRiskConfig = TwoStateRiskConfig(),
    *, replicates: int = 30,
) -> pd.DataFrame:
    if replicates < 1:
        raise ValueError("replicates must be positive.")
    frames = []
    values = solve_bellman_payoff_values(params, risk) if config.use_bellman_payoffs else None
    for sim in range(replicates):
        frame = simulate_two_population_moran(
            params, config, risk, values=values, seed=config.seed + sim
        )
        frame.insert(0, "sim", sim)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
