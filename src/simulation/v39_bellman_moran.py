"""Finite-horizon government Bellman layer nested around enterprise Moran evolution.

The government chooses one of S0/S1/S2/S12 at the beginning of each year.
During that year, the finite enterprise population keeps revising M/N strategies
through the Moran--Fermi transition kernel induced by the chosen regime.

This is deliberately not a replacement for evolutionary dynamics:
Bellman chooses the policy regime; Moran determines the firms' stochastic
population transition. Annual rewards are averaged over the within-year
Moran chain, and the terminal continuation value is zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.model.enterprise_payoffs import payoff_difference
from src.model.government_welfare import fiscal_components, welfare_components
from src.model.parameters import ModelParams, PolicySpec
from src.simulation.v39_moran import transition_probs


@dataclass(frozen=True)
class BellmanMoranConfig:
    horizon_years: int = 15
    moran_steps_per_year: int = 100
    discount_rate: float = 0.06
    beta_per_yuan: float = 1.0e-6
    switch_cost_yuan: float = 250_000.0
    fiscal_penalty_per_yuan: float = 0.0
    initial_signed: int | None = None
    initial_policy: str = "S0"
    replicates: int = 30
    seed: int = 391710

    def __post_init__(self) -> None:
        if self.horizon_years < 1 or self.moran_steps_per_year < 1:
            raise ValueError("horizon_years and moran_steps_per_year must be positive.")
        if not 0.0 < self.discount_rate < 1.0:
            raise ValueError("discount_rate must lie in (0,1).")
        if not np.isfinite(self.beta_per_yuan) or self.beta_per_yuan < 0:
            raise ValueError("beta_per_yuan must be finite and non-negative.")
        if not np.isfinite(self.switch_cost_yuan) or self.switch_cost_yuan < 0:
            raise ValueError("switch_cost_yuan must be finite and non-negative.")
        if not np.isfinite(self.fiscal_penalty_per_yuan) or self.fiscal_penalty_per_yuan < 0:
            raise ValueError("fiscal_penalty_per_yuan must be finite and non-negative.")
        if self.replicates < 1:
            raise ValueError("replicates must be positive.")


@dataclass(frozen=True)
class BellmanMoranSolution:
    actions: tuple[str, ...]
    values: np.ndarray
    policy_choice: np.ndarray
    one_step_kernels: tuple[np.ndarray, ...]
    period_kernels: tuple[np.ndarray, ...]
    annual_rewards: tuple[np.ndarray, ...]
    annual_spending: tuple[np.ndarray, ...]
    config: BellmanMoranConfig


def _moran_kernel(params: ModelParams, policy: PolicySpec, beta: float) -> np.ndarray:
    """State-dependent Moran transition matrix on signed-firm count i=0,...,N."""
    n = params.n_projects
    matrix = np.zeros((n + 1, n + 1), dtype=float)
    for i in range(n + 1):
        gap = payoff_difference(i / n, params, policy)
        p_up, p_down, p_stay = transition_probs(i, n, beta, gap)
        if i < n:
            matrix[i, i + 1] = p_up
        if i > 0:
            matrix[i, i - 1] = p_down
        matrix[i, i] = p_stay
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-12):
        raise ArithmeticError(f"Moran kernel for {policy.policy_id} is not row-stochastic.")
    return matrix


def _within_year_averages(params: ModelParams, policy: PolicySpec, kernel: np.ndarray,
                          steps: int, fiscal_penalty: float):
    """Expected annual reward/spend and end-of-year kernel under repeated Moran steps."""
    n_states = params.n_projects + 1
    power = np.eye(n_states)
    accumulated = np.zeros_like(power)
    for _ in range(steps):
        accumulated += power
        power = power @ kernel

    reward = np.array([
        welfare_components(i / params.n_projects, params, policy)["annual_welfare"]
        for i in range(n_states)
    ], dtype=float)
    spend = np.array([
        fiscal_components(i / params.n_projects, params, policy)["gross_support_outlay"]
        for i in range(n_states)
    ], dtype=float)

    average_reward = accumulated @ reward / steps
    average_spend = accumulated @ spend / steps
    net_reward = average_reward - fiscal_penalty * average_spend
    return power, net_reward, average_spend


def solve_bellman_moran(params: ModelParams, policies: dict[str, PolicySpec],
                        config: BellmanMoranConfig = BellmanMoranConfig()) -> BellmanMoranSolution:
    """Solve the finite-horizon Bellman recursion over (enterprise count, prior regime).

    At each year the government chooses a regime. The selected regime fixes the
    firms' Moran kernel for the whole year. The continuation value is integrated
    over the distribution of enterprise counts after the configured number of
    stochastic strategy revisions.
    """
    actions = tuple(policies.keys())
    if not actions or config.initial_policy not in actions:
        raise ValueError("The initial policy must be one of the supplied policy keys.")
    if config.initial_signed is not None and not 0 <= config.initial_signed <= params.n_projects:
        raise ValueError("initial_signed must lie in [0, n_projects].")

    one_step = []
    period = []
    rewards = []
    spending = []
    for action in actions:
        kernel = _moran_kernel(params, policies[action], config.beta_per_yuan)
        period_kernel, annual_reward, annual_spend = _within_year_averages(
            params, policies[action], kernel, config.moran_steps_per_year,
            config.fiscal_penalty_per_yuan,
        )
        one_step.append(kernel)
        period.append(period_kernel)
        rewards.append(annual_reward)
        spending.append(annual_spend)

    n_states = params.n_projects + 1
    n_actions = len(actions)
    horizon = config.horizon_years
    values = np.zeros((horizon + 1, n_states, n_actions), dtype=float)
    choices = np.zeros((horizon, n_states, n_actions), dtype=np.int64)
    discount = 1.0 / (1.0 + config.discount_rate)

    # V_t(i,j_prev) = max_j { annual welfare - switching cost
    #                         + discount * E[V_{t+1}(i',j)] }.
    for year in range(horizon - 1, -1, -1):
        next_value = values[year + 1]
        for previous in range(n_actions):
            q_values = np.empty((n_states, n_actions), dtype=float)
            for action in range(n_actions):
                switching = config.switch_cost_yuan if action != previous else 0.0
                continuation = period[action] @ next_value[:, action]
                q_values[:, action] = rewards[action] - switching + discount * continuation
            choices[year, :, previous] = np.argmax(q_values, axis=1)
            values[year, :, previous] = np.max(q_values, axis=1)

    return BellmanMoranSolution(
        actions=actions, values=values, policy_choice=choices,
        one_step_kernels=tuple(one_step), period_kernels=tuple(period),
        annual_rewards=tuple(rewards), annual_spending=tuple(spending),
        config=config,
    )


def simulate_bellman_moran(params: ModelParams, policies: dict[str, PolicySpec],
                           solution: BellmanMoranSolution, *, replicates: int | None = None,
                           seed: int | None = None) -> pd.DataFrame:
    """Forward-simulate the optimal Bellman regime rule with Moran firm updates."""
    cfg = solution.config
    n = params.n_projects
    reps = cfg.replicates if replicates is None else int(replicates)
    if reps < 1:
        raise ValueError("replicates must be positive.")
    initial_i = (int(round(params.initial_retention_share * n))
                 if cfg.initial_signed is None else int(cfg.initial_signed))
    previous = solution.actions.index(cfg.initial_policy)
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    rows = []

    for sim in range(reps):
        i = initial_i
        previous_action = previous
        for year in range(cfg.horizon_years):
            action_idx = int(solution.policy_choice[year, i, previous_action])
            action = solution.actions[action_idx]
            start_i = i
            annual_reward = float(solution.annual_rewards[action_idx][start_i])
            annual_spend = float(solution.annual_spending[action_idx][start_i])
            kernel = solution.one_step_kernels[action_idx]

            for _ in range(cfg.moran_steps_per_year):
                draw = rng.random()
                p_down = kernel[i, i - 1] if i > 0 else 0.0
                p_up = kernel[i, i + 1] if i < n else 0.0
                if draw < p_up:
                    i += 1
                elif draw < p_up + p_down:
                    i -= 1

            rows.append({
                "sim": sim, "year": year + 1,
                "signed_start": start_i, "signed_end": i,
                "x_start": start_i / n, "x_end": i / n,
                "previous_policy": solution.actions[previous_action],
                "policy": action,
                "bellman_value_start_yuan": float(solution.values[year, start_i, previous_action]),
                "expected_annual_welfare_yuan": annual_reward,
                "expected_annual_gross_spend_yuan": annual_spend,
            })
            previous_action = action_idx

    return pd.DataFrame(rows)


def bellman_policy_map(solution: BellmanMoranSolution) -> pd.DataFrame:
    """Long-form government action map for every year, enterprise count and prior regime."""
    rows = []
    n = solution.values.shape[1] - 1
    for year in range(solution.config.horizon_years):
        for i in range(n + 1):
            for previous_idx, previous in enumerate(solution.actions):
                action_idx = int(solution.policy_choice[year, i, previous_idx])
                rows.append({
                    "year": year + 1, "signed_count": i, "x": i / n,
                    "previous_policy": previous,
                    "chosen_policy": solution.actions[action_idx],
                    "value_yuan": solution.values[year, i, previous_idx],
                })
    return pd.DataFrame(rows)
