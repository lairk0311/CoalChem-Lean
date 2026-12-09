"""Moran-process stochastic strategy evolution (V3.9 thesis-chapter-6 reproduction).

Birth-death chain on the number of upgrading firms i in {0..N} with the
Fermi-rule transition probabilities of thesis eq. (6-12)/(6-13)/(6-14):

    T+(i) = ((N - i) / N) * logistic(beta * (U_T - U_K))
    T-(i) = (i / N)       * logistic(beta * (U_K - U_T))
    T0(i) = 1 - T+(i) - T-(i)

The chain is irreducible (T+(i) > 0 for i < N and T-(i) > 0 for i > 0),
so the unique stationary distribution satisfies detailed balance and the
recursive closed form of thesis eq. (6-19):

    pi(i+1) = pi(i) * T+(i) / T-(i+1),  pi(0) = 1 / (1 + sum of ratios).

Trajectory simulation follows the thesis protocol: every step picks one firm
uniformly at random, which switches strategies with the Fermi probability;
the government updates its support probability y* through the logit response
(6-15)/(6-17) every gov_revision_period steps.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from src.model.v39_song_payoff import SongGameParams, logistic


def transition_probs(i: int, n: int, beta: float, delta_u: float) -> tuple[float, float, float]:
    """One-step transition probabilities of the Fermi birth-death chain."""
    if not 0 <= i <= n:
        raise ValueError(f"State {i} outside population range 0..{n}.")
    if beta < 0:
        raise ValueError("Selection intensity beta must be non-negative.")
    t_plus = ((n - i) / n) * logistic(beta * delta_u)
    t_minus = (i / n) * logistic(-beta * delta_u)
    return t_plus, t_minus, 1.0 - t_plus - t_minus


def transition_matrix(n: int, beta: float, delta_u: float) -> np.ndarray:
    """Row-stochastic (n+1) x (n+1) kernel of the birth-death chain."""
    matrix = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        up, down, stay = transition_probs(i, n, beta, delta_u)
        if i < n:
            matrix[i, i + 1] = up
        if i > 0:
            matrix[i, i - 1] = down
        matrix[i, i] = stay
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-12):
        raise ArithmeticError("Transition matrix rows do not sum to one.")
    return matrix


def stationary_detailed_balance(n: int, beta: float, delta_u: float) -> np.ndarray:
    """Stationary distribution via the eq. (6-19) detailed-balance recursion."""
    log_weights = np.empty(n + 1)
    log_weights[0] = 0.0
    for i in range(n):
        up, _, _ = transition_probs(i, n, beta, delta_u)
        _, down_next, _ = transition_probs(i + 1, n, beta, delta_u)
        if up <= 0.0 or down_next <= 0.0:
            raise ArithmeticError("Chain is reducible; detailed balance fails.")
        log_weights[i + 1] = log_weights[i] + math.log(up) - math.log(down_next)
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    return weights


def stationary_linear_system(n: int, beta: float, delta_u: float) -> np.ndarray:
    """Stationary distribution solved from pi P = pi (stable near neutrality)."""
    matrix = transition_matrix(n, beta, delta_u)
    equations = matrix.T - np.eye(n + 1)
    equations[-1] = 1.0
    target = np.zeros(n + 1)
    target[-1] = 1.0
    weights = np.linalg.solve(equations, target)
    if weights.min() < -1e-9 or not np.isclose(weights.sum(), 1.0, atol=1e-9):
        raise ArithmeticError("Linear-system stationary solution is invalid.")
    weights = np.maximum(weights, 0.0)
    return weights / weights.sum()


def fixation_probability_upgrade(n: int, beta: float, delta_u: float) -> float:
    """Fixation probability of a single upgrading firm (birth-death formula)."""
    if abs(delta_u) < 1e-15:
        return 1.0 / n
    log_ratios = []
    for k in range(1, n):
        up, _, _ = transition_probs(k, n, beta, delta_u)
        _, down, _ = transition_probs(k, n, beta, delta_u)
        log_ratios.append(math.log(down / up))
    rho = 1.0 / (1.0 + float(np.exp(np.cumsum(log_ratios)).sum()))
    return float(rho)


def run_moran_trajectories(
    params: SongGameParams,
    beta: float,
    n_sims: int = 30,
    steps: int = 10_000,
    government_dynamic: bool = True,
    record_every: int = 10,
    seed: int | None = None,
) -> pd.DataFrame:
    """Monte Carlo trajectories of the Moran process under a fixed beta.

    Government behaviour follows thesis section 6.3(3): the support
    probability y is re-evaluated through the logit response every
    gov_revision_period steps when government_dynamic is True, otherwise it
    stays at initial_support_prob.
    """
    rng = np.random.default_rng(params.n_firms * 1000 + int(round(beta * 100)) if seed is None else seed)
    n = params.n_firms
    records = []
    for sim in range(n_sims):
        i = int(round(params.initial_upgrade_share * n))
        y = params.initial_support_prob
        for step in range(steps + 1):
            if government_dynamic and step > 0 and step % params.gov_revision_period == 0:
                y = params.government_support_prob(i / n)
            if step % record_every == 0 or step == steps:
                records.append({"sim": sim, "beta": beta, "step": step,
                                "upgrading": i, "x": i / n, "support_prob": y})
            if step == steps:
                break
            delta_u = params.enterprise_payoff_gap(y)
            up, down, _ = transition_probs(i, n, beta, delta_u)
            draw = rng.random()
            if draw < up:
                i += 1
            elif draw < up + down:
                i -= 1
    return pd.DataFrame(records)


def beta_sweep(
    params: SongGameParams,
    betas: list[float],
    n_sims: int = 30,
    steps: int = 10_000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Thesis eq. (6-19) stationary statistics and simulated means for each beta."""
    rows = []
    gap = params.enterprise_payoff_gap(params.initial_support_prob)
    for beta in betas:
        pi = stationary_detailed_balance(params.n_firms, beta, gap)
        support = params.government_support_prob(0.5)
        gap = params.enterprise_payoff_gap(params.initial_support_prob)
        theoretical_mean = float(np.arange(params.n_firms + 1) @ pi)
        sim = run_moran_trajectories(params, beta, n_sims=n_sims, steps=steps, seed=seed)
        final = sim[sim["step"] == steps]
        rows.append({
            "beta": beta,
            "payoff_gap_at_y0": gap,
            "stationary_mean_theory": theoretical_mean,
            "stationary_mean_theory_share": theoretical_mean / params.n_firms,
            "sim_mean_share": float(final["x"].mean()),
            "sim_std_share": float(final["x"].std()),
            "sim_p10_share": float(final["x"].quantile(0.10)),
            "sim_p90_share": float(final["x"].quantile(0.90)),
            "support_prob_at_midpoint": support,
            "fixation_prob_upgrade": fixation_probability_upgrade(params.n_firms, beta, gap),
        })
    return pd.DataFrame(rows)


def song_stationary_by_support(params: SongGameParams, beta: float, y: float) -> pd.DataFrame:
    """Stationary distribution of the upgrading count for a fixed support level y."""
    n = params.n_firms
    gap = params.enterprise_payoff_gap(y)
    pi = stationary_detailed_balance(n, beta, gap)
    return pd.DataFrame({
        "support_prob": y,
        "beta": beta,
        "upgrading_count": np.arange(n + 1),
        "stationary_probability": pi,
    })
