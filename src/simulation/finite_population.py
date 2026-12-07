"""Finite-population Fermi pairwise-comparison process."""
from __future__ import annotations

import math
from dataclasses import replace
import numpy as np
import pandas as pd

from src.model.parameters import ModelParams, PolicySpec
from src.model.enterprise_payoffs import payoff_components


def _logistic(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 700.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -700.0))
    return ez / (1.0 + ez)


def run_fermi_pairwise_comparison(
    params: ModelParams, policy: PolicySpec,
    population_size: int | None = None, initial_M: int | None = None,
    steps: int = 20_000, beta: float | None = None,
    mutation_rate: float | None = None, seed: int | None = None,
) -> pd.DataFrame:
    n = params.n_projects if population_size is None else int(population_size)
    if n < 2:
        raise ValueError("Finite population size must be at least 2.")
    k = int(round(params.initial_retention_share * n)) if initial_M is None else int(initial_M)
    if not 0 <= k <= n:
        raise ValueError("initial_M must lie between 0 and population_size.")
    beta_value = params.fermi_selection_intensity_per_yuan if beta is None else float(beta)
    mu = params.mutation_rate if mutation_rate is None else float(mutation_rate)
    if beta_value < 0 or not 0 <= mu <= 1:
        raise ValueError("beta must be non-negative and mutation_rate in [0,1].")

    rng = np.random.default_rng(params.random_seed if seed is None else seed)
    pop_params = replace(params, n_projects=n)
    rows = [{"step": 0, "M_count": k, "x": k / n}]

    for step in range(1, steps + 1):
        x = k / n
        pay = payoff_components(x, pop_params, policy)
        pi_M, pi_N = pay["payoff_M"], pay["payoff_N"]
        if 0 < k < n:
            prob_N_learner_M_model = ((n - k) / n) * (k / (n - 1))
            prob_M_learner_N_model = (k / n) * ((n - k) / (n - 1))
            p_up = prob_N_learner_M_model * _logistic(beta_value * (pi_M - pi_N))
            p_down = prob_M_learner_N_model * _logistic(beta_value * (pi_N - pi_M))
        else:
            p_up = p_down = 0.0

        if rng.random() < mu:
            k += 1 if rng.random() < (n - k) / n else -1
        else:
            u = rng.random()
            if u < p_up:
                k += 1
            elif u < p_up + p_down:
                k -= 1
        rows.append({"step": step, "M_count": k, "x": k / n})
    return pd.DataFrame(rows)


def egttools_matrix_game_benchmark(payoff_matrix, population_size: int = 50, beta: float = 1.0):
    """Optional EGTtools benchmark for a conventional fixed 2x2 matrix game.

    It is not an exact implementation of the nonlinear state-dependent CTL game.
    """
    try:
        import egttools as egt
    except ImportError as exc:
        raise ImportError("Install optional EGTtools with requirements-egttools.txt") from exc
    matrix = np.asarray(payoff_matrix, dtype=float)
    if matrix.shape != (2, 2):
        raise ValueError("payoff_matrix must have shape (2,2).")
    game = egt.games.Matrix2PlayerGameHolder(2, matrix)
    evolver = egt.analytical.PairwiseComparison(population_size, game)
    gradients = []
    for k in range(population_size + 1):
        state = np.array([k, population_size - k], dtype=np.uint64)
        gradients.append(np.asarray(evolver.calculate_gradient_of_selection(beta, state), dtype=float))
    return np.asarray(gradients)
