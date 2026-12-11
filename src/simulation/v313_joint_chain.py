"""V3.13 joint Markov chain over (signed set A, price-crisis state S).

State space 2^N x 4 = 1024 for N = 8.  One chain step = one strategy-update
attempt: the price state switches with the spread-out ANNUAL transition
(I + (T - I)/m keeps the stationary state marginal exactly equal to that of
the annual matrix -- the V3.12 column rule), then one uniform project
updates its strategy with a Fermi probability conditional on the NEW state.
The chain is homogeneous; the stationary law pi(A, S) is exact (trap-2
compatible: the price states are the only stochastic driver and they live
INSIDE the chain, so no external stochastic prices are needed).

Regular states carry identical payoffs, so the L/M/H internal structure
affects the law only through crisis-roundtrip timing; the crisis state
carries the hysteresis gap (restart friction eta).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.model.v313_payoff import V313Cohort, V313Env, V313Regime, v313_payoff_gap
from src.model.v313_price_states import N_PRICE_STATES
from src.model.v39_song_payoff import logistic


def joint_transition_matrix(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    annual_matrix: np.ndarray,
    beta: float,
    excise_tax: float,
    c_e: float,
    steps_per_year: float = 100.0,
) -> sp.csr_matrix:
    """Sparse (2^N x 4) transition matrix; state index = A * 4 + S."""
    n = cohort.n_projects
    t_step = np.eye(N_PRICE_STATES) + (annual_matrix - np.eye(N_PRICE_STATES)) / steps_per_year
    size = (1 << n) * N_PRICE_STATES
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for state_a in range(1 << n):
        for price_state in range(N_PRICE_STATES):
            row = state_a * N_PRICE_STATES + price_state
            for state_new in range(N_PRICE_STATES):
                p_state = float(t_step[price_state, state_new])
                if p_state <= 0.0:
                    continue
                stay_mass = p_state
                for i in range(n):
                    bit = 1 << i
                    gap = v313_payoff_gap(
                        cohort, regime, env, i, state_a, state_new, excise_tax, c_e
                    )
                    if state_a & bit:
                        p_flip = logistic(-beta * gap) / n
                        target_a = state_a & ~bit
                    else:
                        p_flip = logistic(beta * gap) / n
                        target_a = state_a | bit
                    if p_flip > 0.0:
                        rows.append(row)
                        cols.append(target_a * N_PRICE_STATES + state_new)
                        data.append(p_flip * p_state)
                        stay_mass -= p_flip * p_state
                rows.append(row)
                cols.append(state_a * N_PRICE_STATES + state_new)
                data.append(stay_mass)
    return sp.csr_matrix((data, (rows, cols)), shape=(size, size))


def joint_stationary(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    annual_matrix: np.ndarray,
    beta: float,
    excise_tax: float,
    c_e: float,
    steps_per_year: float = 100.0,
) -> np.ndarray:
    """Exact stationary law pi(A, S) via (P^T - I) pi = 0 (anchored solve)."""
    n = cohort.n_projects
    size = (1 << n) * N_PRICE_STATES
    P = joint_transition_matrix(
        cohort, regime, env, annual_matrix, beta, excise_tax, c_e, steps_per_year
    )
    M = (P.T - sp.identity(size, format="csr")).tocsc()
    M_last = M.tolil()
    M_last[size - 1, :] = 1.0
    b = np.zeros(size)
    b[size - 1] = 1.0
    pi = spla.spsolve(M_last.tocsc(), b)
    pi = np.asarray(pi, dtype=float)
    pi = np.clip(pi, 0.0, None)
    total = pi.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ArithmeticError("V3.13 joint stationary solve failed.")
    return pi / total


# ---------------------------------------------------------------------------
# Aggregates on the joint law.
# ---------------------------------------------------------------------------

def pi_matrix(pi: np.ndarray) -> np.ndarray:
    """Reshape the joint law into (2^N, 4): rows = compositions, cols = states."""
    return np.asarray(pi).reshape(-1, N_PRICE_STATES)


def a_marginal(pi: np.ndarray) -> np.ndarray:
    """P(A) under the joint law (vector over the 2^N compositions)."""
    return pi_matrix(pi).sum(axis=1)


def state_marginal(pi: np.ndarray) -> np.ndarray:
    """P(S) under the joint law."""
    return pi_matrix(pi).sum(axis=0)


def signed_capacity_vector(cohort: V313Cohort) -> np.ndarray:
    """K(A) for every composition (t/yr)."""
    n = cohort.n_projects
    out = np.zeros(1 << n)
    for state in range(1 << n):
        total = 0.0
        for i in range(n):
            if state & (1 << i):
                total += cohort.capacity_t_year[i]
        out[state] = total
    return out


def expected_signed_capacity(pi: np.ndarray, cohort: V313Cohort) -> float:
    """E[K(A)] under the joint law (t/yr) -- the mobilisable-capacity metric."""
    return float(a_marginal(pi) @ signed_capacity_vector(cohort))


def conditional_signed_capacity(pi: np.ndarray, cohort: V313Cohort, price_state: int) -> float:
    """E[K(A) | S = price_state]; raises when the state is unreachable."""
    col = pi_matrix(pi)[:, price_state]
    total = col.sum()
    if total <= 1e-10:
        raise ValueError(f"Price state {price_state} has zero stationary mass.")
    return float(col @ signed_capacity_vector(cohort) / total)


def conditional_signed_count(pi: np.ndarray, price_state: int) -> float:
    """E[number signed | S = price_state]."""
    col = pi_matrix(pi)[:, price_state]
    total = col.sum()
    if total <= 1e-10:
        raise ValueError(f"Price state {price_state} has zero stationary mass.")
    n = int(round(np.log2(col.shape[0])))
    counts = np.array([bin(s).count("1") for s in range(col.shape[0])])
    return float(col @ counts / total)


def project_sign_probability(pi: np.ndarray, cohort: V313Cohort) -> np.ndarray:
    """P(i in A) under the joint law, per project."""
    probs = a_marginal(pi)
    out = np.zeros(cohort.n_projects)
    for state in range(1 << cohort.n_projects):
        if probs[state] <= 0.0:
            continue
        for i in range(cohort.n_projects):
            if state & (1 << i):
                out[i] += probs[state]
    return out


def count_distribution(pi: np.ndarray, cohort: V313Cohort) -> np.ndarray:
    """Distribution of the signed COUNT aggregated from the joint law."""
    probs = a_marginal(pi)
    n = cohort.n_projects
    counts = np.array([bin(s).count("1") for s in range(1 << n)])
    agg = np.zeros(n + 1)
    np.add.at(agg, counts, probs)
    return agg


def capacity_share_distribution(pi: np.ndarray, cohort: V313Cohort, bins: int = 20):
    """Distribution of the signed capacity SHARE K(A)/K_total (coarse bins)."""
    probs = a_marginal(pi)
    shares = signed_capacity_vector(cohort) / cohort.total_capacity
    hist, edges = np.histogram(shares, bins=bins, range=(0.0, 1.0), weights=probs)
    return hist, edges


def expected_maintaining_projects_env(pi: np.ndarray, cohort: V313Cohort) -> float:
    """E[sum_{i in A} env_maint_i] under the joint law (maintenance activity)."""
    probs = a_marginal(pi)
    total = 0.0
    for state in range(1 << cohort.n_projects):
        if probs[state] <= 0.0:
            continue
        s = 0.0
        for i in range(cohort.n_projects):
            if state & (1 << i):
                s += cohort.maintenance_env_yuan[i]
        total += probs[state] * s
    return float(total)


# ---------------------------------------------------------------------------
# Annual-step trajectory simulation (for the evolution-trace figure).
# ---------------------------------------------------------------------------

def simulate_trajectories(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    annual_matrix: np.ndarray,
    beta: float,
    excise_tax: float,
    c_e: float,
    n_paths: int = 30,
    n_years: int = 60,
    steps_per_year: int = 50,
    seed: int = 391709,
) -> np.ndarray:
    """Annual signed-capacity traces K(A_t), one row per path (t/yr).

    Mirrors the chain's one-step rule: each update step first redraws the
    price state with the spread annual matrix, then one uniform project
    revises with the Fermi probability conditional on the new state.
    """
    rng = np.random.default_rng(seed)
    n = cohort.n_projects
    t_step = np.eye(N_PRICE_STATES) + (annual_matrix - np.eye(N_PRICE_STATES)) / steps_per_year
    caps = signed_capacity_vector(cohort)
    traces = np.zeros((n_paths, n_years))
    for path in range(n_paths):
        state_a = 0
        price_state = int(np.random.default_rng(seed + path).choice(N_PRICE_STATES))
        for year in range(n_years):
            for _ in range(steps_per_year):
                price_state = int(rng.choice(N_PRICE_STATES, p=t_step[price_state]))
                i = int(rng.integers(n))
                bit = 1 << i
                gap = v313_payoff_gap(
                    cohort, regime, env, i, state_a, price_state, excise_tax, c_e
                )
                if state_a & bit:
                    if rng.random() < logistic(-beta * gap):
                        state_a &= ~bit
                else:
                    if rng.random() < logistic(beta * gap):
                        state_a |= bit
            traces[path, year] = caps[state_a]
    return traces
