"""V3.12 joint Markov chain over (signed set A, shock state S).

Frozen main model (plan B): the state space is the hypercube cross the
shock simplex, |A| x |S| = 2^N x 3 = 768 states for N = 8.  One chain step
is one strategy-update attempt; the annual shock transition is spread over
steps_per_year steps (I + (T - I)/m keeps the stationary shock marginal
exactly equal to that of the annual matrix), and the Fermi flip is
conditional on the CURRENT shock, so the transition matrix is homogeneous
and the stationary law pi(A, S) is exact (trap-2 compatible: no stochastic
prices inside the chain).

Plan A control: the expectation-mixed single chain over A with gap
E_S[Delta_Pi], which collapses exactly to the V3.11 identity chain under
the V3.11 probability/price/tax configuration.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.model.parameters import ModelParams, PolicySpec
from src.model.v311_payoff import CohortParams
from src.model.v312_shock import (
    N_SHOCKS,
    ShockConfig,
    SHOCK_NONE,
    call_quantity_shock,
    identity_payoff_gap_mixture,
    identity_payoff_gap_shock,
)
from src.model.v39_song_payoff import logistic


def joint_transition_matrix(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    cfg: ShockConfig,
    beta: float,
    excise_tax: float | None = None,
    steps_per_year: float = 100.0,
) -> sp.csr_matrix:
    """Sparse (2^N x 3) transition matrix of the (A, S) chain.

    State index = A * N_SHOCKS + S.  Per step: the shock switches with the
    spread-out annual probabilities, then one uniform project updates its
    strategy with a Fermi probability conditional on the new shock.
    """
    n = cohort.n_projects
    t_year = cfg.annual_transition()
    t_step = np.eye(N_SHOCKS) + (t_year - np.eye(N_SHOCKS)) / steps_per_year
    size = (1 << n) * N_SHOCKS
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for state_a in range(1 << n):
        for shock in range(N_SHOCKS):
            row = state_a * N_SHOCKS + shock
            for shock_new in range(N_SHOCKS):
                p_shock = float(t_step[shock, shock_new])
                if p_shock <= 0.0:
                    continue
                # The updater draws ONE project conditional on the NEW shock;
                # a drawn-but-not-flipped updater keeps (A, shock_new).
                stay_mass = p_shock
                for i in range(n):
                    bit = 1 << i
                    gap = identity_payoff_gap_shock(
                        cohort, params, policy, i, state_a, shock_new, cfg, excise_tax
                    )
                    if state_a & bit:
                        p_flip = logistic(-beta * gap) / n
                        target_a = state_a & ~bit
                    else:
                        p_flip = logistic(beta * gap) / n
                        target_a = state_a | bit
                    if p_flip > 0.0:
                        rows.append(row)
                        cols.append(target_a * N_SHOCKS + shock_new)
                        data.append(p_flip * p_shock)
                        stay_mass -= p_flip * p_shock
                rows.append(row)
                cols.append(state_a * N_SHOCKS + shock_new)
                data.append(stay_mass)
    return sp.csr_matrix((data, (rows, cols)), shape=(size, size))


def joint_stationary(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    cfg: ShockConfig,
    beta: float,
    excise_tax: float | None = None,
    steps_per_year: float = 100.0,
) -> np.ndarray:
    """Exact stationary law pi(A, S) via (P^T - I) pi = 0 (anchored solve)."""
    n = cohort.n_projects
    size = (1 << n) * N_SHOCKS
    P = joint_transition_matrix(cohort, params, policy, cfg, beta, excise_tax, steps_per_year)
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
        raise ArithmeticError("Joint stationary solve failed.")
    return pi / total


def mixture_transition_matrix(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    cfg: ShockConfig,
    beta: float,
    excise_tax: float | None = None,
) -> sp.csr_matrix:
    """Plan A control: 2^N chain with the expectation-mixed payoff gap."""
    n = cohort.n_projects
    size = 1 << n
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for state in range(size):
        diag = 1.0
        for i in range(n):
            bit = 1 << i
            gap = identity_payoff_gap_mixture(cohort, params, policy, i, state, cfg, excise_tax)
            if state & bit:
                p_flip = logistic(-beta * gap) / n
                target = state & ~bit
            else:
                p_flip = logistic(beta * gap) / n
                target = state | bit
            if p_flip > 0.0:
                rows.append(state)
                cols.append(target)
                data.append(p_flip)
                diag -= p_flip
        rows.append(state)
        cols.append(state)
        data.append(diag)
    return sp.csr_matrix((data, (rows, cols)), shape=(size, size))


def mixture_stationary(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    cfg: ShockConfig,
    beta: float,
    excise_tax: float | None = None,
) -> np.ndarray:
    """Stationary law of the plan A control chain (anchored solve)."""
    n = cohort.n_projects
    size = 1 << n
    P = mixture_transition_matrix(cohort, params, policy, cfg, beta, excise_tax)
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
        raise ArithmeticError("Mixture stationary solve failed.")
    return pi / total


# ---------------------------------------------------------------------------
# Aggregates on the joint law.
# ---------------------------------------------------------------------------

def pi_matrix(pi: np.ndarray) -> np.ndarray:
    """Reshape the joint law into (2^N, 3): rows = compositions, cols = shocks."""
    return np.asarray(pi).reshape(-1, N_SHOCKS)


def shock_marginal(pi: np.ndarray) -> np.ndarray:
    """P(S) under the joint law."""
    return pi_matrix(pi).sum(axis=0)


def a_marginal(pi: np.ndarray) -> np.ndarray:
    """P(A) under the joint law (vector over the 2^N compositions)."""
    return pi_matrix(pi).sum(axis=1)


def shock_mass(pi: np.ndarray, shock: int) -> float:
    """Stationary mass of one shock state (zero for unreachable states)."""
    return float(pi_matrix(pi)[:, shock].sum())


def conditional_given_shock(pi: np.ndarray, shock: int) -> np.ndarray:
    """P(A | S = shock), normalised conditional law over compositions."""
    col = pi_matrix(pi)[:, shock]
    total = col.sum()
    if total <= 0.0:
        raise ValueError(f"Shock state {shock} has zero stationary mass.")
    return col / total


def expected_signed_capacity_joint(pi: np.ndarray, cohort: CohortParams) -> float:
    """E[sum_{i in A} K_i] under the joint law (t/day)."""
    probs = a_marginal(pi)
    total = 0.0
    for state in range(1 << cohort.n_projects):
        if probs[state] <= 0.0:
            continue
        s = 0.0
        for i in range(cohort.n_projects):
            if state & (1 << i):
                s += cohort.capacity_t_day[i]
        total += probs[state] * s
    return float(total)


def expected_delivery_joint(
    pi: np.ndarray, cohort: CohortParams, cfg: ShockConfig
) -> float:
    """Unconditional expected annual delivery: sum_S P(S) * E[tonnes | S].

    The call happens WITHIN the shock year (the shock state is the realised
    event), so the delivered tonnes per state are the actual sharing outcome.
    """
    mat = pi_matrix(pi)
    total = 0.0
    for state in range(1 << cohort.n_projects):
        for shock in range(N_SHOCKS):
            p = mat[state, shock]
            if p <= 0.0:
                continue
            delivered = 0.0
            for i in range(cohort.n_projects):
                if state & (1 << i):
                    delivered += call_quantity_shock(cohort, i, state, shock, cfg)
            total += p * delivered
    return float(total)


def conditional_delivery(
    pi: np.ndarray, cohort: CohortParams, cfg: ShockConfig, shock: int
) -> float:
    """Expected delivery in years OF shock type `shock` (conditional tonnes)."""
    cond = conditional_given_shock(pi, shock)
    total = 0.0
    for state in range(1 << cohort.n_projects):
        if cond[state] <= 0.0:
            continue
        for i in range(cohort.n_projects):
            if state & (1 << i):
                total += cond[state] * call_quantity_shock(cohort, i, state, shock, cfg)
    return float(total)


def conditional_signed_capacity(
    pi: np.ndarray, cohort: CohortParams, shock: int
) -> float:
    """Expected signed capacity in years OF shock type `shock` (t/day)."""
    cond = conditional_given_shock(pi, shock)
    total = 0.0
    for state in range(1 << cohort.n_projects):
        if cond[state] <= 0.0:
            continue
        for i in range(cohort.n_projects):
            if state & (1 << i):
                total += cond[state] * cohort.capacity_t_day[i]
    return float(total)


def expected_signed_count_joint(pi: np.ndarray) -> float:
    """E[number of signed projects] under the joint law."""
    n = None
    size_a = pi_matrix(pi).shape[0]
    n = int(round(np.log2(size_a)))
    counts = np.array([bin(s).count("1") for s in range(size_a)])
    return float(counts @ a_marginal(pi))


def project_sign_probability_joint(pi: np.ndarray) -> np.ndarray:
    """P(i in A) under the joint law, per project."""
    size_a = pi_matrix(pi).shape[0]
    probs = a_marginal(pi)
    n = int(round(np.log2(size_a)))
    out = np.zeros(n)
    for state in range(size_a):
        if probs[state] <= 0.0:
            continue
        for i in range(n):
            if state & (1 << i):
                out[i] += probs[state]
    return out


def count_distribution_joint(pi: np.ndarray) -> np.ndarray:
    """Distribution of the signed COUNT aggregated from the joint law."""
    size_a = pi_matrix(pi).shape[0]
    n = int(round(np.log2(size_a)))
    probs = a_marginal(pi)
    counts = np.array([bin(s).count("1") for s in range(size_a)])
    agg = np.zeros(n + 1)
    np.add.at(agg, counts, probs)
    return agg


def expected_project_sum_joint(
    pi: np.ndarray, cohort: CohortParams, values: np.ndarray
) -> float:
    """E[sum_{i in A} values_i] under the joint law (generic aggregator)."""
    probs = a_marginal(pi)
    total = 0.0
    for state in range(1 << cohort.n_projects):
        if probs[state] <= 0.0:
            continue
        s = 0.0
        for i in range(cohort.n_projects):
            if state & (1 << i):
                s += values[i]
        total += probs[state] * s
    return float(total)
