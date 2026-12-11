"""V3.11 identity-composition Markov chain on the hypercube {0,1}^N.

Why the V3.9 detailed-balance recursion no longer applies (comment trap 1):
with heterogeneous projects the state is the signed SET A and the Fermi
flip rate of project i depends on the whole composition of A through the
capacity-proportional call sharing.  The chain is a random walk on the
hypercube with generally asymmetric, composition-dependent rates; it is
irreducible and aperiodic (self-loops positive), so a unique stationary
law pi exists, but reversibility requires the Kolmogorov cycle criterion,
which fails for generic sharing rules.  We therefore solve pi P = pi as a
sparse linear system (the V3.5 load_stationary interface), NOT a product
recursion.

The update rule is the identity-level generalisation of the Song (2025)
uniform-updater Moran/Fermi protocol: draw one project uniformly, flip it
to the opposite strategy with Fermi probability sigma(beta * Delta_Pi).
Under homogeneous projects and count-only payoffs this collapses exactly
to the V3.9 birth-death chain (unit test cross-checks the aggregation).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.model.parameters import ModelParams, PolicySpec
from src.model.v311_payoff import CohortParams, identity_payoff_gap
from src.model.v39_song_payoff import logistic


def transition_matrix(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    beta: float,
    excise_tax: float | None = None,
) -> sp.csr_matrix:
    """Sparse 2^N x 2^N transition matrix of the identity chain.

    Row = current state (bitmask, bit i set = project i signed).
    From A: each unsigned i flips in with (1/N) sigma(beta*Delta_i(A+)),
    each signed i flips out with (1/N) sigma(-beta*Delta_i(A)),
    remainder stays at A (positive self-loop -> aperiodic).
    """
    n = cohort.n_projects
    size = 1 << n
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for state in range(size):
        diag = 1.0
        for i in range(n):
            bit = 1 << i
            if state & bit:
                gap = identity_payoff_gap(cohort, params, policy, i, state, excise_tax)
                p_flip = logistic(-beta * gap) / n
                target = state & ~bit
            else:
                gap = identity_payoff_gap(cohort, params, policy, i, state, excise_tax)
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


def stationary_identity(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    beta: float,
    excise_tax: float | None = None,
) -> np.ndarray:
    """Exact stationary distribution over all 2^N compositions.

    Solves pi P = pi via (P^T - I) pi = 0 with one anchoring row
    (V3.5 load_stationary interface), appropriate for near-neutral chains
    where eigenvector selection is numerically fragile.
    """
    size = 1 << cohort.n_projects
    P = transition_matrix(cohort, params, policy, beta, excise_tax)
    M = (P.T - sp.identity(size, format="csr")).tocsc()
    # Replace the last row with the normalisation constraint.
    M_last = M.tolil()
    M_last[size - 1, :] = 1.0
    b = np.zeros(size)
    b[size - 1] = 1.0
    pi = spla.spsolve(M_last.tocsc(), b)
    pi = np.asarray(pi, dtype=float)
    pi = np.clip(pi, 0.0, None)
    total = pi.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ArithmeticError("Stationary solve failed: non-finite or degenerate law.")
    return pi / total


def aggregate_by_count(pi: np.ndarray, n: int) -> np.ndarray:
    """Aggregate the identity law into the signed-count distribution."""
    size = 1 << n
    counts = np.array([bin(s).count("1") for s in range(size)])
    agg = np.zeros(n + 1)
    np.add.at(agg, counts, pi)
    return agg


def expected_signed_capacity(pi: np.ndarray, cohort: CohortParams) -> float:
    """E[sum_{i in A} K_i] under the stationary law (t/day)."""
    n = cohort.n_projects
    size = 1 << n
    caps = cohort.capacity_t_day
    total = 0.0
    for state in range(size):
        if pi[state] <= 0.0:
            continue
        mask = state
        s = 0.0
        for i in range(n):
            if mask & (1 << i):
                s += caps[i]
        total += pi[state] * s
    return float(total)


def expected_delivery(
    pi: np.ndarray, cohort: CohortParams, params: ModelParams
) -> float:
    """E[annual emergency tonnes delivered by signed projects].

    Per event the signed set delivers sum_{i in A} q_i(A); events occur with
    probability annual_call_probability per year.
    """
    n = cohort.n_projects
    size = 1 << n
    total = 0.0
    for state in range(size):
        if pi[state] <= 0.0:
            continue
        delivered = 0.0
        for i in range(n):
            if state & (1 << i):
                delivered += cohort.call_quantity(i, state)
        total += pi[state] * delivered
    return float(params.annual_call_probability * total)


def expected_signed_count(pi: np.ndarray, n: int) -> float:
    """E[number of signed projects] under the stationary law."""
    size = 1 << n
    counts = np.array([bin(s).count("1") for s in range(size)])
    return float(counts @ pi)


def project_sign_probability(pi: np.ndarray, n: int) -> np.ndarray:
    """P(i in A) under the stationary law, per project."""
    size = 1 << n
    probs = np.zeros(n)
    for state in range(size):
        if pi[state] <= 0.0:
            continue
        for i in range(n):
            if state & (1 << i):
                probs[i] += pi[state]
    return probs


def first_arrival_steps(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    beta: float,
    excise_tax: float | None = None,
) -> float:
    """Expected number of update steps until the FIRST project signs, from A = empty.

    From the empty set the chain either stays put (self-loop) or flips
    exactly one project in (one updater per step), so the hitting time is
    geometric with success probability
        (1/N) * sum_i sigma(beta * Delta_Pi_i(empty)),
    i.e. E[T] = N / sum_i sigma(beta * Delta_Pi_i(empty)).  No linear system
    is involved (the earlier absorbing-set version computed the signed
    SOJOURN length, not the first-arrival time).
    """
    from src.model.v311_payoff import payoff_gap_vector

    gaps = payoff_gap_vector(cohort, params, policy, 0, excise_tax)
    success = sum(logistic(beta * g) for g in gaps) / cohort.n_projects
    if success <= 0.0:
        return float("inf")
    return 1.0 / success


def fixation_probability(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    beta: float,
    seed_state: int,
    excise_tax: float | None = None,
) -> float:
    """P(hit the full-signature state before the empty state | start at seed).

    Both the empty set and the full set absorb; the answer is the standard
    absorbing-chain hitting probability solved on the transient states.
    """
    n = cohort.n_projects
    size = 1 << n
    full = size - 1
    if seed_state == full:
        return 1.0
    if seed_state == 0:
        return 0.0
    P = transition_matrix(cohort, params, policy, beta, excise_tax).toarray()
    transient = [s for s in range(size) if s not in (0, full)]
    idx = {s: k for k, s in enumerate(transient)}
    q = P[np.ix_(transient, transient)]
    rhs = P[transient, full].copy()
    m = np.eye(len(transient)) - q
    h = np.linalg.solve(m, rhs)
    return float(h[idx[seed_state]])


def expected_project_sum(pi: np.ndarray, cohort: CohortParams, values: np.ndarray) -> float:
    """E[sum_{i in A} values_i] under the stationary law (generic aggregator)."""
    n = cohort.n_projects
    size = 1 << n
    total = 0.0
    for state in range(size):
        if pi[state] <= 0.0:
            continue
        s = 0.0
        for i in range(n):
            if state & (1 << i):
                s += values[i]
        total += pi[state] * s
    return float(total)
