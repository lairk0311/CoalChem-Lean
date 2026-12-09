"""Unit tests for the V3.11 identity-composition chain and government layer.

Core mathematical safeguards:

1. the identity chain is a proper Markov chain (rows stochastic);
2. HOMOGENEOUS LIMIT: with equal capacities the aggregated identity law
   reproduces the V3.9 detailed-balance birth-death law EXACTLY -- this is
   the bridge proving the identity generalisation did not change the model;
3. the linear-system stationary law actually solves pi P = pi;
4. fee monotonicity (proposition 2): a higher capacity fee shifts the
   stationary signed-capacity distribution up in first-order stochastic
   dominance;
5. tax/subsidy offset (proposition 3): in the unsaturated region the payoff
   gap responds to t_e and s with equal and opposite slopes;
6. budget feasibility of the government enumeration;
7. S0 CAN be optimal (low shortage loss, high funding deadweight);
8. small-N diagnostics: first-arrival times and fixation probabilities are
   well-posed, and a paid regime starts signing earlier than S0.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.model.parameters import ModelParams, build_policies
from src.model.v311_payoff import build_cohort, identity_payoff_gap
from src.model.v39_song_payoff import logistic
from src.simulation.v311_government import (
    choose_regime,
    government_enumeration,
    s12_grid_policy,
)
from src.simulation.v311_identity_chain import (
    aggregate_by_count,
    expected_signed_capacity,
    fixation_probability,
    first_arrival_steps,
    stationary_identity,
    transition_matrix,
)

BETA = 1e-6
TOL = 1e-6


@pytest.fixture(scope="module")
def params() -> ModelParams:
    return ModelParams()


@pytest.fixture(scope="module")
def cohort(params) -> "object":
    return build_cohort(params)


@pytest.fixture(scope="module")
def homogeneous() -> "object":
    """All-equal cohort: the exact bridge back to the V3.9 count chain."""
    n = 8
    from src.model.v311_payoff import CohortParams

    return CohortParams(
        n_projects=n,
        project_ids=tuple(f"p{i}" for i in range(n)),
        project_names=tuple(f"项目{i}" for i in range(n)),
        rel_capacity=np.ones(n),
        capacity_t_day=np.full(n, 85.0),
        maintenance_cost_yuan=np.full(n, 1_600_000.0),
        emergency_quantity=np.full(n, 85.0 * 85.0),
        demand_gap=40_000.0,
    )


def test_transition_rows_stochastic(cohort, params):
    P = transition_matrix(cohort, params, build_policies(params)["S2"], BETA)
    row_sums = np.asarray(P.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 1.0, atol=1e-12)
    assert (P.data >= 0.0).all()
    # Self-loops must be positive -> aperiodicity.
    diag = P.diagonal()
    assert (diag > 0.0).all()


def test_homogeneous_limit_matches_v39(homogeneous, params):
    """The identity law aggregated by count equals the V3.9 birth-death law."""
    from src.simulation.v39_policy_evolution import policy_stationary_distribution

    policies = build_policies(params)
    for policy_id in ("S0", "S1", "S2", "S12"):
        pi_id = stationary_identity(homogeneous, params, policies[policy_id], BETA)
        agg = aggregate_by_count(pi_id, homogeneous.n_projects)
        bd = policy_stationary_distribution(params, policies[policy_id], BETA)
        assert np.allclose(agg, bd, atol=TOL), f"regime {policy_id} diverges"


def test_stationary_residual(cohort, params):
    P = transition_matrix(cohort, params, build_policies(params)["S2"], BETA)
    pi = stationary_identity(cohort, params, build_policies(params)["S2"], BETA)
    residual = pi @ P - pi
    assert np.max(np.abs(residual)) < TOL
    assert abs(pi.sum() - 1.0) < 1e-12
    assert (pi >= 0.0).all()


def test_fee_monotonicity_first_order_stochastic(cohort, params):
    """Doubling the capacity fee shifts signed capacity up (FOSD)."""
    low = build_policies(params)["S1"]
    high = dataclasses.replace(low, capacity_payment_rate=30_000.0)
    pi_low = stationary_identity(cohort, params, low, BETA)
    pi_high = stationary_identity(cohort, params, high, BETA)
    total = float(cohort.capacity_t_day.sum())
    caps = np.array([
        expected_signed_capacity(np.eye(1 << cohort.n_projects)[s], cohort) / total
        for s in range(1 << cohort.n_projects)
    ])
    order = np.argsort(caps)
    cdf_low = np.cumsum(pi_low[order])
    cdf_high = np.cumsum(pi_high[order])
    assert np.all(cdf_high <= cdf_low + 1e-9)


def test_tax_subsidy_offset_unsaturated(cohort, params):
    """In the unsaturated region d(Delta)/d t_e = -d(Delta)/d s (one-for-one)."""
    policy_s2 = build_policies(params)["S2"]
    state_single = 1  # only the largest project (ningmei) signed
    h = 1.0
    base_te = params.effective_excise_tax_yuan_per_tonne
    gap_te_up = identity_payoff_gap(cohort, params, policy_s2, 0, state_single,
                                    excise_tax=base_te + h)
    gap_te_dn = identity_payoff_gap(cohort, params, policy_s2, 0, state_single,
                                    excise_tax=base_te - h)
    d_te = (gap_te_up - gap_te_dn) / (2 * h)
    # Subsidy sensitivity via a finite difference on the policy spec.
    s_up = dataclasses.replace(policy_s2, output_subsidy_rate=policy_s2.output_subsidy_rate + h)
    s_dn = dataclasses.replace(policy_s2, output_subsidy_rate=policy_s2.output_subsidy_rate - h)
    d_s = (identity_payoff_gap(cohort, params, s_up, 0, state_single)
           - identity_payoff_gap(cohort, params, s_dn, 0, state_single)) / (2 * h)
    assert abs(d_te + d_s) < 1e-6
    # Sign check: tax hurts retention, subsidy helps.
    assert d_te < 0.0 and d_s > 0.0


def test_budget_feasibility(cohort, params):
    metrics = government_enumeration(cohort, params, [BETA])
    budget = 6_000_000.0  # tight: excludes the full-stacking S12 grid points
    constrained = choose_regime(metrics, BETA, budget=budget)
    assert constrained["expected_fiscal_outlay_yuan_per_year"] <= budget + 1e-9
    unconstrained = choose_regime(metrics, BETA)
    assert unconstrained["net_welfare_yuan_per_year"] >= constrained["net_welfare_yuan_per_year"] - 1e-9


def test_s0_can_be_optimal(cohort, params):
    """With a small shortage loss and heavy funding deadweight, S0 must win."""
    cheap_safety = dataclasses.replace(
        params,
        shortage_loss_linear_yuan_per_tonne=300.0,
        fiscal_shadow_cost=1.0,
    )
    metrics = government_enumeration(cohort, cheap_safety, [BETA])
    best = choose_regime(metrics, BETA)
    assert best["policy"] == "S0"


def test_first_arrival_and_fixation(cohort, params):
    policies = build_policies(params)
    fa_s0 = first_arrival_steps(cohort, params, policies["S0"], BETA)
    fa_s2 = first_arrival_steps(cohort, params, policies["S2"], BETA)
    assert fa_s0 > 0.0 and fa_s2 > 0.0
    assert fa_s2 < fa_s0, "a paid regime must start signing earlier than S0"
    full = (1 << cohort.n_projects) - 1  # all bits set: every project signed
    fix_s2 = fixation_probability(cohort, params, policies["S2"], BETA, seed_state=1)
    assert 0.0 < fix_s2 <= 1.0
    assert fixation_probability(cohort, params, policies["S2"], BETA, seed_state=full) == 1.0
    assert fixation_probability(cohort, params, policies["S2"], BETA, seed_state=0) == 0.0


def test_first_signer_weights_normalised(cohort, params):
    from src.model.v311_payoff import first_signer_probs

    policies = build_policies(params)
    probs = first_signer_probs(cohort, params, policies["S2"], BETA)
    assert abs(probs.sum() - 1.0) < 1e-12
    assert (probs >= 0.0).all()
