"""V3.13 unit tests: price states, budget-capped regimes, joint chain, welfare.

Run: python -m pytest tests/test_v313_hysteresis.py -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.parameters import ModelParams
from src.model.v313_payoff import (
    V313Env,
    V313Regime,
    build_v313_cohort,
    build_v313_regimes,
    crisis_gap_term,
    first_sign_wait_steps,
    v313_payoff_gap,
)
from src.model.v313_price_states import (
    N_PRICE_STATES,
    STATE_C,
    STATE_H,
    STATE_L,
    STATE_M,
    classify_margins,
    estimate_price_states,
    stationary_of,
)
from src.simulation.v313_government import (
    choose_regime,
    government_enumeration,
    necessity_boundary_eta,
    regime_metrics,
)
from src.simulation.v313_joint_chain import (
    a_marginal,
    conditional_signed_capacity,
    count_distribution,
    expected_signed_capacity,
    joint_stationary,
    pi_matrix,
    project_sign_probability,
    signed_capacity_vector,
    state_marginal,
)

PARAMS = ModelParams()
COHORT = build_v313_cohort(PARAMS)
C_E = 3700.0
TAX = 1320.0
P_NET = 5546.6
NU = 6500.0

# Synthetic monthly spot-price series that visits all three states in blocks.
# The quotation is VAT-INCLUSIVE (estimate divides by 1.13), so the desired
# operating margins are restored as (margin + c_e + t_e) * 1.13.
_BLOCK = np.array([[-400.0] * 10, [150.0] * 10, [600.0] * 10]).ravel()
_SYNTH_MARGINS = np.tile(_BLOCK, 5)
_SYNTH_MONTHS = pd.date_range("2015-01-31", periods=len(_SYNTH_MARGINS), freq="ME")
_SYNTH_NET = pd.Series(
    (_SYNTH_MARGINS + C_E + TAX) * 1.13, index=_SYNTH_MONTHS, name="diesel_spot"
)


def _annual_matrix(p_c: float = 1.0 / 6.0) -> np.ndarray:
    est = estimate_price_states(C_E, TAX, diesel=_SYNTH_NET)
    return est.annual_transition(p_c)


# ---------------------------------------------------------------------------
# Price-state estimation.
# ---------------------------------------------------------------------------

def test_margin_classification_boundaries():
    margins = np.array([-1.0, 0.0, 299.0, 300.0])
    labels = classify_margins(margins)
    assert labels[0] == STATE_L
    assert labels[1] == STATE_M
    assert labels[2] == STATE_M
    assert labels[3] == STATE_H


def test_price_state_matrices_row_stochastic():
    est = estimate_price_states(C_E, TAX, diesel=_SYNTH_NET)
    assert np.allclose(est.monthly_matrix.sum(axis=1), 1.0)
    assert np.allclose(est.annual_regular.sum(axis=1), 1.0)
    assert np.allclose(est.stationary_regular.sum(), 1.0)
    # All three states appear in the synthetic series.
    assert set(np.unique(est.monthly["state"].values)) == {STATE_L, STATE_M, STATE_H}


def test_annual_transition_structure():
    est = estimate_price_states(C_E, TAX, diesel=_SYNTH_NET)
    T = est.annual_transition(1.0 / 6.0)
    assert T.shape == (N_PRICE_STATES, N_PRICE_STATES)
    assert np.allclose(T.sum(axis=1), 1.0)
    # Crisis row equals the regular stationary law (one-year crisis episode).
    assert np.allclose(T[STATE_C, :3], est.stationary_regular)
    assert T[STATE_C, STATE_C] == 0.0
    # Regular rows: p_c mass moves to C, the rest splits by P_norm.
    assert np.allclose(T[:3, STATE_C], 1.0 / 6.0)


def test_crisis_share_analytic_one_seventh():
    T = _annual_matrix(1.0 / 6.0)
    pi_states = stationary_of(T)
    assert abs(pi_states[STATE_C] - (1.0 / 6.0) / (1.0 + 1.0 / 6.0)) < 1e-10
    assert abs(pi_states[STATE_C] - 1.0 / 7.0) < 1e-10


# ---------------------------------------------------------------------------
# Regimes and payoff gaps.
# ---------------------------------------------------------------------------

def test_budget_capped_fee_identity():
    """sum_i tau_i = B_cap identically over every composition."""
    b_cap = float(COHORT.maintenance_cost_yuan.sum())
    regime = V313Regime("S1", "容量补偿", b_cap, 0.0, True, 300_000.0)
    for state in range(1 << COHORT.n_projects):
        total = sum(
            regime.capacity_fee(COHORT, i, state)
            for i in range(COHORT.n_projects)
            if state & (1 << i)
        )
        expected = b_cap if state != 0 else 0.0
        assert abs(total - expected) < 1e-6 * max(expected, 1.0)


def test_full_signature_fee_equals_maintenance():
    """B_cap = sum F_i makes the full-signature fee exactly F_i for everyone."""
    b_cap = float(COHORT.maintenance_cost_yuan.sum())
    regime = V313Regime("S1", "容量补偿", b_cap, 0.0, True, 300_000.0)
    full = (1 << COHORT.n_projects) - 1
    for i in range(COHORT.n_projects):
        assert abs(regime.capacity_fee(COHORT, i, full) - COHORT.maintenance_cost_yuan[i]) < 1e-6


def test_first_signer_claims_whole_budget():
    b_cap = 12_800_000.0
    regime = V313Regime("S1", "容量补偿", b_cap, 0.0, True, 300_000.0)
    for i in range(COHORT.n_projects):
        assert regime.capacity_fee(COHORT, i, 0) == b_cap


def test_regular_gap_is_fee_minus_maintenance():
    regime = build_v313_regimes(12_800_000.0, 300.0)["S2"]
    env = V313Env(p_net_yuan_per_t=P_NET)
    for state in (0, 5, 255):
        for i in (0, 3, 7):
            gap = v313_payoff_gap(COHORT, regime, env, i, state, STATE_M, TAX, C_E)
            expected = (
                regime.capacity_fee(COHORT, i, state) - COHORT.maintenance_cost_yuan[i]
            )
            assert abs(gap - expected) < 1e-6


def test_crisis_gap_hysteresis_structure():
    """Crisis gap = contract margin minus eta-discounted market margin."""
    regime = build_v313_regimes(12_800_000.0, 300.0)["S12"]
    env = V313Env(p_net_yuan_per_t=P_NET, crisis_premium=0.0, restart_rate=0.3)
    i = 2
    term = crisis_gap_term(COHORT, regime, env, i, TAX, C_E)
    k_i = COHORT.capacity_t_year[i]
    m_signed = P_NET - C_E - TAX + 300.0
    m_unsigned = P_NET - C_E - TAX
    expected = k_i * (m_signed - 0.3 * m_unsigned)
    assert abs(term - expected) < 1e-6
    # eta = 1 and pi_L = 0 collapse the term to s * K_i.
    env_no_hyst = V313Env(p_net_yuan_per_t=P_NET, restart_rate=1.0)
    assert abs(crisis_gap_term(COHORT, regime, env_no_hyst, i, TAX, C_E) - 300.0 * k_i) < 1e-6
    # No subsidy, no premium, eta = 1: the crisis term vanishes entirely.
    regime_s0like = V313Regime("S1x", "无补贴", 12_800_000.0, 0.0, True, 0.0)
    assert abs(crisis_gap_term(COHORT, regime_s0like, env_no_hyst, i, TAX, C_E)) < 1e-9


def test_s0_settlement_uses_market_price():
    """S0 (no contract) settles crisis deliveries at the premium market price."""
    regime_s0 = build_v313_regimes(0.0, 0.0)["S0"]
    regime_s1 = build_v313_regimes(12_800_000.0, 0.0)["S1"]
    env = V313Env(p_net_yuan_per_t=P_NET, crisis_premium=0.2, restart_rate=0.3)
    i = 1
    gap_s0 = v313_payoff_gap(COHORT, regime_s0, env, i, 0, STATE_C, TAX, C_E)
    gap_s1 = v313_payoff_gap(COHORT, regime_s1, env, i, 0, STATE_C, TAX, C_E)
    k_i = COHORT.capacity_t_year[i]
    m_mkt = P_NET * 1.2 - C_E - TAX
    m_contract = P_NET - C_E - TAX
    # From the empty set the S1 first signer claims the whole capped budget;
    # the UNSIGNED counterfactual always sells at the premium market price,
    # so the S1 crisis term is K_i * (m_contract - eta * m_mkt) -- the locked
    # contract price forgoes the crisis premium.
    expected_s0 = -COHORT.maintenance_cost_yuan[i] + k_i * 0.7 * m_mkt
    expected_s1 = (
        12_800_000.0 - COHORT.maintenance_cost_yuan[i] + k_i * (m_contract - 0.3 * m_mkt)
    )
    assert abs(gap_s0 - expected_s0) < 1e-6 * max(abs(expected_s0), 1.0)
    assert abs(gap_s1 - expected_s1) < 1e-6 * max(abs(expected_s1), 1.0)


# ---------------------------------------------------------------------------
# Joint chain.
# ---------------------------------------------------------------------------

def test_chain_rows_stochastic_and_stationary_normalised():
    T = _annual_matrix()
    regime = build_v313_regimes(12_800_000.0, 300.0)["S1"]
    env = V313Env(p_net_yuan_per_t=P_NET)
    pi = joint_stationary(COHORT, regime, env, T, 1e-6, TAX, C_E, steps_per_year=40)
    assert abs(pi.sum() - 1.0) < 1e-9
    assert (pi >= 0.0).all()
    assert pi.shape == (1024,)


def test_beta_zero_gives_uniform_half_fleet():
    """beta = 0 exactly: symmetric Fermi chain, uniform law, E[K] = K_total / 2."""
    T = _annual_matrix()
    regime = build_v313_regimes(12_800_000.0, 300.0)["S1"]
    env = V313Env(p_net_yuan_per_t=P_NET)
    pi = joint_stationary(COHORT, regime, env, T, 0.0, TAX, C_E, steps_per_year=40)
    assert abs(expected_signed_capacity(pi, COHORT) - COHORT.total_capacity / 2.0) < 1e-3


def test_crisis_state_pulls_capacity_up_at_strong_selection():
    """Crisis gaps dominate maintenance costs, so E[K|C] >= E[K] at beta = 1e-5."""
    T = _annual_matrix()
    regime = build_v313_regimes(12_800_000.0, 300.0)["S1"]
    env = V313Env(p_net_yuan_per_t=P_NET, restart_rate=0.3)
    pi = joint_stationary(COHORT, regime, env, T, 1e-5, TAX, C_E, steps_per_year=40)
    crisis_cap = conditional_signed_capacity(pi, COHORT, STATE_C)
    mean_cap = expected_signed_capacity(pi, COHORT)
    assert crisis_cap >= mean_cap - 1e-3


def test_no_hysteresis_control_makes_states_equivalent():
    """eta = 1, s = 0, pi_L = 0 -> crisis gap equals the regular gap (S1)."""
    T = _annual_matrix()
    b_cap = float(COHORT.maintenance_cost_yuan.sum())
    regime = V313Regime("S1", "容量补偿", b_cap, 0.0, True, 300_000.0)
    env = V313Env(p_net_yuan_per_t=P_NET, restart_rate=1.0)
    pi = joint_stationary(COHORT, regime, env, T, 1e-6, TAX, C_E, steps_per_year=40)
    # The (A, S) law factorises: P(A | C) equals the regular-state average.
    crisis_col = pi_matrix(pi)[:, STATE_C]
    mean_crisis = crisis_col @ signed_capacity_vector(COHORT) / crisis_col.sum()
    mean_all = expected_signed_capacity(pi, COHORT)
    assert abs(mean_crisis - mean_all) < 1e-3 * max(mean_all, 1.0)


def test_subsidy_monotonicity_at_strong_selection():
    """Raising s lifts the stationary signed capacity (FOSD proxy at beta = 1e-5)."""
    T = _annual_matrix()
    env = V313Env(p_net_yuan_per_t=P_NET, restart_rate=0.3)
    caps = []
    for s_rate in (0.0, 660.0):
        regime = build_v313_regimes(12_800_000.0, s_rate)["S2"]
        pi = joint_stationary(COHORT, regime, env, T, 1e-5, TAX, C_E, steps_per_year=40)
        caps.append(expected_signed_capacity(pi, COHORT))
    assert caps[1] >= caps[0] - 1e-3


def test_count_distribution_valid():
    T = _annual_matrix()
    regime = build_v313_regimes(12_800_000.0, 300.0)["S1"]
    env = V313Env(p_net_yuan_per_t=P_NET)
    pi = joint_stationary(COHORT, regime, env, T, 1e-6, TAX, C_E, steps_per_year=40)
    dist = count_distribution(pi, COHORT)
    assert abs(dist.sum() - 1.0) < 1e-9
    assert (dist >= 0.0).all()
    probs = project_sign_probability(pi, COHORT)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    # Aggregate consistency: E[count] equals the mean of the count distribution.
    n_grid = np.arange(COHORT.n_projects + 1)
    assert abs(float(n_grid @ dist) - float(probs.sum())) < 1e-6


# ---------------------------------------------------------------------------
# Government layer.
# ---------------------------------------------------------------------------

def test_regime_metrics_welfare_accounts():
    T = _annual_matrix()
    regimes = build_v313_regimes(12_800_000.0, 300.0)
    env = V313Env(p_net_yuan_per_t=P_NET, restart_rate=0.3)
    row = regime_metrics(
        COHORT, PARAMS, regimes["S1"], env, T, 1e-6, TAX, C_E, NU
    )
    # Budget identity: the S1 fiscal outlay is B_cap + admin.
    assert abs(row["fiscal_outlay_yuan_per_year"] - (12_800_000.0 + 300_000.0)) < 1e-6
    # No forgone tax at the statutory baseline.
    assert row["tax_revenue_forgone_yuan_per_year"] == 0.0
    # Crisis output = eta*K_total + (1-eta)*E[K|C].
    q_expected = 0.3 * COHORT.total_capacity + 0.7 * row["crisis_year_signed_capacity_t_year"]
    assert abs(row["crisis_year_output_t"] - q_expected) < 1e-3
    # Welfare equals the account sum.
    recomputed = (
        row["substitution_value_yuan_per_year"]
        - row["resource_cost_yuan_per_year"]
        - row["crisis_emissions_yuan_per_year"]
        - row["maintenance_env_yuan_per_year"]
        - row["funding_deadweight_yuan_per_year"]
    )
    assert abs(row["net_welfare_yuan_per_year"] - recomputed) < 1e-3


def test_capacity_fee_beats_no_policy_when_hysteresis_real():
    """With restart friction, S1 delivers more mobilisable capacity than S0."""
    T = _annual_matrix()
    regimes = build_v313_regimes(12_800_000.0, 300.0)
    env = V313Env(p_net_yuan_per_t=P_NET, restart_rate=0.3)
    metrics = government_enumeration(
        COHORT, PARAMS, regimes, env, T, [1e-6], TAX, C_E, NU
    )
    s1 = metrics[metrics["regime"] == "S1"].iloc[0]
    s0 = metrics[metrics["regime"] == "S0"].iloc[0]
    assert s1["mean_signed_capacity_t_year"] > s0["mean_signed_capacity_t_year"]


def test_necessity_boundary_crosses_zero():
    """The S1-minus-S0 welfare gap decreases in eta and crosses zero (prop. 3)."""
    regimes = build_v313_regimes(12_800_000.0, 300.0)
    env = V313Env(p_net_yuan_per_t=P_NET)
    scan = necessity_boundary_eta(
        COHORT, PARAMS, regimes, env, lambda p_c: _annual_matrix(p_c),
        1e-6, TAX, C_E, NU, [0.0, 0.3, 0.6, 1.0],
    )
    gaps = scan["welfare_gap_S1_minus_S0_yuan"].values
    # Strictly decreasing in eta (the (1-eta) structure).
    assert np.all(np.diff(gaps) < 0.0)
    # Sign change: positive at eta = 0, negative at eta = 1.
    assert gaps[0] > 0.0 > gaps[-1]


def test_choose_regime_can_return_s0():
    """With a huge fiscal shadow or tiny value anchor, S0 must stay winnable."""
    T = _annual_matrix()
    regimes = build_v313_regimes(12_800_000.0, 300.0)
    env = V313Env(p_net_yuan_per_t=P_NET, restart_rate=0.99)  # no hysteresis
    metrics = government_enumeration(
        COHORT, PARAMS, regimes, env, T, [1e-6], TAX, C_E, 4000.0
    )
    best = choose_regime(metrics, 1e-6)
    assert best["regime"] == "S0"


def test_first_sign_wait_finite_and_ordered():
    """Geometric first-sign wait: finite under S1, shorter than under S0."""
    T = _annual_matrix()
    regimes = build_v313_regimes(12_800_000.0, 300.0)
    env = V313Env(p_net_yuan_per_t=P_NET)
    state_marg = stationary_of(T)
    wait_s1 = first_sign_wait_steps(COHORT, regimes["S1"], env, state_marg, 1e-6, TAX, C_E)
    wait_s0 = first_sign_wait_steps(COHORT, regimes["S0"], env, state_marg, 1e-6, TAX, C_E)
    assert np.isfinite(wait_s1) and wait_s1 > 0.0
    assert wait_s1 < wait_s0
