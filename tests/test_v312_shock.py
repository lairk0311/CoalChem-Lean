"""V3.12 unit tests: shock process, joint chain, degeneracy to V3.11, government."""
from __future__ import annotations

import numpy as np
import pytest

from src.model.parameters import ModelParams, build_policies
from src.model.v311_payoff import build_cohort, identity_payoff_gap
from src.model.v312_shock import (
    N_SHOCKS,
    SHOCK_LARGE,
    SHOCK_NONE,
    SHOCK_SMALL,
    ShockConfig,
    call_quantity_shock,
    identity_payoff_gap_mixture,
    identity_payoff_gap_shock,
)
from src.simulation.v311_identity_chain import stationary_identity
from src.simulation.v312_government import (
    build_v312_matched_policies,
    choose_regime,
    government_enumeration_joint,
)
from src.simulation.v312_joint_chain import (
    conditional_delivery,
    joint_stationary,
    mixture_stationary,
    shock_marginal,
)


@pytest.fixture
def params() -> ModelParams:
    return ModelParams()


@pytest.fixture
def cohort(params: ModelParams):
    return build_cohort(params)


def _degCfg() -> ShockConfig:
    """V3.11-degenerate shock configuration."""
    return ShockConfig(
        p_none=0.88,
        p_small=0.12,
        p_large=0.0,
        small_demand_gap=40_000.0,
        crisis_premium=0.0,
        basket_price_yuan_per_t=4_200.0,
        variable_cost_yuan_per_t=3_700.0,
    )


def _mainCfg() -> ShockConfig:
    """V3.12 main baseline: every year has a call (80% small, 20% large)."""
    return ShockConfig(
        p_none=0.0,
        p_small=0.8,
        p_large=0.2,
        small_demand_gap=0.692 * 57_800.0,
        crisis_premium=0.0,
        basket_price_yuan_per_t=6332.41,
        variable_cost_yuan_per_t=3700.0,
    )


# ---------------------------------------------------------------------------
# Degeneracy to V3.11 (the cross-version correctness anchor).
# ---------------------------------------------------------------------------

def test_mixture_gap_equals_v311_formula(params, cohort):
    cfg = _degCfg()
    for policy_id in ("S0", "S1", "S2", "S12"):
        policy = build_policies(params)[policy_id]
        for state in (0, 3, 255):
            for i in range(cohort.n_projects):
                v311 = identity_payoff_gap(cohort, params, policy, i, state, excise_tax=100.0)
                v312 = identity_payoff_gap_mixture(
                    cohort, params, policy, i, state, cfg, excise_tax=100.0
                )
                assert v312 == pytest.approx(v311, abs=1e-6), (policy_id, state, i)


def test_mixture_stationary_matches_v311_all_regimes(params, cohort):
    cfg = _degCfg()
    beta = 1e-6
    for policy_id in ("S0", "S1", "S2", "S12"):
        policy = build_policies(params)[policy_id]
        pi_v311 = stationary_identity(cohort, params, policy, beta, excise_tax=100.0)
        pi_v312 = mixture_stationary(cohort, params, policy, cfg, beta, excise_tax=100.0)
        assert np.max(np.abs(pi_v311 - pi_v312)) < 1e-8, policy_id


# ---------------------------------------------------------------------------
# Shock-conditional payoffs.
# ---------------------------------------------------------------------------

def test_call_quantity_by_shock(cohort, params):
    cfg = _mainCfg()
    state = 0b00001111  # first four projects signed
    for i in range(cohort.n_projects):
        assert call_quantity_shock(cohort, i, state, SHOCK_NONE, cfg) == 0.0
        if not state & (1 << i):
            continue  # unsigned projects carry a COUNTERFACTUAL quantity (V3.11 convention)
        q_large = call_quantity_shock(cohort, i, state, SHOCK_LARGE, cfg)
        q_small = call_quantity_shock(cohort, i, state, SHOCK_SMALL, cfg)
        assert q_large == pytest.approx(cohort.emergency_quantity[i])
        assert q_small <= q_large + 1e-9  # sharing can only cut, never raise


def test_premium_only_affects_large_state(cohort, params):
    policy = build_policies(params)["S2"]
    base = ShockConfig(
        p_none=0.0, p_small=0.8, p_large=0.2, small_demand_gap=40_000.0,
        crisis_premium=0.0, basket_price_yuan_per_t=6332.41, variable_cost_yuan_per_t=3700.0,
    )
    prem = ShockConfig(
        p_none=0.0, p_small=0.8, p_large=0.2, small_demand_gap=40_000.0,
        crisis_premium=0.10, basket_price_yuan_per_t=6332.41, variable_cost_yuan_per_t=3700.0,
    )
    for shock in (SHOCK_NONE, SHOCK_SMALL):
        g0 = identity_payoff_gap_shock(cohort, params, policy, 0, 1, shock, base, excise_tax=100.0)
        g1 = identity_payoff_gap_shock(cohort, params, policy, 0, 1, shock, prem, excise_tax=100.0)
        assert g1 == pytest.approx(g0, abs=1e-9)
    g0 = identity_payoff_gap_shock(cohort, params, policy, 0, 1, SHOCK_LARGE, base, excise_tax=100.0)
    g1 = identity_payoff_gap_shock(cohort, params, policy, 0, 1, SHOCK_LARGE, prem, excise_tax=100.0)
    extra = 0.10 * 6332.41 * call_quantity_shock(cohort, 0, 1, SHOCK_LARGE, base)
    assert g1 - g0 == pytest.approx(extra, rel=1e-9)


def test_payoff_gap_hand_check(cohort, params):
    """One hand-computed gap under the main configuration (project 0 = Ningmei)."""
    cfg = _mainCfg()
    policy = build_policies(params)["S1"]  # tau > 0, s = 0
    tau = params.capacity_payment_yuan_per_tonne_day_year
    t_e = 1320.0
    state = 1  # only project 0 signed
    margin = 6332.41 - 3700.0 - t_e
    expected = (
        -cohort.maintenance_cost_yuan[0]
        + tau * cohort.capacity_t_day[0]
        + call_quantity_shock(cohort, 0, state, SHOCK_LARGE, cfg) * margin
    )
    got = identity_payoff_gap_shock(
        cohort, params, policy, 0, state, SHOCK_LARGE, cfg, excise_tax=t_e
    )
    assert got == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# Joint chain.
# ---------------------------------------------------------------------------

def test_joint_stationary_valid(cohort, params):
    import scipy.sparse as sp

    cfg = _mainCfg()
    policy = build_policies(params)["S2"]
    beta = 1e-6
    pi = joint_stationary(cohort, params, policy, cfg, beta, excise_tax=1320.0)
    size = (1 << cohort.n_projects) * N_SHOCKS
    assert pi.shape == (size,)
    assert pi.min() >= 0.0
    assert pi.sum() == pytest.approx(1.0, abs=1e-8)
    # residual of pi P = pi
    from src.simulation.v312_joint_chain import joint_transition_matrix

    P = joint_transition_matrix(cohort, params, policy, cfg, beta, excise_tax=1320.0)
    resid = np.abs(pi @ P.toarray() - pi).max()
    assert resid < 1e-8, resid


def test_shock_marginal_matches_config(cohort, params):
    cfg = _mainCfg()
    policy = build_policies(params)["S2"]
    pi = joint_stationary(cohort, params, policy, cfg, 1e-6, excise_tax=1320.0)
    marginal = shock_marginal(pi)
    target = cfg.stationary_marginal()
    assert np.max(np.abs(marginal - target)) < 1e-6, (marginal, target)


def test_delivery_conditions(cohort, params):
    # A configuration where "no-shock years" exist: NONE delivers zero tonnes.
    cfg = ShockConfig(
        p_none=0.3, p_small=0.5, p_large=0.2, small_demand_gap=40_000.0,
        crisis_premium=0.0, basket_price_yuan_per_t=6332.41, variable_cost_yuan_per_t=3700.0,
    )
    policy = build_policies(params)["S2"]
    pi = joint_stationary(cohort, params, policy, cfg, 1e-6, excise_tax=1320.0)
    d_none = conditional_delivery(pi, cohort, cfg, SHOCK_NONE)
    d_small = conditional_delivery(pi, cohort, cfg, SHOCK_SMALL)
    d_large = conditional_delivery(pi, cohort, cfg, SHOCK_LARGE)
    assert d_none == pytest.approx(0.0, abs=1e-9)
    assert d_large >= d_small  # full mobilisation beats the shared small target

    # Main baseline: p_none = 0 -> the NONE shock column has zero stationary mass.
    cfg_main = _mainCfg()
    pi_main = joint_stationary(
        cohort, params, build_policies(params)["S2"], cfg_main, 1e-6, excise_tax=1320.0
    )
    assert shock_marginal(pi_main)[SHOCK_NONE] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Government layer.
# ---------------------------------------------------------------------------

def test_matched_policies_equal_support(cohort, params):
    cfg = _mainCfg()
    matched = build_v312_matched_policies(params, cohort, cfg)
    support = params.reference_annual_support_yuan_per_project
    mean_cap = float(cohort.capacity_t_day.mean())
    # S1m: tau * K_bar = support
    assert matched["S1m"].capacity_payment_rate * mean_cap == pytest.approx(support, rel=1e-9)
    # S2m: s * E[design tonnes per project] = support
    from src.simulation.v312_government import expected_design_tonnes_per_project

    s_rate = matched["S2m"].output_subsidy_rate
    assert s_rate * expected_design_tonnes_per_project(cohort, cfg) == pytest.approx(
        support, rel=1e-9
    )


def test_government_enumeration_and_s0_possible(cohort, params):
    cfg = _mainCfg()
    low_value = ModelParams(shortage_loss_linear_yuan_per_tonne=100.0, fiscal_shadow_cost=0.6)
    metrics = government_enumeration_joint(
        cohort, low_value, cfg, betas=[1e-6], excise_tax=1320.0
    )
    assert len(metrics) > 4
    best = choose_regime(metrics, beta=1e-6)
    # with a tiny shortage loss and heavy funding deadweight the status quo wins
    assert best["policy"] == "S0"


def test_tax_forgone_account(cohort, params):
    cfg = _mainCfg()
    policy = build_policies(params)["S2"]
    metrics_taxfree = government_enumeration_joint(
        cohort, params, cfg, betas=[1e-6], excise_tax=0.0, tax_reference=1320.0,
        include_s12_grid=False, include_matched=False,
    )
    row = metrics_taxfree[metrics_taxfree["policy"] == "S2"].iloc[0]
    delivery = row["expected_incremental_t_per_year"]
    assert row["tax_revenue_forgone_yuan_per_year"] == pytest.approx(1320.0 * delivery, rel=1e-9)
