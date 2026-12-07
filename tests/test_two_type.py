from dataclasses import replace

import numpy as np
import pytest
from scipy.special import logit
from scipy.integrate import trapezoid

from src.model.parameters import ModelParams, build_matched_policies
from src.model.government_welfare import welfare_components
from src.model.two_type import make_types, simulate_types, state_accounts
from src.simulation.solve_ode import integrate_discounted_welfare, simulate_policy


@pytest.mark.parametrize("policy_id", ["S0", "S1", "S2", "S12"])
def test_homogeneous_reduction_reproduces_v31_path_and_welfare(policy_id):
    params = replace(ModelParams(), n_time_points=151)
    policy = build_matched_policies(params)[policy_id]
    single = simulate_policy(params, policy)
    two = simulate_types(params, policy, make_types(params), "proportional")
    np.testing.assert_allclose(two["retention_low"], single["x"], atol=3e-7, rtol=0.0)
    np.testing.assert_array_equal(two["retention_low"], two["retention_high"])
    discounted = trapezoid(two["annual_welfare"] * np.exp(-params.discount_rate_per_year * two["time_years"]),
                           two["time_years"])
    assert discounted == pytest.approx(integrate_discounted_welfare(single, params, policy), rel=3e-7)
    # Independently compare the full V3.1 annual ledger at the same share.
    state = state_accounts(params, policy, make_types(params), (0.8, 0.8), "merit")
    for key, value in welfare_components(0.8, params, policy).items():
        if value is not None:
            assert state[key] == pytest.approx(value)


@pytest.mark.parametrize("spread, expected_low", [(0, 20_000), (100, 28_900), (-100, 11_100)])
def test_merit_dispatch_orders_by_delivery_cost_and_ties_proportionally(spread, expected_low):
    params = ModelParams()
    policy = build_matched_policies(params)["S2"]
    groups = make_types(params, h=0.05, variable_cost_spread=spread)
    merit = state_accounts(params, policy, groups, (1., 1.), "merit")
    proportional = state_accounts(params, policy, groups, (1., 1.), "proportional")
    assert merit["delivery_low"] == expected_low
    assert merit["delivery_low"] + merit["delivery_high"] == 40_000
    assert merit["aggregate_supply"] == proportional["aggregate_supply"]
    assert merit["gross_support_outlay"] == proportional["gross_support_outlay"]
    assert merit["expected_production_cost"] == pytest.approx(
        params.annual_call_probability * (expected_low * groups[0].social_variable_cost +
                                          (40_000 - expected_low) * groups[1].social_variable_cost))
    saving = proportional["expected_production_cost"] - merit["expected_production_cost"]
    assert saving == pytest.approx(0 if spread == 0 else 213_600)
    assert merit["annual_welfare"] - proportional["annual_welfare"] == pytest.approx(saving)


def test_shares_and_rare_entrant_payoffs_are_distinct_at_absorbing_faces():
    params = replace(ModelParams(), demand_gap_tonnes_per_event=20_000., n_time_points=3, horizon_years=1)
    policy = build_matched_policies(params)["S1"]
    groups = make_types(params, variable_cost_spread=100)
    senior = state_accounts(params, policy, groups, (0., 1.), "merit")
    junior = state_accounts(params, policy, groups, (1., 0.), "merit")
    assert senior["call_low"] == 7225 and senior["delivery_low"] == 0
    assert junior["call_high"] == 0 and junior["delivery_high"] == 0
    for initial in [(0., 1.), (1., 0.)]:
        path = simulate_types(params, policy, groups, "merit", initial=initial)
        assert path["retention_low"].eq(initial[0]).all()
        assert path["retention_high"].eq(initial[1]).all()


def test_cost_only_sorting_follows_log_odds_difference_even_while_rationed():
    params = replace(ModelParams(), horizon_years=1, n_time_points=17)
    policy = build_matched_policies(params)["S12"]
    groups = make_types(params, h=0.05)
    path = simulate_types(params, policy, groups, "proportional", initial=(0.85, 0.85))
    assert path["aggregate_capacity"].iloc[0] > params.demand_gap_tonnes_per_event
    expected_slope = params.kappa_per_yuan * (groups[1].readiness_cost - groups[0].readiness_cost)
    np.testing.assert_allclose(logit(path["retention_low"]) - logit(path["retention_high"]),
                               expected_slope * path["time_years"], atol=1e-10)
    np.testing.assert_allclose(path["delivery_low"] + path["delivery_high"], path["aggregate_supply"])


@pytest.mark.parametrize("overrides", [{"demand_gap_tonnes_per_event": 0.}, {"availability_rate": 0.}])
def test_zero_supply_or_demand_has_no_event_cashflow(overrides):
    params = replace(ModelParams(), **overrides)
    groups = make_types(params, variable_cost_spread=100)
    for rule in ("merit", "proportional"):
        state = state_accounts(params, build_matched_policies(params)["S12"], groups, (0.8, 0.9), rule)
        for key in ("call_low", "call_high", "aggregate_supply", "expected_production_cost", "output_subsidy_outlay"):
            assert state[key] == 0


def test_private_readiness_spread_preserves_mean_and_stays_out_of_real_maintenance_ledger():
    params = replace(ModelParams(), real_emergency_cost_yuan_per_tonne=4_000.)
    policy = build_matched_policies(params)["S1"]
    groups = make_types(params, h=0.05, variable_cost_spread=100)
    assert [group.readiness_cost for group in groups] == [1_520_000, 1_680_000]
    assert sum(group.count * group.readiness_cost for group in groups) / 8 == 1_600_000
    assert [group.social_variable_cost for group in groups] == [3_900., 4_100.]
    assert [group.private_variable_cost for group in groups] == [3_600., 3_800.]
    fixed_ledger = state_accounts(params, policy, groups, (1., 0.), "merit")
    assert fixed_ledger["real_maintenance_cost"] == 4 * params.real_maintenance_cost_yuan_per_project_year
    assert fixed_ledger["expected_production_cost"] == pytest.approx(0.12 * 28_900 * 3_900)
    assert fixed_ledger["payoff_gap_low"] == pytest.approx(
        1_275_000 - 1_520_000 + 0.12 * 7_225 * (4_200 - 100 - 3_600))
