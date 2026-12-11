from dataclasses import replace

import pytest

from src.model.enterprise_payoffs import payoff_difference
from src.model.government_welfare import fiscal_components, welfare_components
from src.model.parameters import ModelParams, build_matched_policies, build_policies, policy_design_diagnostics


def test_matched_contracts_buy_the_same_reference_incentive():
    p = ModelParams()
    matched = build_matched_policies(p)
    legacy = build_policies(p)
    assert legacy["S12"].output_subsidy_rate == 2_000
    assert legacy["S12"].capacity_payment_rate == 15_000
    assert matched["S12"].capacity_payment_rate == 7_500
    assert matched["S12"].output_subsidy_rate == pytest.approx(735.2941176471)
    for name in ("S1", "S2", "S12"):
        design = policy_design_diagnostics(p, matched[name])
        assert design["reference_expected_support"] == pytest.approx(1_275_000)
        assert design["reference_funding_gap"] == pytest.approx(1_253_200)
        assert design["break_even_capacity_rate"] == pytest.approx(1_253_200 / 85)
        assert design["break_even_output_rate"] == pytest.approx(1_253_200 / 867)
        assert design["resource_break_even_shortage_loss_yuan_per_tonne"] == pytest.approx(5_668.51211)
        assert design["reference_payoff_difference"] == pytest.approx(21_800)
        assert payoff_difference(0.1, p, matched[name]) == pytest.approx(21_800)
    assert payoff_difference(1, p, matched["S2"]) < payoff_difference(1, p, matched["S1"])


def test_matched_rates_stay_posted_when_the_call_scenario_changes():
    p = ModelParams()
    stress = replace(p, annual_call_probability=0.0, demand_gap_tonnes_per_event=0.0,
                     availability_rate=0.5)
    matched = build_matched_policies(stress)
    assert matched == build_matched_policies(p)
    assert payoff_difference(0.1, stress, matched["S2"]) == payoff_difference(0.1, stress, matched["S0"])
    assert policy_design_diagnostics(stress, matched["S2"])["resource_break_even_shortage_loss_yuan_per_tonne"] is None


def test_status_quo_tax_credit_is_incremental_and_excess_financing_cost_only():
    p = ModelParams()
    policy = build_matched_policies(p)["S0"]
    default = welfare_components(0.1, p, policy)
    assert default["gross_support_outlay"] == 0
    assert default["gross_excise_revenue"] == pytest.approx(69_360)
    assert default["displaced_excise_revenue"] == 0
    assert default["incremental_excise_revenue"] == pytest.approx(69_360)
    assert default["net_fiscal_requirement"] == pytest.approx(-69_360)
    assert default["fiscal_shadow_cost"] == pytest.approx(-13_872)
    displaced = replace(p, displaced_excise_revenue_yuan_per_tonne=100.0)
    adjusted = welfare_components(0.1, displaced, policy)
    assert adjusted["net_fiscal_requirement"] == 0
    assert adjusted["annual_welfare"] == pytest.approx(default["annual_welfare"] - 13_872)
    assert payoff_difference(0.1, p, policy) == payoff_difference(0.1, displaced, policy)


def test_constraints_use_gross_outlays_and_total_damage():
    p = ModelParams()
    policy = build_matched_policies(p)["S1"]
    fiscal = fiscal_components(0.5, p, policy)
    damage = welfare_components(0.5, p, policy)["total_environmental_damage"]
    # The budget exactly covers net financing but falls short of the required cash outlay.
    binding = replace(p, annual_fiscal_budget_yuan=fiscal["net_fiscal_requirement"],
                      annual_environmental_damage_cap_yuan=damage)
    accounts = welfare_components(0.5, binding, policy)
    assert accounts["gross_budget_headroom"] < 0
    assert not accounts["budget_feasible"]
    assert accounts["environment_feasible"]
    assert not accounts["feasible"]
    env_only = replace(p, annual_fiscal_budget_yuan=fiscal["gross_support_outlay"],
                       annual_environmental_damage_cap_yuan=damage-1)
    accounts = welfare_components(0.5, env_only, policy)
    assert accounts["budget_feasible"]
    assert accounts["environment_headroom"] == -1
    assert not accounts["feasible"]


def test_social_input_cost_changes_welfare_without_altering_private_returns():
    p = ModelParams()
    policy = build_matched_policies(p)["S1"]
    revised = replace(p, real_emergency_cost_yuan_per_tonne=p.emergency_variable_cost_yuan_per_tonne + 100)
    baseline = welfare_components(0.5, p, policy)
    social = welfare_components(0.5, revised, policy)
    expected_quantity = p.annual_call_probability * baseline["aggregate_emergency_supply"]
    assert social["annual_welfare"] == pytest.approx(baseline["annual_welfare"] - 100 * expected_quantity)
    assert payoff_difference(0.5, p, policy) == payoff_difference(0.5, revised, policy)
