from dataclasses import replace

import pytest

from run_all import evaluate_design
from src.model.parameters import ModelParams, build_matched_policies


def test_main_summary_keeps_absorbing_origin_and_matches_baseline_welfare():
    params = replace(ModelParams(), initial_retention_share=0.0, horizon_years=0.2, n_time_points=5)
    _, summary, _, _ = evaluate_design(params, build_matched_policies(params))
    results = summary.set_index("policy_id")
    assert (results["long_run_retention_share"] == 0).all()
    assert (results["terminal_retention_share"] == 0).all()
    assert results.loc["S0", "discounted_welfare_gain_vs_S0_yuan"] == pytest.approx(0.0)
    assert results.loc["S0", "preferred_among_feasible"]


def test_choice_respects_path_caps_even_when_every_regime_is_infeasible():
    params = replace(ModelParams(), annual_fiscal_budget_yuan=0.0, horizon_years=1.0,
                     n_time_points=11, annual_environmental_damage_cap_yuan=0.0)
    _, summary, _, _ = evaluate_design(params, build_matched_policies(params))
    results = summary.set_index("policy_id")
    assert results.loc["S0", "budget_feasible_on_path"]
    assert not results.loc["S0", "environment_feasible_on_path"]
    assert results.loc["S0", "first_environment_breach_year_on_output_grid"] == 0
    assert not results.loc["S1", "budget_feasible_on_path"]
    assert not results["preferred_among_feasible"].any()
