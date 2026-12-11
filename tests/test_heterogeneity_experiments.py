from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit, logit

from src.model.parameters import ModelParams, build_matched_policies
from src.model.two_type import make_types, simulate_types, state_accounts
from src.simulation.heterogeneity_experiments import (
    _path_summary, cost_only_limit, dispatch_experiment, integer_delivery_check,
)


@pytest.mark.parametrize("pid", ["S1", "S2", "S12"])
def test_reachable_cost_sorting_limit_either_side_of_neutral_high_type(pid):
    params = ModelParams()
    policy = build_matched_policies(params)[pid]
    critical = 21_800 / 1_600_000
    for h, shortage in ((critical - .00001, 0.), (critical, 8_210.), (critical + .00001, 11_100.)):
        groups = make_types(params, h)
        low, high = cost_only_limit(params, policy, groups)
        assert low == 1.
        if h == critical:
            assert high == params.initial_retention_share
        state = state_accounts(params, policy, groups, (low, high), "proportional")
        assert state["shortage"] == pytest.approx(shortage, abs=1e-7)
        if high > 0:
            assert state["payoff_gap_high"] == pytest.approx(0., abs=1e-8)
        else:
            assert state["payoff_gap_high"] < 0.


def test_five_percent_matches_independent_unsaturated_logistic_paths_and_reachable_limit():
    params = replace(ModelParams(), n_time_points=121, max_step_years=.25)
    policy = build_matched_policies(params)["S2"]
    groups = make_types(params, .05)
    path = simulate_types(params, policy, groups, "proportional")
    assert path.aggregate_capacity.max() < 40_000
    time = path.time_years.to_numpy()
    for label, gap in [("low", 101_800.), ("high", -58_200.)]:
        exact = expit(logit(.1) + params.kappa_per_yuan * gap * time)
        np.testing.assert_allclose(path["retention_" + label], exact, atol=1e-12)
    assert cost_only_limit(params, policy, groups) == (1., 0.)


def test_near_critical_thirty_year_shortage_and_long_run_shortage_differ():
    params = replace(ModelParams(), n_time_points=31, max_step_years=.25)
    policy = build_matched_policies(params)["S2"]
    groups = make_types(params, .013615)
    low, high = cost_only_limit(params, policy, groups)
    assert state_accounts(params, policy, groups, (low, high), "proportional")["shortage"] == pytest.approx(0.)
    last = simulate_types(params, policy, groups, "proportional").iloc[-1]
    assert last.shortage > 8_000.


def test_dispatch_comparison_pairs_policy_prices_and_separates_composition_from_dispatch():
    params = replace(ModelParams(), n_time_points=301, max_step_years=.25)
    summary, paths, snapshots = dispatch_experiment(params, build_matched_policies(params))
    assert len(summary) == 8
    snapshot = snapshots.set_index(["policy_id", "rule"])
    for pid in ["S0", "S1", "S2", "S12"]:
        pro = snapshot.loc[(pid, "proportional")]
        merit = snapshot.loc[(pid, "merit")]
        assert pro.aggregate_supply == merit.aggregate_supply == 40_000.
        assert [pro.delivery_low, pro.delivery_high] == pytest.approx([20_000., 20_000.])
        assert [merit.delivery_low, merit.delivery_high] == pytest.approx([16_880., 23_120.])
        assert pro.gross_support_outlay == merit.gross_support_outlay
        assert pro.net_fiscal_requirement == merit.net_fiscal_requirement
        assert pro.expected_production_cost - merit.expected_production_cost == pytest.approx(7_488.)
        assert merit.annual_welfare - pro.annual_welfare == pytest.approx(7_488.)
    for _, block in paths.groupby(["policy_id", "rule"]):
        assert len(block) == 121
        assert [block.time_years.min(), block.time_years.max()] == [0., 30.]
    paired = summary[summary.policy_id == "S2"].set_index("rule")
    assert paired.path_certified_feasible.all()
    assert paired.terminal_supply.eq(40_000.).all()
    assert paired.loc["merit", "terminal_delivery_high"] > paired.loc["proportional", "terminal_delivery_high"] + 7_000.
    assert paired.loc["merit", "discounted_welfare_yuan"] > paired.loc["proportional", "discounted_welfare_yuan"]
    baseline = summary[summary.policy_id == "S0"]
    assert baseline.welfare_gain_vs_S0_yuan.eq(0.).all()


def test_conservative_path_bound_distinguishes_grid_violation_from_uncertain_peak():
    params = replace(ModelParams(), horizon_years=1., n_time_points=3)
    policy = build_matched_policies(params)["S1"]
    groups = make_types(params, .05)
    path = simulate_types(params, policy, groups, "proportional")
    result = _path_summary(params, policy, groups, path)
    observed = result["peak_gross_outlay_on_grid"]
    upper = result["peak_gross_outlay_upper_bound"]
    assert observed < upper
    for cap, expected in [(observed - 1., "violated_on_grid"), ((observed + upper) / 2., "unresolved_between_samples"),
                          (upper + 1., "certified_feasible")]:
        capped = _path_summary(replace(params, annual_fiscal_budget_yuan=cap), policy, groups, path)
        assert capped["budget_status"] == expected
        assert capped["path_certified_feasible"] == (expected == "certified_feasible")


def test_finite_physical_delivery_requires_six_of_eight_projects():
    table = integer_delivery_check(ModelParams())
    size = table.retained_low + table.retained_high
    assert len(table.drop_duplicates(["retained_low", "retained_high"])) == 25
    assert table.loc[size == 5, "supply_tonnes"].eq(36_125.).all()
    assert table.meets_gap.eq(size >= 6).all()
