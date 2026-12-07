from dataclasses import replace

import pytest

from src.dynamics.equilibrium import find_equilibria, long_run_from_initial
from src.model.parameters import ModelParams, PolicySpec, build_policies
from src.simulation.sensitivity import capacity_payment_sensitivity, output_subsidy_sensitivity


@pytest.mark.parametrize("boundary", [0.0, 1.0])
def test_absorbing_initial_share_for_every_policy(boundary):
    params = replace(ModelParams(), initial_retention_share=boundary)
    for policy in build_policies(params).values():
        assert long_run_from_initial(params, policy) == boundary


@pytest.mark.parametrize("flat", [
    {"annual_call_probability": 0.0},
    {"emergency_sale_price_yuan_per_tonne": 3800.0},
    {"demand_gap_tonnes_per_event": 0.0},
    {"availability_rate": 0.0},
])
def test_zero_fixed_gap_and_zero_event_income_make_every_share_stationary(flat):
    params = replace(ModelParams(), fixed_maintenance_cost_yuan_per_project_year=0.0, **flat)
    policy = PolicySpec("S0", "No support")
    points = find_equilibria(params, policy)
    assert [(e.kind, e.interval_start, e.interval_end) for e in points] == [("continuum", 0.0, 1.0)]
    assert long_run_from_initial(params, policy, x0=0.91) == 0.91


def test_neutral_plateau_is_reached_at_its_near_edge():
    params = ModelParams()
    low_income = (params.annual_call_probability * params.emergency_unit_margin_yuan_per_tonne
                  * params.emergency_quantity_tonnes_per_event)
    params = replace(params, fixed_maintenance_cost_yuan_per_project_year=low_income,
                     initial_retention_share=0.9)
    policy = PolicySpec("S0", "No support")
    xc = params.saturation_threshold
    assert long_run_from_initial(params, policy) == xc
    assert long_run_from_initial(params, policy, x0=0.4) == 0.4
    for sweep in (capacity_payment_sensitivity, output_subsidy_sensitivity):
        row = sweep(params, policy, values=[0.0]).iloc[0]
        assert row["long_run_retention_share"] == xc


def test_unstable_interior_point_separates_the_two_basins():
    params = replace(ModelParams(), normal_payoff_M_yuan_per_year=2_350_000.0,
                     emergency_sale_price_yuan_per_tonne=2_800.0)
    policy = PolicySpec("S0", "No support")
    middle = next(eq for eq in find_equilibria(params, policy) if eq.kind == "interior")
    assert middle.x == pytest.approx(0.8)
    assert middle.stability == "unstable"
    assert long_run_from_initial(params, policy, x0=middle.x) == middle.x
    assert long_run_from_initial(params, policy, x0=0.79) == 0.0
    assert long_run_from_initial(params, policy, x0=0.81) == 1.0


def test_full_retention_threshold_is_attracting_from_the_left():
    params = ModelParams()
    policy = PolicySpec("S1", "Full-retention threshold", capacity_payment_rate=16_000.0)
    upper = find_equilibria(params, policy)[-1]
    assert upper.x == 1.0
    assert upper.stability == "asymptotically stable"
    assert long_run_from_initial(params, policy) == 1.0


def test_interior_root_very_close_to_saturation_is_still_isolated():
    params = ModelParams()
    expected_root = params.saturation_threshold + 1e-10
    cost = (params.annual_call_probability * params.emergency_unit_margin_yuan_per_tonne
            * params.demand_gap_tonnes_per_event / (params.n_projects * expected_root))
    params = replace(params, fixed_maintenance_cost_yuan_per_project_year=cost)
    policy = PolicySpec("S0", "No support")
    interior = [eq for eq in find_equilibria(params, policy) if eq.kind == "interior"]
    assert len(interior) == 1
    assert interior[0].x == pytest.approx(expected_root, rel=1e-15, abs=0)
    assert interior[0].stability == "asymptotically stable"
