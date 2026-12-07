import math
from src.model.parameters import ModelParams, build_policies
from src.model.emergency_supply import aggregate_emergency_supply, call_quantity_per_active_project, saturation_threshold, supply_identity_error
from src.model.enterprise_payoffs import payoff_difference
from src.dynamics.replicator import replicator_field
from src.dynamics.equilibrium import find_equilibria, stable_isolated_equilibria


def test_supply_is_capped_by_demand():
    p = ModelParams()
    for x in [0.0, 0.1, 0.5, 0.9, 1.0]:
        assert aggregate_emergency_supply(x, p) <= p.demand_gap_tonnes_per_event + 1e-9


def test_proportional_allocation_identity_for_positive_x():
    p = ModelParams()
    for x in [0.01, 0.2, 0.5, 0.9, 1.0]:
        assert abs(supply_identity_error(x, p)) < 1e-7


def test_call_quantity_is_nonincreasing_after_saturation():
    p = ModelParams()
    xc = saturation_threshold(p)
    assert 0 < xc < 1
    xs = [xc, min(xc + 0.05, 1.0), 0.9, 1.0]
    qs = [call_quantity_per_active_project(x, p) for x in xs]
    assert all(qs[i] >= qs[i + 1] - 1e-9 for i in range(len(qs) - 1))


def test_policy_payoff_increments_match_definitions():
    p = ModelParams()
    policies = build_policies(p)
    x = 0.8
    q = call_quantity_per_active_project(x, p)
    kbar = p.reliable_daily_capacity_t_per_day
    assert math.isclose(payoff_difference(x, p, policies["S1"]) - payoff_difference(x, p, policies["S0"]),
                        p.capacity_payment_yuan_per_tonne_day_year * kbar, rel_tol=1e-10)
    assert math.isclose(payoff_difference(x, p, policies["S2"]) - payoff_difference(x, p, policies["S0"]),
                        p.annual_call_probability * p.emergency_output_subsidy_yuan_per_tonne * q, rel_tol=1e-10)
    assert math.isclose(payoff_difference(x, p, policies["S12"]),
                        payoff_difference(x, p, policies["S1"]) + payoff_difference(x, p, policies["S2"])
                        - payoff_difference(x, p, policies["S0"]), rel_tol=1e-10)


def test_replicator_boundaries_are_stationary():
    p = ModelParams()
    for policy in build_policies(p).values():
        assert abs(replicator_field(0.0, p, policy)) < 1e-12
        assert abs(replicator_field(1.0, p, policy)) < 1e-12


def test_illustrative_equilibria():
    p = ModelParams()
    policies = build_policies(p)
    expected = {"S0": 0.0, "S1": 0.7384615384615385, "S2": 0.9, "S12": 1.0}
    for pid, policy in policies.items():
        stable = stable_isolated_equilibria(p, policy)
        assert stable, f"No isolated stable equilibrium found for {pid}"
        assert any(abs(float(eq.x) - expected[pid]) < 1e-6 for eq in stable)


def test_equilibrium_solver_reports_boundaries():
    p = ModelParams()
    for policy in build_policies(p).values():
        xs = [eq.x for eq in find_equilibria(p, policy) if eq.x is not None]
        assert any(abs(x) < 1e-12 for x in xs)
        assert any(abs(x - 1.0) < 1e-12 for x in xs)


def test_finite_population_process_is_reproducible_and_bounded():
    from src.simulation.finite_population import run_fermi_pairwise_comparison
    p = ModelParams()
    policy = build_policies(p)["S1"]
    a = run_fermi_pairwise_comparison(p, policy, steps=200, seed=123)
    b = run_fermi_pairwise_comparison(p, policy, steps=200, seed=123)
    assert a.equals(b)
    assert a["M_count"].between(0, p.n_projects).all()
    assert a["x"].between(0, 1).all()
