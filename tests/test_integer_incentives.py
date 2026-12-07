import pytest

from src.model.parameters import ModelParams, build_matched_policies
from src.model.two_type import make_types
from src.simulation.heterogeneity_experiments import dispatch_design
from src.simulation.integer_incentives import integer_incentives


@pytest.mark.parametrize("pid", ["S1", "S2", "S12"])
def test_discrete_firm_changes_dispatch_when_it_signs(pid):
    params = ModelParams()
    policy = build_matched_policies(params)[pid]
    equilibria = integer_incentives(params, policy, make_types(params), "proportional")
    assert len(equilibria) == 25
    stable = equilibria[equilibria["no_profitable_switch"]]
    assert set(stable.k_low + stable.k_high) == {5}
    assert set(stable.supply_tonnes) == {36125}
    assert (stable.best_deviation_gain_yuan_per_year < 0).all()


@pytest.mark.parametrize("pid", ["S1", "S2", "S12"])
def test_five_percent_split_has_unique_integer_contract_configuration(pid):
    params = ModelParams()
    policy = build_matched_policies(params)[pid]
    states = integer_incentives(params, policy, make_types(params, 0.05), "proportional")
    equilibrium = states[states.strict_equilibrium]
    assert list(zip(equilibrium.k_low, equilibrium.k_high)) == [(4, 0)]
    assert equilibrium.shortage_tonnes.iloc[0] == 11100


def test_paired_s2_dispatch_changes_composition_of_strict_integer_equilibria():
    params, h, spread = dispatch_design(ModelParams())
    types = make_types(params, h, spread)
    policy = build_matched_policies(params)["S2"]
    expected = {
        "proportional": {(1, 4), (2, 3), (3, 2), (4, 1)},
        "merit": {(1, 4)},
    }
    for rule, configurations in expected.items():
        states = integer_incentives(params, policy, types, rule)
        stable = states[states.no_profitable_switch]
        assert stable.strict_equilibrium.all()
        assert set(zip(stable.k_low, stable.k_high)) == configurations
        assert set(stable.supply_tonnes) == {36125}
