import numpy as np
import pytest

from src.model.v39_two_population_game import (
    TwoPopulationGameParams,
    TwoStateRiskConfig,
    interior_equilibrium,
    simulate_replicator,
    solve_bellman_payoff_values,
)
from src.simulation.v39_two_population_moran import (
    TwoPopulationMoranConfig,
    simulate_two_population_moran,
)


def test_two_population_payoff_gaps_match_paper_equations_4_and_8():
    params = TwoPopulationGameParams()
    x, y = 0.5, 0.5
    delta_e, delta_g = params.payoff_differences(x, y)
    expected_e = ((params.R1 - params.C1) - (params.R2 - params.C2)
                  + (params.L - params.D) * (1 - y))
    expected_g = params.E - params.R - x * params.D - x * params.E - x * params.pi * params.T
    assert delta_e == pytest.approx(expected_e)
    assert delta_g == pytest.approx(expected_g)
    assert delta_e == pytest.approx(-5.0)
    assert delta_g == pytest.approx(-4.5)


def test_paper_g1_replicator_trajectory_converges_to_zero_one():
    params = TwoPopulationGameParams()
    path = simulate_replicator(params, x0=0.5, y0=0.5, horizon=10.0, points=1001)
    assert path["x"].between(0, 1).all()
    assert path["y"].between(0, 1).all()
    assert path["x"].iloc[-1] < 1e-3
    assert path["y"].iloc[-1] > 0.99
    assert interior_equilibrium(params) is None


def test_bellman_payoff_values_recover_stationary_expected_payoff_matrix():
    params = TwoPopulationGameParams()
    risk = TwoStateRiskConfig(
        stationary_disruption_probability=params.pi,
        recovery_probability=0.5,
        discount_rate=0.06,
    )
    values = solve_bellman_payoff_values(params, risk)
    assert np.allclose(values.transition.sum(axis=1), 1.0)
    assert np.allclose(values.stationary_distribution @ values.transition,
                       values.stationary_distribution)
    expected_government = params.government_payoff_matrix(expected_disruption=True)
    recovered_government = np.tensordot(
        values.stationary_distribution, values.government_annualized, axes=(0, 0)
    )
    np.testing.assert_allclose(recovered_government, expected_government, atol=1e-9)
    np.testing.assert_allclose(
        values.enterprise_annualized[0], params.enterprise_payoff_matrix(), atol=1e-9
    )
    np.testing.assert_allclose(
        values.enterprise_annualized[1], params.enterprise_payoff_matrix(), atol=1e-9
    )


def test_two_population_moran_paths_are_reproducible_and_bounded():
    params = TwoPopulationGameParams()
    risk = TwoStateRiskConfig(stationary_disruption_probability=params.pi,
                              recovery_probability=0.5)
    config = TwoPopulationMoranConfig(
        enterprise_population=20, government_population=20, steps=300,
        beta_enterprise=0.5, beta_government=0.5,
        government_update_interval=5, risk_update_interval=20,
        record_every=10, seed=19, use_bellman_payoffs=True,
    )
    a = simulate_two_population_moran(params, config, risk)
    b = simulate_two_population_moran(params, config, risk)
    np.testing.assert_array_equal(a[["step", "x", "y", "risk_state"]].to_numpy(),
                                  b[["step", "x", "y", "risk_state"]].to_numpy())
    assert a["x"].between(0, 1).all()
    assert a["y"].between(0, 1).all()
    assert a["risk_state"].isin([0, 1]).all()
    assert a["enterprise_count_import_oil"].between(0, 20).all()
    assert a["government_count_support"].between(0, 20).all()
