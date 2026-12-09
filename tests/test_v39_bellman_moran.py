from dataclasses import replace

import numpy as np
import pytest

from src.model.parameters import ModelParams, build_policies
from src.simulation.v39_bellman_moran import (
    BellmanMoranConfig,
    bellman_policy_map,
    simulate_bellman_moran,
    solve_bellman_moran,
)


def test_bellman_moran_kernels_are_stochastic_and_values_are_finite():
    params = replace(ModelParams(), initial_retention_share=0.5)
    policies = build_policies(params)
    config = BellmanMoranConfig(horizon_years=3, moran_steps_per_year=12, replicates=3)
    solution = solve_bellman_moran(params, policies, config)

    assert solution.values.shape == (4, params.n_projects + 1, 4)
    assert solution.policy_choice.shape == (3, params.n_projects + 1, 4)
    assert np.isfinite(solution.values).all()
    assert np.all((solution.policy_choice >= 0) & (solution.policy_choice < 4))
    for kernel in solution.one_step_kernels + solution.period_kernels:
        assert kernel.shape == (params.n_projects + 1, params.n_projects + 1)
        assert np.allclose(kernel.sum(axis=1), 1.0, atol=1e-10)


def test_one_period_bellman_value_matches_immediate_policy_comparison():
    params = ModelParams()
    policies = build_policies(params)
    switch_cost = 250_000.0
    config = BellmanMoranConfig(
        horizon_years=1, moran_steps_per_year=5, switch_cost_yuan=switch_cost,
        initial_policy="S0",
    )
    solution = solve_bellman_moran(params, policies, config)
    actions = solution.actions
    previous = actions.index("S0")
    for i in range(params.n_projects + 1):
        expected = []
        for action_idx in range(len(actions)):
            cost = 0.0 if action_idx == previous else switch_cost
            expected.append(solution.annual_rewards[action_idx][i] - cost)
        assert solution.values[0, i, previous] == pytest.approx(max(expected))
        assert solution.policy_choice[0, i, previous] == int(np.argmax(expected))


def test_forward_simulation_is_reproducible_and_keeps_population_in_bounds():
    params = ModelParams()
    policies = build_policies(params)
    config = BellmanMoranConfig(
        horizon_years=4, moran_steps_per_year=20, replicates=5, seed=77,
    )
    solution = solve_bellman_moran(params, policies, config)
    a = simulate_bellman_moran(params, policies, solution)
    b = simulate_bellman_moran(params, policies, solution)
    columns = ["sim", "year", "signed_start", "signed_end", "policy"]
    assert a[columns].equals(b[columns])
    assert a["x_start"].between(0, 1).all()
    assert a["x_end"].between(0, 1).all()
    assert a["signed_end"].between(0, params.n_projects).all()
    assert set(a["policy"]).issubset(set(policies))
    assert len(a) == config.replicates * config.horizon_years


def test_bellman_policy_map_covers_all_states_and_previous_regimes():
    params = ModelParams()
    policies = build_policies(params)
    config = BellmanMoranConfig(horizon_years=2, moran_steps_per_year=5)
    solution = solve_bellman_moran(params, policies, config)
    mapping = bellman_policy_map(solution)
    expected_rows = 2 * (params.n_projects + 1) * len(policies) ** 1
    assert len(mapping) == expected_rows
    assert set(mapping["chosen_policy"]).issubset(set(policies))
    assert set(mapping["previous_policy"]).issubset(set(policies))


def test_v39_driver_is_syntactically_valid():
    from pathlib import Path
    driver = Path(__file__).resolve().parents[1] / "run_v39.py"
    compile(driver.read_text(encoding="utf-8"), str(driver), "exec")
