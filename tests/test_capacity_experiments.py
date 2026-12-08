"""Economic and paired-scenario invariants of the two V3.4 experiments."""
import numpy as np
import pandas as pd
import pytest

from src.simulation.capacity_experiments import (
    BUDGET, PROJECTS, _game, rates_at_budget, run_capacity_experiments, shared_panel,
)


def test_size_control_preserves_only_the_aggregate_and_common_unit_inputs():
    projects = pd.read_csv(PROJECTS)
    equal = _game(projects, "equal", "size")
    actual = _game(projects, "actual", "size")
    assert equal.capacities.sum() == pytest.approx(actual.capacities.sum())
    assert np.ptp(equal.capacities) == 0
    assert np.ptp(actual.capacities) > 0
    np.testing.assert_allclose(equal.daily_headroom / equal.capacities,
                               actual.daily_headroom / actual.capacities)
    first = shared_panel(3, 4)
    second = shared_panel(3, 4)
    np.testing.assert_array_equal(first.calls, second.calls)
    np.testing.assert_allclose(first.margins, second.margins)


def test_matched_spend_and_no_qualification_guard():
    game = _game(pd.read_csv(PROJECTS), "actual", "size")
    margins = np.array([[300., 400.], [0., -100.]])
    dispatch = game.physical(30, 20000)
    for policy in ("S1", "S2", "S12"):
        a, s = rates_at_budget(game, dispatch, margins, policy, BUDGET)
        probabilities = game.simulate(dispatch, margins, a, s).mean(axis=(0, 1))
        spend = np.dot(probabilities, a * dispatch.certified_daily.sum(axis=1)
                       + game.call_probability * s * dispatch.allocated.sum(axis=1))
        assert spend == pytest.approx(BUDGET, abs=.01)
    with pytest.raises(ValueError):
        rates_at_budget(game, game.physical(1, 20000), margins, "S2", BUDGET)


def test_archives_all_policies_and_shocks_without_recontracting(tmp_path):
    tables = run_capacity_experiments(tmp_path, n_paths=2, years=2, sensitivity=False, holdout_paths=3)
    summary = tables["policy_summary"]
    assert len(summary) == 44
    assert len(tables["holdout"]) == 40
    assert set(tables["holdout"].first_seed) == {35001}
    assert set(tables["holdout"].rate_rule) == {"frozen_holdout"}
    assert len(tables["price_paths"]) == 4
    assert len(tables["project_summary"]) == 44 * 7
    delivery = summary[summary.experiment == "delivery"]
    assert set(zip(delivery.window_days, delivery.demand_t)) == {
        (7, 3000), (7, 20000), (30, 3000), (30, 20000)}
    index = ["window_days", "demand_t", "policy"]
    healthy = delivery[delivery.outage == "none"].set_index(index).sort_index()
    failed = delivery[delivery.outage == "largest_unavailable"].set_index(index).sort_index()
    for column in ("contracted_projects", "certified_tpd", "normal_expected_spend_yuan",
                   "capacity_rate_yuan_per_tpd_year", "output_rate_yuan_per_t"):
        np.testing.assert_allclose(healthy[column], failed[column])
    assert (failed.conditional_delivery_t <= healthy.conditional_delivery_t + 1e-8).all()
    np.testing.assert_allclose(delivery.conditional_shortage_t + delivery.conditional_delivery_t,
                               delivery.demand_t)
    assert all((tmp_path / f"{name}.csv").is_file() for name in tables)
