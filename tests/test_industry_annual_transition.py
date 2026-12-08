"""Regression tests for the shared annual transition under a policy menu."""
import numpy as np
import pytest

from src.model.industry_v36 import load_projects, prepare_industry, simulate_industry


CHAIN = (np.array([-np.inf, 0., np.inf]), np.array([-500., 1000.]), np.eye(2))
RATES = [(0., 0.), (8000., 20000.)]


def test_fixed_menu_choice_reconciles_with_the_v36_panel_entry_point():
    plants = load_projects().iloc[[0, 1, 7]]
    years = [2027, 2028, 2029]
    forecast = np.array([[-1000., 230., 1100.], [225., -1000., 1000.],
                         [180., 600., 215.], [199., 139., -400.]])
    actual = forecast + 137.
    event = forecast + 557.
    calls = forecast > 0.
    draws = np.random.default_rng(3707).random((*forecast.shape, len(plants)))
    choices = np.array([0, 0, 1, 1])
    kernel = prepare_industry(plants, years[0], RATES, margin_chain=CHAIN)
    state = kernel.initial_state(len(choices))
    results = []
    for t, year in enumerate(years):
        state, settled = kernel.step(state, year, forecast[:, t], actual[:, t], event[:, t],
                                     calls[:, t], draws[:, t], choices)
        results.append(settled)
    for i, (a, s) in enumerate(RATES):
        rows = choices == i
        benchmark = simulate_industry(
            plants, years, forecast[rows], actual[rows], event[rows],
            calls[rows], draws[rows], a, s, margin_chain=CHAIN,
        )
        for key, values in benchmark.items():
            selected = np.stack([settled[key][rows] for settled in results], axis=1)
            np.testing.assert_array_equal(selected, values, err_msg=key)


def test_counterfactual_settlement_neither_revises_nor_mutates_early_choices():
    plants = load_projects().iloc[[0,1,7]]
    kernel = prepare_industry(plants, 2027, RATES, margin_chain=CHAIN)
    state = kernel.initial_state(2)
    begin = state.take([0, 1])
    forecast = np.array([1500., 1000.])
    draws = np.zeros((2, len(plants)))
    next_a, result_a = kernel.step(state, 2027, forecast, forecast, forecast,
                                   [True, True], draws, 1)
    next_b, result_b = kernel.step(state, 2027, forecast, -forecast, -forecast,
                                   [False, False], draws, 1)
    for field in ("load_index", "signed", "alive"):
        np.testing.assert_array_equal(getattr(state, field), getattr(begin, field))
        np.testing.assert_array_equal(getattr(next_a, field), getattr(next_b, field))
    assert not np.array_equal(result_a["ordinary_cash_yuan"], result_b["ordinary_cash_yuan"])


def test_policy_change_after_permanent_exit_does_not_restart_a_plant():
    plants = load_projects().iloc[[0]]
    kernel = prepare_industry(plants, 2027, [(0., 0.), (5e6, 1e5)], margin_chain=CHAIN)
    initial = kernel.initial_state(1)
    old = [-1000.]
    draws = np.zeros((1, 1))
    closed, result = kernel.step(initial, 2027, old, old, old, [False], draws, 0)
    assert result["closed"].item() and not closed.alive.item()
    with pytest.raises(ValueError, match="next review year"):
        kernel.step(closed, 2027, old, old, old, [False], draws, 0)
    high = [1500.]
    next_state, paid = kernel.step(closed, 2028, high, high, high, [True], draws, 1)
    assert not next_state.alive.item()
    assert (paid["capacity_payment_yuan"] + paid["delivery_payment_yuan"]).item() == 0.
