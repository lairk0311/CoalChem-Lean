from dataclasses import replace

import numpy as np

from src.model.government_v37 import WelfareConfig
from src.model.industry_v36 import IndustryConfig, load_projects, prepare_industry
from src.simulation.government_bellman import GovernmentBellman, YearBank, _fit_bank
from src.simulation.industry_experiments import draw_panel


def test_bellman_prefers_preserving_an_asset_for_valuable_future_delivery():
    start = np.zeros((40, 1))
    tomorrow = np.r_[np.zeros(20), np.ones(20)][:, None]
    current_reward = np.tile([4e6, 0.], (40, 1))
    future_reward = np.repeat(20e6 * tomorrow, 2, axis=1)
    spend = np.zeros_like(current_reward)
    stages = [
        YearBank(start, (np.zeros_like(start), np.ones_like(start)), current_reward, spend),
        YearBank(tomorrow, (), future_reward, spend),
    ]
    policy = next(_fit_bank(stages, .9, 0., [0.]))
    np.testing.assert_array_equal(policy.choose(0, start, np.full(40, -1)), np.ones(40))


def test_budget_penalty_is_in_undiscounted_units():
    state = np.zeros((16, 1))
    zero = np.zeros((16, 2))
    stages = [
        YearBank(state, (state, state), zero, zero),
        YearBank(state, (), np.tile([0., 6e6], (16, 1)), np.tile([0., 5e6], (16, 1))),
    ]
    policy = next(_fit_bank(stages, .5, 0., [1.]))
    np.testing.assert_array_equal(policy.choose(1, state, np.zeros(16)), np.zeros(16))


def test_forward_policy_does_not_observe_realized_prices_or_call_draw():
    projects = load_projects()
    industry = IndustryConfig()
    rates = [(0., 0.), (4800., 0.), (0., 40000.), (2300., 19000.)]
    years = np.array([2027, 2028])
    engine = prepare_industry(projects, years[0], rates, industry)
    solver = GovernmentBellman(engine, rates, industry, WelfareConfig())
    train = draw_panel(years, 12, 371, len(projects), industry.call_probability)
    bank = solver.explore(train)
    fit = next(_fit_bank(bank, solver.welfare.discount, solver.welfare.switch_cost, [0.]))
    panel = draw_panel(years, 14, 372, len(projects), industry.call_probability)
    changed = replace(panel, called=~panel.called, prices={
        **panel.prices, "event_margin": panel.prices["event_margin"] - 5000.,
        "realized_margin": panel.prices["realized_margin"] + 4000.,
    })
    normal, acts = solver.evaluate(panel, fit)
    different, new_acts = solver.evaluate(changed, fit)
    np.testing.assert_array_equal(acts, new_acts)
    np.testing.assert_array_equal(normal["alive"], different["alive"])
    np.testing.assert_array_equal(normal["signed"], different["signed"])
    assert np.any(normal["ordinary_cash_yuan"] != different["ordinary_cash_yuan"])

