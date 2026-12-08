from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.model.parameters import ModelParams, build_matched_policies
from src.model.stock_flow import Line, StockFlowConfig, default_projects, simulate_stock_flow


PARAMS = ModelParams()
POLICIES = build_matched_policies(PARAMS)


def test_normal_profit_and_separate_market_and_subsidy_receipts():
    params = replace(PARAMS, annual_call_probability=1.)
    config = StockFlowConfig(review_probability=0.)
    cohort = (Line("retained", -1, 1_000_000., 1., True),)
    for policy in POLICIES.values():
        a, p = simulate_stock_flow([1.], [1.], policy, 10, projects=cohort, config=config, params=params)
        q = params.emergency_quantity_tonnes_per_event
        cap = params.reliable_daily_capacity_t_per_day * policy.capacity_payment_rate
        assert p.loc[0, "normal_cashflow_yuan"] == pytest.approx(20_000 * 400 - 1_000_000)
        assert p.loc[0, "realized_contract_net_yuan"] == pytest.approx(cap - 1_600_000 + q * (400 + policy.output_subsidy_rate))
        assert a.loc[0, "gross_support_yuan"] == pytest.approx(cap + q * policy.output_subsidy_rate)
        assert a.loc[0, "expected_net_financing_yuan"] == pytest.approx(cap + q * policy.output_subsidy_rate - 100 * q)
        assert a.loc[0, "gross_support_yuan"] == a.loc[0, "expected_gross_support_yuan"]


@pytest.mark.parametrize("pid", ["S0", "S1", "S2", "S12"])
def test_balances_and_delivery_reconcile_by_id(pid):
    path = np.linspace(1.15, .7, 12)
    a, p = simulate_stock_flow(path, 2 - path, POLICIES[pid], 805)
    assert (a.active == a.active_opening + a.commissioned - a.new_exits).all()
    assert (a.retained == a.retained_opening + a.new_contracts - a.contract_drops - a.contract_exits).all()
    assert (a.retained + a.normal == a.active).all()
    assert (a.active + a.exited_total + a.not_yet == len(default_projects())).all()
    assert np.allclose(p.groupby("year").conditional_delivery_t.sum(), a.conditional_supply_t)
    assert np.allclose(p.groupby("year").realized_delivery_t.sum(), a.realized_supply_t)
    assert np.allclose(a.conditional_supply_t + a.conditional_shortage_t, PARAMS.demand_gap_tonnes_per_event)
    assert np.allclose(a.called * a.conditional_supply_t, a.realized_supply_t)
    assert not ((p.state != "M") & (p.conditional_delivery_t > 0)).any()
    assert a.loc[a.commissioned == 1, "year"].tolist() == [3, 6]


def test_post_signature_dilution_changes_sixth_entrants_decision():
    fixed_incumbents = tuple(Line(f"plant{i}", -1, 0., 1., True) for i in range(5))
    entrant = Line("new", 0, 0., 1.)
    config = StockFlowConfig(review_probability=0., choice_scale_yuan=1.)
    # At this reference: full allocation gives a +21,800 annual gap to M.
    # The sixth participant would only deliver 40,000 / 6 t, making M unprofitable.
    for others, expected in [(fixed_incumbents, "N"), ((), "M")]:
        _, panel = simulate_stock_flow([1.], [1.], POLICIES["S2"], 5,
                                       projects=(*others, entrant), config=config)
        row = panel.loc[panel.project_id == "new"].iloc[0]
        assert row.opening_state == "C" and row.state == expected


def test_policy_can_rescue_a_line_before_it_permanently_exits():
    cohort = (Line("marginal", -1, 8_040_000., .95),)
    config = StockFlowConfig(review_probability=1.)
    base, _ = simulate_stock_flow([1.], [1.], POLICIES["S0"], 9, projects=cohort, config=config)
    supported, panel = simulate_stock_flow([1.], [1.], POLICIES["S1"], 9, projects=cohort, config=config)
    assert base.new_exits.iat[0] == 1
    assert supported.active.iat[0] == 1 and panel.state.iat[0] == "M"
    assert panel.normal_cashflow_yuan.iat[0] == -40_000.


def test_short_idling_and_irreversible_exit_under_persistently_bad_information():
    cohort = (Line("test", -1, 1_000_000., 20.),)
    config = StockFlowConfig(review_probability=1., valuation_years=3, forecast_persistence=0., expectation_gain=.3)
    _, short = simulate_stock_flow([1., .85, 1.], [1., 1.15, 1.], POLICIES["S0"], 8, projects=cohort, config=config)
    a, sustained = simulate_stock_flow([1., .85, .85, 1.5], [1., 1.15, 1.15, .5],
                                       POLICIES["S0"], 8, projects=cohort, config=config)
    assert short.state.tolist() == ["N", "N", "N"]
    assert short.producing.tolist() == [True, False, True]
    assert short.normal_cashflow_yuan.iat[1] == -1_000_000.
    assert sustained.state.tolist() == ["N", "N", "X", "X"]
    assert a.new_exits.tolist() == [0, 0, 1, 0]


def test_idled_ordinary_line_retains_emergency_deliverability_if_timely_restart_is_certified():
    cohort = (Line("available", -1, 1_000_000., 1., True),)
    config = StockFlowConfig(review_probability=0.)
    for probability in (0., 1.):
        params = replace(PARAMS, annual_call_probability=probability)
        a, p = simulate_stock_flow([.85], [1.15], POLICIES["S1"], 8,
                                   projects=cohort, config=config, params=params)
        assert p.state.iat[0] == "M" and not p.producing.iat[0]
        assert a.idle.iat[0] == 1
        assert p.normal_cashflow_yuan.iat[0] == -1_000_000.
        assert a.conditional_supply_t.iat[0] == 7_225.
        assert a.realized_supply_t.iat[0] == probability * 7_225.
        assert a.gross_support_yuan.iat[0] == 1_275_000.


def test_price_and_rng_information_is_causal_and_future_pipeline_is_exogenous():
    cohort = default_projects()[:8]
    a, p = simulate_stock_flow([1.] * 4, [1.] * 4, POLICIES["S12"], 112, projects=cohort)
    later = Line("future", 4, 2_000_000., .9)
    longer, other = simulate_stock_flow([1.] * 4 + [.6, .4], [1.] * 4 + [2., 2.],
                                        POLICIES["S12"], 112, projects=(later, *reversed(cohort)))
    # Reordering the registry and lengthening a simulation cannot change behaviour
    # before any change in observed prices or any actual commissioning.
    pd.testing.assert_frame_equal(a.drop(columns="not_yet"), longer.iloc[:4].drop(columns="not_yet").reset_index(drop=True))
    common = other.loc[(other.project_id != "future") & (other.year < 4)]
    cols = ["year", "project_id"]
    pd.testing.assert_frame_equal(p.sort_values(cols).reset_index(drop=True),
                                  common.sort_values(cols).reset_index(drop=True))
    assert other.loc[other.project_id == "future", "state"].iloc[:4].tolist() == ["C"] * 4
    assert longer.commissioned.tolist() == [0, 0, 0, 0, 1, 0]
    other_policy, _ = simulate_stock_flow([1.] * 4, [1.] * 4, POLICIES["S0"], 112, projects=cohort)
    assert other_policy.called.equals(a.called)


def test_outside_option_matters_and_is_never_paid_again_after_exit():
    config = StockFlowConfig(review_probability=1., salvage_yuan=100_000_000.)
    line = Line("small", -1, 6_000_000., 1.)
    a, p = simulate_stock_flow([1., 1.], [1., 1.], POLICIES["S0"], 2, config=config, projects=[line])
    assert p.state.tolist() == ["X", "X"]
    assert a.new_exits.tolist() == [1, 0]
    assert p.realized_contract_net_yuan.sum() == p.normal_cashflow_yuan.sum() == 0.


@pytest.mark.parametrize("values", [[], [np.nan], [-1.], [[1.]]])
def test_invalid_prices_rejected(values):
    with pytest.raises(ValueError):
        simulate_stock_flow(values, [1.], POLICIES["S0"], 1)


def test_lagged_decision_prices_change_contracts_only_after_the_shock_is_observed():
    params = replace(PARAMS, annual_call_probability=1.)
    config = StockFlowConfig(review_probability=1., valuation_years=1, choice_scale_yuan=1.)
    lines = (Line("test", -1, 4_000_000., 1.),)
    shared = dict(config=config, projects=lines, params=params)
    base, ordinary = simulate_stock_flow([1.] * 3, [1.] * 3, POLICIES["S1"], 11, **shared)
    shocked, lagged = simulate_stock_flow(
        [1., .5, 1.], [1., 1.5, 1.], POLICIES["S1"], 11, **shared,
        decision_oil_index=[1., 1., .5], decision_coal_index=[1., 1., 1.5],
    )
    assert ordinary.state.tolist() == ["M", "M", "M"]
    assert lagged.state.tolist() == ["M", "M", "X"]
    assert ordinary.producing.iat[1] and not lagged.producing.iat[1]
    assert ordinary.realized_contract_net_yuan.iat[1] > lagged.realized_contract_net_yuan.iat[1]
    assert ordinary.normal_cashflow_yuan.iat[1] > lagged.normal_cashflow_yuan.iat[1]
    assert base.emergency_welfare_yuan.iat[1] > shocked.emergency_welfare_yuan.iat[1]
    assert shocked.new_exits.tolist() == [0, 0, 1]


@pytest.mark.parametrize("oil,coal", [([1.], None), (None, [1.]), ([1., 1.], [1.]),
                                      ([1.], [.9, 1.]), ([-1.], [1.]), ([1.], [float("inf")])])
def test_decision_signals_must_form_a_complete_positive_paired_series(oil, coal):
    with pytest.raises(ValueError, match="([Dd]ecision|both)"):
        simulate_stock_flow([1.], [1.], POLICIES["S0"], 1, decision_oil_index=oil, decision_coal_index=coal)
