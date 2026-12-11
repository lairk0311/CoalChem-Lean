from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model.industry_v36 import IndustryConfig, prepare_industry
from src.model.projects_v37 import REGISTER, load_projects, opening_calendar
from src.model.v36_prices import simulate_prices
from src.simulation.industry_experiments import draw_panel
from src.simulation.v37_experiments import draw_registered_panel, select_feasible_design


def test_registry_distinguishes_phase_one_stocks_dated_plans_and_archives():
    all_rows = pd.read_csv(REGISTER)
    assert all_rows.table_no.tolist() == list(range(1, 21))
    assert all_rows.project_id.is_unique
    roster = load_projects()
    assert roster.query("not pipeline").capacity_wan_tpy.tolist() == [400, 108, 120, 100, 100, 16, 15]
    assert roster.loc[roster.status.isin(["construction", "approved"]), "capacity_wan_tpy"].sum() == 1016
    dated = roster.set_index("project_id")
    assert dated.loc["rongsheng", "capacity_wan_tpy"] == 300
    assert roster.capacity_wan_tpy.sum() == 2175
    assert set(all_rows.loc[all_rows.table_no >= 13, "project_id"]).isdisjoint(roster.project_id)
    for year, july, year_end in [(2027, 959, 1359), (2028, 1359, 1359), (2029, 1575, 2175),
                                (2030, 2175, 2175)]:
        fraction, ready = opening_calendar(roster, year)
        assert roster.loc[ready, "capacity_wan_tpy"].sum() == july
        assert roster.loc[fraction > 0, "capacity_wan_tpy"].sum() == year_end
    late = load_projects("hami_late").set_index("project_id")
    assert late.loc["hami", "target_date"] == "2030-01-01"
    assert (late.target_date.fillna("") != dated.target_date.fillna("")).sum() == 1
    assert load_projects("no_rongsheng").capacity_wan_tpy.sum() == 1875
    no_blend = load_projects("no_yili_blending").set_index("project_id")
    assert no_blend.loc["yitai_yili", "diesel_share"] == 0.
    assert dated.loc["yitai_yili", "diesel_share"] == pytest.approx(.3724)
    assert (no_blend.diesel_share != dated.diesel_share).sum() == 1


def test_opening_interval_uses_only_post_commissioning_realized_days_and_preserves_paths():
    years = [2027, 2028]
    starts = (date(2027, 6, 30), date(2027, 12, 31), date(2028, 2, 29))
    marks = simulate_prices(years, 5, 81, keep_daily=True, opening_dates=starts)
    original = simulate_prices(years, 5, 81)
    for field in original:
        np.testing.assert_array_equal(original[field], marks[field])
    for start in starts:
        forecast, realized = marks["opening_margins"][start.isoformat()]
        days = marks["daily_dates"]
        mask = (days >= np.datetime64(start)) & (days < np.datetime64(date(start.year + 1, 1, 1)))
        np.testing.assert_allclose(realized, marks["daily_margin"][:, mask].mean(axis=1), atol=1e-8)
        assert np.isfinite(forecast).all()
    roster = load_projects()
    old = draw_panel(years, 8, 123, 10, .12)
    expanded = draw_registered_panel(years, 8, 123, roster, .12, starts)
    np.testing.assert_array_equal(expanded.called, old.called)
    np.testing.assert_array_equal(expanded.uniforms[:, :, :10], old.uniforms)
    assert not np.array_equal(expanded.uniforms[:, :, 10], expanded.uniforms[:, :, 11])
    for field in old.prices:
        np.testing.assert_array_equal(expanded.prices[field], old.prices[field])


def test_partial_operation_fees_and_tender_gate_apply_to_decisions_and_cash():
    plants = load_projects().set_index("project_id").loc[["yitai_yili", "hami", "yulin_direct"]].reset_index()
    industry = IndustryConfig()
    rates = [[20000., 15000.]]
    engine = prepare_industry(plants, 2027, rates, industry)
    state = engine.initial_state(2)
    pred = np.array([100., 300.])
    draws = np.zeros((2, len(plants)))
    post = {s: (pred, pred + 1000.) for s in ("2027-06-30", "2027-12-31")}
    def step(prices):
        return engine.step(state, 2027, pred, -pred, pred, [True, True], draws, 0,
                           expected_event_margin=pred, opening_margins=prices)[1]
    with pytest.raises(ValueError, match="Missing post-opening"):
        step({})
    outcome = step(post)
    assert outcome["commissioned"].tolist() == [[True, True, False]] * 2
    assert outcome["alive"][:, :2].all()
    np.testing.assert_allclose(outcome["operating_fraction"][0], [185/365, 1/365, 0.])
    for field in ("eligible", "signed", "certificate_tpd", "market_t", "contract_t",
                  "capacity_payment_yuan", "delivery_payment_yuan", "readiness_cost_yuan"):
        assert not outcome[field][:, 1:].any(), field
    assert outcome["signed"][:, 0].any()
    assert not outcome["ordinary_cash_yuan"][:, 2].any()
    load = outcome["load"]
    capacity = plants.design_capacity_tpy.to_numpy()
    fraction = outcome["operating_fraction"]
    fixed = np.where(load > 0., industry.active_fixed_cost, industry.idle_fixed_cost)
    np.testing.assert_allclose(outcome["fixed_cost_yuan"], fixed * capacity * outcome["alive"] * fraction)
    np.testing.assert_allclose(outcome["capacity_payment_yuan"], rates[0][0] * outcome["certificate_tpd"] * fraction)
    np.testing.assert_allclose(outcome["readiness_cost_yuan"], industry.maintenance_cost * capacity
                               * outcome["signed"] * fraction)
    shifted = step({k: (f, a + 25.) for k, (f, a) in post.items()})
    for key in ("alive", "signed", "load"):
        np.testing.assert_array_equal(outcome[key], shifted[key])
    np.testing.assert_allclose(shifted["ordinary_cash_yuan"] - outcome["ordinary_cash_yuan"],
                               25. * capacity * load * fraction, atol=1e-6)


def test_calibration_can_select_feasible_fixed_policy_over_feedback():
    diagnostics = pd.DataFrame({"candidate": ["fitted", "S0", "S12"], "selected": [True, False, False],
                                "feasible": [True, True, False], "expected_welfare_npv_yuan": [10., 11., 12.]})
    assert select_feasible_design(diagnostics) == "S0"
    diagnostics.loc[0, "expected_welfare_npv_yuan"] = 11.1
    assert select_feasible_design(diagnostics) == "adaptive"


def test_published_project_calendar_reconciles_with_industry_and_budget_choices():
    root = Path(__file__).resolve().parents[1] / "results/v37/tables"
    annual = pd.read_csv(root / "annual.csv").set_index(["design", "year"])
    plants = pd.read_csv(root / "project_annual.csv")
    sums = plants.groupby(["design", "year"])[["market_t", "contract_t", "total_t", "production_mty",
                                               "entries", "closed", "retired", "alive_projects"]].sum()
    np.testing.assert_allclose(sums, annual.loc[sums.index, sums.columns], atol=1e-6)
    live_time = plants.calendar_fraction * plants.alive_projects
    np.testing.assert_allclose(plants.live_year_fraction, live_time, atol=1e-8)
    np.testing.assert_allclose(plants.capacity_year_mty, live_time * plants.design_tpy / 1e6, atol=1e-8)
    capacities = plants.groupby("design").capacity_year_mty.sum()
    summary_main = pd.read_csv(root / "summary.csv").set_index("design")
    np.testing.assert_allclose(capacities, summary_main.loc[capacities.index, "capacity_mty_years"])
    unavailable = plants.registered_by_july_call.eq(0)
    assert not plants.loc[unavailable, ["certificate_tpd", "signed_projects", "total_t"]].to_numpy().any()
    decision = pd.read_csv(root / "schedule_decision.csv")
    diagnostics = pd.read_csv(root / "schedule_budget_calibration.csv")
    summary = pd.read_csv(root / "schedule_summary.csv").set_index(["schedule", "design"])
    for row in decision.itertuples():
        assert row.selected_design == select_feasible_design(diagnostics[diagnostics.schedule.eq(row.schedule)])
        assert row.validation_actual_diesel_t == pytest.approx(summary.loc[
            (row.schedule, row.selected_design), "actual_total_t"])
