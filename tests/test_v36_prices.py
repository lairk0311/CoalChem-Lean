"""Public V3.6 price model and the annual decision information set."""
from datetime import date
import json

import numpy as np
import pytest

from src.model.v36_prices import (CALIBRATION, PriceMargin, _forecast_map, coefficients, margin_chain,
                                  simulate_prices, unit_contribution)


def test_daily_settlement_event_and_year_boundaries():
    path = simulate_prices([2027, 2028], 8, 9261, keep_daily=True)
    days = path["daily_dates"]
    for col, year in enumerate((2027, 2028)):
        mask = (days >= np.datetime64(f"{year}-01-01")) & (days <= np.datetime64(f"{year}-12-31"))
        assert mask.sum() == 365 + col
        margin = path["daily_margin"][:, mask]
        np.testing.assert_allclose(margin.mean(axis=1), path["realized_margin"][:, col])
        np.testing.assert_allclose(unit_contribution(path["oil_mean"][:, col], path["coal_mean"][:, col]),
                                   path["realized_margin"][:, col])
        np.testing.assert_array_equal((margin < 0).sum(axis=1), path["negative_margin_days"][:, col])
        np.testing.assert_array_equal(path["daily_margin"][:, days == np.datetime64(f"{year}-07-01")].ravel(),
                                      path["event_margin"][:, col])
    before = path["daily_margin"][:, days == np.datetime64("2027-12-31")].ravel()
    np.testing.assert_allclose(before, unit_contribution(path["oil_open"][:, 1], path["coal_open"][:, 1]))
    for i, d in enumerate(days[1:], 1):
        if date.fromisoformat(str(d)).weekday() >= 5:
            np.testing.assert_array_equal(path["daily_margin"][:, i], path["daily_margin"][:, i - 1])


def test_full_week_matches_calibrated_var_and_january_information_boundary():
    calibrated = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    start = np.log([70., 460.])
    for process in ("anchored", "slow_reversion", "random_walk"):
        intercept, transition, covariance = coefficients(calibrated, process)
        transform, correction = _forecast_map(0, 5, process)
        friday_mean = transform[-1] @ np.tile(start, 2) + correction[-1]
        np.testing.assert_allclose(friday_mean, intercept + transition @ start + .5 * covariance.diagonal())
    annual = simulate_prices([2027], 5, 79)
    extended = simulate_prices([2027, 2028], 5, 79)
    for key in annual:
        np.testing.assert_array_equal(annual[key][:, 0], extended[key][:, 0])


def test_independent_annual_state_transition():
    edges, centers, probabilities = margin_chain(bins=5, n_paths=64, seed=6249)
    assert np.isneginf(edges[0]) and np.isposinf(edges[-1])
    assert np.all(centers > edges[:-1]) and np.all(centers < edges[1:])
    assert probabilities.shape == (5, 5)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
    with pytest.raises(ValueError, match="no stationary"):
        margin_chain("random_walk")

def test_first_year_forecast_cannot_see_post_decision_innovations(monkeypatch):
    from src.model import v36_prices

    before = simulate_prices([2027, 2028], 3, 1021)
    cutoff = int(np.busday_count("2026-11-07", "2027-01-01"))
    original = np.random.default_rng

    class FutureShift:
        def __init__(self, seed):
            self.generator = original(seed)
            self.n = 0

        def standard_normal(self, shape):
            noise = self.generator.standard_normal(shape)
            if self.n == cutoff:
                noise[:, 0] += 10.
            self.n += 1
            return noise

    monkeypatch.setattr(v36_prices.np.random, "default_rng", FutureShift)
    after = simulate_prices([2027, 2028], 3, 1021)
    for key in ("expected_margin", "expected_event_margin", "oil_open", "coal_open"):
        np.testing.assert_array_equal(before[key][:, 0], after[key][:, 0])
    assert np.all(before["realized_margin"][:, 0] != after["realized_margin"][:, 0])
    assert np.all(before["expected_margin"][:, 1] != after["expected_margin"][:, 1])

def test_single_path_public_ledger_reconciles_engine_cash(tmp_path):
    import pandas as pd
    from src.simulation.industry_experiments import draw_panel, run_panel, load_projects, IndustryConfig
    from src.simulation.v36_ledger import write_example_ledger

    n, seed = 4, 111
    cfg, projects = IndustryConfig(), load_projects()
    panel = draw_panel([2027], n, seed, len(projects), cfg.call_probability)
    result = run_panel(panel, projects, (0., 0.), cfg)
    stream = int(np.random.SeedSequence(seed).spawn(3)[0].generate_state(1)[0])
    write_example_ledger(tmp_path, projects, result, cfg, n, stream)
    ledger = pd.read_csv(tmp_path / "daily_ledger.csv")
    summary = pd.read_csv(tmp_path / "daily_ledger_summary.csv").iloc[0]
    rows = ledger[ledger.project_id == "yk_future"]
    assert len(rows) == 365 and rows.adjustment_cost_yuan.iloc[1:].sum() == 0.
    np.testing.assert_allclose(rows.ordinary_cash_yuan.sum(), summary.engine_ordinary_cash_yuan, atol=.001)
    assert (rows.ordinary_cash_yuan < 0).sum() == summary.negative_cash_days
    np.testing.assert_allclose(rows.drawdown_yuan.max(), summary.max_drawdown_yuan)
def test_margin_stress_shifts_paths_and_continuation_without_changing_prices():
    stress = PriceMargin(other=2952)
    base_paths = simulate_prices([2027], 8, 9261)
    cost_paths = simulate_prices([2027], 8, 9261, margin_basis=stress)
    for key in ("oil_mean", "coal_mean", "oil_open", "coal_open"):
        np.testing.assert_array_equal(cost_paths[key], base_paths[key])
    for key in ("expected_margin", "expected_event_margin", "realized_margin", "event_margin"):
        np.testing.assert_allclose(cost_paths[key], base_paths[key] - 952)
    edges, centers, transition = margin_chain(bins=5, n_paths=64, seed=6249)
    stress_edges, stress_centers, stress_transition = margin_chain(
        bins=5, n_paths=64, seed=6249, margin_basis=stress
    )
    np.testing.assert_allclose(stress_edges, edges - 952)
    np.testing.assert_allclose(stress_centers, centers - 952)
    np.testing.assert_array_equal(stress_transition, transition)


