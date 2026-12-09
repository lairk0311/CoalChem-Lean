"""Policy information sets, matched accounting, and independently held-out outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.model.v38_product_operations import ProductState
from src.simulation.industry_experiments import Panel
from src.simulation.v38_product_policies import features


TABLES = Path(__file__).resolve().parents[1] / "results/v38/economy"


def test_government_features_avoid_realized_prices_and_future_information():
    prices = {
        "expected_margin": np.array([[2.0, 3.0], [5.0, 7.0]]),
        "event_margin": np.zeros((2, 2)),
        "realized_margin": np.zeros((2, 2)),
    }
    panel = Panel(np.array([2027, 2028]), prices, np.zeros((2, 2), bool), np.zeros((2, 2, 1)))
    state = ProductState(np.zeros((2, 1), bool), np.ones((2, 1)), np.zeros((2, 1), bool))
    a = features(0, state, panel, np.ones(1))
    panel.prices["realized_margin"][:] = 1e7
    panel.prices["expected_margin"][:, 1] = -1e7
    panel.prices["event_margin"][:] = -1e7
    panel.called[:] = True
    np.testing.assert_array_equal(a, features(0, state, panel, np.ones(1)))


def test_archived_status_decomposition_and_matched_delivery():
    annual = pd.read_csv(TABLES / "annual.csv")
    projects = pd.read_csv(TABLES / "projects.csv")
    keys = ["window_days", "design", "year"]
    a = annual.set_index(keys)
    assert len(a) == 150 and not a.index.has_duplicates
    np.testing.assert_allclose(
        a.operating_capacity_tpy + a.idle_capacity_tpy, a.alive_capacity_tpy, rtol=1e-8
    )
    np.testing.assert_allclose(a.alive_capacity_tpy + a.exited_capacity_tpy, a.built_capacity_tpy, rtol=1e-8)
    np.testing.assert_allclose(a.ordinary_t + a.market_t + a.contract_t, a.total_t, rtol=1e-8)
    g = projects.groupby(keys).total_t.sum()
    np.testing.assert_allclose(a.loc[g.index].total_t, g, rtol=1e-8)
    baseline = annual.query("design=='S0'")[["window_days", "year", "total_t", "alive_capacity_tpy"]]
    m = annual.merge(baseline, on=["window_days", "year"], suffixes=("", "_S0"))
    np.testing.assert_allclose(m.total_t - m.total_t_S0, m.extra_vs_S0_t, atol=0.02)
    np.testing.assert_allclose(
        m.alive_capacity_tpy - m.alive_capacity_tpy_S0, m.kept_capacity_tpy - m.lost_capacity_tpy, atol=0.02
    )
    assert a.coverage.between(0, 1).all() and a.coverage_half_share.between(0, 1).all()


def test_budget_feasibility_and_policy_shares():
    budget = pd.read_csv(TABLES / "budget.csv")
    choices = pd.read_csv(TABLES / "choices.csv")
    for _, frame in budget.groupby("window_days"):
        assert frame.selected.sum() == frame.selected_overall.sum() == 1
        assert frame.loc[frame.selected, "feasible"].all()
        assert (
            frame.loc[frame.design.isin(["S1", "S2", "S12"]), "expected_spend_yuan"].between(7.9e6, 8e6).all()
        )
    probs = choices.groupby(["window_days", "design", "year"]).share.sum()
    np.testing.assert_allclose(probs, 1.0)
