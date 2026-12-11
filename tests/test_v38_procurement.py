"""Procurement rates use ex ante service-window costs, with held-out conditional delivery."""
from dataclasses import replace

import numpy as np
import pytest

from src.model.government_v37 import WelfareConfig
from src.model.industry_v36 import IndustryConfig
from src.model.projects_v37 import load_projects
from src.model.v36_prices import margin_chain
from src.simulation.industry_experiments import POLICIES, draw_panel
from src.simulation.v38_procurement import _budget_scale, prepare_procurement


def test_calibration_returns_affordable_side_of_discrete_participation_jump():
    def spend(rate):
        return rate if rate < 3 else 2 * rate

    scale = _budget_scale(spend, 5.)
    assert 2.9999 < scale < 3.
    assert spend(scale) <= 5.
    assert _budget_scale(spend, 0.) == 0.
    with pytest.raises(ValueError, match="bracket"):
        _budget_scale(lambda _: 0., 1.)


def test_common_budget_and_conditional_delivery_without_drawn_call():
    projects = load_projects().iloc[:2]
    cfg = IndustryConfig(window_days=90., demand_t=7_327_200.)
    welfare = WelfareConfig()
    years = np.arange(2027, 2030)

    def sample(seed):
        panel = draw_panel(years, 12, seed, len(projects), cfg.call_probability)
        # Some firms always have ordinary spare headroom in this short fixture.
        price = dict(panel.prices)
        for field in ("expected_margin", "expected_event_margin", "event_margin", "realized_margin"):
            price[field] = np.full(panel.called.shape, 260.)
        return replace(panel, prices=price, called=np.zeros_like(panel.called))

    rates, diagnostics, runs = prepare_procurement(projects, sample(8), sample(9), sample(10),
                                                  cfg, welfare, margin_chain())
    fixed = diagnostics.set_index("candidate").loc[list(POLICIES)]
    assert fixed.feasible.all()
    assert fixed.loc["S0", "annual_expected_gross_spend_yuan"] == 0.
    assert (fixed.loc[["S1", "S2", "S12"], "annual_expected_gross_spend_yuan"] > 0).all()
    assert diagnostics.selected_overall.sum() == diagnostics.selected.sum() == 1
    assert diagnostics.loc[diagnostics.selected_overall, "feasible"].all()
    assert (rates[0] == 0).all() and rates[1, 1] == rates[2, 0] == 0.
    assert (rates[3] > 0.).all()
    assert rates[3, 0] / rates[1, 0] == pytest.approx(rates[3, 1] / rates[2, 1])
    names = []
    for name, result, actions in runs:
        names.append(name)
        assert actions.shape == (12, 3)
        assert not result["market_t"].any() and not result["contract_t"].any()
        potential = result["potential_market_t"] + result["potential_contract_t"]
        assert potential.sum() > 0 and (potential.sum(axis=-1) <= cfg.demand_t).all()
        assert (result["potential_contract_t"] <= cfg.window_days * result["certificate_tpd"] + 1e-7).all()
    assert names == [*POLICIES, "adaptive"]

