"""Economic exit and contract delivery under controlled, paired histories."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from src.model.v38_product_operations import ProductOperations
from src.simulation.v38_product_calendar import Project


def fixture(margins, project=None, years=None, window=30):
    margins = np.asarray(margins, float)
    periods = len(margins)
    if years is None:
        years = np.arange(2027, 2027 + periods)
    if project is None:
        project = Project("demo", "demo", "incumbent", 36.5, None)
    # Bad and good prices persist in their respective forecast states.
    chain = ([-np.inf, 0., np.inf], [-1000., 1500.], np.eye(2))
    engine = ProductOperations([project], years, window, chain)
    data = {key: margins[None].copy() for key in (
        "expected_margin", "realized_margin", "expected_event_margin", "event_margin")}
    panel = SimpleNamespace(prices=data, called=np.zeros((1, periods), bool))
    return engine, panel


def test_exit_needs_real_loss_and_both_contract_and_ordinary_failure():
    plant, panel = fixture([-1000., -1000., 1500.])
    state, first = plant.step(plant.start(1), 0, panel, 0., 0.)
    assert first["alive"].item() and first["idle"].item() and state.loss.item()
    assert first["cash_yuan"].item() < 0 and not first["exited"].item()
    for inadequate_rate in (0., 33.):
        shut, second = plant.step(state, 1, panel, inadequate_rate, 0.)
        assert second["exited"].item() and second["continuation_over_exit_per_tpy"].item() < 0
        _, later = plant.step(shut, 2, panel, 100_000., 0.)
        assert later["built"].item() and not later["alive"].item() and not later["total_t"].item()
    saved, funded = plant.step(state, 1, panel, 100_000., 0.)
    assert funded["alive"].item() and funded["signed"].item() and funded["cash_yuan"].item() > 0
    assert funded["contract_t"].item() > 0 and not saved.loss.item()


def test_idle_plant_restarts_if_the_outlook_recovers_and_no_clock_retires_plants():
    plant, panel = fixture([-1000., 1500., 1500.], years=[2077, 2078, 2079])
    state, row = plant.step(plant.start(1), 0, panel, 0., 0.)
    assert row["idle"].item()
    state, row = plant.step(state, 1, panel, 0., 0.)
    assert row["alive"].item() and not row["idle"].item()
    assert row["regular_t"].item() > 0 and not row["exited"].item()


def test_same_contract_and_load_before_call_different_cash_afterwards():
    plant, panel = fixture([-1000., -1000.])
    state = plant.start(1)
    _, absent = plant.step(state, 0, panel, 0., 100_000.)
    panel.called[0, 0] = True
    _, present = plant.step(state, 0, panel, 0., 100_000.)
    for field in ("load", "alive", "signed", "total_t", "regular_t", "certificate_tpd"):
        np.testing.assert_array_equal(absent[field], present[field])
    assert present["signed"].item()
    assert absent["delivery_payment_yuan"].item() == 0
    assert present["delivery_payment_yuan"].item() == pytest.approx(100_000 * present["contract_t"].item())
    assert present["contract_t"].item() <= present["certificate_tpd"].item() * plant.days + 1e-8
    assert present["total_t"].item() <= plant.K.item() * plant.days / 365


def test_midwindow_commissioning_uses_eligible_days_and_post_opening_cash():
    site = Project("new", "new", "reserve", 36.5, date(2028, 7, 16))
    plant, panel = fixture([1500., 1500.], project=site)
    panel.prices["opening_margins"] = {"2028-07-16": (np.array([1500.]), np.array([1500.]))}
    state, pre = plant.step(plant.start(1), 0, panel, 0., 0.)
    assert not pre["built"].item() and pre["total_t"].item() == 0 and pre["cash_yuan"].item() == 0
    panel.prices["realized_margin"][0, 1] = -99999  # irrelevant pre-opening prices
    _, row = plant.step(state, 1, panel, 0., 0.)
    assert row["entered"].item() and row["regular_t"].item() == pytest.approx(15000.)
    assert row["cash_yuan"].item() > 0
    assert row["total_t"].item() == pytest.approx(sum(row[x].item() for x in ("regular_t","market_t","contract_t")))

