from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from src.model.industry_v36 import IndustryConfig
from src.model.projects_v37 import load_projects
from src.simulation.industry_experiments import Panel, run_panel
from src.simulation.v37_experiments import draw_registered_panel
from src.simulation.v38_dispatch import frozen_dispatch


def test_frozen_baseline_replays_native_dispatch_even_when_no_lottery_call_occurs():
    projects = load_projects().iloc[[0, 1, 7, 9]]
    years = np.arange(2027, 2031)
    industry = IndustryConfig()
    dates = [date.fromisoformat(s) for s in projects.target_date.dropna()]
    panel = draw_registered_panel(years, 24, 307, projects, industry.call_probability, dates)
    panel = replace(panel, called=np.zeros_like(panel.called))
    result = run_panel(panel, projects, (4000., 19000.), industry)
    repeated = frozen_dispatch(projects, panel, result, industry)
    assert not (result["market_t"] + result["contract_t"]).any()
    assert (repeated["potential_market_t"] + repeated["potential_contract_t"]).sum() > 0.
    for key, values in repeated.items():
        np.testing.assert_allclose(values, result[key], atol=1e-7)


@pytest.mark.parametrize("days, national_gap", [(30, 2_442_400.), (90, 7_327_200.)])
def test_contract_rolls_original_daily_certificates_only_for_available_signed_plants(days, national_gap):
    projects = load_projects().set_index("project_id").loc[
        ["ningmei", "shenhua_erdos", "hami", "ordos_upgrade"]].reset_index()
    # Hold even future plants artificially alive to exercise the July tender
    # gate separately from economic survival and initial registration.
    shape = (2, 1, 4)
    panel = Panel(np.array([2027]), {"event_margin": np.full((2, 1), -10000.)},
                  np.zeros((2, 1), bool), np.zeros(shape))
    rates = np.broadcast_to([10., 18., 1000., 20.], shape).copy()
    frozen = {"alive": np.ones(shape, bool), "signed": np.ones(shape, bool),
              "load": np.full(shape, .5), "certificate_tpd": rates}
    frozen["signed"][0, 0, 1] = False
    frozen["load"][1, 0, 1] = 1.
    scenario = IndustryConfig(window_days=days, demand_t=national_gap)
    offers = frozen_dispatch(projects, panel, frozen, scenario)
    assert not offers["potential_market_t"].any()
    np.testing.assert_array_equal(offers["certificate_tpd"], rates)
    np.testing.assert_allclose(offers["potential_contract_t"][:, 0, 0], 10 * days)
    assert not offers["potential_contract_t"][:, 0, 1:].any()
    # A binding residual shortage is shared pro rata after commercial clearing.
    capped = frozen_dispatch(projects, panel, frozen, replace(scenario, demand_t=5.))
    np.testing.assert_allclose(capped["potential_contract_t"].sum(axis=-1), 5.)


def test_longer_window_recomputes_uncontracted_market_response_and_charges_one_lag():
    projects = load_projects().iloc[[0]]
    shape = (1, 1, 1)
    panel = Panel(np.array([2027]), {"event_margin": np.full((1, 1), 100000.)},
                  np.zeros((1, 1), bool), np.zeros(shape))
    frozen = {"alive": np.ones(shape, bool), "signed": np.zeros(shape, bool),
              "load": np.full(shape, .5), "certificate_tpd": np.zeros(shape)}
    volumes = []
    asset = projects.iloc[0]
    for days in [30, 90]:
        cfg = IndustryConfig(window_days=days, demand_t=2_442_400. * days / 30)
        offers = frozen_dispatch(projects, panel, frozen, cfg)
        market = offers["potential_market_t"].item()
        expected = (asset.design_capacity_tpy / asset.operating_days * asset.diesel_share * .5
                    * (days - asset.response_days - cfg.market_extra_days))
        assert market == pytest.approx(expected)
        assert offers["potential_contract_t"].item() == 0.
        volumes.append(market)
    assert volumes[1] > 3 * volumes[0]
