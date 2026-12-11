"""Information timing, stock flows and physically additional reserve accounting."""
from dataclasses import replace

import numpy as np
import pytest

from src.model.industry_v36 import IndustryConfig, _Fleet, load_projects, simulate_industry
from src.model.load_response import LoadResponseGame


CHAIN = (np.array([-np.inf, 0., np.inf]), np.array([-500., 500.]), np.eye(2))


def trial(projects, margins, cfg=IndustryConfig(), *, realized=None, event=None,
          forecasts=None, calls=None, a=0., s=0., chain=CHAIN, year=2027):
    margins = np.atleast_2d(np.array(margins, dtype=float))
    p, t = margins.shape
    if calls is None:
        calls = np.ones_like(margins, bool)
    return simulate_industry(
        projects, range(year, year+t), margins, margins if realized is None else realized,
        margins if event is None else event, calls,
        np.random.default_rng(3501).random((p,t,len(projects))), a, s, cfg,
        margin_chain=chain, expected_event_margin=margins if forecasts is None else forecasts,
    )


def test_roster_rolls_in_only_named_completions_and_reconciles_physical_stock():
    plants = load_projects()
    assert plants.iloc[:7].design_capacity_tpy.sum() == 8_590_000
    assert plants.loc[plants.pipeline, "commission_year"].tolist() == [2028, 2030, 2031]
    out = trial(plants, np.full(14, 1500.))
    np.testing.assert_array_equal(out["alive"].sum(-1)[0,:6], [7,8,8,9,10,10])
    assert out["retired"].sum() == 2
    np.testing.assert_array_equal(np.diff(out["alive"].sum(-1)[0], prepend=7),
                                  (out["commissioned"].astype(int) - out["declined_entry"]
                                   - out["closed"] - out["retired"]).sum(-1)[0])


def test_closure_absorbing_and_pipeline_failure_separate_from_incumbent_exit():
    plants = load_projects().iloc[[0,7]]
    out = trial(plants, [-1000., -1000., 1000.])
    np.testing.assert_array_equal(out["closed"][0], [[1,0],[0,0],[0,0]])
    np.testing.assert_array_equal(out["declined_entry"][0], [[0,0],[0,1],[0,0]])
    assert not out["alive"].any()
    np.testing.assert_allclose(out["liquidation_cash_yuan"].sum((0,1)),
                               IndustryConfig().salvage * plants.design_capacity_tpy)


def test_waiting_option_lock_and_annual_daily_account_reconcile():
    plants = load_projects().iloc[[0]]
    recovery = (CHAIN[0], CHAIN[1], np.array([[0.,1.],[0.,1.]]))
    margin = np.array([[-1000., 1500., 1500.]])
    realization = np.array([[-300., -2600., 2400.]])
    cfg = IndustryConfig()
    out = trial(plants, margin, cfg, realized=realization, chain=recovery)
    assert out["alive"].all() and out["load"][0,0,0] == 0 and out["load"][0,1,0] > 0
    # Realized year 2 loss cannot reverse its locked production plan.
    changed = trial(plants, margin, cfg, realized=-realization, event=-realization, chain=recovery)
    for name in ("load","alive","signed","value_over_exit","gain_M_minus_N"):
        np.testing.assert_allclose(out[name], changed[name], equal_nan=True)
    u = out["load"][0,:,0]
    prior = np.r_[plants.normal_load.item(), u[:-1]]
    k = plants.design_capacity_tpy.item()
    daily_account = []
    for j, q in enumerate(u):
        # Two daily price regimes differing by 100; year 2 is leap year 2028.
        days = 366 if j == 1 else 365
        prices = realization[0,j] + np.linspace(-100., 100., days)
        curvature = cfg.reference_margin / plants.normal_load.item()
        charge = cfg.active_fixed_cost if q else cfg.idle_fixed_cost
        daily = (q*prices - .5*curvature*q*q - charge) * k / days
        daily[0] -= k*(cfg.switch_cost*abs(q-prior[j]) + cfg.restart_cost*(prior[j]==0 and q>0))
        daily_account.append(daily.sum())
    np.testing.assert_allclose(out["ordinary_cash_yuan"][0,:,0], daily_account)


def test_commercial_and_contract_book_reproduces_v35_on_same_survivors():
    plants = load_projects().iloc[[0,1,3]]
    f = _Fleet(plants, IndustryConfig(demand_t=20000))
    base = np.array([[.9,.9,.85],[0.,.63,.595],[.63,0.,0.]])
    price = np.array([400.,200.,-450.])
    modern = f.book(price, base, np.ones_like(base,bool))
    benchmark = LoadResponseGame(plants).event(price[:,None], base[:,None], 30, 20000.)
    for actual, old in zip(modern[:5], [benchmark.market_delivery_t, benchmark.market_net_gain_yuan,
                                         benchmark.full_contract_offer_t, benchmark.incremental_margin,
                                         benchmark.extra_activation_cost]):
        np.testing.assert_allclose(actual, old[:,0], atol=1.e-7)


def test_policy_covers_only_accredited_incremental_tonnes_and_cash_reconciles():
    plants = load_projects().iloc[[0,1,3]]
    m = np.full((1,3), 180.)
    e = np.array([[1200., -1000., 600.]])
    called = np.array([[True, False, True]])
    out = trial(plants, m, realized=m, event=e, a=1e5, s=200., calls=called)
    assert out["signed"].any()
    assert np.all(out["potential_contract_t"] <= 30*out["certificate_tpd"] + 1e-9)
    assert np.all((out["potential_market_t"]+out["potential_contract_t"]).sum(-1) <= 20000.+1e-8)
    np.testing.assert_allclose(out["market_t"], called[:,:,None]*out["potential_market_t"])
    np.testing.assert_allclose(out["contract_t"], called[:,:,None]*out["potential_contract_t"])
    np.testing.assert_allclose(out["capacity_payment_yuan"], 1e5*out["certificate_tpd"])
    np.testing.assert_allclose(out["delivery_payment_yuan"], 200.*out["contract_t"])
    outage = trial(plants, m, replace(IndustryConfig(),outage_index=0), event=e, a=1e5, s=200.)
    np.testing.assert_array_equal(outage["signed"], out["signed"])
    np.testing.assert_allclose(outage["certificate_tpd"], out["certificate_tpd"])
    assert not (outage["potential_market_t"][:,:,0] + outage["potential_contract_t"][:,:,0]).any()


def test_policy_can_save_project_only_when_a_viable_option_exists():
    plants = load_projects().iloc[[0]].copy()
    cfg = IndustryConfig(idle_fixed_cost=200., active_fixed_cost=400., salvage=20.)
    # Last service year: tomorrow there is only net salvage, no phantom perpetuity.
    plants["first_unavailable_year"] = 2028
    project_k = plants.design_capacity_tpy.item()
    noaid = trial(plants, [-500., 500.], cfg)
    backed = trial(plants, [-500., 500.], cfg, a=5_000_000.)
    assert noaid["value_over_exit"][0,0,0] < 0 and noaid["closed"][0,0,0]
    assert backed["value_over_exit"][0,0,0] > 0 and backed["signed"][0,0,0]
    assert backed["retired"][0,1,0] and not backed["closed"][0,1,0]
    assert backed["liquidation_cash_yuan"][0,1,0] == pytest.approx(cfg.salvage*project_k)


def test_exit_changes_remaining_commercial_orders_and_zero_rate_contracts_can_be_chosen():
    plants = load_projects().iloc[[0,1]]
    f = _Fleet(plants, IndustryConfig(window_days=30., demand_t=5000.))
    base = np.array([[.63,.63]])
    all_open = f.book(np.array([400.]), base, np.array([[True,True]]))
    survivor = f.book(np.array([400.]), base, np.array([[False,True]]))
    assert survivor[0][0,0] == 0.
    assert survivor[1][0,0] == 0.
    assert survivor[0][0,1] > all_open[0][0,1]
    singleton = _Fleet(plants.iloc[1:], f.cfg).book(np.array([400.]), base[:,1:], np.array([[True]]))
    for field in (0, 1, 2):
        np.testing.assert_allclose(singleton[field][:,0], survivor[field][:,1])
    cfg = IndustryConfig(maintenance_cost=0., diesel_premium=1500.)
    m = np.tile(200., (12,1))
    zero_rate = trial(plants, m, cfg)
    assert zero_rate["signed"].any()
    assert not (zero_rate["capacity_payment_yuan"]+zero_rate["delivery_payment_yuan"]).any()


def test_value_equality_keeps_plant_and_distinguishes_liquidation_from_short_shutdown():
    plants = load_projects().iloc[[2]].copy()  # unqualified
    plants["first_unavailable_year"] = 2028
    cfg = IndustryConfig(salvage=0., active_fixed_cost=999., idle_fixed_cost=0., switch_cost=0.)
    r = trial(plants, [-900., -900.], cfg)
    assert r["value_over_exit"][0,0,0] == 0.
    assert r["load"][0,0,0] == 0 and r["alive"][0,0,0]
    assert not r["closed"].any() and r["retired"][0,1,0]


def test_false_inputs_do_not_silently_change_call_timing():
    with pytest.raises(ValueError, match="Call indicators"):
        trial(load_projects().iloc[:1], [100.], calls=np.array([[np.nan]]))
