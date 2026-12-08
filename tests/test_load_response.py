"""Physical and strategic invariants of the endogenous-load counterfactual."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.model.load_response import LoadConfig, LoadResponseGame


def game(config=LoadConfig(), n=2, large_capacity=33000.):
    return LoadResponseGame(pd.DataFrame({
        "design_capacity_tpy": [large_capacity, 16500.][:n],
        "diesel_share": [.6, .4][:n],
        "normal_load": [.8, .9][:n],
        "response_days": [2., 4.][:n],
        "operating_days": [330., 330.][:n],
    }), config)


def test_ordinary_load_hysteresis_shutdown_and_restart():
    model = game(n=1)
    margins = [[400., -1000., -1000., 400., 1500.],
               [400., 400., 400., 400., 1500.]]
    loads = model.normal_loads(margins)
    np.testing.assert_allclose(loads[0, :, 0], [.8, 0., 0., .56, 1.])
    np.testing.assert_allclose(loads[1, :, 0], [.8, .8, .8, .8, 1.])
    # With no switching friction, both histories choose the reference load.
    flexible = game(LoadConfig(switch_cost=0., restart_cost=0.), n=1)
    np.testing.assert_allclose(flexible.normal_loads(margins)[:, 3, 0], [.8, .8])


def test_market_first_priority_and_contract_tonnes_are_additional():
    model = game()
    margins = np.array([[400.]])
    base = model.normal_loads(margins)
    full = model.event(margins, base, 30, 1e6)
    np.testing.assert_allclose(full.event_target_load, 1.)
    # Market takes 6 and 8 days. Readiness saves four days on both plants.
    np.testing.assert_allclose(full.ordinary_diesel_t[0, 0], [1440., 540.])
    np.testing.assert_allclose(full.market_delivery_t[0, 0], [12 * 24., 2 * 22.])
    np.testing.assert_allclose(full.full_contract_offer_t[0, 0], [48., 8.])
    np.testing.assert_allclose(full.certified_full_tpd, full.full_contract_offer_t / 30.)
    constrained = model.event(margins, base, 30, 360.)
    np.testing.assert_allclose(constrained.extra_delivery_t[0, 0], [0., 28., 8., 28.])
    np.testing.assert_allclose(constrained.extra_by_plant[0, 0, -1], [24., 4.])
    for gap in (0., 15.75, 332.):
        covered = model.event(margins, base, 30., gap)
        np.testing.assert_allclose(covered.market_delivery_t.sum(axis=-1), gap)
        assert not covered.extra_by_plant.any()


def test_outage_redispatches_both_tiers_and_keeps_pre_event_certificate():
    model = game()
    margins = [[400.]]
    normal = model.normal_loads(margins)
    healthy = model.event(margins, normal, 30, 80.)
    outage = model.event(margins, normal, 30, 80., unavailable=0)
    np.testing.assert_allclose(healthy.market_delivery_t.sum(axis=-1), 80.)
    np.testing.assert_allclose(outage.market_delivery_t[0, 0], [0., 44.])
    np.testing.assert_allclose(outage.extra_by_plant[0, 0, -1], [0., 8.])
    np.testing.assert_allclose(outage.certified_tpd, healthy.certified_tpd)
    with pytest.raises(ValueError, match="healthy event"):
        model.simulate(outage, 2000., 1000.)


def test_recertification_removes_ineligible_and_cold_restart_respects_window():
    model = game()
    margins = [[400., 2000., -1500.]]
    loads = model.normal_loads(margins)
    event = model.event(margins, loads, 10, 1000.)
    assert event.certified_full_tpd[0, 0].min() > 0
    assert not event.certified_full_tpd[0, 1:].any()
    dist = model.simulate(event, 2000., 1000., initial_mask=3)
    np.testing.assert_allclose(dist.sum(axis=-1), 1.)
    np.testing.assert_allclose(dist[0, 1:, 0], 1.)
    assert not dist[0, 1:, 1:].any()
    longer = model.event(margins, loads, 30., 1e5)
    assert longer.certified_full_tpd[0, 2].min() > 0


def test_one_project_values_only_its_additional_contract_orders():
    config = LoadConfig(maintenance_cost=.4, choice_scale=.5, call_probability=.75)
    model = game(config, n=1)
    margins = [[400.]]
    load = model.normal_loads(margins)
    event = model.event(margins, load, 30, 300.)
    # Market supplies 288, leaving room for 12 of the 48 extra tonnes.
    np.testing.assert_allclose(event.extra_by_plant[0, 0, 1, 0], 12.)
    # While running at full load for four extra days, incremental mixed product
    # earns 760 - 0.5*500*(1+.8) per tonne, or that amount /.6 per diesel tonne.
    unit_gain = (400 + .6 * 600 - .5 * 500 * (1. + .8)) / .6
    np.testing.assert_allclose(event.incremental_margin, unit_gain)
    gain = (2000. * 48. / 30. + .75 * 12. * (unit_gain + 100.)) / 33000. - .4
    probability = model.simulate(event, 2000., 100.)
    np.testing.assert_allclose(probability[0, 0, 1], expit(gain / .5))


def test_same_speed_and_same_target_leave_no_certificate():
    model = game(LoadConfig(market_extra_days=0.))
    margins = [[400.]]
    event = model.event(margins, model.normal_loads(margins), 30., 10000.)
    np.testing.assert_allclose(event.event_target_load, 1.)
    assert not event.certified_tpd.any()
    assert not event.extra_delivery_t.any()


def test_faster_voluntary_response_keeps_cold_restart_cost_and_private_losses():
    faster = game(LoadConfig(market_extra_days=2.), n=1)
    margins = [[-2000.]]
    idle = faster.normal_loads(margins)
    np.testing.assert_allclose(idle, 0.)
    # Two preparation days, plus a twelve-day cold restart for a signed plant.
    cold = faster.event(margins, idle, 14., 1.)
    assert not cold.full_contract_offer_t.any()
    event = faster.event(margins, idle, 30., 1.)
    assert not event.event_target_load.any()
    np.testing.assert_allclose(event.extra_by_plant[0, 0, 1, 0], 1.)
    np.testing.assert_allclose(event.incremental_margin, (-2000 + .6 * 600 - 250) / .6)
    np.testing.assert_allclose(event.extra_activation_cost, 33000 * (1. + 1.5))
    # With positive but tiny dispatch the full extra mobilisation cost applies.
    delta = (.12 * (event.incremental_margin.item() - event.extra_activation_cost.item())
             / 33000 - 2.)
    np.testing.assert_allclose(faster.simulate(event, 0., 0.)[0, 0, 1], expit(delta / .8))


def test_undersized_commercial_orders_declined_and_startup_charged_once():
    model = game()
    margins = [[400.]]
    normal = model.normal_loads(margins)
    # Full-price market offers would be 288 and 44 t. A 1 t order cannot
    # cover either activation; both contractual offers start from ordinary load.
    tiny = model.event(margins, normal, 30., 1.)
    assert (tiny.market_offer_t > 0).all()
    assert not tiny.market_delivery_t.any()
    assert not tiny.market_net_gain_yuan.any()
    np.testing.assert_allclose(tiny.full_contract_offer_t[0, 0], [336., 52.])
    np.testing.assert_allclose(tiny.extra_activation_cost[0, 0], [6600., 1650.])
    np.testing.assert_allclose(tiny.extra_delivery_t[0, 0, -1], 1.)
    # The smaller plant can accept 10 t by itself. No contractual top-up.
    moderate = model.event(margins, normal, 30., 10.)
    np.testing.assert_allclose(moderate.market_delivery_t[0, 0], [0., 10.])
    np.testing.assert_allclose(moderate.extra_activation_cost[0, 0], [6600., 0.])
    np.testing.assert_allclose(moderate.full_contract_offer_t[0, 0], [336., 42.])
    np.testing.assert_allclose(moderate.market_net_gain_yuan[0, 0], [0., 10 * (544 + 4/9) - 1650.])
    assert not moderate.extra_delivery_t.any()


def test_commercial_dispatch_individual_rationality_and_gap_conservation():
    model = game()
    margins = [[400., -200., 900., 350.], [400., 700., -100., 400.]]
    normal = model.normal_loads(margins)
    for demand in (0., 1., 3., 7., 19., 100., 170., 3000.):
        event = model.event(margins, normal, 30., demand)
        assert (event.market_net_gain_yuan >= 0).all()
        assert (event.market_delivery_t <= event.market_offer_t).all()
        np.testing.assert_array_less(event.market_delivery_t.sum(axis=-1)[..., None]
                                     + event.extra_delivery_t, demand + 1e-8)
        # Every paid contractual tonne is additional and physically offered.
        assert (event.extra_by_plant <= event.full_contract_offer_t[..., None, :] + 1e-10).all()
        assert not event.extra_by_plant[:, :, 0, :].any()


def test_rejected_large_quote_allows_smaller_offer_and_then_contract_top_up():
    model = game(large_capacity=3_300_000.)
    margins = [[400.]]
    event = model.event(margins, model.normal_loads(margins), 30., 80.)
    # Even the entire 80 t gap cannot justify commercial activation at the
    # large plant. Its obligation under M can cover the remaining 36 t.
    np.testing.assert_allclose(event.market_delivery_t[0, 0], [0., 44.])
    np.testing.assert_allclose(event.extra_activation_cost[0, 0], [660000., 0.])
    np.testing.assert_allclose(event.extra_by_plant[0, 0, 1], [36., 0.])
    np.testing.assert_allclose(event.extra_by_plant[0, 0, 2], [0., 8.])
