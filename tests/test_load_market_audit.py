"""Full design and holdout audit, with no saved tables or fitted contract rates."""
import numpy as np
import pandas as pd
import pytest

from src.model.load_response import LoadConfig, LoadResponseGame
from src.simulation.load_experiments import PROJECTS, SCENARIOS, shared_panel


@pytest.mark.parametrize("first_seed,n_paths", [(34001, 24), (35001, 48)])
def test_orders_are_profitable_and_meet_the_physical_balance(first_seed, n_paths):
    projects = pd.read_csv(PROJECTS)
    margins = shared_panel(n_paths, 15, first_seed).margins
    positive_count = 0
    for lag in (4., 2.):
        config = LoadConfig(market_extra_days=lag)
        model = LoadResponseGame(projects, config)
        base = model.normal_loads(margins)
        price = margins[:, :, None] + model.diesel_share * config.diesel_premium
        for days, demand in SCENARIOS:
            for outage in (None, int(np.argmax(model.capacities))):
                event = model.event(margins, base, days, demand, unavailable=outage)
                target, market = event.event_target_load, event.market_delivery_t
                # Reconstruct the receipt and cost of each actual purchase including
                # its full fixed mobilisation cost even if a project was rationed.
                unit_gain = np.divide(price - .5 * model.curvature * (target + base), model.diesel_share,
                                      out=np.zeros_like(base), where=model.diesel_share > 0)
                fixed = model.capacities * (config.event_switch_cost * (target - base)
                                            + config.event_restart_cost * ((base == 0) & (target > 0)))
                gain = market * unit_gain - (market > 0) * fixed
                assert np.all(gain >= -1e-6)
                np.testing.assert_allclose(gain, event.market_net_gain_yuan, atol=1e-6)
                assert np.all(market >= 0) and np.all(market <= event.market_offer_t + 1e-8)
                positive_count += np.count_nonzero(market > 0)

                # Physical balance for all 128 possible signed rosters, including
                # the empty roster. A shortfall is what even full use cannot cover.
                voluntary = market.sum(axis=-1, keepdims=True)
                headroom = np.einsum("pyi,si->pys", event.full_contract_offer_t, model.signed)
                shortage = np.maximum(demand - voluntary - headroom, 0.)
                contract = event.extra_by_plant.sum(axis=-1)
                assert np.all(event.extra_by_plant >= 0)
                np.testing.assert_allclose(contract, event.extra_delivery_t, atol=1e-8)
                np.testing.assert_allclose(voluntary + contract + shortage, demand, rtol=0, atol=1e-7)
    assert positive_count > 0
    print(f"First seed {first_seed}, {positive_count:,} accepted commercial plant/event orders.")
