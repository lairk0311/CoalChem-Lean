from math import comb

import numpy as np
import pandas as pd
from scipy.special import expit

from src.model.load_response import LoadResponseGame
from src.simulation.capacity_experiments import PROJECTS
from src.simulation.load_phase import phase_conditions
from src.simulation.load_stationary import stationary_by_count


def test_saturated_market_no_subsidy_has_independent_stationary_signing():
    model = LoadResponseGame(pd.read_csv(PROJECTS))
    event = next(e for _, _, _, m, e in phase_conditions(model) if np.isclose(m, 400.))
    assert np.isclose(event.market_delivery_t.sum(), event.demand_t)
    mass = stationary_by_count(model, event, 0., 0.)
    n = int(np.count_nonzero(event.certified_full_tpd))
    p = expit(-model.maintenance_cost / model.choice_scale)
    exact = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
    np.testing.assert_allclose(mass, exact, atol=1e-12)
