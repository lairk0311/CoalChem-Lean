"""Payoff revisions and certificate lapses reconcile with the original state process."""
import numpy as np
import pandas as pd

from src.model.load_response import LoadResponseGame
from src.simulation.capacity_experiments import PROJECTS, shared_panel
from src.simulation.load_flows import contract_flows, select_path


def test_flows_track_original_probabilities_and_distinguish_recognition():
    game = LoadResponseGame(pd.read_csv(PROJECTS))
    panel = shared_panel(n_paths=2, years=15)
    normal = game.normal_loads(panel.margins)
    event = game.event(panel.margins, normal, window_days=30, demand_t=20000)
    assert select_path(event) == 1
    fees = (8500., 0.)
    f = contract_flows(game, event, *fees)
    signed = game.simulate(event, *fees) @ game.signed
    np.testing.assert_allclose(f["end_signed"], signed, atol=1e-12)
    np.testing.assert_allclose(f["start_signed"][:, 1:], signed[:, :-1], atol=1e-12)
    np.testing.assert_allclose(f["credential_lapses"], f["start_signed"] *
                               (event.certified_full_tpd <= 0), atol=1e-12)
    np.testing.assert_allclose(f["voluntary_signings"] - f["voluntary_exits"] - f["credential_lapses"],
                               f["end_signed"] - f["start_signed"], atol=1e-12)
    assert np.all(f["start_signed"][:, 0] == 0.)
    assert np.all(f["voluntary_signings"] + f["voluntary_exits"] <= 1 + 1e-12)
    assert np.all(f["voluntary_exits"][event.certified_full_tpd <= 0] == 0.)
    assert f["credential_lapses"][1, 11].sum() > 0.
