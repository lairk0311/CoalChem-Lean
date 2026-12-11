"""Invariant signing distribution when prices, loads and contract terms stay fixed."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.load_response import LoadResponseGame
from src.simulation.capacity_experiments import PROJECTS
from src.simulation.load_phase import phase_conditions, phase_tariffs


def stationary_by_count(game, event, capacity_rate, output_rate):
    """Build the one-revision kernel on admissible identities, and pool only after solving."""
    eligible = event.certified_full_tpd[0, 0] > 0
    masks = np.flatnonzero(~(game.signed & ~eligible).any(axis=1))
    _, choose_m = game.revision_probabilities(event, 0, capacity_rate, output_rate)
    weights_by_edge, stay = game.revision_weights(choose_m)
    starts = np.eye(len(game.signed))[masks]
    transitions = game.advance_revision(starts, weights_by_edge, stay)
    kernel = transitions[:, masks]
    if not np.allclose(kernel.sum(axis=1), 1., rtol=0., atol=1e-12):
        raise ArithmeticError("A transition leaves the set of admissible signing states.")

    equations = kernel.T - np.eye(len(masks))
    equations[-1] = 1.
    target = np.zeros(len(masks))
    target[-1] = 1.
    weights = np.linalg.solve(equations, target)
    if (weights.min() < -1e-10 or not np.allclose(weights @ kernel, weights, rtol=0., atol=1e-11)
            or not np.isclose(weights.sum(), 1., atol=1e-11)):
        raise ArithmeticError("Invalid stationary signing distribution.")
    weights = np.maximum(weights, 0.)
    weights /= weights.sum()
    signed_count = game.signed[masks].sum(axis=1).astype(int)
    size = int(eligible.sum()) + 1
    return np.bincount(signed_count, weights=weights, minlength=size)


def run_stationary(tables_dir):
    tables = Path(tables_dir)
    game = LoadResponseGame(pd.read_csv(PROJECTS))
    rates = phase_tariffs(tables)
    records = []
    for condition, oil, coal, margin, event in phase_conditions(game):
        for policy, (capacity_rate, output_rate) in rates.items():
            mass = stationary_by_count(game, event, capacity_rate, output_rate)
            expected = float(np.arange(len(mass)) @ mass)
            for count, probability in enumerate(mass):
                records.append({"condition": condition, "oil_usd_per_bbl": oil, "coal_yuan_per_t": coal,
                                "unit_margin_yuan_t": margin, "policy": policy, "n_signed": count,
                                "stationary_probability": probability, "expected_signed_plants": expected})
    pd.DataFrame(records).to_csv(tables / "phase_stationary.csv", index=False,
                                 lineterminator="\n", float_format="%.12g")
