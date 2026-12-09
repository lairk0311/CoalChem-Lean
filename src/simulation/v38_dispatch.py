"""Unexpected Hormuz calls against the contracts and fleet states of V3.7."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.industry_v36 import _Fleet, _validate_config, prepare_industry
from src.model.load_response import _allocate
from src.simulation.government_bellman import GovernmentBellman
from src.simulation.industry_experiments import POLICIES


def _check_v37(design, result, actions, validation, rates, industry, summary, original_choices):
    """Reconcile the original lottery outcomes and the fitted government's actions."""
    reference = summary.loc[design]
    actual = (result["market_t"] + result["contract_t"]).sum(axis=(1, 2)).mean()
    expected_spend = (result["capacity_payment_yuan"].sum(axis=2)
                      + industry.call_probability * rates[actions, 1]
                      * result["potential_contract_t"].sum(axis=2)).mean()
    np.testing.assert_allclose([actual, expected_spend],
                               [reference.actual_total_t, reference.expected_annual_spend_yuan],
                               rtol=2e-8, atol=1e-8, err_msg=f"{design} V3.7 historical replay")
    if design == "adaptive":
        for i, policy in enumerate(POLICIES):
            np.testing.assert_array_equal((actions == i).sum(axis=0),
                                          original_choices.loc[validation.years, policy])


def frozen_v37_designs(projects, train, calibration, validation, rates, industry, welfare, chain,
                       *, reference_dir=None):
    """Fit on the legacy task and yield each original design, project panel and action panel.

    Pass the dated V3.7 primary project set and its train/tune/validation panels in
    the same project order. reference_dir enables checks against the full archived
    V3.7 release when running its original seeds and sample sizes.
    """
    rates = np.asarray(rates, dtype=float)
    engine = prepare_industry(projects, train.years[0], rates, industry, margin_chain=chain)
    solver = GovernmentBellman(engine, rates, industry, welfare)
    fit = solver.select(solver.explore(train), calibration)
    if reference_dir is not None:
        folder = Path(reference_dir)
        summary = pd.read_csv(folder / "summary.csv").set_index("design")
        choices = pd.read_csv(folder / "choices.csv").pivot(index="year", columns="policy", values="paths")
    for k, design in enumerate((*POLICIES, "adaptive")):
        if design == "adaptive":
            result, actions = solver.evaluate(validation, fit.policy)
        else:
            result, actions = solver.evaluate_fixed(validation, k)
        if reference_dir is not None:
            _check_v37(design, result, actions, validation, rates, industry, summary, choices)
        yield design, result, actions


def frozen_dispatch(projects, panel, result, stress_config):
    """Clear one conditional call per path and year from frozen pre-call project decisions.

    Quantities are incremental qualified diesel tonnes above normal production.
    The tender uses the incumbent July 1 eligibility date for either window.
    For 90 days the original daily certificate rolls through the extra 60 days,
    with one mobilization and one call, bounded by post-commercial headroom.
    The crisis changes the shortage and window only. The event price is the
    original V3.7 July quotation throughout the event.
    """
    fleet = _Fleet(projects, stress_config)
    _validate_config(stress_config, len(projects))
    n_paths, n_years = panel.called.shape
    shape = (n_paths, n_years, len(projects))
    for field in ("alive", "signed", "load", "certificate_tpd"):
        if result[field].shape != shape:
            raise ValueError(f"{field} must have one entry per path, year and project.")
    certificates = result["certificate_tpd"]
    market = np.empty(shape)
    contract = np.empty(shape)
    for t, year in enumerate(panel.years):
        available = result["alive"][:, t, :].copy()
        available &= fleet.start_year <= year
        if year in fleet.calendars:
            available &= fleet.calendars[year][1]
        if stress_config.outage_index is not None:
            available[:, stress_config.outage_index] = False
        sales, _, headroom, _, _, residual_gap = fleet.book(
            panel.prices["event_margin"][:, t], result["load"][:, t, :], available,
        )
        certificate_t = certificates[:, t, :] * stress_config.window_days
        offer = np.minimum(certificate_t, headroom * result["signed"][:, t, :])
        market[:, t, :] = sales
        contract[:, t, :] = _allocate(offer, residual_gap[:, None])
    return {"certificate_tpd": certificates, "potential_market_t": market,
            "potential_contract_t": contract}
