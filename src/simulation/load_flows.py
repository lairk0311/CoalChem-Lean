"""Annual gross M/N transitions for an explicitly selected V3.5 price path."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.load_response import LoadResponseGame
from src.simulation.capacity_experiments import POLICIES, PROJECTS, shared_panel
from src.simulation.load_phase import DEMAND_T, WINDOW_DAYS, phase_tariffs


def select_path(event):
    """First ordered design seed covering three ex ante physical conditions."""
    eligible = (event.certified_full_tpd > 0).any(axis=-1)
    market_fills = event.market_delivery_t.sum(axis=-1) >= event.demand_t - 1e-7
    candidates = np.flatnonzero((~eligible).any(axis=1)
                                & (eligible & market_fills).any(axis=1)
                                & (eligible & ~market_fills).any(axis=1))
    if not len(candidates):
        raise ValueError("No design path covers the three required physical conditions.")
    return int(candidates[0])


def contract_flows(model, event, capacity_rate, output_rate):
    """Exact expected counts of gross transitions, disaggregated by firm.

    Each firm can revise repeatedly (seven selections with replacement).
    Mandatory lapses take place before the voluntary revisions in each year.
    """
    paths, years, states = event.certified_tpd.shape
    n = model.signed.shape[1]
    probability = np.zeros((paths, states))
    probability[:, 0] = 1.
    flows = {field: np.zeros((paths, years, n)) for field in (
        "start_signed", "credential_lapses", "voluntary_signings", "voluntary_exits", "end_signed")}
    for year in range(years):
        start = probability @ model.signed
        eligible = event.certified_full_tpd[:, year] > 0
        probability = model.recertify(probability, eligible)
        lapses = start * ~eligible
        _, choose_m = model.revision_probabilities(event, year, capacity_rate, output_rate)
        weights, stay = model.revision_weights(choose_m)
        entering = np.where(model.signed, 0., choose_m) / n
        leaving = np.where(model.signed, 1. - choose_m, 0.) / n
        for _ in range(n):
            flows["voluntary_signings"][:, year] += np.einsum("ps,psi->pi", probability, entering)
            flows["voluntary_exits"][:, year] += np.einsum("ps,psi->pi", probability, leaving)
            probability = model.advance_revision(probability, weights, stay)
        flows["start_signed"][:, year] = start
        flows["credential_lapses"][:, year] = lapses
        flows["end_signed"][:, year] = probability @ model.signed
    total = (flows["start_signed"] + flows["voluntary_signings"]
             - flows["credential_lapses"] - flows["voluntary_exits"])
    if not np.allclose(total, flows["end_signed"], rtol=0, atol=1e-11):
        raise ArithmeticError("Every project must balance opening and closing participation.")
    return flows


def run_load_flows(tables_dir):
    """Use the reference 24-path design panel and its published 30-day tariffs."""
    output = Path(tables_dir)
    projects = pd.read_csv(PROJECTS)
    model = LoadResponseGame(projects)
    panel = shared_panel()
    loads = model.normal_loads(panel.margins)
    design_event = model.event(panel.margins, loads, WINDOW_DAYS, DEMAND_T)
    index = select_path(design_event)
    prices = panel.margins[index:index+1]
    normal = loads[index:index+1]
    event = model.event(prices, normal, WINDOW_DAYS, DEMAND_T)
    fees = phase_tariffs(output)
    project_rows, annual_rows = [], []
    for policy in POLICIES:
        stats = contract_flows(model, event, *fees[policy])
        for year in range(prices.shape[1]):
            context = {"price_seed": panel.first_seed + index, "year": year + 1, "policy": policy}
            quantities = {key: a[0, year] for key, a in stats.items()}
            eligible = event.certified_full_tpd[0, year] > 0
            for i, project_id in enumerate(projects.project_id):
                project_rows.append({**context, "project_id": project_id, "eligible": int(eligible[i]),
                                     "ordinary_load": normal[0, year, i],
                                     **{key: v[i] for key, v in quantities.items()}})
            market = event.market_delivery_t[0, year].sum()
            annual_rows.append({
                **context, "unit_margin_yuan_per_t": prices[0, year], "window_days": WINDOW_DAYS,
                "demand_t": DEMAND_T, "eligible_projects": eligible.sum(),
                "at_full_load": (normal[0, year] == 1).sum(), "temporarily_idle": (normal[0, year] == 0).sum(),
                "market_only_t": market, "gap_after_market_t": max(DEMAND_T - market, 0.),
                **{key: v.sum() for key, v in quantities.items()},
            })
    annual, by_project = pd.DataFrame(annual_rows), pd.DataFrame(project_rows)
    annual.to_csv(output / "flow_annual.csv", index=False, lineterminator="\n", float_format="%.10g")
    by_project.to_csv(output / "flow_projects.csv", index=False, lineterminator="\n", float_format="%.10g")
    return annual, by_project
