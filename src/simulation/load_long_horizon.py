"""Sixty-year extension of the paired 30-day diesel experiment at its posted rates."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.load_response import LoadResponseGame
from src.simulation.capacity_experiments import FIRST_SEED, POLICIES, PROJECTS, shared_panel
from src.simulation.load_phase import DEMAND_T, WINDOW_DAYS, phase_tariffs


def run_long_horizon(tables_dir, *, years=60, n_paths=24):
    """Follow the original seeds and contract terms past the 15-year design panel.

    Expected extra tonnes integrate the call probability; the separately reported
    call-calendar total uses the common simulated event years. Both integrate the
    exact probability distribution over the finite set of signed-project states.
    """
    folder = Path(tables_dir)
    rates = phase_tariffs(folder)
    projects = pd.read_csv(PROJECTS)
    model = LoadResponseGame(projects)
    panel = shared_panel(n_paths=n_paths, years=years, first_seed=FIRST_SEED)
    loads = model.normal_loads(panel.margins)
    event = model.event(panel.margins, loads, WINDOW_DAYS, DEMAND_T)
    eligible = event.certified_full_tpd > 0
    if not np.all(eligible[:, 0] == eligible[0, 0]):
        raise ValueError("The two initial conditions require common first-year prices and eligibility.")
    full_mask = int(np.dot(eligible[0, 0], 1 << np.arange(len(projects))))
    count = model.signed.sum(axis=1)
    eligible_count = eligible.sum(axis=-1)
    price_path = panel.prices.loc[panel.prices.price_seed == FIRST_SEED].set_index("year")
    market = event.market_delivery_t.sum(axis=-1)
    example_rows, annual_rows, initial_rows = [], [], []
    baseline = None
    for policy in POLICIES:
        capacity_rate, output_rate = rates[policy]
        dist = model.simulate(event, capacity_rate, output_rate, initial_mask=0)
        alternate = model.simulate(event, capacity_rate, output_rate, initial_mask=full_mask)
        signed = dist @ count
        tv = .5 * np.abs(dist - alternate).sum(axis=-1)
        alternate_signed = alternate @ count
        contracted = np.einsum("pys,pys->py", dist, event.extra_delivery_t)
        certified = np.einsum("pys,pys->py", dist, event.certified_tpd)
        spend = capacity_rate * certified + model.call_probability * output_rate * contracted
        if policy == "S0":
            baseline = contracted
        # All regimes share the same commercial dispatch, so it cancels in the paired gain.
        gain = contracted - baseline
        expected = model.call_probability * gain
        calendar = panel.calls * gain
        cumulative_expected = expected.mean(axis=0).cumsum()
        cumulative_calendar = calendar.mean(axis=0).cumsum()
        for j in range(years):
            year = j + 1
            annual_rows.append({
                "policy": policy, "year": year, "n_paths": n_paths,
                "contracted_projects": signed[:, j].mean(),
                "eligible_projects": eligible_count[:, j].mean(),
                "no_contract_probability": dist[:, j, 0].mean(),
                "certified_tpd": certified[:, j].mean(), "market_only_t": market[:, j].mean(),
                "total_delivery_t": (market[:, j] + contracted[:, j]).mean(),
                "conditional_extra_vs_s0_t": gain[:, j].mean(),
                "expected_annual_extra_vs_s0_t": expected[:, j].mean(),
                "cumulative_expected_extra_vs_s0_t": cumulative_expected[j],
                "cumulative_calendar_extra_vs_s0_t": cumulative_calendar[j],
                "expected_spend_yuan": spend[:, j].mean(),
            })
            row = {
                "policy": policy, "year": year, "price_seed": FIRST_SEED,
                "oil_usd_per_bbl": price_path.at[year, "oil_usd_per_bbl"],
                "coal_yuan_per_t": price_path.at[year, "coal_yuan_per_t"],
                "unit_margin_yuan_t": panel.margins[0, j], "called": int(panel.calls[0, j]),
                "eligible_projects": eligible_count[0, j], "contracted_projects": signed[0, j],
                "total_delivery_t": market[0, j] + contracted[0, j],
                "conditional_extra_vs_s0_t": gain[0, j],
            }
            for k in range(len(projects) + 1):
                row[f"prob_{k}_signed"] = dist[0, j, count == k].sum()
            example_rows.append(row)
            initial_rows.append({
                "policy": policy, "year": year, "n_paths": n_paths,
                "initial_eligible_projects": eligible[0, 0].sum(),
                "signed_from_empty": signed[:, j].mean(),
                "signed_from_all_eligible": alternate_signed[:, j].mean(),
                "mean_total_variation": tv[:, j].mean(),
                "max_total_variation": tv[:, j].max(),
            })
    tables = {"long_annual": pd.DataFrame(annual_rows),
              "long_example_path": pd.DataFrame(example_rows),
              "long_initial_conditions": pd.DataFrame(initial_rows)}
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    return tables
