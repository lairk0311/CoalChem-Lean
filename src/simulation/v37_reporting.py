"""Paired annual, project and lifetime reports for V3.7."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.government_v37 import government_accounts
from src.simulation.industry_experiments import POLICIES, plant_arrays, summarize_delta


DESIGNS = (*POLICIES, "adaptive")


def _previous(actions):
    return np.column_stack((np.full(actions.shape[0], -1), actions[:, :-1]))


def _annual_metrics(panel, projects, result, actions, rates, industry, welfare):
    plant = plant_arrays(projects, result, panel.years[0])
    coverage = result.get("operating_fraction", 1.)
    plant["live_year_fraction"] = plant["alive_projects"] * coverage
    plant["signed_year_fraction"] = plant["signed_projects"] * coverage
    plant["capacity_year_mty"] = plant["capacity_mty"] * coverage
    previous = _previous(actions)
    terms = rates[actions]
    books = government_accounts(result, previous, actions, (terms[:, :, 0], terms[:, :, 1]),
                                industry.call_probability, welfare)
    industry_values = {key: value.sum(axis=-1) for key, value in plant.items()}
    active = plant["alive_projects"]
    initial = projects.commission_year.to_numpy() < panel.years[0]
    previous_alive = np.concatenate((np.broadcast_to(initial, (len(actions), 1, len(projects))),
                                     active[:, :-1, :]), axis=1)
    stock_delta = active.astype(int) - previous_alive.astype(int)
    flows = plant["entries"].astype(int) - plant["closed"].astype(int) - plant["retired"].astype(int)
    if not np.array_equal(stock_delta, flows):
        raise ArithmeticError("Project openings, economic closures and retirements must reconcile.")
    if np.any(industry_values["total_t"] > industry.demand_t + 1e-8):
        raise ArithmeticError("Actual deliveries exceeded the call shortage.")
    np.testing.assert_allclose(industry_values["spend_yuan"], books.realized_spend)
    metrics = {**industry_values, "expected_spend_yuan": books.expected_spend,
               "expected_welfare_yuan": books.expected_welfare,
               "welfare_yuan": books.realized_welfare, "expected_delivery_t": books.expected_delivery,
               "capacity_payment_yuan": books.capacity_payment,
               "expected_output_payment_yuan": books.expected_output_payment,
               "output_payment_yuan": books.realized_output_payment,
               "readiness_cost_yuan": books.readiness_cost,
               "switch_cost_yuan": books.switch_cost,
               "switched": (previous >= 0) & (previous != actions),
               "call": panel.called}
    return metrics, plant


def _lifetime(metrics, settings):
    weights = settings.discount ** np.arange(metrics["total_t"].shape[1])
    expected_delivery_pv = metrics["expected_delivery_t"] @ weights
    expected_benefit = settings.avoided_loss_per_t * expected_delivery_pv
    resource_cost = settings.emergency_resource_cost_per_t * expected_delivery_pv
    readiness_cost = metrics["readiness_cost_yuan"] @ weights
    switch_cost = metrics["switch_cost_yuan"] @ weights
    finance_cost = settings.finance_cost_share * (metrics["expected_spend_yuan"] @ weights)
    expected_net = metrics["expected_welfare_yuan"] @ weights
    np.testing.assert_allclose(expected_net, expected_benefit - resource_cost - readiness_cost
                               - switch_cost - finance_cost, atol=1e-6)
    return {
        "actual_total_t": metrics["total_t"].sum(axis=1),
        "expected_total_t": metrics["expected_delivery_t"].sum(axis=1),
        "market_t": metrics["market_t"].sum(axis=1),
        "contract_t": metrics["contract_t"].sum(axis=1),
        "capacity_mty_years": metrics["capacity_year_mty"].sum(axis=1),
        "entries": metrics["entries"].sum(axis=1),
        "first_productions": metrics["first_productions"].sum(axis=1),
        "closed": metrics["closed"].sum(axis=1),
        "retired": metrics["retired"].sum(axis=1),
        "declined_entry": metrics["declined_entry"].sum(axis=1),
        "signed_project_years": metrics["signed_year_fraction"].sum(axis=1),
        "switch_count": metrics["switched"].sum(axis=1),
        "annual_spend_yuan": metrics["spend_yuan"].mean(axis=1),
        "expected_annual_spend_yuan": metrics["expected_spend_yuan"].mean(axis=1),
        "welfare_npv_yuan": metrics["welfare_yuan"] @ weights,
        "expected_welfare_npv_yuan": expected_net,
        "expected_avoided_shortage_npv_yuan": expected_benefit,
        "expected_incremental_resource_npv_yuan": resource_cost,
        "readiness_cost_npv_yuan": readiness_cost,
        "switch_cost_npv_yuan": switch_cost,
        "expected_finance_cost_npv_yuan": finance_cost,
    }


def _annual_rows(years, entries, s0):
    rows = []
    for design, step in entries.items():
        difference = step["total_t"] - s0["total_t"]
        expected_difference = step["expected_delivery_t"] - s0["expected_delivery_t"]
        cumulative = difference.cumsum(axis=1)
        for i, year in enumerate(years):
            uncertainty = summarize_delta({}, "", cumulative[:, i])
            rows.append({
                "year": year, "design": design, **{k: x[:, i].mean() for k, x in step.items()},
                "extra_vs_S0_t": difference[:, i].mean(),
                "expected_extra_vs_S0_t": expected_difference[:, i].mean(),
                "cumulative_extra_vs_S0_t": uncertainty["mean"],
                "cumulative_extra_vs_S0_lo": uncertainty["lo"],
                "cumulative_extra_vs_S0_hi": uncertainty["hi"],
            })
    return rows


def _choice_tables(panel, actions):
    previous = _previous(actions)
    choice_rows, switch_rows = [], []
    for column, year in enumerate(panel.years):
        chosen = actions[:, column]
        prior = previous[:, column]
        for k, name in enumerate(POLICIES):
            choose = chosen == k
            observed_margin = panel.prices["expected_margin"][choose, column]
            choice_rows.append({
                "year": year, "policy": name, "share": choose.mean(), "paths": choose.sum(),
                "switched_share": ((prior >= 0) & (prior != chosen)).mean(),
                "mean_forecast_margin_if_chosen": observed_margin.mean() if choose.any() else np.nan,
            })
            if column == 0:
                continue
            for j, old in enumerate(POLICIES):
                frequency = (prior == j).sum()
                moves = ((prior == j) & choose).sum()
                switch_rows.append({"year": year, "from_policy": old, "to_policy": name, "paths": moves,
                                    "share": moves/len(actions),
                                    "share_given_previous": moves/frequency if frequency else np.nan})
    return choice_rows, switch_rows


def _project_rows(projects, arrays):
    rows = []
    baseline = arrays["S0"]
    for design, data in arrays.items():
        for i, asset in enumerate(projects.itertuples(index=False)):
            live_years = data["live_year_fraction"][:, :, i]
            extra_years = live_years - baseline["live_year_fraction"][:, :, i]
            extra_supply = data["total_t"][:, :, i] - baseline["total_t"][:, :, i]
            rows.append({
                "design": design, "project_id": asset.project_id,
                "nameplate_tpy": asset.design_capacity_tpy,
                "candidate": bool(asset.pipeline),
                "actual_diesel_t": data["total_t"][:, :, i].sum(axis=1).mean(),
                "market_t": data["market_t"][:, :, i].sum(axis=1).mean(),
                "contract_t": data["contract_t"][:, :, i].sum(axis=1).mean(),
                "mean_alive_years": live_years.sum(axis=1).mean(),
                "extra_alive_years_vs_S0": extra_years.sum(axis=1).mean(),
                "extra_diesel_t_vs_S0": extra_supply.sum(axis=1).mean(),
                "entry_probability": data["entries"][:, :, i].any(axis=1).mean() if asset.pipeline else np.nan,
                "first_production_probability": data["first_productions"][:, :, i].any(axis=1).mean() if asset.pipeline else np.nan,
                "closed_probability": data["closed"][:, :, i].any(axis=1).mean(),
                "retired_probability": data["retired"][:, :, i].any(axis=1).mean(),
            })
    return rows


def _project_calendar_rows(panel, projects, arrays):
    from src.model.projects_v37 import opening_calendar

    rows = []
    for t, year in enumerate(panel.years):
        share, by_call = opening_calendar(projects, year)
        for design, data in arrays.items():
            for i, asset in enumerate(projects.itertuples(index=False)):
                rows.append({
                    "year": year, "design": design, "project_id": asset.project_id,
                    "project_name": asset.project_name, "status": asset.status,
                    "target_date": asset.target_date,
                    "design_tpy": asset.design_capacity_tpy, "diesel_share": asset.diesel_share,
                    "diesel_share_basis": asset.diesel_share_basis,
                    "registered_by_year_end": int(year >= asset.commission_year),
                    "registered_by_july_call": int(by_call[i]),
                    "calendar_fraction": share[i],
                    **{key: data[key][:, t, i].mean() for key in (
                        "entries", "declined_entry", "alive_projects", "first_productions",
                        "eligible_projects", "signed_projects", "closed", "retired", "production_mty",
                        "live_year_fraction", "signed_year_fraction", "capacity_year_mty",
                        "certificate_tpd", "potential_total_t", "market_t", "contract_t", "total_t", "spend_yuan",
                    )},
                })
    return rows


def _supply_sources(result, reference, names):
    alive, other_alive = result["alive_projects"], reference["alive_projects"]
    delivered, other_delivered = result["total_t"], reference["total_t"]
    common = ((alive & other_alive) * (delivered - other_delivered)).sum(axis=(1, 2))
    retained = (delivered * ~other_alive).sum(axis=(1, 2))
    lost = (other_delivered * ~alive).sum(axis=(1, 2))
    np.testing.assert_allclose(common + retained - lost, (delivered - other_delivered).sum(axis=(1, 2)), atol=1e-8)
    return [summarize_delta(names, k, a) for k, a in
            (("common_stock_t", common), ("only_policy_stock_t", retained), ("only_reference_stock_t", lost))]


def verify_v36_baselines(published, lifetime):
    """Require common-random-number controls to recover the published physical totals."""
    source = published.query("scenario == 'central'").set_index("policy")
    for policy in POLICIES:
        for key, old in (("actual_total_t", "total_t"), ("capacity_mty_years", "capacity_mty_years"),
                         ("entries", "entries"), ("closed", "closed"), ("retired", "retired")):
            if not np.isclose(lifetime[policy][key].mean(), source.loc[policy, old], rtol=1e-8, atol=1e-8):
                raise ArithmeticError(f"Fixed {policy} no longer matches V3.6 for {key}.")


def report_experiments(dest, panel, projects, designs, rates, industry, welfare, *, published_levels=None):
    """Write paired holdout summaries. A path, rather than a year, is the sampling unit."""
    annual, project_years = {}, {}
    for design in DESIGNS:
        result, actions = designs[design]
        annual[design], project_years[design] = _annual_metrics(panel, projects, result, actions, rates, industry, welfare)
    lifetime = {design: _lifetime(metrics, welfare) for design, metrics in annual.items()}
    if published_levels is not None:
        verify_v36_baselines(published_levels, lifetime)
    summary, comparisons, sources = [], [], []
    actual_call_gaps = panel.called.sum() * industry.demand_t
    for design, values in lifetime.items():
        summary.append({
            "design": design, "validation_paths": len(panel.called), "years": len(panel.years),
            "budget_target_yuan": welfare.gross_budget_per_year,
            "actual_gap_coverage": values["actual_total_t"].sum()/actual_call_gaps if actual_call_gaps else np.nan,
            **{k: v.mean() for k, v in values.items()},
        })
    for reference, design in combinations(DESIGNS, 2):
        tags = {"design": design, "reference": reference}
        comparisons.extend(summarize_delta(tags, k, x - lifetime[reference][k])
                           for k, x in lifetime[design].items())
        if design == "adaptive":
            sources.extend(_supply_sources(project_years[design], project_years[reference], tags))
    choices, switches = _choice_tables(panel, designs["adaptive"][1])
    trace = []
    for design, values in annual.items():
        actions = designs[design][1]
        for i, year in enumerate(panel.years):
            trace.append({"design": design, "path": 0, "year": year, "policy": POLICIES[actions[0, i]],
                          "oil_at_review_usd": panel.prices["oil_open"][0, i],
                          "coal_at_review_yuan": panel.prices["coal_open"][0, i],
                          "forecast_margin": panel.prices["expected_margin"][0, i],
                          **{k: v[0, i] for k, v in values.items()}})
    datasets = {
        "summary": summary, "comparison": comparisons, "supply_sources": sources,
        "annual": _annual_rows(panel.years, annual, annual["S0"]),
        "choices": choices, "switches": switches, "projects": _project_rows(projects, project_years),
        "trace": trace,
    }
    if "target_date" in projects:
        datasets["project_annual"] = _project_calendar_rows(panel, projects, project_years)
    tables = {name: pd.DataFrame(rows) for name, rows in datasets.items()}
    if dest is not None:
        out = Path(dest)
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    return tables
