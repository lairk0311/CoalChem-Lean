"""Reproducible seven-project experiment with a voluntary no-contract diesel baseline."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student_t

from src.model.load_response import LoadConfig, LoadResponseGame
from src.simulation.capacity_experiments import BUDGET, POLICIES, PROJECTS, shared_panel


SCENARIOS = ((7, 3000), (7, 20000), (30, 3000), (30, 20000))
CENTRAL = "price_responsive"


def _weights(model, event, policy):
    """Choose one reference capacity/output price mix under full signing."""
    capacity_share = {"S0": 0., "S1": 1., "S2": 0., "S12": .5}[policy]
    if policy == "S0":
        return 0., 0.
    full_cap = event.certified_tpd[:, :, -1].mean()
    full_extra = model.config.call_probability * event.extra_delivery_t[:, :, -1].mean()
    if (capacity_share > 0 and full_cap <= 0) or (capacity_share < 1 and full_extra <= 0):
        raise ValueError("No positive qualifying exposure for this budget and contract.")
    return (capacity_share / full_cap if capacity_share > 0 else 0.,
            (1. - capacity_share) / full_extra if capacity_share < 1 else 0.)


def calibrate(model, event, policy, *, budget=BUDGET):
    """Match expected annual expenditure after participation to the design-panel budget."""
    if policy == "S0":
        return 0., 0.
    if budget <= 0:
        raise ValueError("Supported regimes require a positive budget.")
    a, s = _weights(model, event, policy)
    exposure = a * event.certified_tpd + model.config.call_probability * s * event.extra_delivery_t

    def difference(scale):
        if scale == 0:
            return -budget
        dist = model.simulate(event, a * scale, s * scale)
        return scale * np.einsum("pys,pys->py", dist, exposure).mean() - budget

    upper = budget * 2
    while difference(upper) < 0:
        upper *= 2
        if upper > budget * 1e6:
            raise ValueError("Could not bracket endogenous expected annual spending.")
    scale = brentq(difference, 0., upper, xtol=1e-5, rtol=1e-12)
    return a * scale, s * scale


def _project_load_panel(projects, panel, loads):
    prices = panel.prices[["price_seed", "year", "oil_usd_per_bbl", "coal_yuan_per_t",
                           "sales_margin_yuan_per_t", "called"]]
    rows = prices.merge(projects[["project_id"]], how="cross")
    rows = rows.rename(columns={"sales_margin_yuan_per_t": "unit_margin_yuan_t"})
    rows["normal_load"] = loads.reshape(-1)
    return rows


def _evaluate(model, event, panel, policy_rates, *, initial_mask=0, signing_event=None):
    """All outcomes are conditioned on a call except where explicitly annualized."""
    p = model.config.call_probability
    market_plant = event.market_delivery_t
    market = market_plant.sum(axis=-1)
    runs, plants = {}, {}
    if signing_event is None:
        signing_event = event
    for policy, (a, s) in policy_rates.items():
        dist = model.simulate(signing_event, a, s, initial_mask=initial_mask)
        extra = np.einsum("pys,pys->py", dist, event.extra_delivery_t)
        cert = np.einsum("pys,pys->py", dist, event.certified_tpd)
        signed = np.einsum("pys,si->pyi", dist, model.signed)
        total = market + extra
        shortage = np.maximum(0., event.demand_t - total)
        fulfilled = (market[:, :, None] + event.extra_delivery_t >= event.demand_t - 1e-7)
        probability = np.einsum("pys,pys->py", dist, fulfilled)
        ordinary = event.ordinary_diesel_t.sum(axis=-1)
        extra_plant = np.einsum("pys,pysi->pyi", dist, event.extra_by_plant)
        plant_totals = market_plant + extra_plant
        if (not np.allclose(plant_totals.sum(axis=-1), total)
                or np.any(total > event.demand_t + 1e-7)):
            raise ArithmeticError("Plant deliveries must add to at most the requested incremental gap.")
        runs[policy] = {
            "ordinary_diesel_t": ordinary, "market_only_t": market, "contract_extra_t": extra,
            "total_delivery_t": total, "shortage_t": shortage, "full_delivery_probability": probability,
            "certified_tpd": cert, "contracted_projects": signed.sum(axis=-1),
            "expected_spend_yuan": a * cert + p * s * extra,
            "expected_capacity_spend_yuan": a * cert, "expected_output_spend_yuan": p * s * extra,
            "actual_call_delivery_t_per_year": panel.calls * total,
            "actual_call_spend_yuan_per_year": a * cert + panel.calls * s * extra,
        }
        plants[policy] = {
            "sign_probability": signed, "ordinary_diesel_t": event.ordinary_diesel_t,
            "market_only_t": market_plant, "contract_extra_t": extra_plant,
            "total_delivery_t": plant_totals, "certified_tpd": signed * event.certified_full_tpd,
        }
    for policy in POLICIES:
        runs[policy]["policy_extra_vs_s0_t"] = runs[policy]["total_delivery_t"] - runs["S0"]["total_delivery_t"]
        plants[policy]["policy_extra_vs_s0_t"] = plants[policy]["total_delivery_t"] - plants["S0"]["total_delivery_t"]
    return runs, plants


def _mean_row(key, values, rates, n_paths, years):
    row = dict(**key, n_paths=n_paths, years=years, capacity_rate_yuan_per_tpd_year=rates[0],
               output_rate_yuan_per_t=rates[1], **{metric: series.mean() for metric, series in values.items()})
    prob = 1. - row["full_delivery_probability"]
    row["shortage_if_unfilled_t"] = row["shortage_t"] / prob if prob > 1e-12 else np.nan
    return row


def _paired_rows(key, runs):
    output = []
    for policy, reference in (("S1", "S0"), ("S2", "S0"), ("S12", "S0"),
                              ("S2", "S1"), ("S12", "S1"), ("S12", "S2")):
        for metric in ("total_delivery_t", "certified_tpd", "full_delivery_probability"):
            d = (runs[policy][metric] - runs[reference][metric]).mean(axis=1)
            se = d.std(ddof=1) / np.sqrt(len(d))
            width = student_t.ppf(.975, len(d) - 1) * se
            output.append({**key, "policy": policy, "reference": reference, "metric": metric,
                           "paired_mean": d.mean(), "n_price_paths": len(d), "path_se": se,
                           "conditional_ci_95_lower": d.mean() - width, "conditional_ci_95_upper": d.mean() + width})
    return output


def run_load_experiments(tables_dir, *, n_paths=24, years=15, holdout_paths=48):
    """Build the V3.5 article tables. Price seeds and physical calls match V3.4."""
    if not 2 <= n_paths <= 1000 or years < 1 or holdout_paths < 2:
        raise ValueError("Independent calibration and validation panels need at least two paths and one year.")
    projects = pd.read_csv(PROJECTS)
    if (len(projects) != 7 or projects.design_capacity_tpy.sum() != 8_590_000
            or not projects.project_id.is_unique):
        raise ValueError("Seven distinct projects totalling 8.59 million annual tonnes required.")
    panel = shared_panel(n_paths, years)
    holdout = shared_panel(holdout_paths, years, first_seed=35001)
    model = LoadResponseGame(projects, LoadConfig())
    faster = LoadResponseGame(projects, LoadConfig(market_extra_days=2.))
    normal = model.normal_loads(panel.margins)
    validation_normal = model.normal_loads(holdout.margins)
    summary, validation, sensitivity, response_lag = [], [], [], []
    trajectories, project_rows, effects, validation_effects = [], [], [], []
    for days, demand in SCENARIOS:
        key = {"window_days": days, "demand_t": demand}
        event = model.event(panel.margins, normal, days, demand)
        fees = {policy: calibrate(model, event, policy) for policy in POLICIES}
        runs, plants = _evaluate(model, event, panel, fees)
        effects.extend(_paired_rows(key, runs))
        for policy in POLICIES:
            context = {**key, "policy": policy}
            values = runs[policy]
            row = _mean_row(context, values, fees[policy], n_paths, years)
            if policy != "S0" and abs(row["expected_spend_yuan"] - BUDGET) > .01:
                raise ArithmeticError("Participating contracts must match the normal expected budget.")
            summary.append(row)
            for j in range(years):
                trajectories.append({**context, "year": j + 1,
                                     **{m: v[:, j].mean() for m, v in values.items()}})
            for i, project_id in enumerate(projects.project_id):
                project_rows.append({**context, "project_id": project_id,
                                     **{m: v[:, :, i].mean() for m, v in plants[policy].items()}})
        validation_event = model.event(holdout.margins, validation_normal, days, demand)
        validation_runs, _ = _evaluate(model, validation_event, holdout, fees)
        validation_effects.extend(_paired_rows(key, validation_runs))
        for policy, values in validation_runs.items():
            validation.append(_mean_row({**key, "policy": policy}, values, fees[policy], holdout_paths, years))

        # The shortest physical lag plus four market days exhausts the seven-day window.
        # Test whether the market-only zero and the policy comparison survive a shorter lag.
        faster_event = faster.event(panel.margins, normal, days, demand)
        fast_runs, _ = _evaluate(faster, faster_event, panel, fees)
        for lag, lag_runs in ((model.config.market_extra_days, runs), (faster.config.market_extra_days, fast_runs)):
            for policy, values in lag_runs.items():
                response_lag.append(_mean_row({**key, "policy": policy, "market_extra_days": lag},
                                              values, fees[policy], n_paths, years))

        if (days, demand) == (30, 20000):
            # Use the same posted rates and market paths to isolate each operating assumption.
            shaanxi_projects = projects.copy()
            shaanxi_projects.loc[shaanxi_projects.project_id == "yk_future", "normal_load"] = .70
            shaanxi = LoadResponseGame(shaanxi_projects, LoadConfig())
            alternate = [
                (CENTRAL, model, event, 0),
                ("fixed_normal_load", model, model.event(panel.margins,
                 np.broadcast_to(projects.normal_load.to_numpy(), normal.shape), days, demand), 0),
                ("shaanxi_reference_load_70pct", shaanxi,
                 shaanxi.event(panel.margins, shaanxi.normal_loads(panel.margins), days, demand), 0),
                ("faster_voluntary_response", faster, faster_event, 0),
                ("largest_initially_signed", model, event, 1 << int(np.argmax(model.capacities))),
            ]
            for label, variant_model, variant_event, mask in alternate:
                results, _ = _evaluate(variant_model, variant_event, panel, fees, initial_mask=mask)
                for policy, v in results.items():
                    sensitivity.append(_mean_row({**key, "policy": policy, "assumption": label},
                                                 v, fees[policy], n_paths, years))
            # Surprise event: retain the posted rates, pre-event certificates and signing
            # decisions. The incremental gap stays fixed; lost ordinary production is separate.
            outage = model.event(panel.margins, normal, days, demand, unavailable=int(np.argmax(model.capacities)))
            results, _ = _evaluate(model, outage, panel, fees, signing_event=event)
            for policy, values in results.items():
                sensitivity.append(_mean_row({**key, "policy": policy, "assumption": "largest_unavailable"},
                                             values, fees[policy], n_paths, years))
    tables = {
        "policy_summary": pd.DataFrame(summary), "trajectories": pd.DataFrame(trajectories),
        "project_summary": pd.DataFrame(project_rows), "load_paths": _project_load_panel(projects, panel, normal),
        "paired_effects": pd.DataFrame(effects), "holdout": pd.DataFrame(validation),
        "holdout_paired_effects": pd.DataFrame(validation_effects),
        "sensitivity": pd.DataFrame(sensitivity), "response_lag": pd.DataFrame(response_lag),
    }
    output = Path(tables_dir)
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10g")
    return tables
