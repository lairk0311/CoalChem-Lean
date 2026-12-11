"""Recheck V3.6 operating and policy assumptions on common validation paths."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.industry_v36 import IndustryConfig, load_projects
from src.model.v36_prices import BASE_MARGIN, PriceMargin
from src.simulation.industry_experiments import (
    POLICIES, TRAIN_SEED, TRAINING_PATHS, VALIDATION_SEED, VALIDATION_PATHS, YEARS,
    draw_panel, expected_payments, fit_rates, plant_arrays, run_panel, summarize_delta,
)


MATCHED_CASES = {"coal_4", "margin_minus_952", "gap_10k", "gap_40k"}


def _stress_cases():
    """Base prices and portfolio remain common; each row documents its altered inputs."""
    base = IndustryConfig()
    margin_stresses = (
        ("oil_48", PriceMargin(48, 3, 2000)),
        ("oil_64", PriceMargin(64, 3, 2000)),
        ("oil_48_centered", PriceMargin(48, 3, 1252.8)),
        ("oil_64_centered", PriceMargin(64, 3, 2747.2)),
        ("coal_4", PriceMargin(56, 4, 2000)),
        ("coal_4_5", PriceMargin(56, 4.5, 2000)),
        ("coal_4_centered", PriceMargin(56, 4, 1270)),
        ("margin_minus_500", PriceMargin(56, 3, 2500)),
        ("margin_minus_952", PriceMargin(56, 3, 2952)),
    )
    settings_stresses = {
        **{f"fixed_{cost}": dict(active_fixed_cost=cost, idle_fixed_cost=cost / 2)
           for cost in (240, 400, 600, 800, 1000, 1200, 1400, 1600, 1800)},
        "call_06": dict(call_probability=.06),
        "call_24": dict(call_probability=.24),
        "gap_10k": dict(demand_t=10000),
        "gap_40k": dict(demand_t=40000),
        "premium_300": dict(diesel_premium=300),
        "premium_900": dict(diesel_premium=900),
        "logit_0_4": dict(choice_scale=.4),
        "logit_1_6": dict(choice_scale=1.6),
        "idle_120": dict(idle_fixed_cost=120),
        "active_400_idle_60": dict(active_fixed_cost=400),
    }
    yield "central", BASE_MARGIN, base
    for key, margin in margin_stresses:
        yield key, margin, base
    for key, settings in settings_stresses.items():
        yield key, BASE_MARGIN, replace(base, **settings)


def _levels(projects, panel, result, rate, config):
    values = plant_arrays(projects, result, panel.years[0])
    audited = {
        "entered": "entries", "entry_at_positive_load": "entries_producing",
        "declined": "declined_entry", "closed": "closed", "retired": "retired",
        "capacity_mty_years": "capacity_mty", "delivered_t": "total_t", "market_t": "market_t",
    }
    totals = {key: values[field].sum(axis=(1, 2)) for key, field in audited.items()}
    totals["expected_annual_spend_yuan"] = sum(
        expected_payments(result, rate, config.call_probability)
    ).mean(axis=1)
    totals["realized_annual_spend_yuan"] = values["spend_yuan"].sum(axis=2).mean(axis=1)
    return totals, values["total_t"]


def _paired_record(totals, comparisons, differences_to_s1):
    cap = summarize_delta({}, "", comparisons["capacity"])
    supply = summarize_delta({}, "", comparisons["delivery"])
    versus_s1 = (summarize_delta({}, "", differences_to_s1) if differences_to_s1 is not None
                 else dict(mean=np.nan, lo=np.nan, hi=np.nan))
    return {
        **{key: per_path.mean() for key, per_path in totals.items()},
        "extra_t": supply["mean"], "extra_t_lo": supply["lo"], "extra_t_hi": supply["hi"],
        "extra_t_vs_s1": versus_s1["mean"], "extra_t_vs_s1_lo": versus_s1["lo"],
        "extra_t_vs_s1_hi": versus_s1["hi"],
        "extra_capacity_mty_years": cap["mean"], "extra_capacity_lo": cap["lo"],
        "extra_capacity_hi": cap["hi"], "retained_only_t": comparisons["retained_only"].mean(),
        "lost_only_t": comparisons["lost_only"].mean(), "common_stock_t": comparisons["common"].mean(),
    }


def _audit_case(scenario, projects, panel, rates, config, training_spend):
    rows = []
    assets = {}
    margin = panel.margin_basis
    called_gap = panel.called.sum() * config.demand_t
    for policy in POLICIES:
        price = rates[policy]
        result = run_panel(panel, projects, price, config)
        totals, deliveries = _levels(projects, panel, result, price, config)
        alive = result["alive"]
        if policy == "S0":
            base_alive, base_deliveries, base_totals = alive, deliveries, totals
            # Store only the inputs needed for the commercial-market attribution.
            assets = {key: result[key] for key in ("alive", "load", "market_t")}
        if policy == "S1":
            first_policy_deliveries = deliveries
        both = base_alive & alive
        comparisons = {
            "capacity": totals["capacity_mty_years"] - base_totals["capacity_mty_years"],
            "delivery": totals["delivered_t"] - base_totals["delivered_t"],
            "retained_only": ((~base_alive) * deliveries).sum(axis=(1, 2)),
            "lost_only": ((~alive) * base_deliveries).sum(axis=(1, 2)),
            "common": (both * (deliveries - base_deliveries)).sum(axis=(1, 2)),
        }
        accounted = comparisons["common"] + comparisons["retained_only"] - comparisons["lost_only"]
        if not np.allclose(accounted, comparisons["delivery"], atol=1e-8):
            raise ArithmeticError("Paired emergency delivery attribution must reconcile.")
        differences_to_s1 = ((deliveries - first_policy_deliveries).sum(axis=(1, 2))
                             if policy != "S0" else None)
        rows.append({
            "scenario": scenario, "policy": policy, "weeks_process": panel.process,
            "validation_paths": len(panel.uniforms), "oil_coefficient": margin.oil,
            "coal_coefficient": margin.coal, "other_per_t": margin.other,
            "operating_fixed_cost": config.active_fixed_cost, "idle_fixed_cost": config.idle_fixed_cost,
            "call_probability": config.call_probability, "gap_t": config.demand_t,
            "premium": config.diesel_premium, "logit_scale": config.choice_scale,
            "a": price[0], "s": price[1],
            "train_annual_expected_yuan": training_spend.get(policy, np.nan),
            **_paired_record(totals, comparisons, differences_to_s1),
            "share_of_called_gap": totals["delivered_t"].sum() / called_gap if called_gap else np.nan,
        })
    return rows, assets


def _market_attribution(projects, base, higher_cost):
    both = base["alive"] & higher_cost["alive"]
    adjusted = both & (base["load"] != higher_cost["load"])
    difference = higher_cost["market_t"] - base["market_t"]
    groups = {
        "common_stock_load_changed": adjusted * difference,
        "common_stock_load_unchanged": (both & ~adjusted) * difference,
        "only_higher_cost_stock": (~base["alive"]) * higher_cost["market_t"],
        "only_base_stock": -base["market_t"] * (~higher_cost["alive"]),
    }
    if not np.allclose(sum(groups.values()), difference, atol=1e-8):
        raise ArithmeticError("The market-volume change must reconcile across firm-years.")
    return pd.DataFrame({"project_id": projects.project_id, **{
        key: change.sum(axis=1).mean(axis=0) for key, change in groups.items()
    }})


def _commercial_dates(projects, panel, rates, config, central):
    """Two disclosed operating starts, with the same assumed technical service life."""
    new_dates = {"ningmei": 2018, "shenhua_erdos": 2011}
    start = projects.project_id.map(new_dates).fillna(projects.commission_year).astype(int)
    life = projects.first_unavailable_year - projects.commission_year
    commercial = projects.assign(commission_year=start, first_unavailable_year=start + life)
    records, _ = _audit_case("commercial_start", commercial, panel, rates, config, {})
    columns = (
        "policy", "validation_paths", "entered", "closed", "retired", "capacity_mty_years",
        "extra_capacity_mty_years", "delivered_t", "extra_t", "realized_annual_spend_yuan",
    )
    original = [{**{c: row[c] for c in columns}, "scenario": "published_start",
                 "ningmei_age_origin": 2016, "ordos_direct_age_origin": 2009} for row in central]
    altered = [{**{c: row[c] for c in columns}, "scenario": "commercial_start",
                "ningmei_age_origin": new_dates["ningmei"],
                "ordos_direct_age_origin": new_dates["shenhua_erdos"]} for row in records]
    return pd.DataFrame(original + altered)


def run_parameter_audit(tables_dir, *, training_paths=TRAINING_PATHS, validation_paths=VALIDATION_PATHS):
    """Use freshly fitted central rates on all checks, refitting only documented scenarios."""
    dest = Path(tables_dir)
    projects = load_projects().reset_index(drop=True)
    config = IndustryConfig()
    published = pd.read_csv(dest / "rates.csv").query("scenario == 'central'").set_index("policy")
    rates = {key: tuple(published.loc[key, ["capacity_rate", "delivery_rate"]]) for key in POLICIES}
    central_spend = published["central_training_expected_yuan"].to_dict()
    base_valid = draw_panel(YEARS, validation_paths, VALIDATION_SEED, len(projects), config.call_probability)
    base_train = draw_panel(YEARS, training_paths, TRAIN_SEED, len(projects), config.call_probability)
    locked, matched = [], []
    for scenario, basis, cfg in _stress_cases():
        if basis == BASE_MARGIN and cfg.call_probability == config.call_probability:
            valid = base_valid
        else:
            valid = draw_panel(YEARS, validation_paths, VALIDATION_SEED, len(projects),
                               cfg.call_probability, margin_basis=basis)
        rows, assets = _audit_case(scenario, projects, valid, rates, cfg,
                                   central_spend if scenario == "central" else {})
        locked.extend(rows)
        if scenario == "central":
            central_rows, central_market = rows, assets
            matched.extend(rows)
        if scenario == "fixed_600":
            higher_cost_market = assets
        if scenario in MATCHED_CASES:
            train = base_train if basis == BASE_MARGIN else draw_panel(
                YEARS, training_paths, TRAIN_SEED, len(projects), cfg.call_probability, margin_basis=basis
            )
            calibrated, predicted_spend = fit_rates(train, projects, cfg)
            rows, _ = _audit_case(scenario, projects, valid, calibrated, cfg, predicted_spend)
            matched.extend(rows)
    audit_tables = {
        "audit_locked": pd.DataFrame(locked), "audit_matched": pd.DataFrame(matched),
        "audit_market_attribution": _market_attribution(projects, central_market, higher_cost_market),
        "audit_commercial_dates": _commercial_dates(projects, base_valid, rates, config, central_rows),
    }
    for name, frame in audit_tables.items():
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
