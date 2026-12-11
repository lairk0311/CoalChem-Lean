"""Matched-policy Monte Carlo experiment for a finite stock of established CTL projects."""
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.model.industry_v36 import IndustryConfig, load_projects, simulate_industry
from src.model.v36_prices import BASE_MARGIN, PriceMargin, margin_chain, simulate_prices


POLICIES = ("S0", "S1", "S2", "S12")
YEARS = np.arange(2027, 2042)
TRAIN_SEED = 360031
VALIDATION_SEED = 360079
TRAINING_PATHS = 1024
VALIDATION_PATHS = 2048
BUDGET = 8_000_000.


@dataclass(frozen=True)
class Panel:
    years: np.ndarray
    prices: dict
    called: np.ndarray
    uniforms: np.ndarray
    process: str = "anchored"
    margin_basis: PriceMargin = BASE_MARGIN


def draw_panel(years, n_paths, seed, n_projects, call_probability, process="anchored", *,
               margin_basis=BASE_MARGIN, opening_dates=()):
    """Keep commodity, call and firm revision shocks mutually separate and paired by index."""
    streams = np.random.SeedSequence(seed).spawn(3)
    prices = simulate_prices(years, n_paths, int(streams[0].generate_state(1)[0]),
                             process=process, margin_basis=margin_basis, opening_dates=opening_dates)
    called = np.random.default_rng(streams[1]).random((n_paths, len(years))) < call_probability
    uniforms = np.random.default_rng(streams[2]).random((n_paths, len(years), n_projects))
    return Panel(np.asarray(years), prices, called, uniforms, process, margin_basis)


def run_panel(panel, projects, rates, config, *, initial_signed=None):
    price = panel.prices
    return simulate_industry(
        projects, panel.years, price["expected_margin"], price["realized_margin"],
        price["event_margin"], panel.called, panel.uniforms, *rates, config=config,
        expected_event_margin=price["expected_event_margin"],
        opening_margins=price.get("opening_margins"),
        margin_chain=margin_chain(process=panel.process, margin_basis=panel.margin_basis),
        initial_signed=initial_signed,
    )


def expected_payments(result, rates, call_probability):
    capacity = result["capacity_payment_yuan"].sum(axis=2)
    delivery = call_probability * rates[1] * result["potential_contract_t"].sum(axis=2)
    return capacity, delivery


def fit_scalar(direction, panel, projects, config, budget):
    """Calibrate on training paths; report attainable spending across discrete participation jumps."""
    trial = {}

    def objective(scale):
        if scale not in trial:
            rates = tuple(scale * x for x in direction)
            r = run_panel(panel, projects, rates, config)
            capacity, delivery = expected_payments(r, rates, config.call_probability)
            trial[scale] = float((capacity + delivery).mean())
        return trial[scale] - budget

    low, high = 0., 1.
    while objective(high) < 0:
        high *= 2
        if high > 2**20:
            raise ValueError("The training industry cannot spend the requested budget at these rates.")
    for _ in range(22):
        middle = (low + high) / 2
        delta = objective(middle)
        if abs(delta) < .0001 * budget:
            break
        if delta > 0:
            high = middle
        else:
            low = middle
    scale = min(trial, key=lambda x: abs(trial[x] - budget))
    return tuple(scale * x for x in direction), trial[scale]


def fit_rates(panel, projects, config):
    rates, spending = {"S0": (0., 0.)}, {"S0": 0.}
    for policy, direction in (("S1", (4000., 0.)), ("S2", (0., 22000.))):
        rates[policy], spending[policy] = fit_scalar(direction, panel, projects, config, BUDGET)
    # One-half of each stand-alone price defines the mixed contract ray. The endogenous
    # payment components need not each use one-half of the realized budget.
    mixed = (rates["S1"][0] / 2, rates["S2"][1] / 2)
    rates["S12"], spending["S12"] = fit_scalar(mixed, panel, projects, config, BUDGET)
    return rates, spending


def summarize_delta(labels, metric, differences):
    """One independent observation is a full simulated industry history."""
    differences = np.asarray(differences)
    n = len(differences)
    estimate = differences.mean()
    se = differences.std(ddof=1) / np.sqrt(n)
    width = student_t.ppf(.975, n - 1) * se
    return dict(**labels, metric=metric, mean=estimate, lo=estimate-width,
                hi=estimate+width, se=se, n_paths=n)


def plant_arrays(projects, r, first_year):
    capacity = projects.design_capacity_tpy.to_numpy() / 1e6
    alive = r["alive"].astype(bool)
    entered = r["commissioned"].astype(bool) & alive
    signed = r["signed"].astype(bool)
    market, contract = r["market_t"], r["contract_t"]
    candidate = projects.commission_year.to_numpy() >= first_year
    producing = alive & (r["load"] > 0) & candidate
    first_production = producing & (np.cumsum(producing, axis=1) == 1)
    return {
        "alive_projects": alive, "signed_projects": signed, "eligible_projects": r["eligible"],
        "commissioned_projects": r["commissioned"],
        "entries": entered, "closed": r["closed"], "declined_entry": r["declined_entry"],
        "entries_producing": entered & producing, "entries_idle": entered & (~producing),
        "first_productions": first_production, "first_productions_after_wait": first_production & (~entered),
        "retired": r["retired"], "idle_projects": alive & (r["load"] == 0),
        "capacity_mty": alive * capacity, "signed_capacity_mty": signed * capacity,
        "production_mty": r["load"] * capacity * alive * r.get("operating_fraction", 1.),
        "market_t": market, "contract_t": contract,
        "total_t": market + contract, "potential_total_t": r["potential_market_t"] + r["potential_contract_t"],
        "certificate_tpd": r["certificate_tpd"], "spend_yuan":
        r["capacity_payment_yuan"] + r["delivery_payment_yuan"],
    }


def transitions(previous_alive, previous_signed, r):
    alive, signed = r["alive"].astype(bool), r["signed"].astype(bool)
    return {
        "retained_n_to_m": previous_alive & (~previous_signed) & alive & signed,
        "retained_m_to_n": previous_signed & alive & (~signed),
        "entries_m": r["commissioned"].astype(bool) & alive & signed,
        "exit_from_m": previous_signed & (~alive),
    }


def panel_outputs(scenario, projects, panel, runs, rates, config):
    annual, effects, firms, trace, fiscal, levels_rows, stress_firms, candidates = [], [], [], [], [], [], [], []
    arrays = {policy: plant_arrays(projects, r, panel.years[0]) for policy, r in runs.items()}
    n_paths, n_years, n_plants = panel.uniforms.shape
    incumbent = projects.commission_year.to_numpy() < panel.years[0]
    cap = projects.design_capacity_tpy.to_numpy()
    if incumbent.sum() != 7:
        raise ValueError("The start-of-period register must include exactly seven incumbents.")
    totals = {}
    for policy, data in arrays.items():
        r = runs[policy]
        alive = data["alive_projects"]
        prev = np.empty_like(alive)
        prev[:, 0] = incumbent
        prev[:, 1:] = alive[:, :-1]
        signed_prev = np.zeros_like(alive)
        signed_prev[:, 1:] = data["signed_projects"][:, :-1]
        flow = transitions(prev, signed_prev, r)
        if not np.array_equal(alive.astype(int) - prev.astype(int),
                              data["entries"].astype(int) - data["closed"].astype(int)
                              - data["retired"].astype(int)):
            raise ArithmeticError("Incumbent openings plus successful entry less exits must equal closings.")
        capacity_pay, delivery_pay = expected_payments(r, rates[policy], config.call_probability)
        expected_spending = capacity_pay + delivery_pay
        expected_ci = summarize_delta({}, "", expected_spending.mean(axis=1))
        realized_by_path = data["spend_yuan"].sum(axis=2).mean(axis=1)
        realized_ci = summarize_delta({}, "", realized_by_path)
        fiscal.append({
            "scenario": scenario, "policy": policy, "paths": n_paths, "years": n_years,
            "capacity_rate": rates[policy][0], "delivery_rate": rates[policy][1],
            "expected_capacity_yuan": capacity_pay.mean(), "expected_delivery_yuan": delivery_pay.mean(),
            "expected_spend_yuan": expected_spending.mean(),
            "expected_spend_lo": expected_ci["lo"], "expected_spend_hi": expected_ci["hi"],
            "realized_spend_yuan": realized_ci["mean"], "realized_spend_lo": realized_ci["lo"],
            "realized_spend_hi": realized_ci["hi"],
        })
        levels = {key: x.sum(axis=2) for key, x in {**data, **flow}.items()}
        per_path = {key: x.sum(axis=1) for key, x in levels.items()}
        per_path["capacity_mty_years"] = per_path.pop("capacity_mty")
        per_path["incumbent_years"] = alive[:, :, incumbent].sum(axis=(1, 2))
        per_path["candidate_years"] = alive[:, :, ~incumbent].sum(axis=(1, 2))
        per_path["expected_spend_yuan"] = expected_spending.sum(axis=1)
        totals[policy] = per_path
        candidate_records = {}
        for i in np.flatnonzero(~incumbent):
            first = data["first_productions"][:, :, i]
            timing = np.nonzero(first)[1]
            record = {
                "scenario": scenario, "policy": policy, "project_id": projects.project_id.iloc[i],
                "commission_year": projects.commission_year.iloc[i],
                "completed_probability": data["commissioned_projects"][:, :, i].any(axis=1).mean(),
                "entry_probability": data["entries"][:, :, i].any(axis=1).mean(),
                "produced_at_entry_probability": data["entries_producing"][:, :, i].any(axis=1).mean(),
                "idle_at_entry_probability": data["entries_idle"][:, :, i].any(axis=1).mean(),
                "wait_then_produce_probability": data["first_productions_after_wait"][:, :, i].any(axis=1).mean(),
                "ever_produced_probability": first.any(axis=1).mean(),
                "mean_first_productive_year_if_any": panel.years[timing].mean() if len(timing) else np.nan,
            }
            candidates.append(record)
            candidate_records[i] = record
        if scenario != "central":
            for i, project_id in enumerate(projects.project_id):
                stress_firms.append({
                    "scenario": scenario, "policy": policy, "project_id": project_id,
                    "entry_probability": np.nan if incumbent[i] else data["entries"][:, :, i].any(axis=1).mean(),
                    "declined_probability": data["declined_entry"][:, :, i].any(axis=1).mean(),
                    "closed_probability": data["closed"][:, :, i].any(axis=1).mean(),
                    "retired_probability": data["retired"][:, :, i].any(axis=1).mean(),
                    "operating_years": alive[:, :, i].sum(axis=1).mean(),
                    "total_t": data["total_t"][:, :, i].sum(axis=1).mean(),
                })
            continue
        for j, year in enumerate(panel.years):
            annual.append({
                "policy": policy, "year": year, **{k: v[:, j].mean() for k, v in levels.items()},
                "capacity_mty_p10": np.quantile(levels["capacity_mty"][:, j], .1),
                "capacity_mty_p90": np.quantile(levels["capacity_mty"][:, j], .9),
                "expected_spend_yuan": expected_spending[:, j].mean(), "call_frequency": panel.called[:, j].mean(),
            })
        extra_alive = alive.astype(int) - arrays["S0"]["alive_projects"].astype(int)
        extra_t = data["total_t"] - arrays["S0"]["total_t"]
        for i, project_id in enumerate(projects.project_id):
            extra_years = extra_alive[:, :, i].sum(axis=1)
            extra_delivery = extra_t[:, :, i].sum(axis=1)
            firm_labels = {"policy": policy, "project_id": project_id}
            ci_years = summarize_delta(firm_labels, "years", extra_years)
            ci_t = summarize_delta(firm_labels, "tonnes", extra_delivery)
            firms.append({
                **firm_labels, "type": "incumbent" if incumbent[i] else "candidate",
                "capacity_tpy": cap[i], "operating_years": alive[:, :, i].sum(axis=1).mean(),
                "capacity_mty_years": data["capacity_mty"][:, :, i].sum(axis=1).mean(),
                "extra_operating_years_vs_s0": ci_years["mean"], "extra_years_lo": ci_years["lo"],
                "extra_years_hi": ci_years["hi"], "extra_capacity_mty_years_vs_s0":
                ci_years["mean"] * cap[i] / 1e6, "extra_total_t_vs_s0": ci_t["mean"],
                "extra_total_t_lo": ci_t["lo"], "extra_total_t_hi": ci_t["hi"],
                "entry_probability": np.nan if incumbent[i] else data["entries"][:, :, i].any(axis=1).mean(),
                **{k: candidate_records.get(i, {}).get(k, np.nan) for k in (
                    "completed_probability", "produced_at_entry_probability", "idle_at_entry_probability",
                    "wait_then_produce_probability", "ever_produced_probability", "mean_first_productive_year_if_any")},
                "declined_probability": data["declined_entry"][:, :, i].any(axis=1).mean(),
                "closed_probability": data["closed"][:, :, i].any(axis=1).mean(),
                "retired_probability": data["retired"][:, :, i].any(axis=1).mean(),
            })
            for j, year in enumerate(panel.years):
                if year < projects.commission_year.iloc[i]:
                    state = "C"
                elif alive[0, j, i]:
                    state = "M" if r["signed"][0, j, i] else "N"
                elif r["retired"][0, :j + 1, i].any():
                    state = "R"
                else:
                    state = "X"
                trace.append({
                    "validation_path": 0, **firm_labels, "year": year, "state": state,
                    "type": "incumbent" if incumbent[i] else "candidate",
                    "alive": int(alive[0, j, i]), "signed": int(r["signed"][0, j, i]),
                    "commissioned": int(r["commissioned"][0, j, i]),
                    "entered": int(data["entries"][0, j, i]),
                    "first_production": int(data["first_productions"][0, j, i]),
                    "economic_exit": int(r["closed"][0, j, i]),
                    "declined_entry": int(r["declined_entry"][0, j, i]),
                    "technical_retirement": int(r["retired"][0, j, i]),
                    "load": r["load"][0, j, i], "called": int(panel.called[0, j]),
                    "realized_margin": panel.prices["realized_margin"][0, j],
                    "ordinary_cash_yuan": r["ordinary_cash_yuan"][0, j, i],
                    "fixed_cost_yuan": r["fixed_cost_yuan"][0, j, i],
                    "adjustment_cost_yuan": r["adjustment_cost_yuan"][0, j, i],
                    "capacity_payment_yuan": r["capacity_payment_yuan"][0, j, i],
                    "delivery_payment_yuan": r["delivery_payment_yuan"][0, j, i],
                    "market_t": r["market_t"][0, j, i], "contract_t": r["contract_t"][0, j, i],
                })
    for policy, per_path in totals.items():
        row = {"scenario": scenario, "policy": policy, "n_paths": n_paths, "years": n_years,
               "call_frequency": panel.called.mean()}
        for key in ("capacity_mty_years", "commissioned_projects", "entries", "entries_producing",
                    "entries_idle", "first_productions", "first_productions_after_wait",
                    "closed", "retired", "declined_entry", "total_t",
                    "market_t", "contract_t", "potential_total_t", "spend_yuan"):
            row[key] = per_path[key].mean()
        levels_rows.append(row)
    for row in fiscal:
        current = totals[row["policy"]]
        outlay = current["expected_spend_yuan"]
        delivery_gain = current["total_t"] - totals["S0"]["total_t"]
        ratio = np.nan
        low = high = np.nan
        if outlay.mean() > 0:
            ratio = 1e6 * delivery_gain.mean() / outlay.mean()
            # Influence function for a ratio of means, preserving each full paired path.
            influence = (1e6 * delivery_gain - ratio * outlay) / outlay.mean()
            uncertainty = summarize_delta({}, "", influence)
            low, high = ratio + uncertainty["lo"], ratio + uncertainty["hi"]
        row.update(extra_t_per_million_expected_yuan=ratio, extra_t_per_million_lo=low,
                   extra_t_per_million_hi=high)
    for reference, policy in combinations(POLICIES, 2):
        tag = dict(scenario=scenario, policy=policy, reference=reference)
        metrics = ("capacity_mty_years", "total_t", "market_t", "contract_t", "potential_total_t",
                   "incumbent_years", "candidate_years", "closed", "declined_entry", "retired",
                   "entries", "spend_yuan", "expected_spend_yuan", "signed_projects")
        for metric in metrics:
            effects.append(summarize_delta(tag, metric, totals[policy][metric] - totals[reference][metric]))
        ap, ar = arrays[policy], arrays[reference]
        both = ap["alive_projects"] & ar["alive_projects"]
        common = (both * (ap["total_t"] - ar["total_t"])).sum(axis=(1, 2))
        retained_only = ((~ar["alive_projects"]) * ap["total_t"]).sum(axis=(1, 2))
        lost_only = (ar["total_t"] * (~ap["alive_projects"])).sum(axis=(1, 2))
        if not np.allclose(common + retained_only - lost_only,
                           totals[policy]["total_t"] - totals[reference]["total_t"]):
            raise ArithmeticError("Production by common and policy-specific survivors must reconcile.")
        for metric, delta in (("common_stock_t", common), ("retained_only_t", retained_only),
                              ("lost_only_t", lost_only)):
            effects.append(summarize_delta(tag, metric, delta))
    return annual, effects, firms, trace, fiscal, levels_rows, stress_firms, candidates


def conditional_phase(projects, rates, config, chain):
    """One-dimensional unit-margin sections of a 2027 decision, conditional on rival uniforms."""
    selected = projects.index[projects.project_id == "yk_future"].item()
    margins = np.linspace(-1800., 4200., 81)
    prices = margins[:, None]
    calls = np.zeros_like(prices, dtype=bool)
    uniforms = np.full((len(margins), 1, len(projects)), .5)
    rows = []
    for fixed in np.arange(0., 16.5) * config.active_fixed_cost:
        # Adjust fixed upkeep of running and mothballed equipment by the same multiplier.
        # At zero, changing load and maintaining readiness still incur their own costs.
        variant = replace(config, active_fixed_cost=float(fixed),
                          idle_fixed_cost=config.idle_fixed_cost * fixed / config.active_fixed_cost)
        for policy in POLICIES:
            r = simulate_industry(
                projects, YEARS[:1], prices, prices, prices, calls, uniforms, *rates[policy],
                config=variant, expected_event_margin=prices, margin_chain=chain,
            )
            for k, margin in enumerate(margins):
                rows.append({"policy": policy, "project_id": projects.project_id.iloc[selected],
                             "margin_yuan_t": margin, "active_fixed_cost": fixed,
                             "idle_fixed_cost": variant.idle_fixed_cost,
                             "value_over_exit": r["value_over_exit"][k, 0, selected],
                             "gain_M_minus_N": r["gain_M_minus_N"][k, 0, selected],
                             "signed_at_u_half": int(r["signed"][k, 0, selected]),
                             "alive": int(r["alive"][k, 0, selected]),
                             "load": r["load"][k, 0, selected]})
    return rows


def cost_boundaries(projects, rates, config, chain, phase):
    """Refine adjacent keep-to-exit brackets on four declared margin sections."""
    plant = projects.index[projects.project_id == "yk_future"].item()
    records = []
    for margin in (-600., 0., 600., 1200.):
        signal = np.array([[margin]])
        calls = np.zeros((1, 1), dtype=bool)
        uniforms = np.full((1, 1, len(projects)), .5)
        for policy in POLICIES:
            section = sorted((row for row in phase if row["margin_yuan_t"] == margin
                              and row["policy"] == policy), key=lambda row: row["active_fixed_cost"])
            for left, right in zip(section, section[1:]):
                if not left["alive"] or right["alive"]:
                    continue
                low, high = left["active_fixed_cost"], right["active_fixed_cost"]
                while high - low > .25:
                    mid = (low + high) / 2
                    cfg = replace(config, active_fixed_cost=mid,
                                  idle_fixed_cost=mid * config.idle_fixed_cost / config.active_fixed_cost)
                    r = simulate_industry(
                        projects, YEARS[:1], signal, signal, signal, calls, uniforms, *rates[policy],
                        config=cfg, expected_event_margin=signal, margin_chain=chain,
                    )
                    if r["alive"][0, 0, plant]:
                        low = mid
                    else:
                        high = mid
                records.append({"policy": policy, "project_id": projects.project_id.iloc[plant],
                                "margin_yuan_t": margin, "active_cost_keep": low, "active_cost_exit": high,
                                "idle_to_active_cost_ratio": config.idle_fixed_cost / config.active_fixed_cost})
    return records


def summarize_prices(panel):
    rows = []
    for j, year in enumerate(panel.years):
        row = {"year": year, "example_path": 0}
        for key in ("oil_mean", "coal_mean", "expected_margin", "realized_margin", "negative_margin_days"):
            vals = panel.prices[key][:, j]
            row.update({f"{key}_example": vals[0], f"{key}_mean": vals.mean(),
                        f"{key}_p10": np.quantile(vals, .1), f"{key}_p90": np.quantile(vals, .9)})
        rows.append(row)
    return rows


def run_experiments(tables_dir, *, training_paths=TRAINING_PATHS, validation_paths=VALIDATION_PATHS):
    """Each robustness column keeps central tariffs, and pairs the four regimes on its own paths."""
    if min(training_paths, validation_paths) < 2:
        raise ValueError("At least two independent histories per panel are required.")
    dest = Path(tables_dir)
    dest.mkdir(parents=True, exist_ok=True)
    projects = load_projects().reset_index(drop=True)
    config = IndustryConfig()
    train = draw_panel(YEARS, training_paths, TRAIN_SEED, len(projects), config.call_probability)
    valid = draw_panel(YEARS, validation_paths, VALIDATION_SEED, len(projects), config.call_probability)
    rates, matched = fit_rates(train, projects, config)
    delayed = projects.copy()
    candidates = projects.commission_year >= YEARS[0]
    delayed.loc[candidates, ["commission_year", "first_unavailable_year"]] += 2
    unqualified = projects.copy()
    unqualified.loc[candidates, "diesel_share"] = 0.
    short_life = projects.assign(first_unavailable_year=projects.commission_year + 25)
    long_life = projects.assign(first_unavailable_year=projects.commission_year + 35)
    slower = draw_panel(YEARS, validation_paths, VALIDATION_SEED, len(projects), config.call_probability,
                        process="slow_reversion")
    blended = valid.prices["expected_margin"].copy()
    blended[:, 1:] = .5 * (blended[:, 1:] + valid.prices["realized_margin"][:, :-1])
    lagged = replace(valid, prices={**valid.prices, "expected_margin": blended})
    scenarios = (
        ("central", projects, config, valid),
        ("higher_fixed_costs", projects, replace(config, active_fixed_cost=config.active_fixed_cost*1.5,
                                                idle_fixed_cost=config.idle_fixed_cost*1.5), valid),
        ("fixed_5x", projects, replace(config, active_fixed_cost=config.active_fixed_cost*5,
                                      idle_fixed_cost=config.idle_fixed_cost*5), valid),
        ("fixed_10x", projects, replace(config, active_fixed_cost=config.active_fixed_cost*10,
                                       idle_fixed_cost=config.idle_fixed_cost*10), valid),
        ("fixed_15x", projects, replace(config, active_fixed_cost=config.active_fixed_cost*15,
                                       idle_fixed_cost=config.idle_fixed_cost*15), valid),
        ("delayed_pipeline", delayed, config, valid),
        ("life_25y", short_life, config, valid),
        ("life_35y", long_life, config, valid),
        ("pipeline_unqualified", unqualified, config, valid),
        ("slow_reversion", projects, config, slower),
        ("lagged_review", projects, config, lagged),
        ("largest_outage", projects, replace(config, outage_index=int(projects.design_capacity_tpy.idxmax())), valid),
    )
    tables = {"annual": [], "effects": [], "projects": [], "trace": [], "rates": [],
              "levels": [], "project_stress": [], "candidates": []}
    for scenario, register, policy_config, panel in scenarios:
        runs = {policy: run_panel(panel, register, price, policy_config) for policy, price in rates.items()}
        output = panel_outputs(scenario, register, panel, runs, rates, policy_config)
        if scenario == "central":
            from src.simulation.v36_ledger import write_example_ledger
            price_seed = int(np.random.SeedSequence(VALIDATION_SEED).spawn(3)[0].generate_state(1)[0])
            write_example_ledger(dest, projects, runs["S0"], config, n_paths=validation_paths, price_seed=price_seed)
        for key, rows in zip(tables, output):
            tables[key].extend(rows)
        del runs
    for row in tables["rates"]:
        row.update(training_paths=training_paths, budget_target_yuan=BUDGET if row["policy"] != "S0" else 0.,
                   central_training_expected_yuan=matched[row["policy"]])
    chain = margin_chain(process="anchored")
    tables["phase"] = conditional_phase(projects, rates, config, chain)
    tables["cost_boundaries"] = cost_boundaries(projects, rates, config, chain, tables["phase"])
    tables["prices"] = summarize_prices(valid)
    tables["price_bands"] = [
        {"year": year, "commodity": commodity, "p10": v[0], "p50": v[1], "p90": v[2]}
        for key, commodity in (("oil_mean", "oil_usd_per_bbl"), ("coal_mean", "coal_yuan_per_t"))
        for year, v in zip(YEARS, np.quantile(valid.prices[key], [.1, .5, .9], axis=0).T)
    ]
    for key, records in tables.items():
        frame = pd.DataFrame(records)
        frame.to_csv(dest / f"{key}.csv", index=False, float_format="%.10g", lineterminator="\n")
    return {name: len(rows) for name, rows in tables.items()}
