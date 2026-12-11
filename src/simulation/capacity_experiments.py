"""Matched-budget comparisons for the seven incumbent Chinese coal-to-oil projects."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student_t

from src.model.capacity_game import CapacityGame
from src.model.parameters import ModelParams
from src.model.stock_flow import StockFlowConfig, _unit_margin
from src.simulation.stock_prices import make_prices


ROOT = Path(__file__).resolve().parents[2]
PROJECTS = ROOT / "experiments/v34/projects.csv"
FIRST_SEED = 34001
HOLDOUT_FIRST_SEED = 35001
HOLDOUT_PATHS = 96
PATHS = 24
YEARS = 15
BUDGET = 8_000_000.
POLICIES = ("S0", "S1", "S2", "S12")


@dataclass
class PricePanel:
    margins: np.ndarray
    calls: np.ndarray
    prices: pd.DataFrame
    first_seed: int


def shared_panel(n_paths=PATHS, years=YEARS, first_seed=FIRST_SEED):
    """Identical market paths and event dates for both structures and every tariff."""
    params, config = ModelParams(), StockFlowConfig()
    prices, margins, calls = [], [], []
    for seed in range(first_seed, first_seed + n_paths):
        path = make_prices("stochastic", years, seed)
        event_rng = np.random.default_rng(np.random.SeedSequence([34, seed, 1]))
        called = event_rng.random(years) < params.annual_call_probability
        margin = _unit_margin(path.oil_index.to_numpy(), path.coal_index.to_numpy(), config, params)
        path.insert(0, "price_seed", seed)
        path["sales_margin_yuan_per_t"] = margin
        path["called"] = called.astype(int)
        margins.append(margin)
        calls.append(called)
        prices.append(path)
    return PricePanel(np.array(margins), np.array(calls), pd.concat(prices, ignore_index=True), first_seed)


def _game(projects, layout, experiment, input_case="central"):
    capacity = projects.design_capacity_tpy.to_numpy(dtype=float)
    if layout == "equal":
        capacity = np.full(len(capacity), np.mean(capacity))
    if experiment == "size":
        share, load, delay = (np.full(len(capacity), v) for v in (.60, .90, 3.))
    else:
        share = projects.diesel_share.to_numpy(copy=True)
        load = projects.normal_load.to_numpy()
        delay = projects.response_days.to_numpy()
        if input_case == "higher_load_slower_response":
            load = np.minimum(load + .05, 1.)
            delay = delay + 2
        if input_case == "alternative_diesel_qualification":
            share[projects.project_id == "yitai_hangjin"] = .10
            share[projects.project_id == "yitai_demo"] = .5657
    days = projects.operating_days.unique()
    if len(days) != 1:
        raise ValueError("Supply one common annual operating-day basis for these comparisons.")
    return CapacityGame(capacity, share, load, delay, operating_days=float(days[0]),
                        maintenance_cost=2., choice_scale=.80, call_probability=.12)


def rates_at_budget(game, dispatch, margins, policy, budget):
    """Choose posted rates so spending after endogenous signing averages budget.

    The scalar is a reference outlay if everyone signs; the actual expected
    transfer is integrated over contract states, calls, prices and years.
    """
    if policy not in POLICIES or budget <= 0:
        raise ValueError("Choose a known contract and a strictly positive supported-policy budget.")
    if policy == "S0":
        return 0., 0.
    capacity_weight = {"S1": 1., "S2": 0., "S12": .5}[policy]
    capacity = dispatch.certified_daily.sum(axis=1)
    delivery = dispatch.allocated.sum(axis=1)
    if capacity.max() <= 0 or delivery.max() <= 0:
        raise ValueError("A positive budget needs at least one qualified diesel supplier and positive demand.")
    # Full participation fixes the conversion between capacity and output rates
    # before any endogenous contract revision takes place.
    cap_rate_per_yuan = capacity_weight / capacity[-1]
    output_rate_per_yuan = (1. - capacity_weight) / (game.call_probability * delivery[-1])
    state_exposure = (cap_rate_per_yuan * capacity
                      + game.call_probability * output_rate_per_yuan * delivery)

    def gap(scale):
        if scale == 0.:
            return -budget
        dist = game.simulate(dispatch, margins, scale * cap_rate_per_yuan, scale * output_rate_per_yuan)
        spend = scale * np.dot(dist.mean(axis=(0, 1)), state_exposure)
        return float(spend - budget)

    hi = 2. * budget
    while gap(hi) < 0:
        hi *= 2.
        if hi > budget * 1e6:
            raise ArithmeticError("Could not bracket a matched positive-spending tariff.")
    scale = brentq(gap, 0., hi, xtol=1e-4, rtol=1e-11)
    return scale * cap_rate_per_yuan, scale * output_rate_per_yuan


def _state_paths(dist, state_values):
    return np.einsum("pys,s->py", dist, state_values, optimize=False)


def _measure(game, normal, dispatch, dist, panel, cap_rate, out_rate, project_ids, key):
    capacity = normal.certified_daily.sum(1)
    signed_tpy = np.sum(normal.signed * game.capacities, axis=1)
    delivery = dispatch.allocated.sum(1)
    exposure = dispatch.offer.sum(1)
    positive_shortage = np.maximum(0., dispatch.demand_t - delivery)
    fully_served = positive_shortage <= max(1e-7, dispatch.demand_t * 1e-11)
    annual_delivery = _state_paths(dist, delivery)
    annual_retainer = cap_rate * _state_paths(dist, capacity)
    expected_output_fee = game.call_probability * out_rate * annual_delivery
    normal_spend = annual_retainer + game.call_probability * out_rate * _state_paths(dist, normal.allocated.sum(1))
    called_delivery = panel.calls * annual_delivery
    values = {
        "contracted_projects": _state_paths(dist, normal.signed.sum(1)),
        "contracted_nameplate_tpy": _state_paths(dist, signed_tpy),
        "certified_tpd": _state_paths(dist, capacity),
        "offer_t_per_event": _state_paths(dist, exposure),
        "conditional_delivery_t": annual_delivery,
        "conditional_shortage_t": _state_paths(dist, positive_shortage),
        "full_delivery_probability": _state_paths(dist, fully_served),
        "expected_spend_yuan": annual_retainer + expected_output_fee,
        "expected_retainer_yuan": annual_retainer,
        "expected_output_payment_yuan": expected_output_fee,
        "normal_expected_spend_yuan": normal_spend,
        "realized_delivery_t_per_year": called_delivery,
        "realized_spend_yuan_per_year": annual_retainer + out_rate * called_delivery,
    }
    rates = dict(capacity_rate_yuan_per_tpd_year=cap_rate, output_rate_yuan_per_t=out_rate)
    summary = {**key, **rates, **{name: float(v.mean()) for name, v in values.items()}}
    summary["all_signed_physical_max_t"] = float(exposure.max())
    shortage_probability = 1. - summary["full_delivery_probability"]
    summary["mean_shortage_when_short_t"] = (summary["conditional_shortage_t"] / shortage_probability
                                             if shortage_probability > 1e-12 else np.nan)
    if key["rate_rule"] == "equal_budget" and key["policy"] != "S0":
        if abs(summary["normal_expected_spend_yuan"] - key["budget_yuan"]) > .01:
            raise ArithmeticError("Expected spend does not match the budget on the price panel.")
    by_path = [{**key, "price_seed": panel.first_seed + n, "calls": int(panel.calls[n].sum()),
                **{name: float(v[n].mean()) for name, v in values.items()}} for n in range(len(dist))]
    mean_mask = dist.mean(axis=(0, 1))
    by_project = [
        {**key, "project_id": project_id, "nameplate_tpy": game.capacities[j],
         "sign_probability": np.dot(mean_mask, normal.signed[:, j]),
         "certified_tpd": np.dot(mean_mask, normal.certified_daily[:, j]),
         "conditional_delivery_t": np.dot(mean_mask, dispatch.allocated[:, j])}
        for j, project_id in enumerate(project_ids)
    ]
    return summary, by_path, by_project


def _paired_effects(path_data):
    """Price-path paired differences conditional on posted panel-calibrated rates."""
    output = []
    keys = ["experiment", "layout", "rate_rule", "window_days", "demand_t", "outage",
            "budget_yuan", "input_case"]
    for context, group in path_data.groupby(keys, sort=False):
        for metric in ("certified_tpd", "conditional_shortage_t", "full_delivery_probability"):
            wide = group.pivot(index="price_seed", columns="policy", values=metric)
            for policy, reference in (("S1", "S0"), ("S2", "S0"), ("S12", "S0"),
                                      ("S1", "S2"), ("S12", "S1"), ("S12", "S2")):
                delta = (wide[policy] - wide[reference]).to_numpy()
                mean = float(delta.mean())
                se = delta.std(ddof=1) / np.sqrt(len(delta))
                radius = student_t.ppf(.975, len(delta)-1) * se
                output.append({**dict(zip(keys, context)), "metric": metric, "policy": policy,
                               "reference": reference, "n_price_paths": len(delta), "paired_mean": mean,
                               "path_se": se, "conditional_ci_95_lower": mean-radius,
                               "conditional_ci_95_upper": mean+radius})
    return pd.DataFrame(output)


def run_capacity_experiments(tables_dir, *, n_paths=PATHS, years=YEARS, sensitivity=True,
                             holdout_paths=HOLDOUT_PATHS):
    """Run both experiments and write reproducible tables directly in tables_dir."""
    if not 2 <= n_paths <= HOLDOUT_FIRST_SEED - FIRST_SEED or holdout_paths < 2 or years < 1:
        raise ValueError("Use at least two independent paths per panel, nonoverlapping seed ranges and positive years.")
    output = Path(tables_dir)
    projects = pd.read_csv(PROJECTS)
    if len(projects) != 7 or projects.design_capacity_tpy.sum() != 8_590_000:
        raise ValueError("These experiments require the seven projects totalling 8.59 million t/year.")
    panel = shared_panel(n_paths, years)
    validation = shared_panel(holdout_paths, years, HOLDOUT_FIRST_SEED)
    summaries, paths, project_outcomes, sensitivity_rows, validation_rows = [], [], [], [], []

    def run(experiment, layout, window, demand, budget, *, input_case="central", frozen=None, extra=False):
        game = _game(projects, layout, experiment, input_case)
        normal = game.physical(window, demand)
        physical = {"none": normal}
        if experiment == "delivery":
            largest = int(np.argmax(game.capacities))
            physical["largest_unavailable"] = game.physical(window, demand, unavailable=largest)
        rates = {}
        for policy in POLICIES:
            cap_rate, out_rate = (rates_at_budget(game, normal, panel.margins, policy, budget)
                                  if frozen is None else frozen[policy])
            rates[policy] = cap_rate, out_rate
            dist = game.simulate(normal, panel.margins, cap_rate, out_rate)
            val_dist = None
            if frozen is None and not extra:
                val_dist = game.simulate(normal, validation.margins, cap_rate, out_rate)
            for outage, deliverable in physical.items():
                key = dict(experiment=experiment, layout=layout,
                           rate_rule="equal_budget" if frozen is None else "frozen_equal_size",
                           window_days=window, demand_t=demand, outage=outage, policy=policy,
                           budget_yuan=budget, input_case=input_case)
                summary, by_path, by_project = _measure(game, normal, deliverable, dist, panel,
                                                        cap_rate, out_rate, projects.project_id, key)
                if extra:
                    sensitivity_rows.append(summary)
                else:
                    summaries.append(summary)
                    paths.extend(by_path)
                    project_outcomes.extend(by_project)
                if val_dist is not None:
                    validation_key = {**key, "rate_rule": "frozen_holdout"}
                    val, _, _ = _measure(game, normal, deliverable, val_dist, validation, cap_rate,
                                         out_rate, projects.project_id, validation_key)
                    val.update(first_seed=HOLDOUT_FIRST_SEED, n_paths=holdout_paths, years=years,
                               call_years=int(validation.calls.sum()),
                               normal_spend_minus_target_yuan=val["normal_expected_spend_yuan"]
                               - (0. if policy == "S0" else budget))
                    validation_rows.append(val)
        return rates

    reference = run("size", "equal", 30, 20000, BUDGET)
    run("size", "actual", 30, 20000, BUDGET)
    run("size", "actual", 30, 20000, BUDGET, frozen=reference)
    for window in (7, 30):
        for demand in (3000, 20000):
            run("delivery", "actual", window, demand, BUDGET)
    if sensitivity:
        for budget in (BUDGET/2, BUDGET*1.5):
            for layout in ("equal", "actual"):
                run("size", layout, 30, 20000, budget, extra=True)
        for variant in ("higher_load_slower_response", "alternative_diesel_qualification"):
            run("delivery", "actual", 30, 20000, BUDGET, input_case=variant, extra=True)

    tables = {"policy_summary": pd.DataFrame(summaries), "path_summary": pd.DataFrame(paths),
              "project_summary": pd.DataFrame(project_outcomes), "price_paths": panel.prices}
    tables["holdout"] = pd.DataFrame(validation_rows)
    tables["paired_effects"] = _paired_effects(tables["path_summary"])
    if sensitivity:
        tables["sensitivity"] = pd.DataFrame(sensitivity_rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    return tables
