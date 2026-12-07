"""Controlled two-type experiments for the V3.2 policy comparisons."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from src.dynamics.equilibrium import long_run_from_initial
from src.model.parameters import build_matched_policies
from src.model.two_type import make_types, simulate_types, state_accounts


def dispatch_design(params):
    """Same demand, population and prices as the baseline; crossed maintenance and dispatch costs."""
    return params, 0.005, -10.0


def _sign_of_gap(revenue, cost):
    gap = revenue - cost
    roundoff = 4 * np.spacing(max(abs(revenue), abs(cost), 1.0))
    return 0 if abs(gap) <= roundoff else (1 if gap > 0 else -1)


def cost_only_limit(params, policy, groups):
    """Reachable limit under pro-rata allocation, equal physical capability and variable cost.

    For two distinct readiness costs the difference of log odds grows at a constant
    positive rate. Thus at the limit either the low-cost group is full or the
    high-cost group is empty. Each remaining edge has a nonincreasing payoff gap.
    The campaign starts on the unsaturated branch; the neutral high-type limit
    preserves its initial share up to the remaining unsaturated capacity.
    """
    low, high = groups
    if low.private_variable_cost != high.private_variable_cost:
        raise ValueError("The cost-only limit requires common variable costs.")
    x0 = params.initial_retention_share
    if x0 in (0, 1):
        return x0, x0
    if low.readiness_cost == high.readiness_cost:
        x = long_run_from_initial(params, policy)
        return x, x
    qe = params.emergency_quantity_tonnes_per_event
    demand = params.demand_gap_tonnes_per_event
    margin = params.annual_call_probability * (
        params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate
    )
    if margin < 0 or low.readiness_cost > high.readiness_cost:
        raise ValueError("The cost-only experiment requires nonnegative expected call margin and ordered types.")
    if demand == 0:
        qe = 0.0
    capacity_payment = policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day
    full_income = capacity_payment + margin * qe
    n = low.count + high.count
    # In a constant-payoff environment each type independently follows its sign.
    if margin == 0 or n * qe <= demand:
        def individual_limit(cost):
            sign = _sign_of_gap(full_income, cost)
            return x0 if sign == 0 else float(sign > 0)
        return individual_limit(low.readiness_cost), individual_limit(high.readiness_cost)

    low_entry = _sign_of_gap(full_income, low.readiness_cost)
    if low_entry < 0:
        return 0.0, 0.0
    if low_entry == 0:
        if x0 * n * qe > demand:
            raise ValueError("The low-type neutral plateau requires an initially unsaturated cost-sweep scenario.")
        return x0, 0.0

    # Fill in ascending readiness-cost order. A fractional final type is
    # indifferent at q=D/k, where k is the total participating project mass.
    low_only_income = capacity_payment + margin * min(qe, demand / low.count)
    if _sign_of_gap(low_only_income, low.readiness_cost) <= 0:
        mass = margin * demand / (low.readiness_cost - capacity_payment)
        return min(1.0, mass / low.count), 0.0
    high_at_low_only = _sign_of_gap(low_only_income, high.readiness_cost)
    if high_at_low_only < 0:
        return 1.0, 0.0
    if high_at_low_only == 0:
        plateau_end = max(0.0, (demand / qe - low.count) / high.count)
        return 1.0, min(x0, plateau_end)
    all_income = capacity_payment + margin * demand / n
    if _sign_of_gap(all_income, high.readiness_cost) >= 0:
        return 1.0, 1.0
    mass = margin * demand / (high.readiness_cost - capacity_payment)
    return 1.0, (mass - low.count) / high.count


def _h_critical(params, policy):
    """High-type zero-gap point on the unsaturated branch, from the split actually used."""
    base = -params.base_payoff_advantage_yuan_per_year
    if base == 0:
        return np.nan
    low_count = params.n_projects // 2
    potential = state_accounts(params, policy, make_types(params), (0.0, 0.0), "proportional")
    return potential["payoff_gap_high"] / (2 * low_count / params.n_projects * abs(base))


def _dispersion_grid(params, policies):
    values = {0.0, .00001, .0025, .005, .0075, .01, .0125, .013, .014, .015, .02,
              .025, .03, .04, .05, .06, .075, .1}
    for policy in policies.values():
        critical = _h_critical(params, policy)
        if 0 < critical < .1:
            for value in (critical - 1e-5, critical, critical + 1e-5):
                if 0 <= value <= .1:
                    values.add(round(value, 14))
    return sorted(values)


def _constraint_status(observed_peak, upper_bound, cap):
    if cap is not None and observed_peak > cap:
        return "violated_on_grid"
    if cap is None or upper_bound <= cap:
        return "certified_feasible"
    return "unresolved_between_samples"


def _path_summary(params, policy, groups, path):
    """Budget uses gross annual outlay; path extrema can occur between sample points.

    The total enrolled mass k is Lipschitz with |k'| <= sum(n_i*kappa*max|gap_i|/4).
    An upper envelope between each pair of sampled masses gives a conservative
    upper bound on monotone outlay and environmental damage. An inconclusive
    bound is reported separately from actual observed violations.
    """
    times = path["time_years"].to_numpy()
    last = path.iloc[-1]
    discounted = np.exp(-params.discount_rate_per_year * times)
    qe = params.emergency_quantity_tonnes_per_event
    kbar = params.reliable_daily_capacity_t_per_day
    max_speed = 0.0
    for group in groups:
        fixed = policy.capacity_payment_rate * kbar - group.readiness_cost
        margin = (params.emergency_sale_price_yuan_per_tonne - params.effective_excise_tax_yuan_per_tonne
                  - group.private_variable_cost + policy.output_subsidy_rate)
        max_gap = max(abs(fixed), abs(fixed + params.annual_call_probability * qe * margin))
        max_speed += params.kappa_per_yuan * group.count * max_gap / 4
    mass = groups[0].count * path["retention_low"].to_numpy() + groups[1].count * path["retention_high"].to_numpy()
    envelope = (mass[:-1] + mass[1:] + max_speed * np.diff(times)) / 2
    peak_mass_bound = min(params.n_projects, max(float(mass.max()), float(envelope.max())))
    peak_q_bound = min(params.demand_gap_tonnes_per_event, peak_mass_bound * qe)
    budget_bound = (peak_mass_bound * kbar * policy.capacity_payment_rate
                    + params.annual_call_probability * policy.output_subsidy_rate * peak_q_bound)
    damage_bound = (params.maintenance_environmental_damage_yuan_per_project_year * peak_mass_bound
                    + params.annual_call_probability * params.emergency_environmental_damage_yuan_per_tonne * peak_q_bound)
    observed_budget = float(path["gross_support_outlay"].max())
    observed_damage = float(path["total_environmental_damage"].max())
    budget_status = _constraint_status(observed_budget, budget_bound, params.annual_fiscal_budget_yuan)
    damage_status = _constraint_status(observed_damage, damage_bound, params.annual_environmental_damage_cap_yuan)
    return {
        "terminal_retention_low": last.retention_low, "terminal_retention_high": last.retention_high,
        "terminal_supply": last.aggregate_supply, "terminal_shortage": last.shortage,
        "terminal_delivery_low": last.delivery_low, "terminal_delivery_high": last.delivery_high,
        "terminal_expected_production_cost": last.expected_production_cost,
        "terminal_gross_outlay": last.gross_support_outlay, "terminal_net_financing": last.net_fiscal_requirement,
        "terminal_annual_welfare": last.annual_welfare,
        "discounted_welfare_yuan": trapezoid(discounted * path["annual_welfare"], times),
        "discounted_gross_outlay_yuan": trapezoid(discounted * path["gross_support_outlay"], times),
        "discounted_expected_production_cost_yuan": trapezoid(discounted * path["expected_production_cost"], times),
        "peak_gross_outlay_on_grid": observed_budget, "peak_gross_outlay_upper_bound": budget_bound,
        "peak_environmental_damage_on_grid": observed_damage, "peak_environmental_damage_upper_bound": damage_bound,
        "budget_status": budget_status, "environment_status": damage_status,
        "path_certified_feasible": budget_status == damage_status == "certified_feasible",
    }


def _compare_with_baseline(rows, keys):
    frame = pd.DataFrame(rows)
    baseline = frame.loc[frame.policy_id == "S0", keys + ["discounted_welfare_yuan"]]
    baseline = baseline.rename(columns={"discounted_welfare_yuan": "baseline_discounted_welfare_yuan"})
    frame = frame.merge(baseline, on=keys, validate="many_to_one")
    frame["welfare_gain_vs_S0_yuan"] = frame.discounted_welfare_yuan - frame.baseline_discounted_welfare_yuan
    feasible = frame.discounted_welfare_yuan.where(frame.path_certified_feasible)
    best = feasible.groupby([frame[k] for k in keys]).transform("max")
    frame["best_among_certified"] = feasible.eq(best)
    return frame


def _compact_path(path):
    idx = np.unique(np.linspace(0, len(path)-1, min(121, len(path))).round().astype(int))
    columns = ["time_years", "retention_low", "retention_high", "delivery_low", "delivery_high",
               "call_low", "call_high", "payoff_gap_low", "payoff_gap_high", "aggregate_capacity",
               "aggregate_supply", "shortage", "annual_welfare", "gross_support_outlay",
               "net_fiscal_requirement", "total_environmental_damage", "expected_production_cost"]
    return path.iloc[idx][columns].rename(columns={"aggregate_capacity": "available_capacity"})


def cost_dispersion_experiment(params, policies, h_values=None):
    rows = []
    if h_values is None:
        h_values = _dispersion_grid(params, policies)
    for h in h_values:
        types = make_types(params, h)
        for pid, policy in policies.items():
            path = simulate_types(params, policy, types, "proportional")
            low, high = cost_only_limit(params, policy, types)
            limit = state_accounts(params, policy, types, (low, high), "proportional")
            rows.append({
                "h": h, "policy_id": pid, "h_critical": _h_critical(params, policy),
                "demand_gap_tonnes": params.demand_gap_tonnes_per_event,
                "readiness_cost_low": types[0].readiness_cost, "readiness_cost_high": types[1].readiness_cost,
                "long_run_retention_low": low, "long_run_retention_high": high,
                "long_run_supply": limit["aggregate_supply"], "long_run_shortage": limit["shortage"],
                "long_run_annual_welfare": limit["annual_welfare"],
                **_path_summary(params, policy, types, path),
            })
    return _compare_with_baseline(rows, ["h"])


def dispatch_experiment(params, policies):
    params, h, spread = dispatch_design(params)
    groups = make_types(params, h, spread)
    rows, paths, snapshots = [], [], []
    for rule in ("proportional", "merit"):
        for pid, policy in policies.items():
            path = simulate_types(params, policy, groups, rule)
            header = {"rule": rule, "policy_id": pid, "h": h, "variable_cost_half_spread": spread,
                      "variable_cost_low": groups[0].private_variable_cost,
                      "variable_cost_high": groups[1].private_variable_cost,
                      "demand_gap_tonnes": params.demand_gap_tonnes_per_event}
            rows.append({**header, **_path_summary(params, policy, groups, path)})
            paths.append(_compact_path(path).assign(**header))
            # Same 80%-enrolled stocks under each rule. Only the dispatch order changes.
            snap = state_accounts(params, policy, groups, (0.8, 0.8), rule)
            snapshots.append({**header, **snap})
    return _compare_with_baseline(rows, ["rule"]), pd.concat(paths, ignore_index=True), pd.DataFrame(snapshots)


def integer_delivery_check(params):
    """Physical capacity at each integer state, independent of strategy revision or payoffs."""
    low, high = make_types(params)
    qe = params.emergency_quantity_tonnes_per_event
    demand = params.demand_gap_tonnes_per_event
    rows = []
    for k_low in range(low.count + 1):
        for k_high in range(high.count + 1):
            capacity = (k_low + k_high) * qe
            supply = min(capacity, demand)
            rows.append({"retained_low": k_low, "retained_high": k_high, "capacity_tonnes": capacity,
                         "supply_tonnes": supply, "shortage_tonnes": demand-supply, "meets_gap": supply >= demand})
    return pd.DataFrame(rows)


def run_experiments(params, output_dir):
    """Write scalar and path tables; prices remain fixed across types and dispatch rules."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    policies = build_matched_policies(params)
    dispersion = cost_dispersion_experiment(params, policies)
    dispatch, paths, snapshot = dispatch_experiment(params, policies)
    tables = {
        "cost_dispersion.csv": dispersion, "dispatch_comparison.csv": dispatch,
        "dispatch_paths.csv": paths, "dispatch_snapshot.csv": snapshot,
        "integer_delivery.csv": integer_delivery_check(params),
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False, lineterminator="\n")
    return tables
