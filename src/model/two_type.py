"""Participation, dispatch and annual accounts for two project types.

Types can differ in their private readiness cost and their private and social
variable costs. Reliable capacity, contract rates and real readiness costs
are common within each experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import expit, logit

from .government_welfare import welfare_components
from .parameters import ModelParams, PolicySpec


@dataclass(frozen=True)
class ProjectType:
    label: str
    count: int
    readiness_cost: float
    private_variable_cost: float
    social_variable_cost: float


def make_types(params: ModelParams, h: float = 0.0, variable_cost_spread: float = 0.0):
    """Split N into near-equal cohorts, preserving count-weighted mean costs.

    For equal counts the private readiness costs are F ± h|F|; the variable
    costs are the respective V3.1 costs ± spread (yuan/tonne). Negative
    spread reverses the order of variable costs independently of readiness.
    """
    if not isfinite(h) or h < 0 or not isfinite(variable_cost_spread):
        raise ValueError("Use finite cost spreads and nonnegative readiness dispersion.")
    n = params.n_projects
    if n < 2 or int(n) != n:
        raise ValueError("Two project types require at least two whole projects.")
    n_low = int(n) // 2
    n_high = int(n) - n_low
    base_cost = -params.base_payoff_advantage_yuan_per_year
    groups = []
    for label, count, offset in (("low", n_low, -2 * n_high / n),
                                 ("high", n_high, 2 * n_low / n)):
        private_cost = params.emergency_variable_cost_yuan_per_tonne + offset * variable_cost_spread
        resource_cost = params.social_variable_cost_yuan_per_tonne + offset * variable_cost_spread
        if min(private_cost, resource_cost) < 0:
            raise ValueError("The chosen spread creates a negative variable production cost.")
        groups.append(ProjectType(label, count, base_cost + offset * h * abs(base_cost),
                                  private_cost, resource_cost))
    return tuple(groups)


def _check_inputs(params, types, shares, rule):
    if rule not in ("proportional", "merit"):
        raise ValueError("Dispatch rule must be 'proportional' or 'merit'.")
    if len(types) != 2 or sum(group.count for group in types) != params.n_projects:
        raise ValueError("Two cohorts must account for the project population.")
    if len(shares) != 2 or any(not 0 <= value <= 1 for value in shares):
        raise ValueError("Specify two retention shares in [0,1].")


def _volume(remaining, mass, capability):
    """Call per enrolled project, with a one-sided rare-entrant convention."""
    if remaining <= 0:
        return 0.0
    if mass * capability <= remaining:
        return capability
    return remaining / mass


def _calls(params, types, shares, rule):
    demand = params.demand_gap_tonnes_per_event
    qe = params.emergency_quantity_tonnes_per_event
    masses = (types[0].count * shares[0], types[1].count * shares[1])
    if rule == "proportional" or types[0].social_variable_cost == types[1].social_variable_cost:
        call = _volume(demand, sum(masses), qe)
        return call, call

    first = 0 if types[0].social_variable_cost < types[1].social_variable_cost else 1
    second = 1 - first
    calls = [0.0, 0.0]
    calls[first] = _volume(demand, masses[first], qe)
    # Deduct the first tier's actual capacity. Its rare-entrant quantity
    # does not displace any delivered tonnes when that tier has zero mass.
    residual = max(demand - masses[first] * qe, 0.0)
    calls[second] = _volume(residual, masses[second], qe)
    return calls[0], calls[1]


def _payoff_gaps(params, policy, types, calls):
    capacity_payment = policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day
    net_price = (params.emergency_sale_price_yuan_per_tonne
                 - params.effective_excise_tax_yuan_per_tonne + policy.output_subsidy_rate)
    return tuple(capacity_payment - group.readiness_cost
                 + params.annual_call_probability * call * (net_price - group.private_variable_cost)
                 for group, call in zip(types, calls))


def state_accounts(params: ModelParams, policy: PolicySpec, types, shares, rule: str):
    """Instantaneous dispatch (tonnes/event), private payoff gaps and annual welfare."""
    _check_inputs(params, types, shares, rule)
    calls = _calls(params, types, shares, rule)
    gaps = _payoff_gaps(params, policy, types, calls)
    masses = tuple(group.count * x for group, x in zip(types, shares))
    deliveries = tuple(mass * call for mass, call in zip(masses, calls))
    share = sum(masses) / params.n_projects

    # A common capability and work-conserving dispatch make total supply a
    # function of the weighted share. Reuse the V3.1 fiscal and welfare ledger.
    ledger = welfare_components(share, params, policy)
    production = params.annual_call_probability * sum(group.social_variable_cost * quantity
                                                       for group, quantity in zip(types, deliveries))
    welfare = ledger["annual_welfare"] + ledger["expected_real_emergency_production_cost"] - production
    return {
        **ledger, "annual_welfare": welfare,
        "expected_real_emergency_production_cost": production, "expected_production_cost": production,
        "retention_low": shares[0], "retention_high": shares[1],
        "delivery_low": deliveries[0], "delivery_high": deliveries[1],
        "call_low": calls[0], "call_high": calls[1],
        "payoff_gap_low": gaps[0], "payoff_gap_high": gaps[1],
        "aggregate_capacity": sum(masses) * params.emergency_quantity_tonnes_per_event,
        "aggregate_supply": ledger["aggregate_emergency_supply"],
        "shortage": params.demand_gap_tonnes_per_event - ledger["aggregate_emergency_supply"],
    }


def simulate_types(params: ModelParams, policy: PolicySpec, types, rule: str, initial=None):
    """Integrate the two within-type replicators in log odds over the policy horizon."""
    if initial is None:
        initial = (params.initial_retention_share,) * 2
    initial = np.asarray(initial, dtype=float)
    _check_inputs(params, types, initial, rule)
    times = np.linspace(0.0, params.horizon_years, params.n_time_points)
    active = (initial > 0) & (initial < 1)
    paths = np.tile(initial, (len(times), 1))
    if active.any():
        def rhs(time, log_odds):
            shares = initial.copy()
            shares[active] = expit(log_odds)
            calls = _calls(params, types, shares, rule)
            gaps = np.asarray(_payoff_gaps(params, policy, types, calls))
            return params.kappa_per_yuan * gaps[active]

        solution = solve_ivp(rhs, (0.0, params.horizon_years), logit(initial[active]), t_eval=times,
                             rtol=1e-9, atol=1e-11, max_step=params.max_step_years)
        if not solution.success:
            raise RuntimeError(f"Two-type integration failed for {policy.policy_id}: {solution.message}")
        paths[:, active] = expit(solution.y.T)
        paths[0] = initial
    return pd.DataFrame([
        {"time_years": t, **state_accounts(params, policy, types, shares, rule)}
        for t, shares in zip(times, paths)
    ])
