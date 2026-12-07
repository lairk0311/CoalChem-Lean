"""One-way policy-standard sensitivity analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model.parameters import ModelParams, PolicySpec
from src.dynamics.equilibrium import find_equilibria, stable_isolated_equilibria
from src.simulation.solve_ode import simulate_policy


def _long_run_from_initial(params: ModelParams, policy: PolicySpec, horizon: float = 60.0) -> float:
    from src.dynamics.replicator import replicator_field
    x0 = float(params.initial_retention_share)
    if x0 <= 0.0 or x0 >= 1.0:
        return x0
    equilibria = find_equilibria(params, policy)
    stable = [e for e in equilibria if e.x is not None and e.stability == "asymptotically stable"]
    continua = [e for e in equilibria if e.kind == "continuum"]
    for eq in continua:
        lo = 0.0 if eq.interval_start is None else float(eq.interval_start)
        hi = 1.0 if eq.interval_end is None else float(eq.interval_end)
        if lo - 1e-10 <= x0 <= hi + 1e-10:
            return x0
    direction = replicator_field(x0, params, policy)
    if abs(direction) < 1e-12:
        return x0
    if direction > 0:
        candidates = [float(e.x) for e in stable if float(e.x) >= x0 - 1e-10]
        candidates += [float(e.interval_end) for e in continua if e.interval_end is not None and float(e.interval_end) >= x0 - 1e-10]
        return min(candidates) if candidates else 1.0
    candidates = [float(e.x) for e in stable if float(e.x) <= x0 + 1e-10]
    candidates += [float(e.interval_start) for e in continua if e.interval_start is not None and float(e.interval_start) <= x0 + 1e-10]
    return max(candidates) if candidates else 0.0


def capacity_payment_sensitivity(params: ModelParams, base_policy: PolicySpec, values=None) -> pd.DataFrame:
    if values is None:
        values = np.linspace(0.0, 30_000.0, 31)
    rows = []
    for a in values:
        policy = PolicySpec("S1_sensitivity", "Capacity sensitivity",
                            capacity_payment_rate=float(a), output_subsidy_rate=0.0,
                            annual_admin_cost_yuan=base_policy.annual_admin_cost_yuan)
        x_star = _long_run_from_initial(params, policy)
        rows.append({
            "capacity_payment_yuan_per_t_day_year": float(a),
            "long_run_retention_share": x_star,
            "aggregate_emergency_supply_tonnes": min(params.demand_gap_tonnes_per_event,
                params.n_projects * x_star * params.emergency_quantity_tonnes_per_event),
        })
    return pd.DataFrame(rows)


def output_subsidy_sensitivity(params: ModelParams, base_policy: PolicySpec, values=None) -> pd.DataFrame:
    if values is None:
        values = np.linspace(0.0, 4_000.0, 31)
    rows = []
    for s in values:
        policy = PolicySpec("S2_sensitivity", "Output subsidy sensitivity",
                            capacity_payment_rate=0.0, output_subsidy_rate=float(s),
                            annual_admin_cost_yuan=base_policy.annual_admin_cost_yuan)
        x_star = _long_run_from_initial(params, policy)
        rows.append({
            "output_subsidy_yuan_per_tonne": float(s),
            "long_run_retention_share": x_star,
            "aggregate_emergency_supply_tonnes": min(params.demand_gap_tonnes_per_event,
                params.n_projects * x_star * params.emergency_quantity_tonnes_per_event),
        })
    return pd.DataFrame(rows)
