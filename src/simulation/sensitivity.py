"""One-way policy-standard sensitivity analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model.parameters import ModelParams, PolicySpec
from src.dynamics.equilibrium import long_run_from_initial
from src.model.emergency_supply import aggregate_emergency_supply


def capacity_payment_sensitivity(params: ModelParams, base_policy: PolicySpec, values=None) -> pd.DataFrame:
    if values is None:
        values = np.linspace(0.0, 30_000.0, 31)
    rows = []
    for a in values:
        policy = PolicySpec("S1_sensitivity", "Capacity sensitivity",
                            capacity_payment_rate=float(a), output_subsidy_rate=0.0,
                            annual_admin_cost_yuan=base_policy.annual_admin_cost_yuan)
        x_star = long_run_from_initial(params, policy)
        rows.append({
            "capacity_payment_yuan_per_t_day_year": float(a),
            "long_run_retention_share": x_star,
            "aggregate_emergency_supply_tonnes": aggregate_emergency_supply(x_star, params),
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
        x_star = long_run_from_initial(params, policy)
        rows.append({
            "output_subsidy_yuan_per_tonne": float(s),
            "long_run_retention_share": x_star,
            "aggregate_emergency_supply_tonnes": aggregate_emergency_supply(x_star, params),
        })
    return pd.DataFrame(rows)
