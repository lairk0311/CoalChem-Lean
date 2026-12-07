"""Emergency supply and proportional call-allocation rules."""
from __future__ import annotations

import numpy as np
from .parameters import ModelParams


def clip_share(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def per_project_emergency_quantity(params: ModelParams) -> float:
    return params.emergency_quantity_tonnes_per_event


def aggregate_emergency_supply(x: float, params: ModelParams) -> float:
    share = clip_share(x)
    q_e = per_project_emergency_quantity(params)
    demand = params.demand_gap_tonnes_per_event
    if q_e <= 0.0 or demand <= 0.0:
        return 0.0
    return min(demand, params.n_projects * share * q_e)


def call_quantity_per_active_project(x: float, params: ModelParams) -> float:
    share = clip_share(x)
    q_e = per_project_emergency_quantity(params)
    demand = params.demand_gap_tonnes_per_event
    if q_e <= 0.0 or demand <= 0.0:
        return 0.0
    if share <= 0.0:
        return q_e
    return min(q_e, demand / (params.n_projects * share))


def saturation_threshold(params: ModelParams) -> float:
    q_e = per_project_emergency_quantity(params)
    if q_e <= 0.0:
        return float("inf")
    return params.demand_gap_tonnes_per_event / (params.n_projects * q_e)


def supply_identity_error(x: float, params: ModelParams) -> float:
    share = clip_share(x)
    if share <= 0:
        return 0.0
    lhs = params.n_projects * share * call_quantity_per_active_project(share, params)
    rhs = aggregate_emergency_supply(share, params)
    return float(lhs - rhs)
