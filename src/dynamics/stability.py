"""Local stability diagnostics for the scalar replicator field."""
from __future__ import annotations

import math
from src.model.parameters import ModelParams, PolicySpec
from src.model.emergency_supply import saturation_threshold
from src.model.enterprise_payoffs import payoff_difference
from .replicator import replicator_field


def payoff_difference_slope(x: float, params: ModelParams, policy: PolicySpec) -> float:
    """Analytical slope away from the saturation kink."""
    x = float(x)
    xc = saturation_threshold(params)
    if x < 0 or x > 1:
        raise ValueError("x must lie in [0,1].")
    if math.isfinite(xc) and abs(x - xc) < 1e-9:
        return float("nan")
    q_e = params.emergency_quantity_tonnes_per_event
    D = params.demand_gap_tonnes_per_event
    if q_e <= 0 or D <= 0 or x < xc or x <= 0:
        return 0.0
    v = params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate
    return -params.annual_call_probability * v * D / (params.n_projects * x**2)


def replicator_derivative(x: float, params: ModelParams, policy: PolicySpec) -> float:
    delta = payoff_difference(x, params, policy)
    d_delta = payoff_difference_slope(x, params, policy)
    if math.isnan(d_delta):
        return float("nan")
    kappa = params.kappa_per_yuan
    return kappa * ((1.0 - 2.0 * x) * delta + x * (1.0 - x) * d_delta)


def finite_difference_jacobian(x: float, params: ModelParams, policy: PolicySpec, h: float = 1e-6) -> float:
    left = max(0.0, x - h)
    right = min(1.0, x + h)
    if right == left:
        return 0.0
    return (replicator_field(right, params, policy) - replicator_field(left, params, policy)) / (right - left)
