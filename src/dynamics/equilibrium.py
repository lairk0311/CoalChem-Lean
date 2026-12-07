"""Analytical equilibrium candidates and one-sided stability classification.

The payoff difference is piecewise smooth because emergency demand is capped.
The solver handles the unsaturated constant-payoff segment, the saturated
1/x segment, boundary equilibria, and degenerate continua.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import math

from src.model.parameters import ModelParams, PolicySpec
from src.model.emergency_supply import saturation_threshold
from src.model.enterprise_payoffs import payoff_difference


@dataclass
class Equilibrium:
    x: Optional[float]
    kind: str
    stability: str
    note: str = ""
    interval_start: Optional[float] = None
    interval_end: Optional[float] = None


def _boundary_stability(boundary, params, policy, tol):
    xc = saturation_threshold(params)
    if boundary == 0.0:
        eps = 1e-7
        if math.isfinite(xc) and xc > 0:
            eps = min(eps, max(xc / 10.0, 1e-10))
        delta = payoff_difference(eps, params, policy)
    else:
        eps = 1e-7
        if math.isfinite(xc) and 0 < xc < 1:
            eps = min(eps, max((1.0 - xc) / 10.0, 1e-10))
        delta = payoff_difference(1.0 - eps, params, policy)
    if boundary == 0.0:
        if delta < -tol:
            return "asymptotically stable"
        if delta > tol:
            return "unstable"
    else:
        if delta > tol:
            return "asymptotically stable"
        if delta < -tol:
            return "unstable"
    return "neutral / non-hyperbolic"


def _interior_stability(root, params, policy, tol):
    xc = saturation_threshold(params)
    eps = min(1e-6, root / 10.0, (1.0 - root) / 10.0)
    if math.isfinite(xc):
        distance = abs(root - xc)
        if distance > 0:
            eps = min(eps, distance / 3.0)
    eps = max(eps, 1e-10)
    left = payoff_difference(max(root - eps, 0.0), params, policy)
    right = payoff_difference(min(root + eps, 1.0), params, policy)
    if left > tol and right < -tol:
        return "asymptotically stable"
    if left < -tol and right > tol:
        return "unstable"
    if left * right > 0:
        return "semi-stable / higher-order"
    return "non-hyperbolic / kink"


def find_equilibria(params: ModelParams, policy: PolicySpec, tol: float = 1e-8) -> List[Equilibrium]:
    """Find all stationary points in [0,1], including degenerate intervals."""
    A = params.base_payoff_advantage_yuan_per_year
    A_j = A + policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day
    v_j = params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate
    p = params.annual_call_probability
    D = params.demand_gap_tonnes_per_event
    N = float(params.n_projects)
    q_e = params.emergency_quantity_tonnes_per_event
    xc = saturation_threshold(params)

    if D <= 0.0 or q_e <= 0.0:
        if abs(A_j) <= tol:
            return [Equilibrium(None, "continuum", "neutral / non-hyperbolic",
                                 "Every x in [0,1] is stationary.", 0.0, 1.0)]
        return [
            Equilibrium(0.0, "boundary", _boundary_stability(0.0, params, policy, tol)),
            Equilibrium(1.0, "boundary", _boundary_stability(1.0, params, policy, tol)),
        ]

    low_delta = A_j + p * v_j * q_e
    if xc >= 1.0:
        if abs(low_delta) <= tol:
            return [Equilibrium(None, "continuum", "neutral / non-hyperbolic",
                                "Every x in [0,1] is stationary.", 0.0, 1.0)]
        return [
            Equilibrium(0.0, "boundary", _boundary_stability(0.0, params, policy, tol)),
            Equilibrium(1.0, "boundary", _boundary_stability(1.0, params, policy, tol)),
        ]

    points: List[Equilibrium] = []
    if abs(low_delta) <= tol and xc > 0:
        points.append(Equilibrium(None, "continuum", "neutral / non-hyperbolic",
                                  "Every x in the unsaturated interval is stationary.",
                                  0.0, min(xc, 1.0)))
    else:
        points.append(Equilibrium(0.0, "boundary", _boundary_stability(0.0, params, policy, tol)))

    if abs(A_j) > tol and xc < 1.0:
        root = -(p * v_j * D) / (N * A_j)
        if xc + tol < root < 1.0 - tol:
            points.append(Equilibrium(float(root), "interior",
                                      _interior_stability(float(root), params, policy, tol),
                                      "Root in the demand-saturated region."))

    points.append(Equilibrium(1.0, "boundary", _boundary_stability(1.0, params, policy, tol)))
    return points


def stable_isolated_equilibria(params: ModelParams, policy: PolicySpec) -> List[Equilibrium]:
    return [
        eq for eq in find_equilibria(params, policy)
        if eq.x is not None and eq.stability == "asymptotically stable"
    ]
