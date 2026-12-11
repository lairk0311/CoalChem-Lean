"""Stationary sets, one-sided stability and reachable limits of the V3 replicator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from src.model.emergency_supply import call_quantity_per_active_project, saturation_threshold
from src.model.parameters import ModelParams, PolicySpec


@dataclass
class Equilibrium:
    x: Optional[float]
    kind: str
    stability: str
    note: str = ""
    interval_start: Optional[float] = None
    interval_end: Optional[float] = None


_ATTRACTING = "asymptotically stable"


def _gap_sign(fixed: float, call_income: float, tol: float) -> int:
    """Only snap cancellation at floating-point precision, in payoff units."""
    gap = fixed + call_income
    if (fixed < 0 < call_income) or (call_income < 0 < fixed):
        roundoff = math.ulp(max(abs(fixed), abs(call_income)))
        if abs(gap) <= min(tol, roundoff):
            return 0
    return int(gap > 0) - int(gap < 0)


def find_equilibria(params: ModelParams, policy: PolicySpec, tol: float = 1e-8) -> list[Equilibrium]:
    """Return the stationary sets in ascending order, including their endpoints."""
    if tol < 0 or not math.isfinite(tol):
        raise ValueError("tol must be finite and non-negative.")
    fixed = (params.base_payoff_advantage_yuan_per_year
             + policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day)
    call_margin = params.annual_call_probability * (
        params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate
    )
    rare_volume = call_quantity_per_active_project(0.0, params)
    full_volume = call_quantity_per_active_project(1.0, params)
    low_sign = _gap_sign(fixed, call_margin * rare_volume, tol)
    high_sign = _gap_sign(fixed, call_margin * full_volume, tol)
    constant_gap = call_margin == 0 or full_volume == rare_volume
    if constant_gap and low_sign == 0:
        return [Equilibrium(None, "continuum", "neutral / non-hyperbolic",
                            "Every share is stationary.", 0.0, 1.0)]

    points = []
    if low_sign == 0:
        points.append(Equilibrium(None, "continuum", "neutral / non-hyperbolic",
                                  "Every share through demand saturation is stationary.",
                                  0.0, saturation_threshold(params)))
    else:
        points.append(Equilibrium(0.0, "boundary", _ATTRACTING if low_sign < 0 else "unstable"))

    # A strictly monotone saturated branch crosses zero once iff its signs differ.
    if low_sign * high_sign < 0:
        root = -(call_margin * full_volume) / fixed
        stability = _ATTRACTING if call_margin > 0 else "unstable"
        points.append(Equilibrium(root, "interior", stability, "Root in the saturated branch."))

    # At equality at x=1, q(x)>q(1) immediately to its left.
    left_of_one = high_sign if high_sign else (1 if call_margin > 0 else -1)
    note = "" if high_sign else "Non-hyperbolic endpoint; stability is one-sided."
    points.append(Equilibrium(1.0, "boundary", _ATTRACTING if left_of_one > 0 else "unstable", note))
    return points


def stable_isolated_equilibria(params: ModelParams, policy: PolicySpec) -> list[Equilibrium]:
    return [eq for eq in find_equilibria(params, policy)
            if eq.x is not None and eq.stability == _ATTRACTING]


def long_run_from_initial(params: ModelParams, policy: PolicySpec, x0: float | None = None) -> float:
    """Limit reached from x0 under the deterministic one-dimensional dynamics."""
    initial = float(params.initial_retention_share if x0 is None else x0)
    if not 0.0 <= initial <= 1.0:
        raise ValueError("x0 must lie in [0,1].")
    if initial == 0.0 or initial == 1.0:
        return initial

    previous_end = 0.0
    for eq in find_equilibria(params, policy):
        if eq.x is None:
            left, right = eq.interval_start, eq.interval_end
        else:
            left = right = eq.x
        if left <= initial <= right:
            return initial
        if initial < left:
            # No stationary point lies in this open interval. Its right endpoint
            # is isolated because any stationary interval begins at zero.
            return left if eq.stability == _ATTRACTING else previous_end
        previous_end = right
    raise RuntimeError("The stationary set must contain the boundary x=1.")
