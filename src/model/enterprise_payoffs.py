"""Enterprise payoffs under S0, S1, S2 and S12."""
from __future__ import annotations

from typing import Dict
from .parameters import ModelParams, PolicySpec
from .emergency_supply import call_quantity_per_active_project, clip_share


def payoff_components(x: float, params: ModelParams, policy: PolicySpec) -> Dict[str, float]:
    share = clip_share(x)
    q_call = call_quantity_per_active_project(share, params)
    q_e = params.emergency_quantity_tonnes_per_event
    reliable_daily_capacity = params.reliable_daily_capacity_t_per_day
    capacity_payment = policy.capacity_payment_rate * reliable_daily_capacity
    expected_call_quantity = params.annual_call_probability * q_call
    emergency_margin_including_subsidy = (
        params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate
    )
    expected_emergency_contribution = expected_call_quantity * emergency_margin_including_subsidy
    payoff_M = (
        params.normal_payoff_M_yuan_per_year
        - params.fixed_maintenance_cost_yuan_per_project_year
        + capacity_payment
        + expected_emergency_contribution
    )
    payoff_N = params.normal_payoff_N_yuan_per_year
    return {
        "x": share,
        "q_emergency_per_project": q_e,
        "call_quantity_per_active_project": q_call,
        "base_payoff_advantage": params.base_payoff_advantage_yuan_per_year,
        "emergency_unit_margin": params.emergency_unit_margin_yuan_per_tonne,
        "capacity_payment_per_project": capacity_payment,
        "expected_emergency_contribution": expected_emergency_contribution,
        "payoff_M": payoff_M,
        "payoff_N": payoff_N,
        "payoff_difference": payoff_M - payoff_N,
    }


def payoff_difference(x: float, params: ModelParams, policy: PolicySpec) -> float:
    return payoff_components(x, params, policy)["payoff_difference"]
