"""Reduced-form incremental government welfare and fiscal accounting."""
from __future__ import annotations

from typing import Dict
from .parameters import ModelParams, PolicySpec
from .emergency_supply import aggregate_emergency_supply, clip_share


def shortage_loss(shortage_tonnes: float, params: ModelParams) -> float:
    z = max(float(shortage_tonnes), 0.0)
    return (
        params.shortage_loss_linear_yuan_per_tonne * z
        + 0.5 * params.shortage_loss_quadratic_yuan_per_tonne2 * z**2
    )


def fiscal_components(x: float, params: ModelParams, policy: PolicySpec) -> Dict[str, float]:
    share = clip_share(x)
    q_total = aggregate_emergency_supply(share, params)
    capacity_outlay = (
        params.n_projects * share * policy.capacity_payment_rate
        * params.reliable_daily_capacity_t_per_day
    )
    output_subsidy_outlay = (
        params.annual_call_probability * policy.output_subsidy_rate * q_total
    )
    gross_support_outlay = capacity_outlay + output_subsidy_outlay
    expected_tonnes = params.annual_call_probability * q_total
    gross_excise_revenue = expected_tonnes * params.effective_excise_tax_yuan_per_tonne
    displaced_excise_revenue = expected_tonnes * params.displaced_excise_revenue_yuan_per_tonne
    incremental_excise_revenue = gross_excise_revenue - displaced_excise_revenue
    net_fiscal_requirement = gross_support_outlay - incremental_excise_revenue
    return {
        "capacity_outlay": capacity_outlay,
        "output_subsidy_outlay": output_subsidy_outlay,
        "gross_support_outlay": gross_support_outlay,
        "gross_excise_revenue": gross_excise_revenue,
        "displaced_excise_revenue": displaced_excise_revenue,
        "incremental_excise_revenue": incremental_excise_revenue,
        "net_fiscal_requirement": net_fiscal_requirement,
    }


def welfare_components(x: float, params: ModelParams, policy: PolicySpec) -> dict[str, float | bool | None]:
    share = clip_share(x)
    q_total = aggregate_emergency_supply(share, params)
    demand = params.demand_gap_tonnes_per_event
    remaining_shortage = max(demand - q_total, 0.0)
    avoided_shortage_loss = params.annual_call_probability * (
        shortage_loss(demand, params) - shortage_loss(remaining_shortage, params)
    )
    real_maintenance_cost = (
        params.n_projects * share * params.real_maintenance_cost_yuan_per_project_year
    )
    expected_real_emergency_production_cost = (
        params.annual_call_probability * q_total
        * params.social_variable_cost_yuan_per_tonne
    )
    maintenance_environmental_damage = (
        params.n_projects * share
        * params.maintenance_environmental_damage_yuan_per_project_year
    )
    emergency_environmental_damage = (
        params.annual_call_probability * q_total
        * params.emergency_environmental_damage_yuan_per_tonne
    )
    total_environmental_damage = (
        maintenance_environmental_damage + emergency_environmental_damage
    )
    fiscal = fiscal_components(share, params, policy)
    fiscal_shadow_cost = params.fiscal_shadow_cost * fiscal["net_fiscal_requirement"]
    gross_budget_headroom = params.annual_fiscal_budget_yuan - fiscal["gross_support_outlay"]
    environment_cap = params.annual_environmental_damage_cap_yuan
    environment_headroom = None if environment_cap is None else environment_cap - total_environmental_damage
    budget_feasible = gross_budget_headroom >= 0
    environment_feasible = environment_headroom is None or environment_headroom >= 0
    admin_cost = policy.annual_admin_cost_yuan
    total_welfare = (
        avoided_shortage_loss - real_maintenance_cost
        - expected_real_emergency_production_cost
        - total_environmental_damage - admin_cost - fiscal_shadow_cost
    )
    return {
        "x": share,
        "aggregate_emergency_supply": q_total,
        "avoided_shortage_loss": avoided_shortage_loss,
        "real_maintenance_cost": real_maintenance_cost,
        "expected_real_emergency_production_cost": expected_real_emergency_production_cost,
        "maintenance_environmental_damage": maintenance_environmental_damage,
        "emergency_environmental_damage": emergency_environmental_damage,
        "total_environmental_damage": total_environmental_damage,
        "admin_cost": admin_cost,
        **fiscal,
        "fiscal_shadow_cost": fiscal_shadow_cost,
        "gross_budget_headroom": gross_budget_headroom,
        "environment_headroom": environment_headroom,
        "budget_feasible": budget_feasible,
        "environment_feasible": environment_feasible,
        "feasible": budget_feasible and environment_feasible,
        "annual_welfare": total_welfare,
    }
