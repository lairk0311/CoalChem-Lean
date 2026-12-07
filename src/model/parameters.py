"""Model parameters and the four policy regimes.

All monetary payoffs are annual yuan per project unless stated otherwise.
The defaults are illustrative, not empirical.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Dict


@dataclass(frozen=True)
class ModelParams:
    n_projects: int = 8
    daily_net_incremental_capacity_t_per_day: float = 100.0
    availability_rate: float = 0.85
    emergency_window_days: float = 90.0
    response_time_days: float = 5.0
    demand_gap_tonnes_per_event: float = 40_000.0
    annual_call_probability: float = 0.12
    normal_payoff_M_yuan_per_year: float = 0.0
    normal_payoff_N_yuan_per_year: float = 0.0
    fixed_maintenance_cost_yuan_per_project_year: float = 1_600_000.0
    emergency_sale_price_yuan_per_tonne: float = 4_200.0
    emergency_variable_cost_yuan_per_tonne: float = 3_700.0
    effective_excise_tax_yuan_per_tonne: float = 100.0
    capacity_payment_yuan_per_tonne_day_year: float = 15_000.0
    emergency_output_subsidy_yuan_per_tonne: float = 2_000.0
    kappa_per_yuan: float = 1.0e-5
    initial_retention_share: float = 0.10
    horizon_years: float = 30.0
    n_time_points: int = 1501
    max_step_years: float = 0.05
    discount_rate_per_year: float = 0.03
    shortage_loss_linear_yuan_per_tonne: float = 8_000.0
    shortage_loss_quadratic_yuan_per_tonne2: float = 0.10
    real_maintenance_cost_yuan_per_project_year: float = 1_600_000.0
    maintenance_environmental_damage_yuan_per_project_year: float = 20_000.0
    emergency_environmental_damage_yuan_per_tonne: float = 100.0
    fiscal_shadow_cost: float = 0.20
    annual_fiscal_budget_yuan: float = 100_000_000.0
    fermi_selection_intensity_per_yuan: float = 1.0e-6
    mutation_rate: float = 0.0
    random_seed: int = 20261207
    # Quantities used to price the contract ex ante. Scenario inputs above
    # can change without renegotiating the posted rates.
    reference_call_probability: float = 0.12
    reference_call_quantity_tonnes: float = 7_225.0
    reference_reliable_daily_capacity_t_per_day: float = 85.0
    reference_annual_support_yuan_per_project: float = 1_275_000.0
    combined_capacity_payment_share: float = 0.5
    displaced_excise_revenue_yuan_per_tonne: float = 0.0
    real_emergency_cost_yuan_per_tonne: float | None = None
    annual_environmental_damage_cap_yuan: float | None = None

    def __post_init__(self) -> None:
        if self.n_projects <= 0:
            raise ValueError("n_projects must be positive.")
        if self.daily_net_incremental_capacity_t_per_day < 0:
            raise ValueError("Daily incremental capacity cannot be negative.")
        if not 0.0 <= self.availability_rate <= 1.0:
            raise ValueError("availability_rate must lie in [0, 1].")
        if self.emergency_window_days < 0 or self.response_time_days < 0:
            raise ValueError("Emergency window and response time must be non-negative.")
        if self.demand_gap_tonnes_per_event < 0:
            raise ValueError("Demand gap cannot be negative.")
        if not 0.0 <= self.annual_call_probability <= 1.0:
            raise ValueError("annual_call_probability must lie in [0, 1].")
        if self.kappa_per_yuan <= 0:
            raise ValueError("kappa_per_yuan must be positive.")
        if not 0.0 <= self.initial_retention_share <= 1.0:
            raise ValueError("initial_retention_share must lie in [0, 1].")
        if self.horizon_years <= 0 or self.n_time_points < 2:
            raise ValueError("Simulation horizon and number of time points are invalid.")
        if self.fiscal_shadow_cost < 0:
            raise ValueError("fiscal_shadow_cost must be non-negative.")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must lie in [0, 1].")
        if not 0.0 < self.reference_call_probability <= 1.0:
            raise ValueError("reference_call_probability must lie in (0, 1].")
        for name in ("reference_call_quantity_tonnes", "reference_reliable_daily_capacity_t_per_day"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not 0.0 <= self.combined_capacity_payment_share <= 1.0:
            raise ValueError("combined_capacity_payment_share must lie in [0, 1].")
        for name in ("reference_annual_support_yuan_per_project", "annual_fiscal_budget_yuan",
                     "displaced_excise_revenue_yuan_per_tonne", "real_emergency_cost_yuan_per_tonne",
                     "annual_environmental_damage_cap_yuan", "emergency_environmental_damage_yuan_per_tonne",
                     "maintenance_environmental_damage_yuan_per_project_year"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative.")

    @property
    def reliable_daily_capacity_t_per_day(self) -> float:
        return self.daily_net_incremental_capacity_t_per_day * self.availability_rate

    @property
    def emergency_quantity_tonnes_per_event(self) -> float:
        usable_days = max(self.emergency_window_days - self.response_time_days, 0.0)
        return self.reliable_daily_capacity_t_per_day * usable_days

    @property
    def base_payoff_advantage_yuan_per_year(self) -> float:
        return (
            self.normal_payoff_M_yuan_per_year
            - self.normal_payoff_N_yuan_per_year
            - self.fixed_maintenance_cost_yuan_per_project_year
        )

    @property
    def emergency_unit_margin_yuan_per_tonne(self) -> float:
        return (
            self.emergency_sale_price_yuan_per_tonne
            - self.emergency_variable_cost_yuan_per_tonne
            - self.effective_excise_tax_yuan_per_tonne
        )

    @property
    def saturation_threshold(self) -> float:
        q_e = self.emergency_quantity_tonnes_per_event
        if q_e <= 0:
            return float("inf")
        return self.demand_gap_tonnes_per_event / (self.n_projects * q_e)

    @property
    def social_variable_cost_yuan_per_tonne(self) -> float:
        if self.real_emergency_cost_yuan_per_tonne is None:
            return self.emergency_variable_cost_yuan_per_tonne
        return self.real_emergency_cost_yuan_per_tonne


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    name: str
    capacity_payment_rate: float = 0.0
    output_subsidy_rate: float = 0.0
    annual_admin_cost_yuan: float = 0.0
    description: str = ""


def build_policies(params: ModelParams) -> Dict[str, PolicySpec]:
    """Original V3.0 rates, including full stacking of S1 and S2 in S12."""
    a = params.capacity_payment_yuan_per_tonne_day_year
    s = params.emergency_output_subsidy_yuan_per_tonne
    return {
        "S0": PolicySpec("S0", "Status quo", 0.0, 0.0, 0.0,
                         "No additional emergency-capacity support."),
        "S1": PolicySpec("S1", "Capacity compensation", a, 0.0, 300_000.0,
                         "Payment for verified and contracted emergency availability."),
        "S2": PolicySpec("S2", "Emergency-output subsidy", 0.0, s, 200_000.0,
                         "Additional payment only for verified emergency incremental output."),
        "S12": PolicySpec("S12", "Capacity + output support", a, s, 450_000.0,
                          "Combination of availability payment and output subsidy."),
    }


def build_matched_policies(params: ModelParams) -> Dict[str, PolicySpec]:
    """Price S1, S2 and S12 for equal expected support at the reference call volume."""
    policies = build_policies(params)
    support = params.reference_annual_support_yuan_per_project
    capacity_rate = support / params.reference_reliable_daily_capacity_t_per_day
    output_rate = support / (params.reference_call_probability * params.reference_call_quantity_tonnes)
    shares = {"S1": 1.0, "S2": 0.0, "S12": params.combined_capacity_payment_share}
    for policy_id, share in shares.items():
        policies[policy_id] = replace(
            policies[policy_id],
            capacity_payment_rate=share * capacity_rate,
            output_subsidy_rate=(1.0 - share) * output_rate,
        )
    return policies


def policy_design_diagnostics(params: ModelParams, policy: PolicySpec) -> dict[str, float | None]:
    """Annual private break-even at the design point and marginal real cost of extra supply."""
    expected_reference_tonnes = params.reference_call_probability * params.reference_call_quantity_tonnes
    readiness_cost = -params.base_payoff_advantage_yuan_per_year
    market_contribution = expected_reference_tonnes * params.emergency_unit_margin_yuan_per_tonne
    funding_gap = max(readiness_cost - market_contribution, 0.0)
    capacity_payment = params.reference_reliable_daily_capacity_t_per_day * policy.capacity_payment_rate
    expected_output_payment = expected_reference_tonnes * policy.output_subsidy_rate
    support = capacity_payment + expected_output_payment

    # Resource-only marginal social break-even in the unsaturated region.
    expected_tonnes = params.annual_call_probability * params.emergency_quantity_tonnes_per_event
    resource_threshold = None
    if expected_tonnes > 0 and params.demand_gap_tonnes_per_event > 0:
        real_readiness_cost = (
            params.real_maintenance_cost_yuan_per_project_year
            + params.maintenance_environmental_damage_yuan_per_project_year
        )
        resource_threshold = (
            params.social_variable_cost_yuan_per_tonne
            + params.emergency_environmental_damage_yuan_per_tonne
            + real_readiness_cost / expected_tonnes
        )
    return {
        "reference_call_probability": params.reference_call_probability,
        "reference_call_quantity_tonnes": params.reference_call_quantity_tonnes,
        "reference_reliable_daily_capacity_t_per_day": params.reference_reliable_daily_capacity_t_per_day,
        "capacity_payment_rate": policy.capacity_payment_rate,
        "output_subsidy_rate": policy.output_subsidy_rate,
        "annual_private_readiness_cost": readiness_cost,
        "reference_market_contribution": market_contribution,
        "reference_funding_gap": funding_gap,
        "break_even_capacity_rate": funding_gap / params.reference_reliable_daily_capacity_t_per_day,
        "break_even_output_rate": funding_gap / expected_reference_tonnes,
        "reference_capacity_payment": capacity_payment,
        "reference_expected_output_payment": expected_output_payment,
        "reference_expected_support": support,
        "reference_payoff_difference": support + market_contribution - readiness_cost,
        "resource_break_even_shortage_loss_yuan_per_tonne": resource_threshold,
    }
