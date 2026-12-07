"""Model parameters and the four policy regimes.

All monetary payoffs are annual yuan per project unless stated otherwise.
The defaults are illustrative, not empirical.
"""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    name: str
    capacity_payment_rate: float = 0.0
    output_subsidy_rate: float = 0.0
    annual_admin_cost_yuan: float = 0.0
    description: str = ""


def build_policies(params: ModelParams) -> Dict[str, PolicySpec]:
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
