"""Annual project commissioning, contract revision and irreversible line closure."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from scipy.special import expit

from .government_welfare import shortage_loss
from .parameters import ModelParams, PolicySpec


@dataclass(frozen=True)
class StockFlowConfig:
    """Illustrative operating economics and revision process, common across policies."""

    normal_output_tonnes: float = 20_000.
    coal_reference_yuan_per_t: float = 600.
    coal_tonnes_per_product_tonne: float = 3.
    review_probability: float = .65
    choice_scale_yuan: float = 80_000.
    valuation_years: int = 7
    expectation_gain: float = .15
    forecast_persistence: float = .50
    salvage_yuan: float = 0.

    def __post_init__(self):
        for value in (self.normal_output_tonnes, self.coal_reference_yuan_per_t,
                      self.coal_tonnes_per_product_tonne, self.choice_scale_yuan):
            if not isfinite(value) or value <= 0:
                raise ValueError("Physical prices, throughput, coal intensity and choice scale must be positive.")
        for rate in (self.review_probability, self.expectation_gain, self.forecast_persistence):
            if not 0 <= rate <= 1:
                raise ValueError("All probabilities and expectation weights must lie in [0, 1].")
        if not isinstance(self.valuation_years, int) or self.valuation_years < 1:
            raise ValueError("valuation_years must be a positive integer.")
        if not isfinite(self.salvage_yuan):
            raise ValueError("salvage_yuan must be finite.")


@dataclass(frozen=True)
class Line:
    project_id: str
    commission_year: int  # -1 denotes an incumbent at the opening of year zero.
    normal_fixed_cost_yuan: float  # paid while active, including while ordinary production is idle
    readiness_multiplier: float  # multiplies the benchmark private annual readiness cost
    initially_retained: bool = False

    def __post_init__(self):
        if not self.project_id or not isinstance(self.commission_year, int) or self.commission_year < -1:
            raise ValueError("Each line needs an identifier and an integer commissioning year >= -1.")
        if self.commission_year >= 0 and self.initially_retained:
            raise ValueError("Construction projects cannot have an opening contract.")
        if any(not isfinite(x) or x < 0 for x in (self.normal_fixed_cost_yuan, self.readiness_multiplier)):
            raise ValueError("Line fixed costs and readiness multipliers must be finite and nonnegative.")


def default_projects() -> tuple[Line, ...]:
    """Eight operating lines and two known completions; no decision to build additional lines."""
    projects = []
    for kind, multiplier in (("L", .95), ("H", 1.05)):
        for j, fraction in enumerate((.35, .58, .80, 1.005), start=1):
            projects.append(Line(f"{kind}{j}", -1, 8_000_000. * fraction, multiplier,
                                 initially_retained=(kind, j) == ("L", 1)))
    projects.extend((Line("L5", 3, 6_400_000., .95), Line("H5", 6, 6_400_000., 1.05)))
    return tuple(projects)


def _prices(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array) & (array > 0)):
        raise ValueError(f"{name} must be a nonempty, finite, positive one-dimensional price index.")
    return array


def _unit_margin(product_index, coal_index, config, params):
    """Yuan/t of ordinary or incremental output; index = one at the posted contract reference."""
    return (params.emergency_sale_price_yuan_per_tonne * product_index
            - params.emergency_variable_cost_yuan_per_tonne
            - config.coal_tonnes_per_product_tonne * config.coal_reference_yuan_per_t * (coal_index - 1.)
            - params.effective_excise_tax_yuan_per_tonne)


def _call_per_contract(count, params):
    if count == 0:
        return 0.
    return min(params.emergency_quantity_tonnes_per_event, params.demand_gap_tonnes_per_event / count)


def simulate_stock_flow(oil_index, coal_index, policy: PolicySpec, seed: int, *,
                        config: StockFlowConfig | None = None, projects=None, params: ModelParams | None = None,
                        decision_oil_index=None, decision_coal_index=None):
    """Simulate one paired path, returning annual totals and a year-by-line panel.

    oil_index is the *sale-price proxy* relative to its reference, supplied by the
    crude-to-product mapping. One row is one year, beginning with year 0. C, N,
    M and X denote construction, unsigned, retained and permanently closed. All
    contracted lines have the same qualified deliverable capacity. Ordinary
    idling permits emergency deliveries only under the explicit assumption that
    the retained line can restart inside the existing response window.
    Optional paired decision indices specify prices observable at the contract
    review. Production and cash accounts always use the two realized indices.
    """
    config = StockFlowConfig() if config is None else config
    params = ModelParams() if params is None else params
    projects = default_projects() if projects is None else tuple(projects)
    product = _prices(oil_index, "oil_index")
    coal = _prices(coal_index, "coal_index")
    if len(product) != len(coal) or not projects or len({p.project_id for p in projects}) != len(projects):
        raise ValueError("Both price series must span the same years, with distinct identifiable projects.")
    if (decision_oil_index is None) != (decision_coal_index is None):
        raise ValueError("Provide both decision price indices together.")
    decision_product, decision_coal = product, coal
    if decision_oil_index is not None:
        decision_product = _prices(decision_oil_index, "decision_oil_index")
        decision_coal = _prices(decision_coal_index, "decision_coal_index")
        if len(decision_product) != len(product) or len(decision_coal) != len(product):
            raise ValueError("Decision price indices must span the same years as the realized prices.")
    if not isfinite(params.discount_rate_per_year) or params.discount_rate_per_year < 0:
        raise ValueError("Discount rate must be finite and nonnegative.")
    coal_component = config.coal_tonnes_per_product_tonne * config.coal_reference_yuan_per_t
    if min(params.emergency_variable_cost_yuan_per_tonne, params.social_variable_cost_yuan_per_tonne) < coal_component:
        raise ValueError("Reference coal input costs cannot exceed total reference variable production costs.")

    # Each permanent ID owns a distinct stream. Changing a policy, extending the
    # time horizon, or adding a future project preserves all shared innovations.
    draws = np.empty((len(product), len(projects), 3))
    for j, project in enumerate(projects):
        key = (1, *project.project_id.encode("utf-8"))
        project_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
        draws[:, j] = project_rng.random((len(product), 3))
    order = np.argsort(draws[:, :, 0], axis=1)
    eligible_draw = draws[:, :, 1]
    choice_draw = draws[:, :, 2]
    call_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    call_draw = call_rng.random(len(product))

    fixed = np.array([p.normal_fixed_cost_yuan for p in projects])
    readiness = -params.base_payoff_advantage_yuan_per_year * np.array([p.readiness_multiplier for p in projects])
    states = ["C" if p.commission_year >= 0 else ("M" if p.initially_retained else "N") for p in projects]
    # Year-end cash flows and common end-of-window residual; the outside
    # option is immediate net salvage. Both future prices use information available now.
    h = np.arange(config.valuation_years)
    beta = 1. / (1. + params.discount_rate_per_year)
    weights = beta ** (h + 1)
    annuity = float(np.sum(weights))
    residual = config.salvage_yuan * beta ** config.valuation_years
    reversion = config.forecast_persistence ** h
    learned_product = learned_coal = 1.
    capacity_fee = params.reliable_daily_capacity_t_per_day * policy.capacity_payment_rate
    prob = params.annual_call_probability
    demand = params.demand_gap_tonnes_per_event
    annual, panel = [], []

    for year, (p_oil, p_coal) in enumerate(zip(product, coal)):
        opening = states.copy()
        new_ids = {j for j, p in enumerate(projects) if p.commission_year == year}
        for j in new_ids:
            states[j] = "N"
        retained_count = states.count("M")
        observed_oil, observed_coal = decision_product[year], decision_coal[year]
        learned_product += config.expectation_gain * (observed_oil - learned_product)
        learned_coal += config.expectation_gain * (observed_coal - learned_coal)
        forecast_margin = _unit_margin(learned_product + reversion * (observed_oil - learned_product),
                                       learned_coal + reversion * (observed_coal - learned_coal), config, params)
        normal_values = np.dot(weights, np.maximum(forecast_margin, 0.)) * config.normal_output_tonnes - annuity * fixed + residual
        event_value_per_t = prob * np.dot(weights, forecast_margin + policy.output_subsidy_rate)
        current_margin = float(_unit_margin(p_oil, p_coal, config, params))
        signed = dropped = contract_exits = closed = 0

        for j in order[year]:
            old = states[j]
            if old not in ("M", "N") or (j not in new_ids and eligible_draw[year, j] >= config.review_probability):
                continue
            # The candidate is part of its own post-signature allocation; an
            # incumbent also evaluates M with itself in the market.
            m_if_signed = retained_count + int(old == "N")
            volume = _call_per_contract(m_if_signed, params)
            gap_pv = annuity * (capacity_fee - readiness[j]) + event_value_per_t * volume
            value_n = normal_values[j]
            value_m = value_n + gap_pv
            if max(value_m, value_n) < config.salvage_yuan:
                states[j] = "X"
            elif value_m < config.salvage_yuan:
                states[j] = "N"
            elif value_n < config.salvage_yuan:
                states[j] = "M"
            else:
                chance_m = expit(gap_pv / (annuity * config.choice_scale_yuan))
                states[j] = "M" if choice_draw[year, j] < chance_m else "N"
            new = states[j]
            retained_count += int(new == "M") - int(old == "M")
            signed += int(old == "N" and new == "M")
            dropped += int(old == "M" and new == "N")
            contract_exits += int(old == "M" and new == "X")
            closed += int(new == "X")

        called = int(call_draw[year] < prob)
        q = _call_per_contract(retained_count, params)
        conditional = retained_count * q
        actual = called * conditional
        expected_gross = capacity_fee * retained_count + prob * policy.output_subsidy_rate * conditional
        gross = capacity_fee * retained_count + policy.output_subsidy_rate * actual
        expected_tax = prob * conditional * (params.effective_excise_tax_yuan_per_tonne - params.displaced_excise_revenue_yuan_per_tonne)
        resource_price = params.social_variable_cost_yuan_per_tonne + coal_component * (p_coal - 1.)
        resource_cost = (params.real_maintenance_cost_yuan_per_project_year * retained_count + prob * conditional * resource_price)
        damage = (params.maintenance_environmental_damage_yuan_per_project_year * retained_count
                  + prob * conditional * params.emergency_environmental_damage_yuan_per_tonne)
        avoided_loss = prob * (shortage_loss(demand, params) - shortage_loss(max(0., demand - conditional), params))
        expected_welfare = (avoided_loss - resource_cost - damage - policy.annual_admin_cost_yuan
                            - params.fiscal_shadow_cost * (expected_gross - expected_tax))

        active = retained_count + states.count("N")
        annual.append(dict(year=year, oil_index=p_oil, coal_index=p_coal,
                           active_opening=opening.count("M") + opening.count("N"),
                           retained_opening=opening.count("M"), commissioned=len(new_ids), active=active,
                           retained=retained_count, normal=states.count("N"), not_yet=states.count("C"),
                           exited_total=states.count("X"), new_exits=closed, new_contracts=signed,
                           contract_drops=dropped, contract_exits=contract_exits, idle=active if current_margin <= 0 else 0,
                           called=called, conditional_supply_t=conditional, realized_supply_t=actual,
                           conditional_shortage_t=max(0., demand - conditional), expected_gross_support_yuan=expected_gross,
                           gross_support_yuan=gross, expected_net_financing_yuan=expected_gross-expected_tax,
                           emergency_welfare_yuan=expected_welfare))
        for j, p in enumerate(projects):
            live = states[j] in ("M", "N")
            enrolled = states[j] == "M"
            normal_cash = config.normal_output_tonnes * max(current_margin, 0.) - fixed[j] if live else 0.
            contract_cash = capacity_fee - readiness[j] + called * q * (current_margin + policy.output_subsidy_rate) if enrolled else 0.
            panel.append(dict(year=year, project_id=p.project_id, commission_year=p.commission_year,
                              state=states[j], opening_state=opening[j], producing=bool(live and current_margin > 0),
                              conditional_delivery_t=q if enrolled else 0., realized_delivery_t=called*q if enrolled else 0.,
                              normal_cashflow_yuan=normal_cash, realized_contract_net_yuan=contract_cash))
    return pd.DataFrame(annual), pd.DataFrame(panel)
