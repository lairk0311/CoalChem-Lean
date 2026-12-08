"""Fiscal and social accounts for one year of the V3.7 procurement problem."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WelfareConfig:
    """Illustrative monetary values, with the V3.6 procurement budget as reference."""

    discount: float = 1 / 1.06
    avoided_loss_per_t: float = 30_000.
    emergency_resource_cost_per_t: float = 1_500.
    finance_cost_share: float = .20
    switch_cost: float = 250_000.
    gross_budget_per_year: float = 8_000_000.

    def __post_init__(self):
        amounts = (self.avoided_loss_per_t, self.emergency_resource_cost_per_t,
                   self.finance_cost_share, self.switch_cost, self.gross_budget_per_year)
        if not 0 < self.discount <= 1 or not np.isfinite(amounts).all() or min(amounts) < 0:
            raise ValueError("Use a positive discount factor no greater than one and finite nonnegative amounts.")


@dataclass(frozen=True)
class GovernmentAccounts:
    expected_welfare: np.ndarray
    realized_welfare: np.ndarray
    expected_spend: np.ndarray
    realized_spend: np.ndarray
    expected_delivery: np.ndarray
    realized_delivery: np.ndarray
    capacity_payment: np.ndarray
    expected_output_payment: np.ndarray
    realized_output_payment: np.ndarray
    readiness_cost: np.ndarray
    switch_cost: np.ndarray


def government_accounts(result, prior_policy, policy, rates, call_probability, config):
    """Account at annual resolution; the strike is priced only on contract tonnes.

    Annual arrays are indexed by path and plant. A prior tariff of -1 marks
    the common initialization with no incumbent government contract. The
    expected fields integrate the call draw given July prices and availability.
    Training integrates over these future prices conditional on January data.
    """
    capacity = result["capacity_payment_yuan"].sum(axis=-1)
    expected_output = call_probability * rates[1] * result["potential_contract_t"].sum(axis=-1)
    realized_output = result["delivery_payment_yuan"].sum(axis=-1)
    expected_delivery = call_probability * (
        result["potential_market_t"] + result["potential_contract_t"]
    ).sum(axis=-1)
    realized_delivery = (result["market_t"] + result["contract_t"]).sum(axis=-1)
    expected_spend = capacity + expected_output
    realized_spend = capacity + realized_output
    previous = np.asarray(prior_policy)
    switching = np.broadcast_to(
        config.switch_cost * ((previous >= 0) & (previous != policy)), capacity.shape)
    readiness = result["readiness_cost_yuan"].sum(axis=-1)
    per_tonne = config.avoided_loss_per_t - config.emergency_resource_cost_per_t
    expected_welfare = per_tonne * expected_delivery - readiness - switching - config.finance_cost_share * expected_spend
    realized_welfare = per_tonne * realized_delivery - readiness - switching - config.finance_cost_share * realized_spend
    return GovernmentAccounts(expected_welfare, realized_welfare, expected_spend, realized_spend,
                              expected_delivery, realized_delivery, capacity, expected_output,
                              realized_output, readiness, switching)
