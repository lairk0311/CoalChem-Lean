"""V3.9 main model: Moran/Fermi evolution of emergency-retention strategies.

This module restores the finite-population evolutionary main line of the
repo (V3.1-V3.5) and drives it with the same birth-death machinery used for
the thesis reproduction.  Each project chooses between

    M  verified emergency capability retained under contract,
    N  ordinary market operation only.

The payoff gap Delta_U(x) is state dependent through the contract demand
sharing rule, so the stationary distribution still follows the detailed
balance recursion with x-dependent transition probabilities.  The government
is the Stackelberg regime chooser: it compares the induced stationary
outcomes of S0/S1/S2/S12; it is not an evolving population.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.model.emergency_supply import call_quantity_per_active_project
from src.model.enterprise_payoffs import payoff_components, payoff_difference
from src.model.parameters import ModelParams, PolicySpec
from src.simulation.v39_moran import transition_probs


def _chain_arrays(params: ModelParams, policy: PolicySpec, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute payoff gaps and one-step transition probabilities by state."""
    n = params.n_projects
    gaps = np.array([payoff_difference(i / n, params, policy) for i in range(n + 1)])
    ups = np.empty(n + 1)
    downs = np.empty(n + 1)
    for i in range(n + 1):
        up, down, _ = transition_probs(i, n, beta, float(gaps[i]))
        ups[i] = up
        downs[i] = down
    return gaps, ups, downs


def policy_stationary_distribution(params: ModelParams, policy: PolicySpec, beta: float) -> np.ndarray:
    """Detailed-balance stationary distribution with x-dependent payoff gap."""
    n = params.n_projects
    _, ups, downs = _chain_arrays(params, policy, beta)
    log_weights = np.empty(n + 1)
    log_weights[0] = 0.0
    for i in range(n):
        if ups[i] <= 0.0 or downs[i + 1] <= 0.0:
            raise ArithmeticError("Chain is reducible; detailed balance fails.")
        log_weights[i + 1] = log_weights[i] + math.log(ups[i]) - math.log(downs[i + 1])
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    return weights


def run_policy_trajectories(
    params: ModelParams, policy: PolicySpec, beta: float,
    n_sims: int = 30, steps: int = 10_000, seed: int = 391709,
) -> pd.DataFrame:
    """Monte Carlo trajectories of the signed-project count under one regime."""
    n = params.n_projects
    _, ups, downs = _chain_arrays(params, policy, beta)
    rng = np.random.default_rng(seed)
    records = []
    for sim in range(n_sims):
        i = int(round(params.initial_retention_share * n))
        for step in range(steps + 1):
            if step % 10 == 0 or step == steps:
                records.append({"sim": sim, "policy": policy.policy_id, "step": step,
                                "signed": i, "x": i / n})
            if step == steps:
                break
            draw = rng.random()
            if draw < ups[i]:
                i += 1
            elif draw < ups[i] + downs[i]:
                i -= 1
    return pd.DataFrame(records)


def policy_metrics(params: ModelParams, policy: PolicySpec, beta: float) -> dict:
    """Stationary expected outcomes of one regime, all flows per year."""
    n = params.n_projects
    pi = policy_stationary_distribution(params, policy, beta)
    counts = np.arange(n + 1)
    gaps, ups, downs = _chain_arrays(params, policy, beta)

    expected_signed = float(counts @ pi)
    q_per_call = np.array([call_quantity_per_active_project(i / n, params) for i in counts])
    expected_incremental_t = float((counts * q_per_call * params.annual_call_probability) @ pi)
    expected_retained_capacity_tpd = expected_signed * params.reliable_daily_capacity_t_per_day

    # Fiscal outlay: availability fees plus expected output subsidies plus admin cost.
    cap_payment = policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day
    expected_output_payment = (counts * q_per_call * params.annual_call_probability
                               * policy.output_subsidy_rate) @ pi
    expected_fiscal_outlay = float(expected_output_payment) + expected_signed * cap_payment \
        + policy.annual_admin_cost_yuan

    # Firm-side expected payoffs under the stationary mix.
    payoff_m = np.array([payoff_components(i / n, params, policy)["payoff_M"] for i in counts])
    payoff_n = payoff_components(0.0, params, policy)["payoff_N"]
    expected_firm_profit = float((counts * payoff_m + (n - counts) * payoff_n) @ pi)

    # Society: avoided shortage loss minus real resource and environmental costs.
    avoided_shortage_value = expected_incremental_t * params.shortage_loss_linear_yuan_per_tonne
    real_resource_cost = (
        expected_incremental_t * params.social_variable_cost_yuan_per_tonne
        + expected_signed * params.real_maintenance_cost_yuan_per_project_year
    )
    environmental_damage = (
        expected_incremental_t * params.emergency_environmental_damage_yuan_per_tonne
        + expected_signed * params.maintenance_environmental_damage_yuan_per_project_year
    )
    net_welfare = avoided_shortage_value - real_resource_cost - environmental_damage

    return {
        "policy": policy.policy_id,
        "beta_per_yuan": beta,
        "stationary_mean_signed": expected_signed,
        "stationary_mean_share": expected_signed / n,
        "expected_incremental_t_per_year": expected_incremental_t,
        "expected_retained_capacity_tpd": expected_retained_capacity_tpd,
        "expected_fiscal_outlay_yuan_per_year": expected_fiscal_outlay,
        "expected_firm_profit_yuan_per_year": expected_firm_profit,
        "avoided_shortage_value_yuan_per_year": avoided_shortage_value,
        "real_resource_cost_yuan_per_year": real_resource_cost,
        "environmental_damage_yuan_per_year": environmental_damage,
        "net_welfare_yuan_per_year": net_welfare,
        "payoff_gap_at_x0": float(gaps[0]),
        "payoff_gap_at_x1": float(gaps[n]),
        "p_up_at_x0": float(ups[0]),
        "p_down_at_xn": float(downs[n]),
    }
