"""V3.13 government layer: rational Stackelberg leader with the reserve-substitution anchor.

V3.13 welfare accounts (per year, yuan). For V3.15.1, run_v3151.solve
also deducts expected real maintenance expenditure from this result.

    W_k = nu * pi_C * Q_crisis_k                  (reserve-substitution value)
        - c_soc * pi_C * Q_crisis_k               (real resource cost)
        - e_em * pi_C * Q_crisis_k                (crisis-year emissions)
        - E[sum_{i in A} env_maint_i]             (maintenance activity)
        - lambda_F * Phi_k                        (fiscal deadweight)

    Q_crisis_k = eta * K_total + (1 - eta) * E[K(A) | C]     (crisis-year output)
    Q_annual   = (1 - pi_C) * K_total + pi_C * Q_crisis_k    (all-year output)

Fiscal account Phi_k:

    Phi_k = B_cap * 1{k in S1, S12}                  (capped capacity fee)
          + pi_C * s * E[K(A) | C] * 1{s > 0}        (output subsidy on crisis deliveries)
          + admin_k
          + max(t_ref - t_e, 0) * Q_annual         (forgone excise on full output)
          + P_net * pi_L * pi_C * Q_crisis_S0 * 1{k = S0}   (S0 crisis-market premium)

Difference between V3.13 welfare totals:
    W_k - W_S0 = (1 - eta) * pi_C * (nu - c_soc - e_em) * dE[K|C]
                 - lambda_F * (Phi_k - Phi_S0) - dEnv_maint,
so the survival value of a signed tonne of capacity is
(1 - eta) * pi_C * (nu - c_soc - e_em) per year -- proposition 3's
necessity boundary in eta.  S0 stays in the choice set and can win.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Cohort, V313Env, V313Regime
from src.model.v313_price_states import N_PRICE_STATES, STATE_C
from src.simulation.v313_joint_chain import (
    conditional_signed_capacity,
    expected_maintaining_projects_env,
    expected_signed_capacity,
    joint_stationary,
    pi_matrix,
)


def regime_metrics(
    cohort: V313Cohort,
    params: ModelParams,
    regime: V313Regime,
    env: V313Env,
    annual_matrix: np.ndarray,
    beta: float,
    excise_tax: float,
    c_e: float,
    value_per_tonne: float,
    tax_reference: float | None = None,
    steps_per_year: float = 100.0,
) -> dict:
    """All stationary expected outcomes of one regime (exact, no Monte Carlo)."""
    t_ref = excise_tax if tax_reference is None else tax_reference
    pi = joint_stationary(
        cohort, regime, env, annual_matrix, beta, excise_tax, c_e, steps_per_year
    )
    p_c = env.crisis_probability
    pi_c = p_c / (1.0 + p_c)
    eta = env.restart_rate
    k_total = cohort.total_capacity

    crisis_capacity = conditional_signed_capacity(pi, cohort, STATE_C)  # t/yr
    mean_capacity = expected_signed_capacity(pi, cohort)                # t/yr
    share = mean_capacity / k_total
    crisis_share = crisis_capacity / k_total

    # Crisis-year output: signed fleet at full rate + eta-restarted remainder.
    q_crisis = eta * k_total + (1.0 - eta) * crisis_capacity
    q_annual = (1.0 - pi_c) * k_total + pi_c * q_crisis

    # --- Fiscal account (symmetric) -----------------------------------------
    subsidy_outlay = pi_c * regime.output_subsidy_yuan_per_t * crisis_capacity
    s0_premium = 0.0
    if not regime.contract_settlement and env.crisis_premium > 0.0:
        s0_premium = env.p_net_yuan_per_t * env.crisis_premium * pi_c * q_crisis
    forgone_tax = max(t_ref - excise_tax, 0.0) * q_annual
    # Symmetric fiscal account (turn-44 audit fix): S0 buys crisis-year
    # deliveries at the crisis-market premium -- that cash outlay must enter
    # the fiscal account just like contract-regime subsidies do.  Zero when
    # pi_L = 0, so every published pi_L = 0 result is unchanged.
    fiscal_outlay = (
        regime.capacity_budget_yuan
        + subsidy_outlay
        + regime.admin_cost_yuan
        + s0_premium
    )
    fiscal_with_tax = fiscal_outlay + forgone_tax

    # --- Welfare accounts (ALL per year: crisis-year flows carry pi_C) -------
    nu = value_per_tonne
    c_soc = params.social_variable_cost_yuan_per_tonne
    e_em = params.emergency_environmental_damage_yuan_per_tonne
    substitution_value = nu * pi_c * q_crisis
    resource_cost = c_soc * pi_c * q_crisis
    crisis_emissions = e_em * pi_c * q_crisis
    maint_env = expected_maintaining_projects_env(pi, cohort)
    funding_deadweight = params.fiscal_shadow_cost * fiscal_with_tax
    net_welfare = (
        substitution_value - resource_cost - crisis_emissions - maint_env - funding_deadweight
    )

    return {
        "regime": regime.regime_id,
        "name": regime.name,
        "beta_per_yuan": beta,
        "excise_tax_yuan_per_tonne": excise_tax,
        "restart_rate_eta": eta,
        "value_per_tonne_nu": nu,
        "pi_crisis": pi_c,
        "mean_signed_capacity_t_year": mean_capacity,
        "mean_capacity_share": share,
        "crisis_year_signed_capacity_t_year": crisis_capacity,
        "crisis_year_capacity_share": crisis_share,
        "crisis_year_output_t": q_crisis,
        "annual_output_t": q_annual,
        "capacity_budget_yuan": regime.capacity_budget_yuan,
        "output_subsidy_yuan_per_t": regime.output_subsidy_yuan_per_t,
        "fiscal_outlay_yuan_per_year": fiscal_outlay,
        "fiscal_outlay_with_forgone_tax_yuan": fiscal_with_tax,
        "tax_revenue_forgone_yuan_per_year": forgone_tax,
        "s0_crisis_premium_outlay_yuan": s0_premium,
        "substitution_value_yuan_per_year": substitution_value,
        "resource_cost_yuan_per_year": resource_cost,
        "crisis_emissions_yuan_per_year": crisis_emissions,
        "maintenance_env_yuan_per_year": maint_env,
        "funding_deadweight_yuan_per_year": funding_deadweight,
        "net_welfare_yuan_per_year": net_welfare,
    }


def government_enumeration(
    cohort: V313Cohort,
    params: ModelParams,
    regimes: dict[str, V313Regime],
    env: V313Env,
    annual_matrix: np.ndarray,
    betas: list[float],
    excise_tax: float,
    c_e: float,
    value_per_tonne: float,
    tax_reference: float | None = None,
) -> pd.DataFrame:
    """Enumerate the four regimes across betas."""
    rows = [
        regime_metrics(
            cohort, params, regime, env, annual_matrix, beta,
            excise_tax, c_e, value_per_tonne, tax_reference,
        )
        for beta in betas
        for regime in regimes.values()
    ]
    return pd.DataFrame(rows)


def choose_regime(
    metrics: pd.DataFrame,
    beta: float,
    annual_budget: float | None = None,
    crisis_budget: float | None = None,
) -> pd.Series:
    """Welfare maximiser among budget-feasible regimes at one beta.

    `annual_budget` caps the recurring fiscal outlay (capacity fee + subsidy
    expectation + admin); `crisis_budget` caps the crisis-year cash outlay
    (same items evaluated in a crisis year, all regimes alike -- the S0
    premium outlay included).  S0 stays in the choice set, so it can win.
    """
    pool = metrics[np.isclose(metrics["beta_per_yuan"], beta)].copy()
    crisis_outlay = pool["capacity_budget_yuan"] + np.where(
        pool["output_subsidy_yuan_per_t"] > 0.0,
        pool["output_subsidy_yuan_per_t"] * pool["crisis_year_signed_capacity_t_year"],
        0.0,
    ) + pool["regime"].map(_ADMIN_DEFAULTS).fillna(0.0)
    pool["crisis_year_fiscal_outlay_yuan"] = crisis_outlay
    if annual_budget is not None:
        pool = pool[pool["fiscal_outlay_yuan_per_year"] <= annual_budget]
        if pool.empty:
            raise ValueError("No regime is feasible under the annual fiscal budget.")
    if crisis_budget is not None:
        crisis_pool = pool[pool["crisis_year_fiscal_outlay_yuan"] <= crisis_budget]
        if not crisis_pool.empty:
            pool = crisis_pool
    return pool.sort_values(
        ["net_welfare_yuan_per_year", "fiscal_outlay_yuan_per_year"],
        ascending=[False, True],
    ).iloc[0]


_ADMIN_DEFAULTS = {"S0": 0.0, "S1": 300_000.0, "S2": 200_000.0, "S12": 450_000.0}


def necessity_boundary_eta(
    cohort: V313Cohort,
    params: ModelParams,
    regimes: dict[str, V313Regime],
    env_base: V313Env,
    annual_matrix_fn,
    beta: float,
    excise_tax: float,
    c_e: float,
    value_per_tonne: float,
    eta_grid: list[float],
) -> pd.DataFrame:
    """Proposition-3 scan: S1-minus-S0 welfare across restart rates eta.

    `annual_matrix_fn(eta)` must return the annual 4-state matrix (the
    matrix itself does not depend on eta in the frozen design; the hook
    keeps the signature honest for future state-dependent frictions).
    """
    annual_matrix = annual_matrix_fn(env_base.crisis_probability)
    rows = []
    for eta in eta_grid:
        env = V313Env(
            p_net_yuan_per_t=env_base.p_net_yuan_per_t,
            crisis_premium=env_base.crisis_premium,
            restart_rate=eta,
            crisis_probability=env_base.crisis_probability,
        )
        s1 = regime_metrics(
            cohort, params, regimes["S1"], env, annual_matrix, beta,
            excise_tax, c_e, value_per_tonne,
        )
        s0 = regime_metrics(
            cohort, params, regimes["S0"], env, annual_matrix, beta,
            excise_tax, c_e, value_per_tonne,
        )
        rows.append({
            "eta": eta,
            "welfare_S1_yuan": s1["net_welfare_yuan_per_year"],
            "welfare_S0_yuan": s0["net_welfare_yuan_per_year"],
            "welfare_gap_S1_minus_S0_yuan": (
                s1["net_welfare_yuan_per_year"] - s0["net_welfare_yuan_per_year"]
            ),
            "capacity_S1_t_year": s1["mean_signed_capacity_t_year"],
            "capacity_S0_t_year": s0["mean_signed_capacity_t_year"],
            "crisis_capacity_S1_t_year": s1["crisis_year_signed_capacity_t_year"],
            "crisis_capacity_S0_t_year": s0["crisis_year_signed_capacity_t_year"],
        })
    return pd.DataFrame(rows)
