"""V3.12 government layer: rational Stackelberg leader over the joint (A, S) chain.

Additions over V3.11 (Qwen-audit requirements implemented):

* Crisis-conditional reporting -- the government sees NOT ONLY unconditional
  expectations but also what happens in LARGE-shock years: conditional
  signed capacity, conditional delivery and the crisis-year fiscal outlay
  (the "crisis cash constraint" criticism).
* Displaced excise revenue enters the fiscal account -- a reduction of the
  effective tax below the statutory reference t_ref forgone revenue
  (t_ref - t_e) * delivery, weighted by lambda_F together with explicit
  outlays.  With t_e = t_ref the account is zero (pure subsidy regimes).
* Budget-matched S1/S2/S12 variants priced at equal expected support per
  project under the V3.12 shock structure (build_matched_policies existed
  but was never used in the main table -- fixed here).
* The welfare function allows S0 to win (low shortage loss / high lambda_F).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model.parameters import ModelParams, PolicySpec, build_policies
from src.model.v311_payoff import CohortParams
from src.model.v312_shock import (
    SHOCK_LARGE,
    SHOCK_SMALL,
    N_SHOCKS,
    ShockConfig,
    call_quantity_shock,
)
from src.simulation.v312_joint_chain import (
    conditional_delivery,
    conditional_signed_capacity,
    expected_delivery_joint,
    expected_project_sum_joint,
    expected_signed_capacity_joint,
    expected_signed_count_joint,
    joint_stationary,
    mixture_stationary,
    shock_mass,
)

# S12 rate grid as fractions of the posted V3.9 rates (tau0, s0) -- unchanged
# posted contract rates; only the shock environment moves around them.
S12_GRID: tuple[tuple[float, float], ...] = (
    (0.25, 0.25), (0.25, 0.5), (0.25, 1.0),
    (0.5, 0.25), (0.5, 0.5), (0.5, 1.0),
    (1.0, 0.25), (1.0, 0.5), (1.0, 1.0),
)


def s12_grid_policy(params: ModelParams, tau_share: float, s_share: float) -> PolicySpec:
    """S12 grid point with independently scaled capacity fee and output subsidy."""
    return PolicySpec(
        policy_id=f"S12(t{tau_share:g}s{s_share:g})",
        name=f"组合制度（容量费×{tau_share:g}，增供补贴×{s_share:g}）",
        capacity_payment_rate=params.capacity_payment_yuan_per_tonne_day_year * tau_share,
        output_subsidy_rate=params.emergency_output_subsidy_yuan_per_tonne * s_share,
        annual_admin_cost_yuan=450_000.0,
        description="S12 grid point for budget-feasible welfare enumeration.",
    )


def expected_design_tonnes_per_project(cohort: CohortParams, cfg: ShockConfig) -> float:
    """Design-point expected annual tonnes per mean project (for matched pricing).

    Design point = full-signature fleet: SMALL state shares D_c^small by
    capacity (mean project gets its proportional share, capped by q_e),
    LARGE state delivers the full per-project emergency quantity.
    """
    mean_capacity = float(cohort.capacity_t_day.mean())
    q_e = float(cohort.emergency_quantity.mean())
    fleet = float(cohort.capacity_t_day.sum())
    small_full = min(q_e, cfg.small_demand_gap * mean_capacity / fleet) if fleet > 0 else 0.0
    return cfg.p_small * small_full + cfg.p_large * q_e


def build_v312_matched_policies(
    params: ModelParams, cohort: CohortParams, cfg: ShockConfig
) -> dict[str, PolicySpec]:
    """S1/S2/S12 priced for EQUAL expected support per project under the V3.12 shocks.

    Anchor: reference_annual_support_yuan_per_project (V3.11, 1.275 M yuan/yr).
    S1 pays it as a capacity fee; S2 as an output subsidy scaled by the
    design-point expected tonnes; S12 splits the two by
    combined_capacity_payment_share.
    """
    base = build_policies(params)
    support = params.reference_annual_support_yuan_per_project
    mean_capacity = float(cohort.capacity_t_day.mean())
    expected_t = expected_design_tonnes_per_project(cohort, cfg)
    tau_rate = support / mean_capacity
    s_rate = support / expected_t if expected_t > 0 else 0.0
    share = params.combined_capacity_payment_share
    return {
        "S1m": PolicySpec(
            "S1m", "容量补偿（等预算）", tau_rate, 0.0, 300_000.0,
            "Capacity fee priced for equal expected support under V3.12 shocks.",
        ),
        "S2m": PolicySpec(
            "S2m", "按量补贴（等预算）", 0.0, s_rate, 200_000.0,
            "Output subsidy priced for equal expected support under V3.12 shocks.",
        ),
        "S12m": PolicySpec(
            "S12m", "组合（等预算）", share * tau_rate, (1.0 - share) * s_rate, 450_000.0,
            "Budget-matched combination.",
        ),
    }


def regime_metrics_joint(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    cfg: ShockConfig,
    beta: float,
    excise_tax: float | None = None,
    tax_reference: float | None = None,
) -> dict:
    """All stationary expected outcomes of one regime under the joint (A, S) chain.

    Deterministic-price baseline (trap 2): one exact stationary law per
    regime, no Monte Carlo.  All flows are per year; the LARGE-conditional
    columns describe a crisis year.
    """
    t_e = params.effective_excise_tax_yuan_per_tonne if excise_tax is None else excise_tax
    t_ref = (
        params.effective_excise_tax_yuan_per_tonne if tax_reference is None else tax_reference
    )
    pi = joint_stationary(cohort, params, policy, cfg, beta, excise_tax)
    n = cohort.n_projects

    signed_count = expected_signed_count_joint(pi)
    signed_capacity = expected_signed_capacity_joint(pi, cohort)   # t/day
    delivery = expected_delivery_joint(pi, cohort, cfg)            # t/year

    # Crisis-conditional quantities are undefined for unreachable shock states
    # (e.g. p_large = 0 in the V3.11-comparison environment) -> NaN, not an
    # error.  Threshold 1e-10 guards against spsolve positive noise on
    # structurally-zero columns.
    crisis_capacity = (
        conditional_signed_capacity(pi, cohort, SHOCK_LARGE)
        if shock_mass(pi, SHOCK_LARGE) > 1e-10 else float("nan")
    )
    crisis_delivery = (
        conditional_delivery(pi, cohort, cfg, SHOCK_LARGE)
        if shock_mass(pi, SHOCK_LARGE) > 1e-10 else float("nan")
    )
    small_delivery = (
        conditional_delivery(pi, cohort, cfg, SHOCK_SMALL)
        if shock_mass(pi, SHOCK_SMALL) > 1e-10 else float("nan")
    )

    # Fiscal account: capacity fees on signed capacity + output subsidies on
    # delivered tonnes + administration.  Forgone excise revenue: a tax cut
    # below the statutory effective reference surrenders (t_ref - t_e) * Q.
    fiscal = (
        policy.capacity_payment_rate * signed_capacity
        + policy.output_subsidy_rate * delivery
        + policy.annual_admin_cost_yuan
    )
    tax_forgone = max(t_ref - t_e, 0.0) * delivery
    crisis_fiscal = (
        policy.capacity_payment_rate * crisis_capacity
        + policy.output_subsidy_rate * crisis_delivery
        + policy.annual_admin_cost_yuan
    )

    # Welfare accounts (V3.11 structure, deliveries now shock-weighted).
    avoided_shortage = params.shortage_loss_linear_yuan_per_tonne * delivery
    real_resource = (
        params.social_variable_cost_yuan_per_tonne * delivery
        + expected_project_sum_joint(pi, cohort, cohort.maintenance_cost_yuan)
    )
    env_project = (
        params.maintenance_environmental_damage_yuan_per_project_year
        * cohort.rel_capacity
    )
    environmental = (
        params.emergency_environmental_damage_yuan_per_tonne * delivery
        + expected_project_sum_joint(pi, cohort, env_project)
    )
    funding_deadweight = params.fiscal_shadow_cost * (fiscal + tax_forgone)
    net_welfare = avoided_shortage - real_resource - environmental - funding_deadweight

    total_capacity = float(cohort.capacity_t_day.sum())
    return {
        "policy": policy.policy_id,
        "beta_per_yuan": beta,
        "excise_tax_yuan_per_tonne": t_e,
        "p_small": cfg.p_small,
        "p_large": cfg.p_large,
        "basket_price_yuan_per_t": cfg.basket_price_yuan_per_t,
        "stationary_mean_signed": signed_count,
        "stationary_mean_capacity_t_day": signed_capacity,
        "stationary_mean_capacity_share": signed_capacity / total_capacity,
        "expected_incremental_t_per_year": delivery,
        "crisis_year_signed_capacity_t_day": crisis_capacity,
        "crisis_year_delivery_t": crisis_delivery,
        "small_year_delivery_t": small_delivery,
        "expected_fiscal_outlay_yuan_per_year": fiscal,
        "crisis_year_fiscal_outlay_yuan": crisis_fiscal,
        "tax_revenue_forgone_yuan_per_year": tax_forgone,
        "avoided_shortage_value_yuan_per_year": avoided_shortage,
        "real_resource_cost_yuan_per_year": real_resource,
        "environmental_damage_yuan_per_year": environmental,
        "funding_deadweight_yuan_per_year": funding_deadweight,
        "net_welfare_yuan_per_year": net_welfare,
        "_n_shocks": N_SHOCKS,
    }


def regime_metrics_mixture(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    cfg: ShockConfig,
    beta: float,
    excise_tax: float | None = None,
    tax_reference: float | None = None,
) -> dict:
    """Plan A control metrics: expectation-mixed single chain (V3.11 structure)."""
    t_e = params.effective_excise_tax_yuan_per_tonne if excise_tax is None else excise_tax
    t_ref = (
        params.effective_excise_tax_yuan_per_tonne if tax_reference is None else tax_reference
    )
    pi = mixture_stationary(cohort, params, policy, cfg, beta, excise_tax)
    n = cohort.n_projects
    counts = np.array([bin(s).count("1") for s in range(1 << n)])
    signed_count = float(counts @ pi)

    caps_vector = np.array([
        sum(cohort.capacity_t_day[i] for i in range(n) if state & (1 << i))
        for state in range(1 << n)
    ])
    signed_capacity = float(pi @ caps_vector)

    deliv_vector = np.zeros(1 << n)
    for state in range(1 << n):
        for shock, prob in ((SHOCK_SMALL, cfg.p_small), (SHOCK_LARGE, cfg.p_large)):
            if prob <= 0.0:
                continue
            for i in range(n):
                if state & (1 << i):
                    deliv_vector[state] += prob * call_quantity_shock(
                        cohort, i, state, shock, cfg
                    )
    delivery = float(pi @ deliv_vector)

    fiscal = (
        policy.capacity_payment_rate * signed_capacity
        + policy.output_subsidy_rate * delivery
        + policy.annual_admin_cost_yuan
    )
    tax_forgone = max(t_ref - t_e, 0.0) * delivery
    avoided_shortage = params.shortage_loss_linear_yuan_per_tonne * delivery
    maint_vector = np.array([
        sum(cohort.maintenance_cost_yuan[i] for i in range(n) if state & (1 << i))
        for state in range(1 << n)
    ])
    real_resource = (
        params.social_variable_cost_yuan_per_tonne * delivery
        + float(pi @ maint_vector)
    )
    env_project = (
        params.maintenance_environmental_damage_yuan_per_project_year
        * cohort.rel_capacity
    )
    env_vector = np.array([
        sum(env_project[i] for i in range(n) if state & (1 << i))
        for state in range(1 << n)
    ])
    environmental = (
        params.emergency_environmental_damage_yuan_per_tonne * delivery
        + float(pi @ env_vector)
    )
    funding_deadweight = params.fiscal_shadow_cost * (fiscal + tax_forgone)
    net_welfare = avoided_shortage - real_resource - environmental - funding_deadweight
    total_capacity = float(cohort.capacity_t_day.sum())
    return {
        "policy": policy.policy_id,
        "beta_per_yuan": beta,
        "excise_tax_yuan_per_tonne": t_e,
        "p_small": cfg.p_small,
        "p_large": cfg.p_large,
        "basket_price_yuan_per_t": cfg.basket_price_yuan_per_t,
        "stationary_mean_signed": signed_count,
        "stationary_mean_capacity_t_day": caps_total,
        "stationary_mean_capacity_share": caps_total / total_capacity,
        "expected_incremental_t_per_year": delivery,
        "expected_fiscal_outlay_yuan_per_year": fiscal,
        "tax_revenue_forgone_yuan_per_year": tax_forgone,
        "net_welfare_yuan_per_year": net_welfare,
        "model": "mixture",
    }


def government_enumeration_joint(
    cohort: CohortParams,
    params: ModelParams,
    cfg: ShockConfig,
    betas: list[float],
    excise_tax: float | None = None,
    tax_reference: float | None = None,
    include_s12_grid: bool = True,
    include_matched: bool = True,
) -> pd.DataFrame:
    """Enumerate regimes x betas under the joint chain."""
    base = build_policies(params)
    entries = list(base.values())
    if include_s12_grid:
        entries += [
            s12_grid_policy(params, t, s)
            for t, s in S12_GRID if (t, s) != (1.0, 1.0)
        ]
    if include_matched:
        entries += list(build_v312_matched_policies(params, cohort, cfg).values())
    rows = [
        regime_metrics_joint(cohort, params, policy, cfg, beta, excise_tax, tax_reference)
        for beta in betas
        for policy in entries
    ]
    return pd.DataFrame(rows)


def choose_regime(
    metrics: pd.DataFrame,
    beta: float,
    budget: float | None = None,
    crisis_budget: float | None = None,
) -> pd.Series:
    """Budget-feasible welfare maximiser among enumerated regimes at one beta.

    `budget` constrains the unconditional expected annual outlay;
    `crisis_budget` constrains the LARGE-year fiscal outlay (the crisis cash
    constraint).  S0 stays in the choice set, so it can win.
    """
    pool = metrics[np.isclose(metrics["beta_per_yuan"], beta)]
    if "crisis_year_fiscal_outlay_yuan" not in pool.columns:
        pool = pool.copy()
        pool["crisis_year_fiscal_outlay_yuan"] = np.nan
    if budget is not None:
        pool = pool[pool["expected_fiscal_outlay_yuan_per_year"] <= budget]
        if pool.empty:
            raise ValueError("No regime is feasible under the fiscal budget.")
    if crisis_budget is not None and pool["crisis_year_fiscal_outlay_yuan"].notna().any():
        crisis_pool = pool[pool["crisis_year_fiscal_outlay_yuan"] <= crisis_budget]
        if not crisis_pool.empty:
            pool = crisis_pool
    best = pool.sort_values(
        ["net_welfare_yuan_per_year", "expected_fiscal_outlay_yuan_per_year"],
        ascending=[False, True],
    ).iloc[0]
    return best
