"""V3.11 government layer: rational Stackelberg leader with explicit welfare accounts.

Comment requirements implemented here:

* Trap 2 -- the baseline is a DETERMINISTIC-price benchmark: the stationary
  law pi^k(A) is exact and unique for each regime.  Stochastic prices are a
  separate Monte-Carlo robustness layer and are deliberately NOT mixed into
  this object (a time-varying transition matrix has no fixed stationary law).
* Welfare consistency -- avoided-shortage value, real resource cost,
  environmental damage and the fiscal funding deadweight (lambda_F) are
  separate accounts; transfers (capacity fees, subsidies, sale revenue)
  never enter the social accounts twice.
* S12 is no longer hard-coded at 50:50: the (tau, s) rate pair is enumerated
  on a discrete grid subject to the annual fiscal budget.  The continuous
  joint optimisation is a bilevel/MPEC problem (the lower-level stationary
  law itself depends on the rates) and is explicitly deferred.
* The welfare function must ALLOW S0 to be optimal: with a low shortage
  loss or a high funding deadweight the enumeration returns S0 (tested).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model.parameters import ModelParams, PolicySpec, build_policies
from src.model.v311_payoff import CohortParams
from src.simulation.v311_identity_chain import (
    expected_delivery,
    expected_project_sum,
    expected_signed_capacity,
    expected_signed_count,
    stationary_identity,
)

# S12 rate grid as fractions of the posted V3.9 rates (tau0, s0).
S12_GRID: tuple[tuple[float, float], ...] = (
    (0.25, 0.25), (0.25, 0.5), (0.25, 1.0),
    (0.5, 0.25), (0.5, 0.5), (0.5, 1.0),
    (1.0, 0.25), (1.0, 0.5), (1.0, 1.0),
)


def s12_grid_policy(params: ModelParams, tau_share: float, s_share: float) -> PolicySpec:
    """S12 variant with independently scaled capacity fee and output subsidy.

    Administration cost kept at the V3.9 full-stacking S12 level: the
    combined regime bears the same institutional overhead for every grid
    point, so grid points differ only through their payment rules.
    """
    return PolicySpec(
        policy_id=f"S12(t{tau_share:g}s{s_share:g})",
        name=f"组合制度（容量费×{tau_share:g}，增供补贴×{s_share:g}）",
        capacity_payment_rate=params.capacity_payment_yuan_per_tonne_day_year * tau_share,
        output_subsidy_rate=params.emergency_output_subsidy_yuan_per_tonne * s_share,
        annual_admin_cost_yuan=450_000.0,
        description="S12 grid point for budget-feasible welfare enumeration.",
    )


def regime_metrics(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    beta: float,
    excise_tax: float | None = None,
) -> dict:
    """All stationary expected outcomes of one regime under the identity chain.

    Deterministic-price baseline (trap 2): one exact stationary law per
    regime, no Monte Carlo.  All flows are per year.
    """
    pi = stationary_identity(cohort, params, policy, beta, excise_tax)
    n = cohort.n_projects

    signed_count = expected_signed_count(pi, n)
    signed_capacity = expected_signed_capacity(pi, cohort)      # t/day
    delivery = expected_delivery(pi, cohort, params)            # t/year

    # Fiscal account: availability fees on signed capacity + output subsidies
    # on delivered tonnes + fixed administration cost.
    fiscal = (
        policy.capacity_payment_rate * signed_capacity
        + policy.output_subsidy_rate * delivery
        + policy.annual_admin_cost_yuan
    )

    # Welfare accounts.  Avoided shortage uses the residual-gap convention:
    # the unserved residual per event is (D_c - delivery) and the normal
    # operation term is regime-invariant, so the regime-differential safety
    # value is L * E[annual delivery].  Transfers are excluded.
    avoided_shortage = params.shortage_loss_linear_yuan_per_tonne * delivery
    real_resource = (
        params.social_variable_cost_yuan_per_tonne * delivery
        + expected_project_sum(pi, cohort, cohort.maintenance_cost_yuan)
    )
    env_project = (
        params.maintenance_environmental_damage_yuan_per_project_year
        * cohort.rel_capacity
    )
    environmental = (
        params.emergency_environmental_damage_yuan_per_tonne * delivery
        + expected_project_sum(pi, cohort, env_project)
    )
    funding_deadweight = params.fiscal_shadow_cost * fiscal
    net_welfare = avoided_shortage - real_resource - environmental - funding_deadweight

    total_capacity = float(cohort.capacity_t_day.sum())
    return {
        "policy": policy.policy_id,
        "beta_per_yuan": beta,
        "excise_tax_yuan_per_tonne": (
            params.effective_excise_tax_yuan_per_tonne if excise_tax is None else excise_tax
        ),
        "stationary_mean_signed": signed_count,
        "stationary_mean_share": signed_count / n,
        "stationary_mean_capacity_t_day": signed_capacity,
        "stationary_mean_capacity_share": signed_capacity / total_capacity,
        "expected_incremental_t_per_year": delivery,
        "expected_fiscal_outlay_yuan_per_year": fiscal,
        "avoided_shortage_value_yuan_per_year": avoided_shortage,
        "real_resource_cost_yuan_per_year": real_resource,
        "environmental_damage_yuan_per_year": environmental,
        "funding_deadweight_yuan_per_year": funding_deadweight,
        # V3.9-comparable net welfare (no funding shadow) for cross-version audit.
        "net_welfare_without_funding_shadow_yuan_per_year": (
            avoided_shortage - real_resource - environmental
        ),
        "net_welfare_yuan_per_year": net_welfare,
    }


def government_enumeration(
    cohort: CohortParams,
    params: ModelParams,
    betas: list[float],
    excise_tax: float | None = None,
    include_s12_grid: bool = True,
) -> pd.DataFrame:
    """Enumerate all regimes (S0/S1/S2/S12 plus the S12 rate grid) x betas."""
    base = build_policies(params)
    entries = list(base.values())
    if include_s12_grid:
        # The full-stacking S12 is already in build_policies; add the rest.
        entries += [
            s12_grid_policy(params, t, s)
            for t, s in S12_GRID if (t, s) != (1.0, 1.0)
        ]
    rows = [
        regime_metrics(cohort, params, policy, beta, excise_tax)
        for beta in betas
        for policy in entries
    ]
    return pd.DataFrame(rows)


def choose_regime(
    metrics: pd.DataFrame, beta: float, budget: float | None = None
) -> pd.Series:
    """Budget-feasible welfare maximiser among all enumerated regimes at one beta.

    The government commits to one discrete regime; ties broken by lower
    fiscal outlay.  S0 stays in the choice set, so it can win.
    """
    pool = metrics[np.isclose(metrics["beta_per_yuan"], beta)]
    if budget is not None:
        pool = pool[pool["expected_fiscal_outlay_yuan_per_year"] <= budget]
        if pool.empty:
            raise ValueError("No regime is feasible under the fiscal budget.")
    best = pool.sort_values(
        ["net_welfare_yuan_per_year", "expected_fiscal_outlay_yuan_per_year"],
        ascending=[False, True],
    ).iloc[0]
    return best
