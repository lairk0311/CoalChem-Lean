"""V3.12 two-state emergency shock process and shock-conditional payoffs.

Physical chain for the event demand (calibrated, not assumed):

    D_national = Q_import * theta * y_refine * W/365 * (1 - phi_buffer)

with Q_import ~ 5.53e8 t/yr (customs 2024), refining yield 56%, windows
W = 30 (small) / 90 (large) days.  The LARGE shock saturates the CTL fleet
(D_national >> fleet emergency capacity) so the government mobilises the
full signed capacity and CROWDING VANISHES; the SMALL shock keeps a
purchase target D_c^small below fleet capacity so the capacity-proportional
sharing (the frequency-dependence the evolutionary layer rests on) survives.

Shock states: NONE (no call event that year), SMALL (crowded call),
LARGE (full-mobilisation call, optional crisis price premium).

The payoff gap becomes shock-conditional, Delta_Pi_i(A, S); the joint chain
over (A, S) is the frozen main model (plan B from the discussion), the
expectation-mixed single chain over A (plan A) is retained as the
V3.11-degenerate control: with (p_none, p_small, p_large) = (0.88, 0.12, 0),
D_c^small = 40,000 t, no premium and the V3.11 price/tax pair it collapses
EXACTLY to the V3.11 identity chain (unit-tested).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.model.parameters import ModelParams, PolicySpec
from src.model.v311_payoff import CohortParams
from src.model.v39_song_payoff import logistic

SHOCK_NONE: int = 0
SHOCK_SMALL: int = 1
SHOCK_LARGE: int = 2
N_SHOCKS: int = 3


@dataclass(frozen=True)
class ShockConfig:
    """Annual shock probabilities and shock-conditional price parameters."""

    p_none: float                     # share of years with no call event
    p_small: float                    # share of years with a small (crowded) call
    p_large: float                    # share of years with a large (full) call
    small_demand_gap: float           # D_c^small, tonnes (government purchase target)
    crisis_premium: float = 0.0       # LARGE-state price premium on the basket price
    basket_price_yuan_per_t: float = 6332.41   # measured 2014-2026 mean (experiments/v312)
    variable_cost_yuan_per_t: float = 3700.0   # emergency variable cost (V3.11 anchor)

    def __post_init__(self) -> None:
        total = self.p_none + self.p_small + self.p_large
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Shock probabilities must sum to 1, got {total}.")
        for name in ("p_none", "p_small", "p_large"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if self.small_demand_gap < 0.0:
            raise ValueError("small_demand_gap must be non-negative.")
        if self.crisis_premium < 0.0:
            raise ValueError("crisis_premium must be non-negative.")
        if self.basket_price_yuan_per_t <= 0.0 or self.variable_cost_yuan_per_t < 0.0:
            raise ValueError("basket price must be positive; variable cost non-negative.")

    def annual_transition(self) -> np.ndarray:
        """3x3 annual shock transition matrix (iid: identical rows)."""
        probs = np.array([self.p_none, self.p_small, self.p_large])
        return np.tile(probs, (N_SHOCKS, 1))

    def stationary_marginal(self) -> np.ndarray:
        """Stationary distribution of the shock state (iid: the probs row)."""
        return np.array([self.p_none, self.p_small, self.p_large])

    def unit_margin(self, shock: int, excise_tax: float) -> float:
        """Shock-conditional emergency unit margin m_e(S), yuan per tonne."""
        price = self.basket_price_yuan_per_t
        if shock == SHOCK_LARGE:
            price *= 1.0 + self.crisis_premium
        return price - self.variable_cost_yuan_per_t - excise_tax


def call_quantity_shock(
    cohort: CohortParams, i: int, state: int, shock: int, cfg: ShockConfig
) -> float:
    """Tonnes delivered by project i in one call event under shock state S.

    NONE: no event.  LARGE: full mobilisation (no crowding -- the national
    gap dwarfs the fleet).  SMALL: capacity-proportional sharing of the
    purchase target, identical sharing rule to V3.11.
    """
    if shock == SHOCK_NONE:
        return 0.0
    q_e_i = cohort.emergency_quantity[i]
    if q_e_i <= 0.0:
        return 0.0
    if shock == SHOCK_LARGE:
        return q_e_i
    total_capacity = cohort.signed_capacity(state)
    if total_capacity <= 0.0:
        return q_e_i
    return min(q_e_i, cfg.small_demand_gap * cohort.capacity_t_day[i] / total_capacity)


def identity_payoff_gap_shock(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    i: int,
    state: int,
    shock: int,
    cfg: ShockConfig,
    excise_tax: float | None = None,
) -> float:
    """Shock-conditional payoff gap Delta_Pi_i(A, S), yuan per year.

    Convention carried over from V3.9/V3.11: the gap is parameterised by
    the CURRENT composition A (the entrant's own capacity is not added to
    the sharing base).  In the joint chain the shock is REALISED within the
    year, so the call term is the actual delivery times the taxed margin --
    no extra probability factor (the shock probability lives in the chain).
    """
    t_e = params.effective_excise_tax_yuan_per_tonne if excise_tax is None else excise_tax
    gap = -cohort.maintenance_cost_yuan[i]
    gap += policy.capacity_payment_rate * cohort.capacity_t_day[i]
    if shock != SHOCK_NONE:
        delivered = call_quantity_shock(cohort, i, state, shock, cfg)
        gap += delivered * (cfg.unit_margin(shock, t_e) + policy.output_subsidy_rate)
    return gap


def identity_payoff_gap_mixture(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    i: int,
    state: int,
    cfg: ShockConfig,
    excise_tax: float | None = None,
) -> float:
    """Expectation-mixed payoff gap E_S[Delta_Pi_i(A, S)] (plan A control).

    With (p_none, p_small, p_large) = (0.88, 0.12, 0), D_c^small = 40,000,
    premium = 0, basket price = 4,200 and tax = 100 this equals the V3.11
    gap EXACTLY -- the cross-version degeneracy anchor (unit-tested).
    """
    t_e = params.effective_excise_tax_yuan_per_tonne if excise_tax is None else excise_tax
    gap = -cohort.maintenance_cost_yuan[i]
    gap += policy.capacity_payment_rate * cohort.capacity_t_day[i]
    for shock, prob in ((SHOCK_SMALL, cfg.p_small), (SHOCK_LARGE, cfg.p_large)):
        if prob > 0.0:
            delivered = call_quantity_shock(cohort, i, state, shock, cfg)
            gap += prob * delivered * (cfg.unit_margin(shock, t_e) + policy.output_subsidy_rate)
    return gap


def payoff_gap_vector_shock(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    state: int,
    shock: int,
    cfg: ShockConfig,
    excise_tax: float | None = None,
) -> np.ndarray:
    """All N shock-conditional gaps at one composition."""
    return np.array([
        identity_payoff_gap_shock(cohort, params, policy, i, state, shock, cfg, excise_tax)
        for i in range(cohort.n_projects)
    ])
