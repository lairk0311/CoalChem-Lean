"""V3.11 identity-level payoffs for the emergency-retention game.

Upgrades the V3.9 count-based payoff gap to the identity-composition level:
the state is the signed set A of projects and the call-allocation rule
splits the event demand gap PROPORTIONALLY TO SIGNED CAPACITY, so the
payoff gap of project i depends on the whole composition of A (crowding).

Consumption tax channel (comment requirement: tax is a policy lever, not a
background constant): the emergency unit margin is
    m_e = p_sale - c_var - t_e
with t_e an explicit parameter.  In the frozen deterministic-price baseline
the normal-operation margin cancels in the M/N difference (both strategies
operate normally), so t_e acts on the retention decision ONLY through the
taxed emergency deliveries; a capacity/output subsidy s therefore offsets
t_e one-for-one in the unsaturated region (proposition 3 of theory doc).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.model.parameters import ModelParams, PolicySpec
from src.model.v39_song_payoff import logistic

# Registered operating projects (V3.8 economy module, year-2027 cohort),
# sorted by nameplate capacity.  Capacity in tonnes per year of liquid fuel.
PROJECTS: tuple[tuple[str, str, float], ...] = (
    ("ningmei", "神华宁煤煤间接液化", 4_000_000.0),
    ("yitai_hangjin", "伊泰杭锦旗120万吨", 1_200_000.0),
    ("shenhua_erdos", "神华鄂尔多斯直接液化一期", 1_080_000.0),
    ("yk_future", "兖矿煤间接液化示范", 1_000_000.0),
    ("luan", "潞安油化电热一体化一期", 1_000_000.0),
    ("yitai_yili", "伊泰伊犁100万吨", 1_000_000.0),
    ("yitai_demo", "伊泰16万吨示范", 160_000.0),
    ("yc_yulin", "延长石油榆林合成气制油", 150_000.0),
)


@dataclass(frozen=True)
class CohortParams:
    """Per-project identity parameters anchored to the V3.9 aggregate scale.

    Reliable emergency capacity of project i is
        K_i = reliable_per_firm * r_i,   r_i = capacity_i / mean(capacity),
    so sum_i K_i equals the V3.9 homogeneous total (n * 85 t/day) and every
    fiscal / demand parameter stays comparable across versions.
    """

    n_projects: int
    project_ids: tuple[str, ...]
    project_names: tuple[str, ...]
    rel_capacity: np.ndarray        # r_i, dimensionless
    capacity_t_day: np.ndarray      # K_i, reliable emergency incremental capacity
    maintenance_cost_yuan: np.ndarray  # c_i^M, scaled with capacity share
    emergency_quantity: np.ndarray  # q_e_i, max tonnes deliverable per call event
    demand_gap: float               # event demand gap D_c, tonnes

    @classmethod
    def from_model_params(cls, params: ModelParams) -> "CohortParams":
        caps = np.array([row[2] for row in PROJECTS], dtype=float)
        n = params.n_projects
        if len(caps) != n:
            raise ValueError(f"PROJECTS registry has {len(caps)} entries, expected {n}.")
        rel = caps / caps.mean()
        reliable_per_firm = params.reliable_daily_capacity_t_per_day
        capacity = reliable_per_firm * rel
        maintenance = params.fixed_maintenance_cost_yuan_per_project_year * rel
        usable_days = max(params.emergency_window_days - params.response_time_days, 0.0)
        return cls(
            n_projects=n,
            project_ids=tuple(row[0] for row in PROJECTS),
            project_names=tuple(row[1] for row in PROJECTS),
            rel_capacity=rel,
            capacity_t_day=capacity,
            maintenance_cost_yuan=maintenance,
            emergency_quantity=capacity * usable_days,
            demand_gap=params.demand_gap_tonnes_per_event,
        )

    def signed_capacity(self, state: int) -> float:
        """Total reliable emergency capacity of the signed set A (bitmask)."""
        mask = state
        total = 0.0
        for i in range(self.n_projects):
            if mask & (1 << i):
                total += self.capacity_t_day[i]
        return total

    def call_quantity(self, i: int, state: int) -> float:
        """Delivered tonnes of project i in one call event under composition.

        Proportional-to-capacity sharing of the event demand gap, capped by
        the single-project emergency quantity.  For the counterfactual
        "i joins" (i not in state) pass state | (1 << i) explicitly.
        """
        q_e_i = self.emergency_quantity[i]
        demand = self.demand_gap
        if q_e_i <= 0.0 or demand <= 0.0:
            return 0.0
        total_capacity = self.signed_capacity(state)
        if total_capacity <= 0.0:
            return q_e_i
        return min(q_e_i, demand * self.capacity_t_day[i] / total_capacity)


def build_cohort(params: ModelParams, demand_gap: float | None = None) -> CohortParams:
    """Cohort from the registry; optional event-demand override for scenarios."""
    cohort = CohortParams.from_model_params(params)
    if demand_gap is not None:
        object.__setattr__(cohort, "demand_gap", float(demand_gap))
    return cohort


def identity_payoff_gap(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    i: int,
    state: int,
    excise_tax: float | None = None,
) -> float:
    """Payoff gap Delta_Pi_i^k(A) in yuan per year.

    Convention (Song 2025 / V3.9, carried over verbatim): the payoff gap is
    parameterised by the CURRENT composition A, for both flip directions.
    For an unsigned project the sharing denominator is the signed capacity
    already in place -- the marginal entrant's own capacity is NOT added to
    the base (its entry effect on the allocation is marginalised, exactly as
    in the V3.9 count chain).  This makes the homogeneous limit collapse
    EXACTLY to the V3.9 detailed-balance birth-death chain (unit-tested).

    The normal-operation margin cancels (both strategies operate), so the
    gap is: -c_i^M + capacity payment + expected taxed emergency margin.
    """
    t_e = params.effective_excise_tax_yuan_per_tonne if excise_tax is None else excise_tax
    emergency_margin = (
        params.emergency_sale_price_yuan_per_tonne
        - params.emergency_variable_cost_yuan_per_tonne
        - t_e
    )
    gap = -cohort.maintenance_cost_yuan[i]
    gap += policy.capacity_payment_rate * cohort.capacity_t_day[i]
    expected_call = params.annual_call_probability * cohort.call_quantity(i, state)
    gap += expected_call * (emergency_margin + policy.output_subsidy_rate)
    return gap


def payoff_gap_vector(
    cohort: CohortParams,
    params: ModelParams,
    policy: PolicySpec,
    state: int,
    excise_tax: float | None = None,
) -> np.ndarray:
    """All N project gaps at one composition (for transition-matrix builds)."""
    return np.array([
        identity_payoff_gap(cohort, params, policy, i, state, excise_tax)
        for i in range(cohort.n_projects)
    ])


def first_signer_probs(
    cohort: CohortParams, params: ModelParams, policy: PolicySpec, beta: float,
    excise_tax: float | None = None,
) -> np.ndarray:
    """Probability that project i is the FIRST signer starting from the empty set.

    Analytic: at A = empty the flip rate of i is sigma(beta * Delta_Pi_i(empty)),
    so conditional on a sign-up happening first, project i wins with weight
    sigma(beta * Delta_Pi_i(empty)).
    """
    gaps = payoff_gap_vector(cohort, params, policy, 0, excise_tax)
    weights = np.array([logistic(beta * g) for g in gaps])
    total = weights.sum()
    if total <= 0.0:
        return np.full(cohort.n_projects, 1.0 / cohort.n_projects)
    return weights / total
