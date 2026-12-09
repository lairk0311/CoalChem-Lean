"""V3.13 identity-level payoffs for the capacity-retention game.

Upgrades from the V3.11/V3.12 emergency-increment capacity (t/day) to the
FULL ANNUAL NAMEPLATE CAPACITY (t/year) of the eight operating projects:
under the all-out Hormuz benchmark (theta = 30%, D(30%) ~ 30.6 Mt/yr >> the
9.59 Mt fleet) every tonne of crisis-year CTL output substitutes strategic
reserve use one-for-one ("the more the better" -- no saturation target),
so the mobilised quantity of a signed project is its annual capacity K_i.

Regimes (budget-capped capacity fee = the frequency-dependence carrier):

    tau_i(A) = B_cap * K_i / K(A)      (K(A) = 0 -> the first signer takes all)

so sum_i tau_i = B_cap identically for every composition A.  With
B_cap = sum_i F_i the FULL-SIGNATURE fee exactly equals each project's
maintenance cost F_i, which places the internal steady state at the
break-even boundary (crowding self-dilution).

Crisis-state payoff gap (the hysteresis economics):

    Delta_Pi_i(A, C) = tau_i(A) - F_i
                       + K_i * (P_contract - c_e - t_e + s)
                       - eta * K_i * (P_market - c_e - t_e)

with P_contract = P_net for contract regimes (S1/S2/S12) and P_net*(1+pi_L)
for S0 (market settlement, no locked contract price); un-signed capacity
restarts in the crisis year at rate eta (production friction).  Regular
states carry Delta_Pi = tau_i(A) - F_i only (V3.9 convention: both
strategies operate normally; the normal margin cancels).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.model.parameters import ModelParams
from src.model.v311_payoff import PROJECTS
from src.model.v39_song_payoff import logistic
from src.model.v313_price_states import STATE_C


@dataclass(frozen=True)
class V313Cohort:
    """Eight operating CTL projects at full annual nameplate capacity."""

    n_projects: int
    project_ids: tuple[str, ...]
    project_names: tuple[str, ...]
    capacity_t_year: np.ndarray        # K_i, annual liquid-fuel capacity
    rel_capacity: np.ndarray           # r_i = K_i / mean(K_i)
    maintenance_cost_yuan: np.ndarray  # F_i = 1.6M * r_i (V3.11 scale kept)
    maintenance_env_yuan: np.ndarray   # 20k * r_i (V3.11 account kept)

    @property
    def total_capacity(self) -> float:
        return float(self.capacity_t_year.sum())

    def signed_capacity(self, state: int) -> float:
        """K(A): total annual capacity of the signed set (bitmask), t/yr."""
        total = 0.0
        for i in range(self.n_projects):
            if state & (1 << i):
                total += self.capacity_t_year[i]
        return total


def build_v313_cohort(params: ModelParams) -> V313Cohort:
    """Cohort from the shared project registry; capacity in t per YEAR."""
    caps = np.array([row[2] for row in PROJECTS], dtype=float)
    n = params.n_projects
    if len(caps) != n:
        raise ValueError(f"PROJECTS registry has {len(caps)} entries, expected {n}.")
    rel = caps / caps.mean()
    return V313Cohort(
        n_projects=n,
        project_ids=tuple(row[0] for row in PROJECTS),
        project_names=tuple(row[1] for row in PROJECTS),
        capacity_t_year=caps,
        rel_capacity=rel,
        maintenance_cost_yuan=params.fixed_maintenance_cost_yuan_per_project_year * rel,
        maintenance_env_yuan=(
            params.maintenance_environmental_damage_yuan_per_project_year * rel
        ),
    )


@dataclass(frozen=True)
class V313Regime:
    """One of the four institutional regimes under the budget-capped design."""

    regime_id: str
    name: str
    capacity_budget_yuan: float        # B_cap, total annual capacity-fee budget
    output_subsidy_yuan_per_t: float   # s, crisis-delivery output subsidy
    contract_settlement: bool          # True: crisis deliveries at the contract anchor
    admin_cost_yuan: float

    def capacity_fee(self, cohort: V313Cohort, i: int, state: int) -> float:
        """tau_i(A) = B_cap * K_i / K(A); empty composition -> signer takes all."""
        budget = self.capacity_budget_yuan
        if budget <= 0.0:
            return 0.0
        base = cohort.signed_capacity(state)
        if base <= 0.0:
            return budget  # the first signer claims the whole capped budget
        return budget * cohort.capacity_t_year[i] / base


@dataclass(frozen=True)
class V313Env:
    """Price environment and hysteresis parameters of one experiment run."""

    p_net_yuan_per_t: float            # P_net anchor (diesel spot / 1.13, mean)
    crisis_premium: float = 0.0        # pi_L on the crisis market price
    restart_rate: float = 0.3          # eta: crisis-year restart rate of unsigned capacity
    crisis_probability: float = 1.0 / 6.0   # p_c (user decision)

    def crisis_market_price(self) -> float:
        return self.p_net_yuan_per_t * (1.0 + self.crisis_premium)

    def crisis_contract_price(self) -> float:
        return self.p_net_yuan_per_t


def crisis_gap_term(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    i: int,
    excise_tax: float,
    c_e: float,
) -> float:
    """Crisis-state delivery gap: contract settlement minus eta-discounted market.

    Signed project i delivers K_i at the settlement price; the unsigned
    counterfactual restarts at rate eta and sells at the crisis market price.
    With pi_L = 0 and eta = 1 this collapses to s * K_i (the "no-hysteresis"
    control), and the whole crisis term vanishes when s = 0 as well.
    """
    p_settle = (
        env.crisis_contract_price() if regime.contract_settlement
        else env.crisis_market_price()
    )
    p_market = env.crisis_market_price()
    m_signed = p_settle - c_e - excise_tax + regime.output_subsidy_yuan_per_t
    m_unsigned = p_market - c_e - excise_tax
    return cohort.capacity_t_year[i] * (m_signed - env.restart_rate * m_unsigned)


def v313_payoff_gap(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    i: int,
    state: int,
    price_state: int,
    excise_tax: float,
    c_e: float,
) -> float:
    """State-conditional payoff gap Delta_Pi_i(A, S), yuan per year.

    Convention carried over (Song 2025 / V3.9 / V3.11): the gap is
    parameterised by the CURRENT composition A for both flip directions;
    the entrant's own capacity is not added to the sharing base.
    """
    gap = regime.capacity_fee(cohort, i, state) - cohort.maintenance_cost_yuan[i]
    if price_state == STATE_C:
        gap += crisis_gap_term(cohort, regime, env, i, excise_tax, c_e)
    return gap


def v313_gap_vector(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    state: int,
    price_state: int,
    excise_tax: float,
    c_e: float,
) -> np.ndarray:
    """All N gaps at one composition / price state."""
    return np.array([
        v313_payoff_gap(cohort, regime, env, i, state, price_state, excise_tax, c_e)
        for i in range(cohort.n_projects)
    ])


def first_sign_wait_steps(
    cohort: V313Cohort,
    regime: V313Regime,
    env: V313Env,
    state_marginal: np.ndarray,
    beta: float,
    excise_tax: float,
    c_e: float,
) -> float:
    """Expected number of update steps until the FIRST signature from the empty set.

    From A = empty the per-step entry rate is
        sum_S pi_S * mean_i sigma(beta * gap_i(empty, S)),
    so the waiting time is geometric with mean 1 / rate.
    """
    rate = 0.0
    for price_state, pi_s in enumerate(state_marginal):
        if pi_s <= 0.0:
            continue
        gaps = v313_gap_vector(cohort, regime, env, 0, price_state, excise_tax, c_e)
        rate += pi_s * float(np.mean([logistic(beta * g) for g in gaps]))
    if rate <= 0.0:
        return float("inf")
    return 1.0 / rate


def build_v313_regimes(b_cap: float, s_rate: float) -> dict[str, V313Regime]:
    """The four regimes; S12 stacks both instruments on one budget frame."""
    return {
        "S0": V313Regime("S0", "无政策", 0.0, 0.0, False, 0.0),
        "S1": V313Regime("S1", "容量补偿（预算封顶）", b_cap, 0.0, True, 300_000.0),
        "S2": V313Regime("S2", "按量补贴", 0.0, s_rate, True, 200_000.0),
        "S12": V313Regime("S12", "容量补偿+按量补贴", b_cap, s_rate, True, 450_000.0),
    }
