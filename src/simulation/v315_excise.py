"""V3.15. Excise relief in the seven-project, zero-premium V3.14.1 experiment.

S5 is uniform all-year relief, with no other instrument. The optional signed
credit is a separate counterfactual. All amounts are yuan and tonnes per year.
The original fiscal reference stays fixed even when the policy tax changes.
"""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Env, V313Regime, build_v313_regimes
from src.model.v313_price_states import STATE_C, estimate_price_states
from src.model.v3131_projects import build_operating_cohort
from src.simulation.v313_joint_chain import joint_stationary, pi_matrix

DATA = Path(__file__).resolve().parents[2] / "experiments/v3141/basket_price_v2.csv"
REF = 1320.0
BETA = 1e-6
NU = 6500.0
PARAMS = ModelParams()
COHORT = build_operating_cohort(PARAMS)
K = COHORT.capacity_t_year
KT = COHORT.total_capacity
F = COHORT.maintenance_cost_yuan
REGIMES = build_v313_regimes(F.sum(), 300.0)
S5 = V313Regime("S5", "全年普惠减税", 0.0, 0.0, False, 0.0)
CREDIT = V313Regime("signed", "签约定向抵减（扩展）", 0.0, 0.0, False, 300_000.0)


class PostEntry(V313Regime):
    """Use the composition conditional on i signing, counting i exactly once."""

    def capacity_fee(self, cohort, i, state):
        return super().capacity_fee(cohort, i, state | (1 << i))


@lru_cache(maxsize=1)
def basket():
    return pd.read_csv(DATA, parse_dates=["date"], index_col="date")["basket_yuan_per_t"]


@lru_cache(maxsize=64)
def prices(cost, tax):
    return estimate_price_states(cost, tax, diesel=basket())


@dataclass(frozen=True)
class Scenario:
    cost: float = 3700.0
    eta: float = 0.3
    pc: float = 1 / 6
    steps: int = 100
    social_cost: float = PARAMS.social_variable_cost_yuan_per_tonne

    @property
    def pi(self):
        return self.pc / (1 + self.pc)

    @property
    def price(self):
        return prices(3700, REF).p_net_mean


@dataclass(frozen=True)
class Outcome:
    regime: str
    tax: float
    regular_share: float
    share: float
    crisis_share: float
    q_crisis: float
    annual_output: float
    tax_loss: float
    fiscal: float
    welfare: float

    def row(self, scenario):
        return {**asdict(scenario), **asdict(self)}


def account(sc, regime, tax, overall, crisis):
    """Equations (12)–(15). Deduct real maintenance even for tax credits."""
    signed, in_crisis = K @ overall, K @ crisis
    q = sc.eta * KT + (1 - sc.eta) * in_crisis
    annual = (1 - sc.pi) * KT + sc.pi * q
    loss = (REF - tax) * (signed if regime == CREDIT else annual)
    fiscal = (regime.capacity_budget_yuan + regime.admin_cost_yuan
              + sc.pi * regime.output_subsidy_yuan_per_t * in_crisis + loss)
    net_value = NU - sc.social_cost - PARAMS.emergency_environmental_damage_yuan_per_tonne
    welfare = (net_value * sc.pi * q - (F + COHORT.maintenance_env_yuan) @ overall
               - PARAMS.fiscal_shadow_cost * fiscal)
    regular = (signed - sc.pi * in_crisis) / (1 - sc.pi)
    return Outcome(regime.regime_id, tax, regular / KT, signed / KT, in_crisis / KT,
                   q, annual, loss, fiscal, welfare)


def relief(sc, tax, *, targeted=False):
    """Exact marginal solution (D2–D3). 'tax' is the eligible group's tax."""
    if not 0 <= tax <= REF:
        raise ValueError("Effective excise must be between 0 and 1320 yuan/t.")
    # With uniform relief the regular margins cancel. A signed credit also
    # benefits regular production and leaves the unsigned rate at REF.
    credit = REF - tax if targeted else 0.0
    common_tax = REF if targeted else tax
    regular_gap = credit * K - F
    crisis_gap = regular_gap + (1 - sc.eta) * K * (sc.price - sc.cost - common_tax)
    x, y = expit(BETA * regular_gap), expit(BETA * crisis_gap)
    overall = (1 - sc.pi) * x + sc.pi * y
    lag = (len(K) - 1) / (sc.steps + (len(K) - 1) * (1 + sc.pc))
    crisis = y + lag * (x - y)
    return account(sc, CREDIT if targeted else S5, tax, overall, crisis)


@lru_cache(maxsize=512)
def chain(sc, regime, tax=REF):
    """Independent 512-state calculation, reclassifying prices at each tax."""
    if not 0 <= tax <= REF:
        raise ValueError("Invalid tax")
    common_tax = REF if regime == CREDIT else tax
    est = prices(sc.cost, common_tax)
    env = V313Env(sc.price, 0.0, sc.eta, sc.pc)
    cohort = COHORT
    if regime == CREDIT:
        # Add the signed credit to both payoff gaps only. Never reduce F in W.
        cohort = replace(COHORT, maintenance_cost_yuan=F - (REF - tax) * K)
    pi = joint_stationary(cohort, regime, env, est.annual_transition(sc.pc),
                          BETA, common_tax, sc.cost, sc.steps)
    m = pi_matrix(pi)
    bits = (np.arange(len(m))[:, None] >> np.arange(len(K))) & 1
    if abs(m[:, STATE_C].sum() - sc.pi) > 1e-10:
        raise ArithmeticError("Incorrect crisis marginal")
    return account(sc, regime, tax, m.sum(axis=1) @ bits, m[:, STATE_C] @ bits / sc.pi)


def comparison(sc, *, targeted=False):
    """Find all numerical crossings with the best original policy at REF.

    Bracket on the full interval, then refine sign changes and local maxima.
    Include both endpoints and the refined maxima so a narrow positive region
    cannot be lost between the grid point and its neighbouring crossing.
    """
    best = max((chain(sc, r) for r in REGIMES.values()), key=lambda v: v.welfare)

    def evaluate(t):
        return relief(sc, t, targeted=targeted)

    grid = np.linspace(0, REF, 5281)  # 0.25 yuan/t
    values = np.array([evaluate(t).welfare for t in grid])
    candidates = [0.0, REF]
    for i in np.flatnonzero((values[1:-1] > values[:-2]) &
                            (values[1:-1] >= values[2:])) + 1:
        optimum = minimize_scalar(lambda t: -evaluate(t).welfare, method="bounded",
                                  bounds=(grid[i - 1], grid[i + 1]))
        candidates.append(optimum.x)
    peak = max(map(evaluate, candidates), key=lambda v: v.welfare)
    points = np.unique(np.r_[grid, candidates])

    def crossings(metric):
        def gap(t):
            return getattr(evaluate(t), metric) - getattr(best, metric)
        g = np.array([gap(t) for t in points])
        roots = list(points[g == 0])
        for i in np.flatnonzero(g[:-1] * g[1:] < 0):
            roots.append(brentq(gap, points[i], points[i + 1]))
        return [evaluate(t) for t in sorted(roots, reverse=True)]

    return best, peak, {k: crossings(k) for k in ("welfare", "share", "crisis_share", "fiscal")}
