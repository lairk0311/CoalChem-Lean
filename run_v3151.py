"""Reproduce V3.15.1 from the checked-in price basket and the four-policy model."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.model.parameters import ModelParams
from src.model.v3131_projects import build_operating_cohort
from src.model.v313_payoff import V313Env, V313Regime, build_v313_regimes
from src.model.v313_price_states import STATE_C, estimate_price_states
from src.simulation.v313_government import regime_metrics
from src.simulation.v313_joint_chain import (
    joint_stationary, joint_transition_matrix, pi_matrix, signed_capacity_vector,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v3151"
PARAMS = ModelParams(n_projects=7)
COHORT = build_operating_cohort(PARAMS)
KT = COHORT.total_capacity
BUDGET = float(COHORT.maintenance_cost_yuan.sum())
POLICIES = tuple(build_v313_regimes(BUDGET, 300))
REF = 1320.0
NU = 6500.0


@dataclass(frozen=True)
class Case:
    cost: float = 3700
    tax: float = REF
    pc: float = 1 / 6
    eta: float = 0.3
    steps: int = 100
    kappa: float = 1.0
    beta: float = 1e-6
    entry: str = "current"


class PostEntry(V313Regime):
    """The fee denominator includes the entrant exactly once."""

    def capacity_fee(self, cohort, i, state):
        return super().capacity_fee(cohort, i, state | (1 << i))


@lru_cache(maxsize=1)
def basket():
    path = ROOT / "experiments/v3141/basket_price_v2.csv"
    return pd.read_csv(path, parse_dates=["date"], index_col="date")["basket_yuan_per_t"]


@lru_cache(maxsize=128)
def prices(cost, tax):
    return estimate_price_states(cost, tax, diesel=basket())


def inputs(policy, case):
    reg = build_v313_regimes(BUDGET * case.kappa, 300)[policy]
    if case.entry == "post":
        reg = PostEntry(**asdict(reg))
    elif case.entry != "current":
        raise ValueError("Unknown fee denominator")
    est = prices(case.cost, case.tax)
    env = V313Env(est.p_net_mean, 0, case.eta, case.pc)
    return reg, env, est.annual_transition(case.pc)


@lru_cache(maxsize=512)
def solve(policy, case=Case()):
    reg, env, annual = inputs(policy, case)
    m = regime_metrics(COHORT, PARAMS, reg, env, annual, case.beta, case.tax,
                       case.cost, NU, tax_reference=REF, steps_per_year=case.steps)
    pi_c = m["pi_crisis"]
    share = m["mean_capacity_share"]
    crisis = m["crisis_year_capacity_share"]
    # F_i is proportional to K_i. The real maintenance expense is independent
    # of the policy budget multiplier and absent from the V3.13 welfare total.
    maintenance = BUDGET * share
    return dict(regime=policy, **asdict(case), pi_c=pi_c,
                regular_share=(share - pi_c * crisis) / (1 - pi_c), share=share,
                crisis_share=crisis, q_crisis_t=m["crisis_year_output_t"],
                maintenance_yuan=maintenance,
                tax_loss_yuan=m["tax_revenue_forgone_yuan_per_year"],
                fiscal_yuan=m["fiscal_outlay_with_forgone_tax_yuan"],
                welfare_yuan=m["net_welfare_yuan_per_year"] - maintenance)


def diagnostics(policy, case=Case()):
    """Condition on actual state blocks independently of solve's weighted average."""
    args = (COHORT, *inputs(policy, case), case.beta, case.tax, case.cost, case.steps)
    p = joint_transition_matrix(*args)
    pi = joint_stationary(*args)
    m = pi_matrix(pi)
    regular = m[:, :STATE_C].sum(axis=1)
    crisis = m[:, STATE_C]
    shares = signed_capacity_vector(COHORT) / KT
    r = (regular @ shares) / regular.sum()
    c = (crisis @ shares) / crisis.sum()
    row = solve(policy, case)
    pi_c = row["pi_c"]
    errors = dict(stationarity_max=np.max(abs(pi @ p - pi)),
                  row_sum_max=np.max(abs(np.asarray(p.sum(axis=1)) - 1)),
                  normalization_abs=abs(pi.sum() - 1), pi_c_abs=abs(crisis.sum() - pi_c),
                  total_probability_abs=abs((1 - pi_c) * r + pi_c * c - row["share"]),
                  regular_abs=abs(r - row["regular_share"]),
                  crisis_abs=abs(c - row["crisis_share"]))
    if pi.size != 512 or np.min(pi) < 0 or not np.all(np.array(list(errors.values())) < 1e-10):
        raise ArithmeticError(f"Failed joint-chain checks: {errors}")
    return dict(regime=policy, states=pi.size, **errors)


def grid():
    for cost in (3700, 4200, 4700):
        for tax in (0, 500, 847, 952, REF):
            sc = Case(cost=cost, tax=tax)
            welfare = {k: solve(k, sc)["welfare_yuan"] for k in POLICIES}
            yield dict(cost=cost, tax=tax, winner=max(welfare, key=welfare.get),
                       **{k + "_yuan": w for k, w in welfare.items()})


def crossing(cost):
    """Bracket the local S1/S12 crossing near the zero crisis delivery margin."""
    zero = prices(cost, REF).p_net_mean - cost

    def difference(tax):
        sc = Case(cost=cost, tax=tax)
        return solve("S1", sc)["welfare_yuan"] - solve("S12", sc)["welfare_yuan"]

    tax = brentq(difference, zero - 10, min(REF, zero + 10))
    sc = Case(cost=cost, tax=tax)
    return dict(cost=cost, margin_zero_tax=zero, equal_welfare_tax=tax,
                **{k + "_yuan": solve(k, sc)["welfare_yuan"] for k in POLICIES},
                gap_minus_1_yuan=difference(tax - 1), gap_plus_1_yuan=difference(tax + 1))


def contrast(case):
    a, b = (solve(k, case) for k in ("S0", "S1"))
    delta = b["welfare_yuan"] - a["welfare_yuan"]
    dq = b["pi_c"] * (b["q_crisis_t"] - a["q_crisis_t"])
    value = (NU - PARAMS.social_variable_cost_yuan_per_tonne
             - PARAMS.emergency_environmental_damage_yuan_per_tonne)
    return dict(**asdict(case), s0_share=a["share"], s1_share=b["share"],
                s0_crisis_share=a["crisis_share"], s1_crisis_share=b["crisis_share"],
                delta_w_yuan=delta, net_ratio=delta / b["fiscal_yuan"],
                gross_ratio=dq * value / b["fiscal_yuan"])


def thresholds():
    base = Case()
    for name, metric, target in [("zero_net", "net_ratio", 0),
                                 ("net_ratio_one", "net_ratio", 1),
                                 ("gross_ratio_one", "gross_ratio", 1)]:
        pc = brentq(lambda p: contrast(replace(base, pc=p))[metric] - target, 0.01, 0.06)
        yield dict(check="pc_" + name, value=pc)
    eta = brentq(lambda x: contrast(replace(base, eta=x))["net_ratio"], 0.9, 0.95)
    yield dict(check="eta_zero_net", value=eta)
    dq = (solve("S1")["q_crisis_t"] - solve("S0")["q_crisis_t"]) * solve("S1")["pi_c"]
    yield dict(check="nu_zero_net", value=NU - contrast(base)["delta_w_yuan"] / dq)


def main(out=OUT):
    out.mkdir(exist_ok=True, parents=True)

    def save(name, rows):
        pd.DataFrame(list(rows)).to_csv(out / f"{name}.csv", index=False, float_format="%.14g")

    save("baseline", (solve(k) for k in POLICIES))
    save("diagnostics", (diagnostics(k) for k in POLICIES))
    save("entry_rules", (solve(k, Case(cost=c, entry=rule)) for c in (3700, 4200, 4700)
                         for rule in ("current", "post") for k in POLICIES))
    save("same_tax_grid", grid())
    save("same_tax_crossings", (crossing(c) for c in (4200, 4700)))
    variants = [Case(), Case(pc=1 / 30), Case(entry="post")]
    variants += [Case(steps=n) for n in (10, 14, 25, 50, 84, 200, 400)]
    variants += [Case(eta=e) for e in (0, 0.15, 0.45, 0.6, 0.8, 0.9, 0.95, 1)]
    variants += [Case(kappa=k) for k in (0.5, 0.75, 1.5)]
    variants += [Case(beta=b) for b in (1e-7, 3e-7, 3e-6, 1e-5, 1e-4, 1e-2, 1)]
    save("sensitivity", (contrast(sc) for sc in variants))
    save("thresholds", thresholds())


if __name__ == "__main__":
    main()
    print(f"V3.15.1 results written to {OUT}")
