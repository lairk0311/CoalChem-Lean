"""Reverse comparison: least expected outlay for a common effective supply target.

There is NO 11.5 million budget in this search. B ranges from 0 to 24
million yuan/year and s from 0 to 300 yuan/tonne. A target is an expected
physical flow conditional on C, not a guarantee for every emergency.
The search uses a finite grid, plus interpolation by direct stationary
re-solution for bracketed crossings in both directions. For mixed winners
we also refine the rate locally while solving for the target capacity.
This procedure does not
certify a global optimum on the continuous rectangle.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from src.simulation.v316 import (
    ADMIN,
    ETA_BY_PROJECT,
    Case,
    Offer,
    metrics,
    no_fee_marginals,
)

TARGETS = (0.85, 0.90, 0.95, 0.97)
CAP_MAX = 24_000_000
RATE_MAX = 300


def offer(b, s):
    """Keep corners exclusive: no fictitious administrative charge."""
    k = ("S12" if s else "S1") if b else ("S2" if s else "S0")
    return Offer(k, b, s)


def free_rate_limit(case):
    """S2 coverage as s -> infinity (assumes strictly positive choice intensity)."""
    if case.beta <= 0 or case.crisis_scale <= 0:
        raise ValueError("Positive choice response required")
    # Reconstruct x from the regular conditional law. The subsidy never
    # enters x. With zero capacity fees, the crisis redraw tends to 1.
    regular, crisis = no_fee_marginals(case, 0)
    n = len(case.caps)
    offset = 0 if case.independent_clocks else 1
    a = (n - offset) * case.p / case.steps
    b = (n / case.opportunity - offset) * case.exit_rate / case.steps
    x = regular - a * (crisis - regular)
    c = 1 - b * (1 - x) / (1 + a + b)
    return float(np.average(c + (1 - c) * np.asarray(case.eta), weights=case.caps))


def coverage_search(args):
    label, case, b_step, s_step = args
    if b_step <= 0 or s_step <= 0 or CAP_MAX % b_step or RATE_MAX % s_step:
        raise ValueError("Steps must partition the contract ranges")
    bs = list(range(0, CAP_MAX + 1, b_step))
    ss = list(range(0, RATE_MAX + 1, s_step))
    fleet = sum(case.caps)
    s2_limit = free_rate_limit(case)
    zero = metrics(case, Offer("S0"))
    best = {}
    high = {k: 0.0 for k in ADMIN}

    @lru_cache(maxsize=32768)
    def evaluate(b, s):
        row = metrics(case, offer(b, s))
        k = row["policy"]
        coverage = row["q_c_t"] / fleet
        high[k] = max(high[k], coverage)
        for target in TARGETS:
            idx = target, k
            if coverage >= target - 1e-11 and (
                idx not in best or row["fiscal_yuan"] < best[idx]["fiscal_yuan"]
            ):
                best[idx] = dict(
                    coverage=coverage, gain_yuan=(row["welfare_yuan"] - zero["welfare_yuan"]), **row
                )
        return coverage

    def crossings(x, y, f):
        # Explicitly check all adjacent sign changes. Do not assume that
        # the mixed contract's stationary response is globally monotone.
        for t in TARGETS:
            for j in np.flatnonzero((y[1:] - t) * (y[:-1] - t) < 0):
                root = brentq(lambda z: f(z) - t, x[j], x[j + 1], xtol=1e-9, rtol=1e-14)
                if abs(f(root) - t) > 1e-9:
                    raise ArithmeticError("Supply crossing residual")

    q = np.array([[evaluate(b, s) for s in ss] for b in bs])
    for b, row in zip(bs, q):
        crossings(ss, row, lambda z: evaluate(b, z))
    for s, col in zip(ss, q.T):
        crossings(bs, col, lambda z: evaluate(z, s))
    # Refine only a mixed winner from a bracket around the observed peak.
    # Keep the original feasible candidates. Each new candidate is also
    # checked by the stationary solver. No global monotonicity is assumed.
    coarse = {idx: v["fiscal_yuan"] for idx, v in best.items()}
    for target in TARGETS:
        if (target, "S12") not in best:
            continue
        v = best[target, "S12"]
        if any(t == target and val < v["fiscal_yuan"] for (t, _), val in coarse.items()):
            continue
        b, s = v["cap_yuan"], v["subsidy"]
        lo, hi = max(0.0, b - 4 * b_step), min(CAP_MAX, b + 4 * b_step)

        def cost(z):
            if evaluate(lo, z) > target or evaluate(hi, z) < target:
                return 1e15
            fee = brentq(lambda x: evaluate(x, z) - target, lo, hi, xtol=1e-8)
            return metrics(case, offer(fee, z))["fiscal_yuan"]

        minimize_scalar(
            cost,
            bounds=(max(0.0, s - s_step), min(RATE_MAX, s + s_step)),
            method="bounded",
            options={"xatol": 1e-7},
        )
    results = []
    for target in TARGETS:
        valid = [v for (t, _), v in best.items() if t == target]
        winner = min(valid, key=lambda a: a["fiscal_yuan"])["policy"] if valid else "none"
        for k in ADMIN:
            row = best.get((target, k), {})
            results.append(
                dict(
                    case=label,
                    cap_step=b_step,
                    rate_step=s_step,
                    target=target,
                    best=winner,
                    policy=k,
                    feasible=bool(row),
                    max_coverage=high[k],
                    s2_limit=s2_limit,
                    grid_fiscal_yuan=coarse.get((target, k), np.nan),
                    **{
                        a: row.get(a, np.nan)
                        for a in (
                            "cap_yuan",
                            "subsidy",
                            "fiscal_yuan",
                            "coverage",
                            "gain_yuan",
                            "max_outlay_yuan",
                        )
                    },
                )
            )
    return results


def service(out, workers=1):
    sc = {
        "reference": Case(),
        "cost4200": Case(cost=4200),
        "cost4700": Case(cost=4700),
        "heterogeneous": Case(eta=ETA_BY_PROJECT),
        "paired2024": Case(cost=4200, price=6200),
    }
    tasks = [(name, c, b, s) for b, s in ((500_000, 5), (100_000, 2)) for name, c in sc.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arg, chunk in zip(tasks, pool.map(coverage_search, tasks)):
            rows.extend(chunk)
            print(f"Service target: {arg[0]} step {arg[2]}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "service.csv", index=False, float_format="%.14g")
    return df
