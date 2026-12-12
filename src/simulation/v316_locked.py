"""No hindsight: post one contract before the 25 cost/price pairs are known.

For each of three fixed menus impose the same 11.5m yuan expected budget
in *every* pair. Exclude contracts that fail this check, including from
the statewise comparator. This is a conditional expected-cost constraint,
not a hard ceiling for a realized year. Each regret is W_best - W_offer.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulation.v316 import ADMIN, CEILING, Case, Offer, match, metrics
from src.simulation.v316_grid import COST, PRICES

# Check the high-margin corner first, allowing early rejection without
# relying on a global monotonicity assumption for the mixed contract.
SCENARIOS = tuple(Case(cost=c, price=p) for c, p in product(COST, reversed(PRICES)))


def catalogue(parts, step):
    yield Offer("S0")
    for k in ("S1", "S2", "S12"):
        for i in range(1, parts + 1) if k == "S1" else (0,) if k == "S2" else range(1, parts):
            b = (CEILING - ADMIN[k]) * i / parts
            for s in (0,) if k == "S1" else range(step, 301, step):
                yield Offer(k, b, s)


def evaluate(o):
    spending, welfare = [], []
    for c in SCENARIOS:
        m = metrics(c, o)
        if m["fiscal_yuan"] > CEILING + 0.01:
            return None
        spending.append(m["fiscal_yuan"])
        welfare.append(m["welfare_yuan"])
    return o, spending, welfare


def selection(out, workers=1):
    results, gaps = [], []
    for parts, step in ((20, 10), (40, 5), (100, 2)):
        candidates = list(catalogue(parts, step))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [r for r in pool.map(evaluate, candidates, chunksize=16) if r is not None]
        offers, costs, values = zip(*rows)
        costs, values = np.asarray(costs), np.asarray(values)
        regret = np.max(values, axis=0) - values
        max_regret = np.max(regret, axis=1)
        chosen = int(np.argmin(max_regret))
        for k in ADMIN:
            mask = np.array([o.policy == k for o in offers])
            idx = int(np.argmin(np.where(mask, max_regret, np.inf)))
            o = offers[idx]
            results.append(
                dict(
                    parts=parts,
                    stride=step,
                    n_offered=len(candidates),
                    n_valid=len(rows),
                    policy=k,
                    feasible_arm=mask.sum(),
                    cap_yuan=o.capacity,
                    subsidy=o.subsidy,
                    admin_yuan=o.admin,
                    selected=chosen == idx,
                    worst_regret_yuan=max_regret[idx],
                    min_gain_yuan=min(values[idx] - values[0]),
                    max_spend_yuan=costs[idx].max(),
                )
            )
            for col, c in enumerate(SCENARIOS):
                best = offers[np.argmax(values[:, col])]
                gaps.append(
                    dict(
                        parts=parts,
                        policy=k,
                        cost=c.cost,
                        price=c.price,
                        state_best=best.policy,
                        best_cap=best.capacity,
                        best_rate=best.subsidy,
                        fiscal_yuan=costs[idx, col],
                        gain_yuan=values[idx, col] - values[0, col],
                        regret_yuan=regret[idx, col],
                    )
                )
        print(f"Locked menu {parts}: {len(rows)} feasible. Selected {offers[chosen]}", flush=True)
    for name, table in (("locked_menu", results), ("locked_regret", gaps)):
        pd.DataFrame(table).to_csv(Path(out) / (name + ".csv"), index=False, float_format="%.14g")


MARGINS = np.arange(-1020, 1481)


def margin_profiles(block):
    """Evaluate one capacity level for every integer margin (eta=0.6).

    Flips depend on m and s only via 0.4*m+s, so +2 yuan/t of s shifts
    the argument by five grid points. Reuse the stationary distribution,
    but ALWAYS evaluate payments and welfare at the original subsidy.
    """
    # Reject any offer exceeding the allowance in the upper corner.
    # Every surviving offer is still checked at every point, without
    # assuming any monotonicity of equilibrium signed capacity.
    base = Case()
    highest = replace(base, price=base.cost + base.tax + float(MARGINS[-1]))
    allowed = [o for o in block if metrics(highest, o)["fiscal_yuan"] <= CEILING + 0.01]
    if not allowed:
        return []
    b = allowed[0].capacity
    shifts = [round(o.subsidy / (1 - base.eta)) for o in allowed]
    if not all(
        o.capacity == b and abs((1 - base.eta) * j - o.subsidy) < 1e-9 for o, j in zip(allowed, shifts)
    ):
        raise ValueError("Contract lattice incompatible with the margin shift")
    support = range(int(MARGINS[0]) + min(shifts), int(MARGINS[-1]) + max(shifts) + 1)
    benefit, signed = [], []
    for m in support:
        c = replace(base, price=base.cost + base.tax + m)
        y = metrics(c, Offer("S1" if b else "S0", b))
        benefit.append(y["benefit_yuan"] - y["maintenance_yuan"] - y["maint_env_yuan"])
        signed.append(base.pi_c * y["signed_c_t"])
    benefit, signed = np.array(benefit), np.array(signed)
    results = []
    for o, shift in zip(allowed, shifts):
        start = shift - min(shifts)
        ix = slice(start, start + len(MARGINS))
        fiscal = b + o.admin + signed[ix] * o.subsidy
        if fiscal.max() <= CEILING + 0.01:
            results.append((o, float(fiscal.max()), benefit[ix] - base.funding * fiscal))
    return results


def boundary_profile(i):
    """Additional offers on the expected-budget boundary at the high-margin
    endpoint. Check the budget at every integer margin, not just that endpoint.
    """
    base = Case()
    ref = replace(base, price=base.cost + base.tax + float(MARGINS[-1]))
    o = match(ref, "S12" if i else "S2", frac=(i / 100 if i else 0.5))
    welfare = []
    spend = 0.0
    for m in MARGINS:
        case = replace(base, price=base.cost + base.tax + float(m))
        result = metrics(case, o)
        spend = max(spend, result["fiscal_yuan"])
        if spend > CEILING + 0.01:
            return None
        welfare.append(result["welfare_yuan"])
    return o, spend, np.asarray(welfare)


def criteria(out, rows):
    # Two distinct questions: maximize the guaranteed gain over S0,
    # or minimize the worst shortfall from that state's best eligible offer.
    contracts, max_spend, w = zip(*rows)
    w = np.asarray(w)
    gain = w - w[0]
    floor = gain.min(axis=1)
    regret = (gain.max(axis=0) - gain).max(axis=1)
    for name, score in (("maximin", -floor), ("minimax_regret", regret)):
        i = int(score.argmin())
        o = contracts[i]
        out.append(
            dict(
                n_valid=len(contracts),
                rule=name,
                policy=o.policy,
                cap_yuan=o.capacity,
                subsidy=o.subsidy,
                max_spend_yuan=max_spend[i],
                min_gain_yuan=floor[i],
                worst_regret_yuan=regret[i],
                reference_gain_yuan=metrics(Case(), o)["welfare_yuan"]
                - metrics(Case(), Offer("S0"))["welfare_yuan"],
            )
        )


def dense_selection(out, workers=1):
    """Re-evaluate the 100 x 2 menu on the whole integer interval."""
    grouped = {}
    for o in catalogue(100, 2):
        grouped.setdefault(o.capacity, []).append(o)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, block in enumerate(pool.map(margin_profiles, grouped.values()), 1):
            rows.extend(block)
            if i % 25 == 0:
                print(f"Dense scan: {i}/{len(grouped)} capacity levels", flush=True)
    offers, max_spend, welfare = zip(*rows)
    welfare = np.asarray(welfare)
    assert offers[0].policy == "S0"
    ref = np.array([round(c.margin) for c in SCENARIOS]) - MARGINS[0]
    choices, traces = [], {"margin": MARGINS}
    top = welfare.max(axis=0)
    traces["best_gain_yuan"] = top - welfare[0]
    traces["best"] = [offers[i].policy for i in welfare.argmax(axis=0)]
    subsamples = [
        ("pairs", ref),
        ("step5", np.arange(0, len(MARGINS), 5)),
        ("step1", np.arange(len(MARGINS))),
    ]
    for label, idx in subsamples:
        regret = top[idx] - welfare[:, idx]
        worst = regret.max(axis=1)
        chosen = int(np.argmin(worst))
        traces[label + "_gain_yuan"] = welfare[chosen] - welfare[0]
        traces[label + "_regret_yuan"] = top - welfare[chosen]
        for k in ADMIN:
            mask = np.array([o.policy == k for o in offers])
            i = int(np.argmin(np.where(mask, worst, np.inf)))
            o = offers[i]
            choices.append(
                dict(
                    grid=label,
                    n_points=len(idx),
                    n_valid=len(rows),
                    policy=k,
                    cap_yuan=o.capacity,
                    subsidy=o.subsidy,
                    selected=i == chosen,
                    max_spend_yuan=max_spend[i],
                    worst_regret_yuan=worst[i],
                    dense_regret_yuan=max(top - welfare[i]),
                    dense_worst_margin=MARGINS[np.argmax(top - welfare[i])],
                    min_gain_yuan=min(welfare[i] - welfare[0]),
                    reference_gain_yuan=metrics(Case(), o)["welfare_yuan"]
                    - metrics(Case(), Offer("S0"))["welfare_yuan"],
                )
            )
    pd.DataFrame(choices).to_csv(Path(out) / "margin_menu.csv", index=False, float_format="%.14g")
    pd.DataFrame(traces).to_csv(Path(out) / "margin_regret.csv", index=False, float_format="%.14g")

    checks = []
    criteria(checks, rows)
    del welfare, regret
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, candidate in enumerate(pool.map(boundary_profile, range(100)), 1):
            if candidate is not None:
                rows.append(candidate)
            if i % 25 == 0:
                print(f"Checking exact rate limits {i}/100", flush=True)
    criteria(checks, rows)
    pd.DataFrame(checks).to_csv(Path(out) / "frontier.csv", index=False, float_format="%.14g")
