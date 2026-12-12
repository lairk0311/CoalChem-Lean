"""Comparison under an annual expected ceiling with optional savings.

Net welfare can favor spending less. This finite, symmetric menu allows
capacity-only, delivery-only, and mixed contracts to leave money unspent.
It is not a continuous optimum. No part of the code revises a policy in
response to the realized signed set or a price shock.
"""

from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.simulation.v316 import (
    ADMIN,
    CEILING,
    ETA_BY_PROJECT,
    Case,
    Offer,
    match,
    metrics,
)


def menu(case, parts, stride, ceiling=CEILING, hard=False):
    """Enumerate independent capacity and rate choices, including boundary rates.

    For S1 and S12, use a fraction of the after-admin budget for capacity.
    Rates are evaluated at positive integer multiples of 'stride' up to 300
    and the exact matched rate, when that rate lies in (0, 300].
    Under a hard cash ceiling the entire feasible rate interval can
    be narrower than a single stride. Subdivide THAT interval into
    'parts' equal pieces instead. All offers face the same cash test.
    """
    if parts < 2 or stride <= 0 or 300 % stride:
        raise ValueError("Invalid menu resolution")
    zero = metrics(case, Offer("S0"))
    cost_field = "max_outlay_yuan" if hard else "fiscal_yuan"
    zero.update(gain_yuan=0.0, slack_yuan=ceiling, fraction=0.0)
    yield zero
    for k in ("S1", "S2", "S12"):
        net = ceiling - ADMIN[k]
        indexes = {"S1": range(1, parts + 1), "S2": (0,), "S12": range(1, parts)}[k]
        for i in indexes:
            frac = i / parts
            b = frac * net
            if k == "S1":
                rates = {0.0}
            else:
                root = match(case, k, ceiling, frac or 0.5, hard=hard).subsidy
                if hard:
                    rates = {min(root, 300.0) * j / parts for j in range(1, parts + 1)}
                else:
                    rates = set(range(stride, 301, stride))
                    if root <= 300.0:
                        rates.add(root)
            for s in sorted(rates):
                m = metrics(case, Offer(k, b, s))
                slack = ceiling - m[cost_field]
                if slack >= -0.01:
                    m.update(
                        gain_yuan=m["welfare_yuan"] - zero["welfare_yuan"], slack_yuan=slack, fraction=frac
                    )
                    yield m


def best(case, parts=20, stride=10, hard=False):
    """One best feasible contract per arm and the best policy within the menu."""
    top, count = {}, dict.fromkeys(ADMIN, 0)
    for m in menu(case, parts, stride, hard=hard):
        k = m["policy"]
        count[k] += 1
        if k not in top or m["welfare_yuan"] > top[k]["welfare_yuan"]:
            top[k] = m
    winner = max(top, key=lambda k: top[k]["welfare_yuan"])
    return [
        dict(parts=parts, stride=0 if hard else stride, hard=hard, n_feasible=count[k], best=winner, **m)
        for k, m in top.items()
    ]


def scenarios():
    c = Case()
    return dict(
        central=c,
        cost4200=replace(c, cost=4200),
        cost4700=replace(c, cost=4700),
        heterogeneous=replace(c, eta=ETA_BY_PROJECT),
        lower_risk=replace(c, p=1 / 60),
        high_risk=replace(c, p=1 / 6),
        cheap_delivery=replace(c, price=5000),
    )


def envelope(out):
    results = []
    for label, c in scenarios().items():
        resolutions = [(20, 10), (50, 4), (100, 2)]
        for parts, stride in resolutions:
            records = best(c, parts, stride)
            results.extend(dict(case=label, **m) for m in records)
            print(f"Menu {label} {parts}: {records[0]['best']}", flush=True)
        records = best(c, 100, 2, hard=True)
        results.extend(dict(case=label, **m) for m in records)
    df = pd.DataFrame(results)
    df.to_csv(Path(out) / "budget_menu.csv", index=False, float_format="%.14g")
    return df


def local_search(case, seed, ceiling=CEILING):
    """Add contracts near each arm's best coarse feasible offer.

    Changes of 0.05 percentage points in the capacity allocation and
    0.1 yuan/tonne in the delivery rate, including the exact budget
    crossing for each mixed fraction. Retain all original candidates.
    """
    by_arm = {r["policy"]: dict(r) for r in seed}
    zero = by_arm["S0"]["welfare_yuan"]
    for k in ("S1", "S2", "S12"):
        row = by_arm[k]
        net = ceiling - ADMIN[k]
        b0 = int(round(row["fraction"] * 2000))
        s0 = int(round(row["subsidy"] * 10))
        fractions = (
            (0,) if k == "S2" else range(max(1, b0 - 20), min(2000 if k == "S1" else 1999, b0 + 20) + 1)
        )
        for i in fractions:
            frac = i / 2000
            b = frac * net
            if k == "S1":
                rates = {0.0}
            else:
                rates = {j / 10 for j in range(max(1, s0 - 20), min(3000, s0 + 20) + 1)}
                root = match(case, k, ceiling, frac or 0.5).subsidy
                if root <= 300.0:
                    rates.add(root)
            for rate in sorted(rates):
                m = metrics(case, Offer(k, b, rate))
                slack = ceiling - m["fiscal_yuan"]
                if slack >= -0.01 and m["welfare_yuan"] > by_arm[k]["welfare_yuan"]:
                    by_arm[k] = dict(m, fraction=frac, slack_yuan=slack, gain_yuan=m["welfare_yuan"] - zero)
    winner = max(by_arm, key=lambda k: by_arm[k]["welfare_yuan"])
    return [
        dict(
            policy=k,
            best=winner,
            first_best=r["best"],
            first_gain_yuan=r["gain_yuan"],
            **{
                key: by_arm[k][key]
                for key in (
                    "cap_yuan",
                    "subsidy",
                    "fiscal_yuan",
                    "gain_yuan",
                    "fraction",
                    "max_outlay_yuan",
                    "slack_yuan",
                )
            },
        )
        for k, r in ((r["policy"], r) for r in seed)
    ]


def refine(out):
    main = pd.read_csv(Path(out) / "budget_menu.csv")
    rows = []
    for label, case in scenarios().items():
        selected = main[(main["case"] == label) & (main.parts == 100) & ~main.hard]
        rows.extend(dict(case=label, **r) for r in local_search(case, selected.to_dict("records")))
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "budget_local.csv", index=False, float_format="%.14g")
    return df
