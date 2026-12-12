"""Run from the repository root. No local Excel files or Windows paths needed."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.simulation.v315_excise import (
    CREDIT, REF, REGIMES, S5, PostEntry, Scenario, chain, comparison, prices, relief,
)

OUT = Path(__file__).resolve().parent / "results/v315"


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.13g")


def policy_comparisons():
    rows = []
    for cost, social, signed in [(3700, 3700, False), (4200, 3700, False),
                                 (4700, 3700, False), (4700, 4700, False),
                                 (3700, 3700, True)]:
        sc = Scenario(cost=cost, social_cost=social)
        best, peak, roots = comparison(sc, targeted=signed)
        cases = {"benchmark": [best], "peak": [peak], **roots}
        if signed:
            # Compare the two adjacent cent-denominated credits at the first crossing.
            cases["cent_check"] = [relief(sc, REF - cut, targeted=True)
                                   for cut in (1.74, 1.75)]
        for kind, results in cases.items():
            for result in results:
                if kind != "benchmark":
                    check = chain(sc, CREDIT if signed else S5, result.tax)
                    np.testing.assert_allclose(
                        [result.share, result.crisis_share, result.welfare],
                        [check.share, check.crisis_share, check.welfare], rtol=1e-9)
                rows.append(dict(design="signed" if signed else "S5", match=kind,
                                 **result.row(sc)))
    save("equivalences", rows)


def baseline_and_grid():
    grid, examples = [], []
    for cost in (3700, 4200, 4700):
        sc = Scenario(cost)
        for tax in (0, 500, 847, 952, REF):
            cell = [chain(sc, r, tax) for r in REGIMES.values()]
            winner = max(cell, key=lambda v: v.welfare).regime
            for out in cell:
                grid.append(dict(best_same_tax=winner, **out.row(sc)))
        for tax in (0, 100, 500, 847, 952, REF):
            est = prices(cost, tax)
            out = relief(sc, tax)
            examples.append(dict(sample_loss=(est.monthly.state == 0).mean(),
                                 stationary_loss=est.loss_state_frequency, **out.row(sc)))
    save("same_tax_grid", grid)
    save("s5_examples", examples)


def checks():
    sc = Scenario()
    rows = []

    def ratios(s):
        a, b = (chain(s, REGIMES[r]) for r in ("S0", "S1"))
        gross = s.pi * (b.q_crisis - a.q_crisis) * (6500 - s.social_cost - 100)
        return np.array([b.welfare - a.welfare, gross]) / b.fiscal

    for key, s in [("base", sc), ("low_pc", replace(sc, pc=1/30)),
                   ("slow", replace(sc, steps=14)), ("fast", replace(sc, steps=84))]:
        net, gross = ratios(s)
        rows.extend([dict(check=key + "_net_ratio", value=net),
                     dict(check=key + "_gross_ratio", value=gross)])
    for name, i, target in [("zero_net", 0, 0), ("net_ratio_one", 0, 1), ("gross_ratio_one", 1, 1)]:
        pc = brentq(lambda x: ratios(replace(sc, pc=x))[i] - target, 0.01, 0.06)
        rows.append(dict(check="pc_" + name, value=pc))
    eta = brentq(lambda e: ratios(replace(sc, eta=e))[0], 0.9, 0.95)
    rows.append(dict(check="eta_zero_net", value=eta))
    for cost in (4200, 4700):
        high = replace(sc, cost=cost)
        zero = high.price - cost

        def diff(tax):
            return (chain(high, REGIMES["S1"], tax).welfare
                    - chain(high, REGIMES["S12"], tax).welfare)

        tax = brentq(diff, zero - 10, zero + 10)
        rows.append(dict(check=f"same_tax_S1_S12_{cost}", value=tax))
    save("sensitivity_checks", rows)
    entry = []
    for cost in (3700, 4200, 4700):
        high = replace(sc, cost=cost)
        for r in REGIMES.values():
            result = chain(high, PostEntry(**vars(r)))
            entry.append(result.row(high))
    save("post_entry", entry)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    policy_comparisons()
    baseline_and_grid()
    checks()
    print(f"Wrote V3.15 comparisons to {OUT}")
