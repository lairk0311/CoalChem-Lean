"""Full factorial design for V3.16. Monetary values in yuan, volumes in tonnes."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulation.v316 import (
    ADMIN,
    CEILING,
    ETA_BY_PROJECT,
    Case,
    Offer,
    fixed,
    matched,
    metrics,
)

STEPS = (14, 28, 50, 84, 100, 200)
P_DEN = (6, 15, 30, 60)
DAYS = (30, 90, 180, 365)
ETA = ("0.3", "0.6", "0.8", "project")
F0 = (800_000, 1_600_000, 3_200_000, 8_000_000)
COST = (3700, 4000, 4200, 4500, 4700)
# Grid uses the requested rounded 5496. Main scenario keeps the unrounded price.
PRICES = (5000, 5496, 5800, 6200, 6500)
NU = (5000, 6500, 8000)
FUNDING = (0.10, 0.20, 0.30)

# Each comparison puts S0 and S1 against a pure delivery and a mixed contract.
DESIGNS = {
    "equal": ("S2", "S12"),
    "limit300": ("S2_lim", "S12_lim"),
    "locked": ("S2_lock", "S12_lock"),
    **{f"fixed{s}": (f"S2_{s}", f"S12_{s}") for s in (100, 200, 300)},
}


def cases():
    return product(P_DEN, DAYS, STEPS, ETA, F0, COST, PRICES)


def to_case(args):
    p_den, days, steps, eta, f0, cost, price = args
    return Case(
        p=1 / p_den,
        days=days,
        steps=steps,
        eta=ETA_BY_PROJECT if eta == "project" else float(eta),
        f0=f0,
        cost=cost,
        price=price,
    )


@lru_cache(maxsize=1)
def central_contracts():
    return matched(Case())


def scenario(args):
    case = to_case(args)
    out = dict(zip(("p_den", "days", "steps", "eta", "f0_yuan", "cost", "price"), args))
    out["pi_c"] = case.pi_c
    contracts = matched(case)
    arms = {o.policy: o for o in contracts}
    for o, locked in zip(contracts[2:], central_contracts()[2:]):
        arms[o.policy + "_lock"] = locked
        arms[o.policy + "_lim"] = Offer(o.policy, o.capacity, min(300, o.subsidy))
    for rate in (100, 200, 300):
        for o in fixed(rate)[2:]:
            arms[f"{o.policy}_{rate}"] = o
    for label, o in arms.items():
        m = metrics(case, o)
        # Sufficient statistics to reprice every arm under all 3x3 social values.
        out[label + "_q"] = m["q_c_t"]
        out[label + "_share"] = m["share"]
        out[label + "_fiscal"] = m["fiscal_yuan"]
        if label in ADMIN:
            out[label + "_crisis"] = m["crisis"]
            out[label + "_regular"] = m["regular"]
        if label in ("S2", "S12"):
            out[label + "_rate"] = o.subsidy
            if abs(m["fiscal_yuan"] - CEILING) > 0.01:
                raise ArithmeticError(("budget miss", args, o))
        if label.endswith("_lim") and m["fiscal_yuan"] > CEILING + 0.01:
            raise ArithmeticError(("rate limit overspent", args, o))
    return out


def values(df, design, nu=6500, funding=0.2):
    """Annual welfare for all four arms. No probabilities assigned to cases."""
    cols = ["S0", "S1", *DESIGNS[design]]
    q = df[[k + "_q" for k in cols]].to_numpy()
    retention = df[[k + "_share" for k in cols]].to_numpy()
    fiscal = df[[k + "_fiscal" for k in cols]].to_numpy()
    margin = (nu - 3700 - 100) * df.pi_c.to_numpy()[:, None]
    maintenance = (df.f0_yuan.to_numpy()[:, None] + 20_000) * 7
    return margin * q - maintenance * retention - funding * fiscal


def labels(w):
    """Do not assign near ties to the first arm."""
    y = np.asarray([*ADMIN, "tie"])
    win = np.argmax(w, axis=1)
    win[np.sum(w.max(axis=1, keepdims=True) - w <= 1.0, axis=1) > 1] = 4
    return y[win]


def summarize(df, out):
    out = Path(out)
    counts = []
    for design, nu, funding in product(DESIGNS, NU, FUNDING):
        w = values(df, design, nu, funding)
        win = labels(w)
        counts.append(
            dict(
                design=design,
                nu=nu,
                funding=funding,
                n=len(df),
                **{k: (win == k).sum() for k in (*ADMIN, "tie")},
                S1_gt_S0=(w[:, 1] - w[:, 0] > 1.0).sum(),
            )
        )
    pd.DataFrame(counts).to_csv(out / "grid_counts.csv", index=False)
    # Rate feasibility and violations from applying the baseline
    # contracts unchanged. They are diagnostics, not binding caps.
    stress = []
    for k in ("S2", "S12"):
        for denom in (0, *P_DEN):
            sub = df if denom == 0 else df[df.p_den == denom]
            x = sub[k + "_rate"]
            locked = sub[k + "_lock_fiscal"]
            stress.append(
                dict(
                    policy=k,
                    p_den=denom,
                    n=len(sub),
                    over300=(x > 300 + 1e-8).sum(),
                    rate_min=x.min(),
                    rate_median=x.median(),
                    rate_max=x.max(),
                    locked_over=(locked > CEILING + 0.01).sum(),
                    locked_max_yuan=locked.max(),
                )
            )
    pd.DataFrame(stress).to_csv(out / "grid_feasibility.csv", index=False, float_format="%.12g")


def full_grid(out, workers=1):
    """Run separately from the core tables. Fixed ordering is independent of jobs."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    configs = list(cases())
    if workers < 1:
        raise ValueError("At least one worker is needed")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for n, row in enumerate(pool.map(scenario, configs, chunksize=32), 1):
            rows.append(row)
            if n % 1600 == 0:
                print(f"Grid {n}/{len(configs)}", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == 38400 and not df.isna().any().any()
    df.to_csv(
        out / "grid.csv.gz",
        index=False,
        float_format="%.15g",
        compression=dict(method="gzip", compresslevel=6, mtime=0),
    )
    summarize(df, out)
