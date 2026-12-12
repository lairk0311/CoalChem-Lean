"""Reproduce the V3.16 manuscript. Run 'python run_v316.py --help'."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.model.v3131_projects import OPERATING_PROJECTS, calendar_periods
from src.simulation.v316 import (
    ADMIN,
    CAPS,
    ETA_BY_PROJECT,
    PRICE,
    ROOT,
    Case,
    Offer,
    data,
    fixed,
    geometry,
    marginals,
    matched,
    metrics,
    phase_marginals,
    price_estimate,
    stationary,
    transition,
)
from src.simulation.v316_grid import COST, DAYS, F0, FUNDING, NU, P_DEN, PRICES, STEPS

OUT = ROOT / "results" / "v316"
BASE = Case()
LEGACY = Case(p=1 / 6, steps=100, eta=0.30, days=365, entry="current")
S0, S1, _, _ = fixed()
CENTRAL = matched(BASE)
BETA = (1e-7, 3e-7, 1e-6, 3e-6, 1e-5)


def save(out, name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / (name + ".csv"), index=False, float_format="%.14g")
    return df


def compare(case, offers, paid=False):
    zero = metrics(case, S0)
    for contract in offers:
        row = metrics(case, contract, paid=paid)
        row["gain_yuan"] = row["welfare_yuan"] - zero["welfare_yuan"]
        row["extra_q_c_t"] = row["q_c_t"] - zero["q_c_t"]
        row["extra_expected_t"] = row["expected_t"] - zero["expected_t"]
        row["episode_subsidy_yuan"] = row["delivery_yuan"] / case.pi_c * case.days / 365
        yield row


def designs():
    """Both new and old baseline, calibrated, cash-bounded and fixed instruments."""
    for label, case in (
        ("reference", BASE),
        ("old", LEGACY),
        ("cost4200", replace(BASE, cost=4200)),
        ("cost4700", replace(BASE, cost=4700)),
        ("heterogeneous", replace(BASE, eta=ETA_BY_PROJECT)),
        ("entry_current", replace(BASE, entry="current")),
    ):
        for design, offers in (
            ("equal", matched(case)),
            ("hard", matched(case, hard=True)),
            ("actual", matched(case, paid=True)),
            ("same_admin", matched(case, admin=300_000.0)),
            ("locked", CENTRAL),
            *((f"fixed{s}", fixed(s)) for s in (100, 200, 300)),
        ):
            for row in compare(case, offers, paid=design == "actual"):
                yield dict(case=label, design=design, **row)


def project_level():
    """Expected project probabilities and additive contributions to extra supply."""
    mean = float(np.average(ETA_BY_PROJECT, weights=CAPS))
    for label, eta in [("reference", 0.6), ("same_mean", mean), ("project", ETA_BY_PROJECT)]:
        c = replace(BASE, eta=eta)
        eta_i = np.broadcast_to(eta, (len(CAPS),))
        r0, c0 = marginals(c, S0)
        r1, c1 = marginals(c, S1)
        for i, (pid, name, cap) in enumerate(OPERATING_PROJECTS):
            yield dict(
                case=label,
                project=pid,
                name=name,
                capacity_t=cap,
                eta=eta_i[i],
                r0=r0[i],
                c0=c0[i],
                r1=r1[i],
                c1=c1[i],
                extra_q_c_t=cap * (1 - eta_i[i]) * (c1[i] - c0[i]),
                logit_width_yuan_t=2 * np.log(19) / (c.beta * cap * (1 - eta_i[i])),
            )


def diagnostics():
    """Independent four-price check, including boundary and heterogeneous cases."""
    for label, c in (
        ("reference", BASE),
        ("legacy", LEGACY),
        ("cost4200", replace(BASE, cost=4200)),
        ("heterogeneous", replace(BASE, eta=ETA_BY_PROJECT)),
        ("short", replace(BASE, opportunity=0.25, steps=14, days=30, p=1 / 60)),
        ("price5000", replace(BASE, price=5000, cost=4700)),
    ):
        for o in matched(c):
            p = transition(c, o, full=True)
            pi = stationary(c, o, full=True)
            reduced = stationary(c, o)
            matrix = pi.reshape(4, -1)
            aggregate = np.r_[matrix[:3].sum(0), matrix[3]]
            r, y = phase_marginals(c, pi)
            a, b = marginals(c, o)
            m = metrics(c, o)
            err = dict(
                row_sum=np.max(abs(np.asarray(p.sum(axis=1)) - 1)),
                stationary=np.max(abs(pi @ p - pi)),
                pi_c=abs(matrix[-1].sum() - c.pi_c),
                normalization=abs(pi.sum() - 1),
                projected=np.max(abs(reduced - aggregate)),
                marginal=max(np.max(abs(r - a)), np.max(abs(y - b))),
                total_probability=abs(m["share"] - ((1 - c.pi_c) * m["regular"] + c.pi_c * m["crisis"])),
            )
            if max(err.values()) > 1e-9 or p.min() < -1e-12 or pi.min() < 0:
                raise ArithmeticError((label, o, err))
            yield dict(case=label, policy=o.policy, states=p.shape[0], **err)


def gain(case):
    return metrics(case, S1)["welfare_yuan"] - metrics(case, S0)["welfare_yuan"]


def compare_capacity(c):
    zero, one = list(compare(c, (S0, S1)))
    q = one["extra_expected_t"]
    return dict(
        r0=zero["regular"],
        r1=one["regular"],
        c0=zero["crisis"],
        c1=one["crisis"],
        pi_c=c.pi_c,
        q_c_extra_t=one["extra_q_c_t"],
        annual_extra_t=q,
        gain_yuan=one["gain_yuan"],
        nu_break=(c.value - one["gain_yuan"] / q if q > 1e-7 else np.nan),
    )


def risk():
    for den, eta in product(P_DEN, np.linspace(0.0, 1.0, 101)):
        yield dict(p_den=den, eta=eta, **compare_capacity(replace(BASE, p=1 / den, eta=float(eta))))


def duration():
    for den, days, steps, eta in product(P_DEN, DAYS, STEPS, (0.3, 0.6, 0.8)):
        c = replace(BASE, p=1 / den, steps=steps, days=days, eta=eta)
        yield dict(p_den=den, days=days, steps=steps, eta=eta, **compare_capacity(c))


def threshold_rows():
    def root(label, f, lo, hi):
        x = brentq(f, lo, hi, xtol=1e-13)
        delta = 1e-5 * (hi - lo)
        return dict(
            threshold=label,
            value=x,
            residual_yuan=f(x),
            shift=delta,
            below_yuan=f(x - delta),
            above_yuan=f(x + delta),
        )

    for den in P_DEN:
        c = replace(BASE, p=1 / den)
        yield root(f"eta_p{den}", lambda e: gain(replace(c, eta=e)), 0, 1)
    yield root("entry_rate", lambda p: gain(replace(BASE, p=p)), 0.01, 0.08)
    yield root("funding", lambda f: gain(replace(BASE, funding=f)), 0, 0.6)
    yield root("value", lambda v: gain(replace(BASE, value=v)), 4000, 8000)
    yield root("maintenance", lambda f: gain(replace(BASE, f0=f)), 1.6e6, 4e6)
    yield root("social_cost", lambda v: gain(replace(BASE, social=v)), 3500, 5000)

    def second(cost):
        sc = replace(BASE, cost=cost)
        policies = matched(sc)
        return metrics(sc, policies[2])["welfare_yuan"] - metrics(sc, policies[3])["welfare_yuan"]

    yield root("cost_S2_minus_S12_equal", second, 4350, 4450)
    for design in ("equal", "fixed300", "locked"):

        def difference(cost):
            sc = replace(BASE, cost=cost)
            choices = dict(equal=matched, fixed300=lambda _: fixed(), locked=lambda _: CENTRAL)[design](sc)
            return metrics(sc, choices[3])["welfare_yuan"] - metrics(sc, choices[1])["welfare_yuan"]

        yield root("cost_S12_minus_S1_" + design, difference, 4100, 4200)


def price_cost():
    """Distinguish contracts recalibrated ex ante from rates fixed at the reference."""
    for price, cost in product((*PRICES, PRICE), COST):
        c = replace(BASE, cost=cost, price=price)
        for design, offers in [("equal", matched(c)), ("locked", CENTRAL), ("fixed300", fixed())]:
            records = list(compare(c, offers))
            winner = max(records, key=lambda m: m["welfare_yuan"])["policy"]
            for m in records:
                yield dict(price=price, cost=cost, margin=c.margin, design=design, winner=winner, **m)


def margin_curve():
    # With no crisis premium or tax reduction, the common settlement price
    # and private cost enter the firm decision only via the unit margin.
    for m in sorted(set(range(-1020, 1481, 5)) | set(range(-245, -190)) | set(range(-15, 30))):
        sc = replace(BASE, price=BASE.cost + BASE.tax + m)
        records = list(compare(sc, matched(sc)))
        winner = max(records, key=lambda r: r["welfare_yuan"])["policy"]
        yield dict(
            margin=m,
            winner=winner,
            s2=records[2]["subsidy"],
            s12=records[3]["subsidy"],
            **{r["policy"] + "_yuan": r["gain_yuan"] for r in records},
        )


def crisis_path():
    # Conditional on uninterrupted C, before any revision the signed
    # distribution equals the stationary regular distribution. Step 1 is
    # the first C opportunity. No randomly chosen path or sample seed.
    n = 1 << len(CAPS)
    weights = geometry(CAPS)[0] @ np.asarray(CAPS) / sum(CAPS)
    for o in CENTRAL:
        pi = stationary(BASE, o)
        dist = pi[:n] / pi[:n].sum()
        update = transition(BASE, o)[n:, n:] / (1 - BASE.exit_rate / BASE.steps)
        for j in range(43):
            share = dist @ weights
            yield dict(
                policy=o.policy,
                step=j,
                nominal_days=j * 365 / BASE.steps,
                share=share,
                q_c_t=(BASE.eta + (1 - BASE.eta) * share) * sum(CAPS),
            )
            dist = dist @ update


def composition():
    shares = geometry(CAPS)[0] @ np.asarray(CAPS) / sum(CAPS)
    for o in CENTRAL:
        r, c = stationary(BASE, o).reshape(2, -1)
        for state, share in enumerate(shares):
            yield dict(
                policy=o.policy, mask=state, share=share, r=r[state], c=c[state], mass=r[state] + c[state]
            )


def price_audit():
    frame = data()
    net = frame.basket_net_yuan_per_t
    observed = net[~frame.naphtha_reconstructed]
    alt = net + 0.09 * frame.lpg_yuan_per_t.where(frame.index >= "2019-04-01", 0.0) * (1 / 1.09 - 1 / 1.13)
    for label, series in (
        ("full", net),
        ("unreconstructed", observed),
        ("2025", net.loc["2025"]),
        ("recent", net.loc["2023-12-01":]),
        ("interpolate", net.interpolate("time")),
        ("lpg_vat9_sensitivity", alt),
    ):
        price = series.mean()
        for cost in (3700, 4200, 4700):
            c = replace(BASE, price=price, cost=cost)
            a = list(compare(c, matched(c)))
            yield dict(
                sample=label,
                first=series.index.min().date(),
                last=series.index.max().date(),
                rows=len(series),
                valid=series.count(),
                monthly=series.resample("ME").mean().count(),
                price=price,
                cost=cost,
                winner=max(a, key=lambda x: x["welfare_yuan"])["policy"],
                S1_gain_yuan=a[1]["gain_yuan"],
                S12_minus_S1_yuan=a[3]["gain_yuan"] - a[1]["gain_yuan"],
            )


def paired():
    """Same-period comparisons with Yitai Chemical's published accounting data.

    Source: Inner Mongolia Yitai Coal, 900948, 2026-009 pp. 8-10.
    https://static.cninfo.com.cn/finalpage/2026-01-27/1224950435.PDF
    Reported costs (10k yuan) / total product sales volume (10k tonnes).
    These are scale checks, not observed emergency marginal costs or a
    matched product mix. The modeled price is the archived basket, NOT
    the firm's realized transaction price.
    """
    reports = [
        ("2022", "2022-01", "2022-12", 576_228.45, 128.61),
        ("2023", "2023-01", "2023-12", 550_972.97, 120.35),
        ("2024", "2024-01", "2024-12", 561_808.64, 133.99),
        ("2025_8m", "2025-01", "2025-08", 312_838.10, 4.25 + 80.20),
    ]
    for period, start, end, amount, volume in reports:
        basket = data().basket_net_yuan_per_t.loc[start:end]
        for mode, price, cost in [
            ("reported_scale", basket.mean(), amount / volume),
            (
                "nearest_grid",
                min(PRICES, key=lambda p: abs(p - basket.mean())),
                min(COST, key=lambda c: abs(c - amount / volume)),
            ),
        ]:
            # Portion of each increment over 3700 assumed to be a real resource cost.
            for passthrough in (0.0, 0.5, 1.0):
                social = BASE.social + passthrough * (cost - BASE.cost)
                c = replace(BASE, cost=cost, price=price, social=social)
                records = list(compare(c, matched(c)))
                best = max(records, key=lambda m: m["welfare_yuan"])["policy"]
                for row in records:
                    yield dict(
                        period=period,
                        mode=mode,
                        n_quotes=basket.count(),
                        cost_10k_yuan=amount,
                        sales_10k_t=volume,
                        price=price,
                        cost=cost,
                        margin=c.margin,
                        passthrough=passthrough,
                        social=social,
                        best=best,
                        **row,
                    )


def robustness():
    c = BASE
    options = []
    for key, vs in [
        ("value", NU),
        ("funding", FUNDING),
        ("f0", F0),
        ("beta", BETA),
        ("opportunity", (1.0, 0.75, 0.5, 0.25, 0.1)),
        ("entry", ("current", "post")),
        ("normalize_size", (0.0, 0.5, 1.0)),
        ("damage", (0.0, 100.0, 200.0, 400.0, 800.0)),
    ]:
        options.extend((key, v, replace(c, **{key: v})) for v in vs)
    mean = np.average(ETA_BY_PROJECT, weights=CAPS)
    options += [
        ("eta", "project", replace(c, eta=ETA_BY_PROJECT)),
        ("eta", "same_mean", replace(c, eta=float(mean))),
    ]
    for cost in COST:
        # Optional curtailment of unprofitable *uncontracted* output.
        if BASE.price - BASE.tax < cost:
            options.append(("uncontracted_curtailment", cost, replace(c, cost=cost, eta=0.0)))
        options.append(("social_equal_private", cost, replace(c, cost=cost, social=cost)))
    for center, spread in product((3700, 4200, 4700), (-200.0, -100.0, 0.0, 100.0, 200.0)):
        other = -spread * CAPS[0] / sum(CAPS[1:])
        offsets = (spread,) + (other,) * (len(CAPS) - 1)
        options.append((f"cost_spread_{center}", spread, replace(c, cost=center, offsets=offsets)))
    for label, x, sc in options:
        for row in compare(sc, matched(sc)):
            yield dict(variable=label, level=x, **row)


def clocks():
    """Match all rates afresh under changes in the timing of decisions."""
    for days, steps, cost in product(DAYS, (14, 84, 100, 200), (3700, 4200, 4700)):
        for independent, scale in product((False, True), (False, True)):
            c = replace(
                BASE,
                days=days,
                steps=steps,
                cost=cost,
                independent_clocks=independent,
                crisis_scale=days / 365 if scale else 1.0,
            )
            records = list(compare(c, matched(c)))
            winner = max(records, key=lambda m: m["welfare_yuan"])["policy"]
            for row in records:
                yield dict(
                    days=days,
                    steps=steps,
                    cost=cost,
                    independent=independent,
                    scale_by_duration=scale,
                    best=winner,
                    **row,
                )


def budgets():
    for cost in (3700, 4200, 4700):
        c = replace(BASE, cost=cost)
        for scale in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            ceiling = 11_200_000 * scale + ADMIN["S1"]
            for row in compare(c, matched(c, ceiling)):
                yield dict(cost=cost, multiplier=scale, ceiling_yuan=ceiling, **row)


def mix():
    for cost in (3700, 4200, 4700):
        c = replace(BASE, cost=cost)
        for i in range(101):
            # Pure contracts at the endpoints have their own overheads.
            o = matched(c, frac=i / 100)[3] if 0 < i < 100 else matched(c)[2 if i == 0 else 1]
            yield dict(cost=cost, fraction=i / 100, **next(compare(c, (o,))))


def calendar():
    """Only the two policies relevant to the pre-commitment comparison."""
    for cp in calendar_periods():
        ks = tuple(x[2] for x in cp.project_rows)
        n = len(ks)
        # Keep fee, real maintenance and environmental damage per unit
        # of nameplate capacity fixed, preserving 12 revisions/plant/year.
        scale = np.mean(ks) / np.mean(CAPS)
        c = replace(BASE, caps=ks, steps=12 * n, f0=BASE.f0 * scale, env0=BASE.env0 * scale)
        cap = c.f0 * n
        for rule, amount in [("per_capacity", cap), ("unchanged", S1.capacity)]:
            m = list(compare(c, (S0, Offer("S1", amount))))
            yield dict(
                period=cp.label,
                year=cp.year,
                n=n,
                total_t=sum(ks),
                rule=rule,
                cap_yuan=amount,
                r0=m[0]["share"],
                r1=m[1]["share"],
                c0=m[0]["crisis"],
                c1=m[1]["crisis"],
                gain_yuan=m[1]["gain_yuan"],
            )


def accounting_bridge():
    """Exact Shapley allocation of S1−S0 change; no choice of switch order."""
    keys = ("p", "eta", "steps", "days", "entry")
    n = len(keys)

    @lru_cache(maxsize=None)
    def value(mask):
        return gain(replace(LEGACY, **{k: getattr(BASE, k) for i, k in enumerate(keys) if mask & (1 << i)}))

    for i, key in enumerate(keys):
        bit = 1 << i
        d = sum(
            (value(mask | bit) - value(mask)) / (n * comb(n - 1, mask.bit_count()))
            for mask in range(1 << n)
            if not mask & bit
        )
        yield dict(
            parameter=key,
            old=getattr(LEGACY, key),
            new=getattr(BASE, key),
            shapley_yuan=d,
            old_gain_yuan=value(0),
            new_gain_yuan=value((1 << n) - 1),
        )


def core(out=OUT):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if abs(price_estimate().p_net_mean - PRICE) > 1e-8:
        raise ValueError("Archived price series changed; review price calibration")
    for name, generator in [
        ("contracts", designs),
        ("diagnostics", diagnostics),
        ("projects", project_level),
        ("risk_eta", risk),
        ("timing", duration),
        ("thresholds", threshold_rows),
        ("clocks", clocks),
        ("paired", paired),
        ("price_cost", price_cost),
        ("price_audit", price_audit),
        ("robustness", robustness),
        ("margin", margin_curve),
        ("crisis_path", crisis_path),
        ("composition", composition),
        ("budgets", budgets),
        ("mix", mix),
        ("bridge", accounting_bridge),
        ("calendar", calendar),
    ]:
        df = save(out, name, generator())
        print(f"{name}: {len(df)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grid", action="store_true", help="include all 38,400 physical scenarios")
    parser.add_argument("--menu", action="store_true", help="include the constrained contract search")
    parser.add_argument("--all", action="store_true", help="include --grid and --menu")
    args = parser.parse_args()
    core(args.output)
    if args.grid or args.all:
        from src.simulation.v316_grid import full_grid

        full_grid(args.output, args.workers)
    if args.menu or args.all:
        from src.simulation.v316_envelope import envelope, refine

        envelope(args.output)
        refine(args.output)
        from src.simulation.v316_service import service

        service(args.output, args.workers)
        from src.simulation.v316_locked import dense_selection, selection

        selection(args.output, args.workers)
        dense_selection(args.output, args.workers)


if __name__ == "__main__":
    main()
