"""V3.16. Duration-aware CTL game and prospective budget matching.

Units are tonnes/year, yuan/year and yuan/tonne. The two-state projection
(R, C) is exact for the signed-set dynamics because regular payoff gaps
and crisis-entry intensities coincide in all three regular price states.
Full four-price transition matrices are also available for verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve
from scipy.special import expit

from src.model.v313_price_states import estimate_price_states
from src.model.v3131_projects import OPERATING_PROJECTS

ROOT = Path(__file__).resolve().parents[2]
CAPS = tuple(x[2] for x in OPERATING_PROJECTS)
# Scenario from run_v314_extra2.ea_heterogeneous_eta, in registry order.
ETA_BY_PROJECT = (0.80, 0.15, 0.70, 0.60, 0.55, 0.20, 0.45)
ADMIN = {"S0": 0.0, "S1": 300_000.0, "S2": 200_000.0, "S12": 450_000.0}
CEILING = 11_500_000.0
TAX = 1320.0
PRICE = 5496.200786492494


@lru_cache(maxsize=1)
def data():
    path = ROOT / "experiments/v3141/basket_price_v2.csv"
    return pd.read_csv(path, index_col="date", parse_dates=["date"])


@lru_cache(maxsize=16)
def price_estimate(cost=3700.0, tax=TAX):
    return estimate_price_states(cost, tax, diesel=data().basket_yuan_per_t)


@dataclass(frozen=True)
class Case:
    """Policy-invariant inputs. p is an entry intensity in regular years."""

    p: float = 1 / 30
    eta: float | tuple[float, ...] = 0.6
    days: float = 90.0
    steps: int = 84
    cost: float = 3700.0
    price: float = PRICE
    f0: float = 1_600_000.0
    beta: float = 1e-6
    tax: float = TAX
    value: float = 6500.0
    social: float = 3700.0
    damage: float = 100.0
    funding: float = 0.2
    env0: float = 20_000.0
    caps: tuple[float, ...] = CAPS
    entry: str = "post"
    # Probability of a revision opportunity in C; prices always update.
    opportunity: float = 1.0
    # Two timing sensitivities; the main design uses annual rates and discrete steps.
    crisis_scale: float = 1.0
    independent_clocks: bool = False
    # 0 = common response to annual money; 1 = common response per tonne.
    normalize_size: float = 0.0
    # Allow private costs to differ between firms at a fixed weighted mean.
    offsets: tuple[float, ...] = ()

    def __post_init__(self):
        n = len(self.caps)
        if n == 0 or not all(v > 0 for v in self.caps):
            raise ValueError("All projects must have positive capacity")
        if self.entry not in ("post", "current"):
            raise ValueError("Unknown capacity denominator")
        if not (
            self.steps >= 1
            and 0 < self.p < 1
            and self.days > 0
            and self.exit_rate <= self.steps
            and 0 < self.opportunity <= 1
        ):
            raise ValueError("Infeasible switching or revision intensity")
        if isinstance(self.eta, tuple) and len(self.eta) != n:
            raise ValueError("One mobilization parameter per plant required")
        if self.offsets and len(self.offsets) != n:
            raise ValueError("One cost offset per plant required")
        if not 0 <= self.normalize_size <= 1:
            raise ValueError("Size exponent must lie in [0,1]")
        if not np.all((np.asarray(self.eta) >= 0) & (np.asarray(self.eta) <= 1)):
            raise ValueError("Mobilization must be in [0, 1]")
        if min(self.f0, self.beta, self.funding, self.env0, self.crisis_scale) < 0:
            raise ValueError("Negative behavioral or cost parameter")

    @property
    def exit_rate(self):
        return 365 / self.days

    @property
    def pi_c(self):
        return self.p / (self.p + self.exit_rate)

    @property
    def net_value(self):
        return self.value - self.social - self.damage

    @property
    def margin(self):
        return self.price - self.cost - self.tax


@dataclass(frozen=True)
class Offer:
    policy: str
    capacity: float = 0.0
    subsidy: float = 0.0
    overhead: float | None = None

    def __post_init__(self):
        if self.policy not in ADMIN or min(self.capacity, self.subsidy, self.admin) < 0:
            raise ValueError("Invalid contract")
        if self.capacity and self.policy not in ("S1", "S12"):
            raise ValueError("Unexpected capacity fee")
        if self.subsidy and self.policy not in ("S2", "S12"):
            raise ValueError("Unexpected output subsidy")

    @property
    def admin(self):
        return ADMIN[self.policy] if self.overhead is None else self.overhead


def fixed(rate=300.0, capacity=11_200_000.0):
    """Offers posted independently of the environment, including S0."""
    return (Offer("S0"), Offer("S1", capacity), Offer("S2", subsidy=rate), Offer("S12", capacity, rate))


@lru_cache(maxsize=16)
def geometry(caps):
    n = len(caps)
    ids = np.arange(1 << n, dtype=int)[:, None]
    bits = 1 << np.arange(n)
    signed = ((ids & bits) != 0).astype(float)
    k = np.asarray(caps, dtype=float)
    s = signed @ k
    post = k / (s[:, None] + (1 - signed) * k)
    current = np.divide(k, s[:, None], out=np.ones_like(signed), where=s[:, None] > 0)
    return signed, ids ^ bits, k, post, current


def price_step(case, full=False):
    """The actual microstep probabilities. A crisis can last less than a year."""
    p, mu, m = case.p, case.exit_rate, case.steps
    if not full:
        return np.array([[1 - p / m, p / m], [mu / m, 1 - mu / m]])
    market = price_estimate(case.cost, case.tax)
    t = np.zeros((4, 4))
    t[:3, :3] = (1 - 1 / m) * np.eye(3) + (1 - p) / m * market.annual_regular
    t[:3, 3] = p / m
    t[3, :3] = mu / m * market.stationary_regular
    t[3, 3] = 1 - mu / m
    return t


def _payoffs(case, cap, subsidy):
    signed, _, k, post, current = geometry(case.caps)
    fee = post if case.entry == "post" else current
    delta_r = cap * fee - case.f0 * (k / k.mean())
    margin = case.margin - np.asarray(case.offsets or 0.0)
    delta_c = delta_r + k * ((1 - np.asarray(case.eta)) * margin + subsidy)
    # Compute the smaller tail directly for both directions of a flip.
    direction = (1 - 2 * signed) * case.beta
    if case.normalize_size:
        direction *= (k.mean() / k) ** case.normalize_size
    return expit(direction * delta_r) / k.size, expit(
        direction * delta_c * case.crisis_scale
    ) * case.opportunity / k.size


def transition(case, offer, full=False):
    """Order by price block then signed mask. New price determines the revision."""
    signed, targets, *_ = geometry(case.caps)
    row = np.arange(len(signed))
    src = np.broadcast_to(row[:, None], targets.shape).ravel()
    n = len(row)

    def strategy(flips):
        f = sparse.csr_matrix((flips.ravel(), (src, targets.ravel())), shape=(n, n))
        return f + sparse.diags(1 - flips.sum(1))

    r, c = map(strategy, _payoffs(case, offer.capacity, offer.subsidy))
    t = price_step(case, full)
    if case.independent_clocks:
        # Check the alternative with independent Poisson price changes
        # and revision opportunities. Uniformize Q = λ(T−I)⊗I + λ diag(S−I).
        # At most one type of event occurs on a uniformized tick.
        state = sparse.eye(n, format="csr")
        identity = sparse.eye(n * len(t), format="csr")
        redraw = sparse.block_diag([r] * (len(t) - 1) + [c], format="csr")
        intensity = case.steps + max(1.0, case.exit_rate)
        return identity + (case.steps / intensity) * (
            sparse.kron(t - np.eye(len(t)), state, format="csr") + redraw - identity
        )
    return sparse.bmat(
        [[t[i, j] * (c if j == len(t) - 1 else r) for j in range(len(t))] for i in range(len(t))],
        format="csr",
    )


def _solve(P, case):
    m = P.shape[0]
    # Leave out the equation for the empty set in R, and normalize.
    if sparse.issparse(P):
        a = (P.T - sparse.eye(m)).tolil()
        a[0, :] = 1.0
        rhs = np.zeros(m)
        rhs[0] = 1.0
        pi = spsolve(a.tocsc(), rhs)
    else:
        a = P.T.copy()
        a.flat[:: m + 1] -= 1.0
        a[0, :] = 1.0
        rhs = np.zeros(m)
        rhs[0] = 1.0
        pi = np.linalg.solve(a, rhs)
    if not np.all(np.isfinite(pi)) or pi.min() < -1e-9:
        raise ArithmeticError("Invalid stationary distribution")
    pi = np.maximum(pi, 0)
    pi /= pi.sum()
    err = np.max(np.abs(pi @ P - pi))
    mass = pi[-(1 << len(case.caps)) :].sum()
    if err > 1e-10 or abs(case.pi_c - mass) > 1e-10:
        raise ArithmeticError(f"Stationarity residual {err}, crisis mass {mass}")
    return pi


def stationary(case, offer, full=False):
    """Solve the projected or full chain; the seven-project dense path is faster."""
    if full or len(case.caps) > 7 or case.independent_clocks:
        return _solve(transition(case, offer, full), case)
    signed, targets, *_ = geometry(case.caps)
    n = len(signed)
    rows = np.arange(n)
    t = price_step(case)
    P = np.zeros((2 * n, 2 * n))
    for j, f in enumerate(_payoffs(case, offer.capacity, offer.subsidy)):
        step = np.zeros((n, n))
        step[rows[:, None], targets] = f
        step[rows, rows] = 1 - f.sum(1)
        P[:n, j * n : (j + 1) * n] = t[0, j] * step
        P[n:, j * n : (j + 1) * n] = t[1, j] * step
    return _solve(P, case)


def phase_marginals(case, pi):
    signed = geometry(case.caps)[0]
    joint = pi.reshape(-1, len(signed))
    r = joint[:-1].sum(axis=0)
    c = joint[-1]
    return r @ signed / r.sum(), c @ signed / c.sum()


def no_fee_marginals(case, subsidy):
    """Exact conditional project probabilities, even with heterogeneous eta_i."""
    k = np.asarray(case.caps)
    margin = case.margin - np.asarray(case.offsets or 0.0)
    reg = -case.f0 * k / k.mean()
    beta = case.beta * (k.mean() / k) ** case.normalize_size if case.normalize_size else case.beta
    x = expit(beta * reg)
    y = expit(beta * case.crisis_scale * (reg + k * ((1 - np.asarray(case.eta)) * margin + subsidy)))
    # Independent clocks do not force an immediate redraw at a price change.
    offset = 0 if case.independent_clocks else 1
    a = (len(k) - offset) * case.p / case.steps
    b = (len(k) / case.opportunity - offset) * case.exit_rate / case.steps
    gap = (y - x) / (1 + a + b)
    return x + a * gap, y - b * gap


@lru_cache(maxsize=4096)
def _marginals(case, cap, subsidy):
    if cap == 0:
        return no_fee_marginals(case, subsidy)
    return phase_marginals(case, stationary(case, Offer("S12", cap, subsidy)))


def marginals(case, offer):
    return _marginals(case, offer.capacity, offer.subsidy)


def metrics(case, offer, *, paid=False):
    """Fiscal cost uses the annual reservation unless paid=True (sensitivity)."""
    k = np.asarray(case.caps)
    n = len(k)
    pc = case.pi_c
    if paid and offer.capacity:
        pi = stationary(case, offer)
        empty = pi.reshape(-1, 1 << n)[:, 0].sum()
        r, c = phase_marginals(case, pi)
    else:
        empty = 0.0
        r, c = marginals(case, offer)
    sr, sc = r @ k, c @ k
    total = k.sum()
    share = ((1 - pc) * sr + pc * sc) / total
    q = sc + ((1 - c) * np.asarray(case.eta)) @ k
    f = n * case.f0 * share
    em = n * case.env0 * share
    capacity = offer.capacity * (1 - empty)
    payment = pc * offer.subsidy * sc
    tax_loss = max(0.0, TAX - case.tax) * ((1 - pc) * total + pc * q)
    fiscal = capacity + payment + offer.admin + tax_loss
    gross = pc * q * case.net_value
    net = gross - f - em - case.funding * fiscal
    # A full year at nameplate is a conservative bound on contractual payouts.
    upper = offer.capacity + offer.admin + offer.subsidy * total
    return dict(
        policy=offer.policy,
        cap_yuan=offer.capacity,
        subsidy=offer.subsidy,
        admin_yuan=offer.admin,
        pi_c=pc,
        regular=sr / total,
        crisis=sc / total,
        share=share,
        signed_c_t=sc,
        q_c_t=q,
        expected_t=pc * q,
        maintenance_yuan=f,
        maint_env_yuan=em,
        capacity_yuan=capacity,
        delivery_yuan=payment,
        tax_loss_yuan=tax_loss,
        fiscal_yuan=fiscal,
        max_outlay_yuan=upper,
        benefit_yuan=gross,
        welfare_yuan=net,
    )


def match(case, policy, ceiling=CEILING, frac=0.5, *, paid=False, admin=None, hard=False):
    """Prospective equality of annual expected fiscal resources.

    frac is capacity's share *after* overhead in S12. Solve for the output
    rate jointly with endogenous deliveries. No assumption of uniqueness
    is needed for a bracketed crossing. hard=True bounds cash even if every
    project delivers at nameplate the entire year. Tax is held fixed here.
    """
    if case.tax != TAX or ceiling <= 0 or (hard and paid):
        raise ValueError("Matching requires common tax and a positive budget")
    if policy == "S0":
        return Offer("S0")
    a = ADMIN[policy] if admin is None else admin
    if ceiling <= a or not 0 < frac < 1:
        raise ValueError("Insufficient funds or invalid mixed share")
    amount = ceiling - a
    b = {"S1": amount, "S2": 0.0, "S12": amount * frac}[policy]
    if hard:
        return Offer(policy, b, (amount - b) / sum(case.caps), a)

    def offer(s):
        cap = b
        if paid and b > 0:
            # Match both instruments' expected actual expenditures when
            # the government pays nothing in an empty signed set.
            def fee_gap(candidate):
                contract = Offer(policy, candidate, s, a)
                return metrics(case, contract, paid=True)["capacity_yuan"] - b

            high = b * 2
            while fee_gap(high) < 0 and high < 1e11:
                high *= 2
            cap = brentq(fee_gap, 0, high)
        return Offer(policy, cap, s, a)

    if policy == "S1":
        return offer(0.0)

    def gap(s):
        return metrics(case, offer(s), paid=paid)["fiscal_yuan"] - ceiling

    top = max(1.0, 2 * (amount - b) / (case.pi_c * sum(case.caps)))
    while gap(top) < 0 and top < 1e7:
        top *= 2
    rate = brentq(gap, 0.0, top, xtol=1e-10, rtol=1e-14)
    if abs(gap(rate)) > 0.01:
        raise ArithmeticError("Unmatched expected envelope")
    return offer(rate)


def matched(case, ceiling=CEILING, frac=0.5, **kwargs):
    return tuple(match(case, policy, ceiling, frac, **kwargs) for policy in ADMIN)
