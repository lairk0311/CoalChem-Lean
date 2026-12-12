"""V3.13 price-state process: diesel net price -> {L, M, H} states -> transitions.

The three regular price states are defined by the UNIT OPERATING MARGIN
(not price quantiles), which is what makes "low oil price = idle capacity"
an economic statement rather than a statistical one:

    m(t) = P_net(t) - c_e - t_e          (yuan per tonne, normal operation)
    L (loss)      : m < 0
    M (thin)      : 0 <= m < THIN_PROFIT (= 300)
    H (healthy)   : m >= 300

P_net = spot diesel / 1.13 (VAT-exclusive, user decision turn 32; the
spot quotation is the VAT-inclusive wholesale convention).

Estimation (turn 38 explanation, frozen):
  * daily diesel spot -> monthly means -> monthly state labels;
  * monthly transition counts -> Jeffreys-smoothed (0.5 pseudo-count) MLE
    monthly matrix P_m;
  * annual regular-state matrix P_norm = P_m ** 12 (12-step embedding);
  * the crisis state C is an annual iid event with probability p_c that
    may be entered from any regular state and lasts exactly one year:
        T[s, s'] = (1 - p_c) * P_norm[s, s']   for regular s, s'
        T[s, C]  = p_c
        T[C, s'] = pi_norm[s']                  (regular stationary law)
        T[C, C]  = 0
    giving the analytic crisis share pi_C = p_c / (1 + p_c).

Honest simplification (declared in theory/v313_hysteresis.md): crisis and
the price state are INDEPENDENT (in reality a Hormuz-type closure raises
oil prices; left for robustness).  The regular payoffs do not depend on
which regular state prevails (V3.9 convention: both strategies operate
normally), so the L/M/H internal structure matters through the calibrated
loss-state FREQUENCY (the hysteresis evidence) and the crisis-roundtrip
timing, not through the payoff gap itself.
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from openpyxl import load_workbook

# State indices
STATE_L: int = 0
STATE_M: int = 1
STATE_H: int = 2
STATE_C: int = 3
N_PRICE_STATES: int = 4
N_REGULAR: int = 3

STATE_LABELS = ("L", "M", "H", "C")
STATE_NAMES = ("低油价亏损态", "中性微利态", "良好态", "危机态")

THIN_PROFIT: float = 300.0        # yuan/t: healthy-state profit threshold
VAT_RATE: float = 0.13            # spot quotations are VAT-inclusive

DIESEL_FILE = os.path.join(
    r"D:\煤化工项目\Background Files\煤制油",
    "二维数据_中国_市场价(现货基准价)_柴油(0%23).xlsx",
)


@dataclass(frozen=True)
class PriceStateEstimate:
    """Estimated price-state process for one (c_e, t_e) configuration."""

    c_e: float                       # emergency/operating variable cost, yuan/t
    t_e: float                       # excise tax, yuan/t
    p_net_mean: float                # mean net diesel price, yuan/t
    monthly: pd.DataFrame            # columns: month, p_spot, p_net, margin, state
    monthly_matrix: np.ndarray       # 3x3 smoothed MLE monthly transition
    annual_regular: np.ndarray       # 3x3 annual regular-state matrix (P_m ** 12)
    stationary_regular: np.ndarray   # 3x3 stationary law of annual_regular
    loss_state_frequency: float      # stationary share of the L state
    n_transition_pairs: int          # monthly transition pairs used

    def annual_transition(self, p_crisis: float) -> np.ndarray:
        """4x4 annual matrix over (L, M, H, C) for crisis probability p_c."""
        p_norm = self.annual_regular
        pi_norm = self.stationary_regular
        T = np.zeros((N_PRICE_STATES, N_PRICE_STATES))
        T[:N_REGULAR, :N_REGULAR] = (1.0 - p_crisis) * p_norm
        T[:N_REGULAR, STATE_C] = p_crisis
        T[STATE_C, :N_REGULAR] = pi_norm
        T[STATE_C, STATE_C] = 0.0
        return T

    def state_at(self, t_e: float | None = None) -> np.ndarray:
        """Reclassify the monthly net prices under a different tax (frequency channel)."""
        tax = self.t_e if t_e is None else t_e
        margin = self.monthly["p_net_yuan_per_t"].values - self.c_e - tax
        return classify_margins(margin)


def read_diesel_series(path: str = DIESEL_FILE) -> pd.Series:
    """Parse the Wind daily diesel spot export (rows whose first cell is a date)."""
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    ws.reset_dimensions()  # Wind exports lack a dimension declaration
    dates: list[dt.datetime] = []
    values: list[float] = []
    for row in ws.iter_rows(values_only=True):
        if len(row) < 2:
            continue
        first = row[0]
        if isinstance(first, dt.datetime) and isinstance(row[1], (int, float)):
            dates.append(first)
            values.append(float(row[1]))
    wb.close()
    if not dates:
        raise ValueError(f"No data rows parsed from {os.path.basename(path)}")
    return pd.Series(values, index=pd.DatetimeIndex(dates), name="diesel_spot")


def classify_margins(margins: np.ndarray) -> np.ndarray:
    """Unit-margin state labels: L (<0), M ([0, 300)), H (>=300)."""
    out = np.full(len(margins), STATE_H, dtype=int)
    out[margins < THIN_PROFIT] = STATE_M
    out[margins < 0.0] = STATE_L
    return out


def _smoothed_mle(counts: np.ndarray) -> np.ndarray:
    """Row-normalised transition matrix with 0.5 Jeffreys pseudo-counts."""
    smoothed = counts + 0.5
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def stationary_of(matrix: np.ndarray) -> np.ndarray:
    """Stationary distribution of a finite Markov matrix (linear solve)."""
    n = matrix.shape[0]
    A = np.vstack([matrix.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[n] = 1.0
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.clip(np.asarray(pi, dtype=float), 0.0, None)
    total = pi.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ArithmeticError("Regular-state stationary solve failed.")
    return pi / total


def estimate_price_states(
    c_e: float,
    t_e: float,
    diesel: pd.Series | None = None,
    vat_rate: float = VAT_RATE,
) -> PriceStateEstimate:
    """Full estimation pipeline for one (c_e, t_e) configuration."""
    if diesel is None:
        diesel = read_diesel_series()
    p_net = diesel / (1.0 + vat_rate)

    # Monthly means of the DAILY series (turn 38: monthly prices drive the
    # state labels; monthly averaging removes quote-calendar noise).
    monthly_net = p_net.resample("ME").mean().dropna()
    margins = monthly_net.values - c_e - t_e
    states = classify_margins(margins)
    n_states = len(states)

    # Monthly transition counts (pairs of consecutive months).
    counts = np.zeros((N_REGULAR, N_REGULAR))
    for a, b in zip(states[:-1], states[1:]):
        counts[a, b] += 1.0
    monthly_matrix = _smoothed_mle(counts)
    annual_regular = np.linalg.matrix_power(monthly_matrix, 12)
    stationary_regular = stationary_of(annual_regular)

    frame = pd.DataFrame({
        "month": monthly_net.index,
        "p_spot_yuan_per_t": diesel.resample("ME").mean().reindex(monthly_net.index).values,
        "p_net_yuan_per_t": monthly_net.values,
        "operating_margin_yuan_per_t": margins,
        "state": states,
    })

    return PriceStateEstimate(
        c_e=c_e,
        t_e=t_e,
        p_net_mean=float(p_net.mean()),
        monthly=frame,
        monthly_matrix=monthly_matrix,
        annual_regular=annual_regular,
        stationary_regular=stationary_regular,
        loss_state_frequency=float(stationary_regular[STATE_L]),
        n_transition_pairs=n_states - 1,
    )
