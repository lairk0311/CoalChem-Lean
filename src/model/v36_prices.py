"""Calibrated oil and coal paths. January decisions observe December 31 information."""
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


CALIBRATION = Path(__file__).resolve().parents[2] / "experiments/v36/price_calibration.json"
PROCESSES = ("anchored", "slow_reversion", "random_walk")


@dataclass(frozen=True)
class PriceMargin:
    """Per-tonne exposure to USD/bbl oil and CNY/t coal, plus other CNY/t cost."""

    oil: float = 56.
    coal: float = 3.
    other: float = 2000.


BASE_MARGIN = PriceMargin()


def coefficients(calibration, process):
    """Weekly log VAR, with ordered commodity coordinates (Daqing, Dongsheng)."""
    if process not in PROCESSES:
        raise ValueError(f"Unknown price process {process!r}")
    if process == "random_walk":
        return np.zeros(2), np.eye(2), np.asarray(calibration["return_covariance"])
    speed = 1.0 if process == "anchored" else 0.5
    intercept = np.array(calibration["intercept"]) * speed
    transition = np.eye(2) + speed * (np.array(calibration["transition"]) - np.eye(2))
    return intercept, transition, np.array(calibration["innovation_covariance"])


def unit_contribution(oil, coal, margin_basis=BASE_MARGIN):
    """CNY/t mixed product before variable load cost and fixed upkeep."""
    return margin_basis.oil * oil - margin_basis.coal * coal - margin_basis.other


def _daily_transition(weekday, intercept, transition, covariance):
    # State concatenates last Friday's and most recently marked log prices.
    transform = np.eye(4)
    drift = np.zeros(4)
    noise = np.zeros((4, 2))
    if weekday < 5:
        transform[2:, :2] = (transition - np.eye(2)) / 5
        drift[2:] = intercept / 5
        noise[2:] = np.eye(2)
        if weekday == 4:
            transform[:2] = transform[2:]
            drift[:2] = drift[2:]
            noise[:2] = noise[2:]
    return transform, drift, noise @ covariance @ noise.T / 5


@lru_cache(maxsize=32)
def _forecast_map(first_weekday, year_days, process):
    """Conditional lognormal mean as an affine map of the state on December 31."""
    raw = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    parameters = coefficients(raw, process)
    operators = [_daily_transition(w, *parameters) for w in range(7)]
    transitions, offsets = [], []
    sensitivity, mean, uncertainty = np.eye(4), np.zeros(4), np.zeros((4, 4))
    for index in range(year_days):
        matrix, drift, covariance = operators[(first_weekday + index) % 7]
        sensitivity = matrix @ sensitivity
        mean = matrix @ mean + drift
        uncertainty = matrix @ uncertainty @ matrix.T + covariance
        transitions.append(sensitivity[2:].copy())
        offsets.append(mean[2:] + .5 * np.diag(uncertainty)[2:])
    return np.array(transitions), np.array(offsets)


def _annual_expectations(start, year, process, margin_basis, opening_dates=()):
    first = date(year, 1, 1)
    days = (date(year + 1, 1, 1) - first).days
    matrix, correction = _forecast_map(first.weekday(), days, process)
    event_index = (date(year, 7, 1) - first).days
    result = np.empty((len(start), 2 + len(opening_dates)))
    # Limit peak memory when a large parameter study requests thousands of paths.
    for left in range(0, len(start), 256):
        sl = slice(left, left + 256)
        levels = np.exp(np.einsum("ijk,pk->pij", matrix, start[sl]) + correction)
        margin = unit_contribution(levels[:, :, 0], levels[:, :, 1], margin_basis)
        result[sl, 0], result[sl, 1] = margin.mean(axis=1), margin[:, event_index]
        for j, opening in enumerate(opening_dates, start=2):
            result[sl, j] = margin[:, (opening - first).days:].mean(axis=1)
    return result


def simulate_prices(years, n_paths, seed, process="anchored", *, keep_daily=False, trace_path=None,
                    margin_basis=BASE_MARGIN, opening_dates=()):
    """Generate policy-independent price paths and annual accounts.

    The origin is the last matched historical Friday. All dates thereafter,
    including the bridge to the first decision, are simulated. A project can
    use expected_margin/expected_event_margin ex ante. Realized and event
    margins are settled after observing prices. With keep_daily=True the
    separate daily_dates and daily_margin fields allow ledger reconciliation.
    trace_path records the two price marks for just one indexed path.
    margin_basis converts prices to operating contributions without changing
    the generated commodity prices or the order of the random draws.
    """
    years = list(years)
    if not years or years != list(range(2027, 2027 + len(years))):
        raise ValueError("Use consecutive calendar years starting in 2027.")
    if not isinstance(n_paths, (int, np.integer)) or n_paths <= 0:
        raise ValueError("n_paths must be a positive integer.")
    if trace_path is not None and not 0 <= trace_path < n_paths:
        raise ValueError("trace_path is outside the joint simulation panel.")
    calibrated = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    intercept, transition, covariance = coefficients(calibrated, process)
    root = np.linalg.cholesky(covariance / 5)
    rng = np.random.default_rng(seed)
    previous_day = date.fromisoformat(calibrated["origin"])
    friday = np.tile(np.log(calibrated["origin_prices"]), (n_paths, 1))
    current = friday.copy()
    weekly_drift = (intercept + friday @ (transition - np.eye(2)).T) / 5

    def advance(day):
        nonlocal friday, current, weekly_drift
        if day.weekday() < 5:
            shocks = rng.standard_normal((n_paths, 2)) @ root.T
            current = current + weekly_drift + shocks
            if day.weekday() == 4:
                friday = current.copy()
                weekly_drift = (intercept + friday @ (transition - np.eye(2)).T) / 5

    keys = ("expected_margin", "expected_event_margin", "realized_margin", "event_margin",
            "oil_mean", "coal_mean", "oil_open", "coal_open", "negative_margin_days")
    out = {k: np.empty((n_paths, len(years))) for k in keys}
    opening_dates = sorted(set(opening_dates))
    if opening_dates:
        out["opening_margins"] = {}
    daily_dates, daily_values, traced = [], [], []
    day = previous_day + timedelta(days=1)
    while day < date(years[0], 1, 1):
        advance(day)
        day += timedelta(days=1)
    for col, year in enumerate(years):
        openings = [d for d in opening_dates if d.year == year]
        forecast = _annual_expectations(np.column_stack((friday, current)), year, process, margin_basis, openings)
        out["expected_margin"][:, col] = forecast[:, 0]
        out["expected_event_margin"][:, col] = forecast[:, 1]
        out["oil_open"][:, col], out["coal_open"][:, col] = np.exp(current).T
        cum_prices, cum_margin = np.zeros((n_paths, 2)), np.zeros(n_paths)
        negative_days = np.zeros(n_paths)
        before_opening = {}
        n_days = (date(year + 1, 1, 1) - day).days
        while day.year == year:
            if day in openings:
                before_opening[day] = cum_margin.copy()
            advance(day)
            daily = np.exp(current)
            margin = unit_contribution(daily[:, 0], daily[:, 1], margin_basis)
            cum_prices += daily
            cum_margin += margin
            negative_days += margin < 0
            if day.month == 7 and day.day == 1:
                out["event_margin"][:, col] = margin
            if keep_daily or trace_path is not None:
                daily_dates.append(day)
            if keep_daily:
                daily_values.append(margin)
            if trace_path is not None:
                traced.append(daily[trace_path].copy())
            day += timedelta(days=1)
        out["oil_mean"][:, col], out["coal_mean"][:, col] = (cum_prices / n_days).T
        out["realized_margin"][:, col] = cum_margin / n_days
        for j, opening in enumerate(openings, start=2):
            remaining = (day - opening).days
            out["opening_margins"][opening.isoformat()] = (
                forecast[:, j], (cum_margin - before_opening[opening]) / remaining,
            )
        out["negative_margin_days"][:, col] = negative_days
    if keep_daily or trace_path is not None:
        out["daily_dates"] = np.array(daily_dates, dtype="datetime64[D]")
    if trace_path is not None:
        out["trace_oil"], out["trace_coal"] = np.stack(traced).T
    if keep_daily:
        out["daily_margin"] = np.stack(daily_values, axis=1)
    return out


@lru_cache(maxsize=8)
def margin_chain(process="anchored", bins=9, n_paths=768, seed=369112, *, margin_basis=BASE_MARGIN):
    """Independent stationary annual transition approximation for firms' continuation value.

    Simulate in weekly time directly from the invariant Gaussian VAR law.
    Each state is Friday's conditional mean unit contribution over the next
    52 full weeks; this compresses the two price coordinates to one statistic.
    Quantile cutpoints are internal and the two end bins are open.
    """
    from scipy.linalg import solve_discrete_lyapunov

    if process == "random_walk":
        raise ValueError("The random walk has no stationary annual state distribution.")
    if not 2 <= bins <= n_paths:
        raise ValueError("Use at least two bins and enough independent draws.")
    data = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
    intercept, transition, covariance = coefficients(data, process)
    mean = np.linalg.solve(np.eye(2) - transition, intercept)
    stationary_cov = solve_discrete_lyapunov(transition, covariance)
    rng = np.random.default_rng(seed)
    annual_transition = np.linalg.matrix_power(transition, 52)
    annual_cov = stationary_cov - annual_transition @ stationary_cov @ annual_transition.T
    root = np.linalg.cholesky(annual_cov)
    state = rng.multivariate_normal(mean, stationary_cov, size=n_paths)
    margins = []
    for step in range(25):
        # Saturday after a marked Friday; align the conditional daily mark convention.
        matrix, offset = _forecast_map(5, 364, process)
        start = np.column_stack((state, state))
        margin = np.empty(n_paths)
        for left in range(0, n_paths, 256):
            sl = slice(left, left + 256)
            levels = np.exp(np.einsum("ijk,pk->pij", matrix, start[sl]) + offset)
            margin[sl] = unit_contribution(levels[:, :, 0], levels[:, :, 1], margin_basis).mean(axis=1)
        margins.append(margin)
        state = mean + (state - mean) @ annual_transition.T + rng.standard_normal((n_paths, 2)) @ root.T
    sample = np.stack(margins, axis=1)
    cuts = np.quantile(sample, np.arange(1, bins) / bins)
    states = np.searchsorted(cuts, sample)
    centers = np.array([sample[states == i].mean() for i in range(bins)])
    counts = np.zeros((bins, bins))
    np.add.at(counts, (states[:, :-1], states[:, 1:]), 1)
    return np.r_[-np.inf, cuts, np.inf], centers, counts / counts.sum(axis=1, keepdims=True)
