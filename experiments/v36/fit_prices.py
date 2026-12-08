"""Recompute shareable weekly coefficients and rolling daily-account scores from local Wind files."""
import argparse
from datetime import date
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.model.v36_prices import PROCESSES, coefficients
from src.simulation.stock_prices import OIL_WORKBOOK, COAL_WORKBOOK, _OIL_INDICATOR, _COAL_INDICATOR


def read_quotes(directory):
    from openpyxl import load_workbook

    series = []
    for name, filename, identifier, unit in [
        ("oil", OIL_WORKBOOK, _OIL_INDICATOR, "美元/桶"),
        ("coal", COAL_WORKBOOK, _COAL_INDICATOR, "元/吨"),
    ]:
        book = load_workbook(directory / filename, read_only=True, data_only=True)
        dated, metadata = [], {}
        try:
            sheet = book.worksheets[0]
            sheet.reset_dimensions()
            for row in sheet.values:
                if len(row) < 2:
                    continue
                key, value = row[:2]
                if isinstance(key, date) and value is not None:
                    dated.append((pd.Timestamp(key), float(value)))
                elif key in ("指标名称", "单位"):
                    metadata[key] = value
        finally:
            book.close()
        if metadata != {"指标名称": identifier, "单位": unit}:
            raise ValueError(f"Unexpected indicator/units in {filename!r}.")
        dates, values = zip(*dated)
        s = pd.Series(values, index=pd.DatetimeIndex(dates), name=name).sort_index()
        if s.index.has_duplicates or not np.isfinite(s).all() or s.min() <= 0:
            raise ValueError(f"Invalid quotes in {filename!r}.")
        series.append(s)
    return pd.concat(series, axis=1).sort_index()


def week_grid(quotes):
    start = max(quotes[c].first_valid_index() for c in quotes)
    end = min(quotes[c].last_valid_index() for c in quotes)
    calendar = pd.date_range(start, end, freq="W-FRI")
    return pd.DataFrame({c: quotes[c].dropna().reindex(
        calendar, method="ffill", tolerance=pd.Timedelta(days=7)) for c in quotes})


def fit(weekly):
    if not (np.diff(weekly.index.values).astype("timedelta64[D]").astype(int) == 7).all():
        raise ValueError("Missing calendar Fridays must be explicit NA rows.")
    x = np.log(weekly.to_numpy())
    ok = np.isfinite(x).all(axis=1)
    valid = ok[:-1] & ok[1:]
    left, right = x[:-1][valid], x[1:][valid]
    design = np.column_stack((np.ones(len(left)), left))
    beta, _, rank, _ = np.linalg.lstsq(design, right, rcond=None)
    if rank != 3:
        raise ValueError("Insufficient joint oil and coal observations.")
    residual = right - design @ beta
    returns = right - left
    return {
        "intercept": beta[0].tolist(),
        "transition": beta[1:].T.tolist(),
        "innovation_covariance": np.cov(residual.T, ddof=1).tolist(),
        "return_covariance": np.cov(returns.T, ddof=1).tolist(),
        "first_friday": weekly.index[0].date().isoformat(),
        "origin": weekly.index[-1].date().isoformat(),
        "origin_prices": weekly.iloc[-1].to_list(),
        "grid_weeks": len(x), "complete_fridays": int(ok.sum()),
        "adjacent_complete_weeks": len(left),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(beta[1:].T)))),
    }


def rolling_scores(quotes, weekly):
    """Forecast from the known Friday close and score consecutive full weeks.

    Friday-only targets hide daily accrual. The truth here is the actual
    calendar-day mean, carrying each series from its own latest quote.
    Each scored window requires a nonstale matched quote on every Friday.
    """
    days = pd.date_range(weekly.index[0], weekly.index[-1])
    marks = quotes.reindex(quotes.index.union(days)).ffill().reindex(days)
    errors = []
    # For Saturday..Friday the number of new trading sessions is 0,0,1,...,5.
    frac = np.array([0, 0, 1, 2, 3, 4, 5])[:, None, None] / 5
    for k, origin in enumerate(weekly.index):
        if origin < pd.Timestamp("2022-01-07") or weekly.iloc[k].isna().any():
            continue
        future = weekly.iloc[k + 1:k + 53]
        max_horizon = int(future.notna().all(axis=1).cumprod().sum())
        if max_horizon == 0:
            continue
        origin_fit = fit(weekly.iloc[:k + 1])
        start = np.log(weekly.iloc[k].to_numpy())
        for process in PROCESSES:
            intercept, transition, covariance = coefficients(origin_fit, process)
            # Conditional distribution on each subsequent Saturday..Friday.
            step_matrix = np.eye(2) + frac * (transition - np.eye(2))
            step_offset = frac[:, 0, :] * intercept
            mean, uncertainty = start.copy(), np.zeros((2, 2))
            sum_levels = np.zeros(2)
            for week in range(1, max_horizon + 1):
                avg_log = step_matrix @ mean + step_offset
                var_log = step_matrix @ uncertainty @ step_matrix.transpose(0, 2, 1) + frac * covariance
                sum_levels += np.exp(avg_log + .5 * var_log.diagonal(axis1=1, axis2=2)).sum(axis=0)
                mean = intercept + transition @ mean
                uncertainty = transition @ uncertainty @ transition.T + covariance
                if week in (1, 13, 52):
                    truth = marks.loc[origin + pd.Timedelta(days=1):origin + pd.Timedelta(weeks=week)].mean()
                    diff = sum_levels / (7 * week) - truth.to_numpy()
                    errors.append((process, week, 56 * diff[0] - 3 * diff[1], *diff))
    records = []
    df = pd.DataFrame(errors, columns=["process", "weeks", "margin", "oil", "coal"])
    for (process, weeks), group in df.groupby(["process", "weeks"]):
        records.append(dict(process=process, weeks=weeks, n_origins=len(group),
                            margin_mae=group.margin.abs().mean(), margin_rmse=np.sqrt((group.margin ** 2).mean()),
                            oil_mae=group.oil.abs().mean(), coal_mae=group.coal.abs().mean()))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    quotes = read_quotes(args.raw_dir)
    weekly = week_grid(quotes)
    # Preserve the publication vintage if additional history exists on later runs.
    weekly = weekly.loc[:"2026-11-06"]
    model = fit(weekly)
    if model["origin"] != "2026-11-06" or weekly.iloc[-1].isna().any():
        raise ValueError("V3.6 requires a valid matched quote on its stated origin.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "price_calibration.json").write_text(
        json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scores = rolling_scores(quotes, weekly)
    scores.to_csv(args.output_dir / "price_validation.csv", index=False, float_format="%.6f",
                  lineterminator="\n")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
