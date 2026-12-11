"""Exogenous annual crude/coal prices and an optional local historical replay."""
from __future__ import annotations

from datetime import date
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd


OIL_REFERENCE_USD_PER_BBL = 75.0
COAL_REFERENCE_YUAN_PER_T = 600.0
PRODUCT_REFERENCE_YUAN_PER_T = 4_200.0
PRICE_SCENARIOS = ("reference", "stress_recovery", "stochastic")
OIL_WORKBOOK = "二维数据_全球_现货价_原油(中国大庆).xlsx"
COAL_WORKBOOK = "二维数据_中国_鄂尔多斯_东胜区_坑口价_原煤(A.xlsx"
_OIL_INDICATOR = "全球:现货价:原油(中国大庆)"
_COAL_INDICATOR = "中国:鄂尔多斯:东胜区:坑口价:原煤(A20%,V34.5%,S0.65%,Q5200)"


def _price_frame(oil_price: np.ndarray, coal_price: np.ndarray) -> pd.DataFrame:
    oil_index = oil_price / OIL_REFERENCE_USD_PER_BBL
    return pd.DataFrame({
        "year": np.arange(1, len(oil_price) + 1),
        "oil_usd_per_bbl": oil_price,
        "coal_yuan_per_t": coal_price,
        "product_yuan_per_t": PRODUCT_REFERENCE_YUAN_PER_T * oil_index,
        "oil_index": oil_index,
        "coal_index": coal_price / COAL_REFERENCE_YUAN_PER_T,
    })


def make_prices(scenario: str, years: int, seed: int) -> pd.DataFrame:
    """Return one positive annual path. A seed affects only the stochastic scenario."""
    if scenario not in PRICE_SCENARIOS:
        raise ValueError(f"Unknown price scenario {scenario!r}; choose one of {PRICE_SCENARIOS}.")
    if isinstance(years, bool) or not isinstance(years, Integral) or years < 1:
        raise ValueError("years must be a positive integer.")
    oil = np.full(years, OIL_REFERENCE_USD_PER_BBL)
    coal = np.full(years, COAL_REFERENCE_YUAN_PER_T)
    if scenario == "stress_recovery":
        period = np.arange(1, years + 1)
        # Six years of pressure followed by four equal recovery steps.
        intensity = np.where(period >= 7, np.clip((16 - period) / 4, 0, 1), 0)
        oil *= 1 - 0.15 * intensity
        coal *= 1 + 0.15 * intensity
    elif scenario == "stochastic":
        rng = np.random.default_rng(seed)
        persistence = np.array([0.60, 0.65])
        volatility = np.array([0.12, 0.14])
        correlation = 0.45
        standard_draws = rng.standard_normal((years - 1, 2))
        standard_draws[:, 1] = (
            correlation * standard_draws[:, 0]
            + np.sqrt(1 - correlation**2) * standard_draws[:, 1]
        )
        log_index = np.zeros((years, 2))
        for t in range(1, years):
            log_index[t] = persistence * log_index[t - 1] + volatility * standard_draws[t - 1]
        oil *= np.exp(log_index[:, 0])
        coal *= np.exp(log_index[:, 1])
    return _price_frame(oil, coal)


def _monthly_quotes(path: Path, indicator: str, unit: str) -> pd.Series:
    # Synthetic runs do not require the Excel reader.
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError("Install openpyxl to read the optional local price workbooks.") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.worksheets[0]
        sheet.reset_dimensions()  # Some exports report A1 as their used range.
        metadata = {}
        dates = []
        quotes = []
        for row in sheet.values:
            if len(row) < 2:
                continue
            label, value = row[:2]
            if isinstance(label, str) and label in ("指标名称", "单位"):
                metadata[label] = value
            elif isinstance(label, date) and value is not None:
                if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid quote on {label} in {path.name}.")
                dates.append(pd.Timestamp(label).normalize())
                quotes.append(float(value))
    finally:
        workbook.close()
    if metadata.get("指标名称") != indicator or metadata.get("单位") != unit:
        raise ValueError(f"Unexpected indicator or units in {path.name}.")
    if not quotes:
        raise ValueError(f"No usable dated quotes in {path.name}.")
    result = pd.Series(quotes, index=pd.DatetimeIndex(dates), dtype=float)
    if result.index.has_duplicates:
        raise ValueError(f"Duplicate quote dates in {path.name}.")
    return result.groupby(result.index.to_period("M")).mean()


def load_historical_prices(directory: str | Path) -> pd.DataFrame:
    """Align two Wind exports by observed month; equally weight 12 months per year."""
    directory = Path(directory)
    oil = _monthly_quotes(directory / OIL_WORKBOOK, _OIL_INDICATOR, "美元/桶")
    coal = _monthly_quotes(directory / COAL_WORKBOOK, _COAL_INDICATOR, "元/吨")
    monthly = pd.concat([oil.rename("oil"), coal.rename("coal")], axis=1, join="inner").sort_index()
    groups = monthly.groupby(monthly.index.year)
    annual = groups.mean().loc[groups.size() == 12]
    if annual.empty or np.any(np.diff(annual.index.to_numpy()) != 1):
        raise ValueError("A contiguous series of complete 12-month calendar years is required.")
    frame = _price_frame(annual.oil.to_numpy(), annual.coal.to_numpy())
    frame.insert(1, "calendar_year", annual.index.to_numpy())
    return frame
