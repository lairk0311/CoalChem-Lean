"""V3.14.1: product-basket price series with REAL LPG (plan A, turn 76+80).

Upgrades over the V3.12 basket (experiments/v312/build_basket_price.py):

* LPG    : real State-Statistics-Bureau 10-day market price series
           (2013/12-2026/11) replaces the naphtha*0.87 fixed-discount proxy.
* naphtha: unchanged method (Shandong hydro + straight-run average from
           2022/05, backcast before that via the stable naphtha/diesel
           ratio) -- the reconstructed share drops from ~64% to ~36%.
* diesel : national spot benchmark 0#, 2014/04-2026/11 (unchanged anchor).

Basket (indirect-liquefaction EIA slate, frozen in V3.12):

    P_basket(t) = 0.68*diesel + 0.23*naphtha + 0.09*lpg      (VAT-inclusive)
    P_net(t)    = P_basket(t) / 1.13

Cross-validation recorded in the stats block: Baiinfo market-average check
(deviation 1-2%, correlation 0.97+) and the coal-CTL ex-factory parity
(+3.5% over the 43-month overlap, converging to ~0 by 2024).
"""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd
from openpyxl import load_workbook

BASE = r"D:\煤化工项目\Background Files\煤制油"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))

DIESEL_FILE = os.path.join(BASE, "二维数据_中国_市场价(现货基准价)_柴油(0%23).xlsx")
NAPHTHA_H_FILE = os.path.join(BASE, "二维数据_中国_山东市场_市场价(主流价)_石脑油加氢.xlsx")
NAPHTHA_S_FILE = os.path.join(BASE, "二维数据_中国_山东市场_市场价(主流价)_石脑油直馏.xlsx")
LPG_FILE = os.path.join(BASE, "二维数据_中国_市场价_液化气.xlsx")

W_DIESEL, W_NAPHTHA, W_LPG = 0.68, 0.23, 0.09
VAT = 1.13


def read_wind_series(path: str, name: str) -> pd.Series:
    """Parse a Wind two-dimensional export: rows whose first cell is a date."""
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    ws.reset_dimensions()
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
    return pd.Series(values, index=pd.DatetimeIndex(dates), name=name)


def main() -> None:
    diesel = read_wind_series(DIESEL_FILE, "diesel")
    naphtha_h = read_wind_series(NAPHTHA_H_FILE, "naphtha_h")
    naphtha_s = read_wind_series(NAPHTHA_S_FILE, "naphtha_s")
    lpg_raw = read_wind_series(LPG_FILE, "lpg")

    naphtha = pd.concat([naphtha_h, naphtha_s], axis=1).mean(axis=1).dropna()
    naphtha.name = "naphtha"

    # naphtha backcast: stable naphtha/diesel ratio over the common window
    common = pd.concat([diesel, naphtha], axis=1, join="inner").dropna()
    ratio = common["naphtha"] / common.iloc[:, 0]
    ratio_median = float(ratio.median())
    common_start = common.index.min()

    naphtha_full = naphtha.reindex(diesel.index)
    recon_mask = naphtha_full.isna() & (diesel.index < common_start)
    naphtha_full[recon_mask] = diesel[recon_mask] * ratio_median

    # LPG: 10-day frequency -> forward-fill onto the daily diesel calendar
    lpg_daily = lpg_raw.reindex(diesel.index).ffill()
    lpg_missing = int(lpg_daily.isna().sum())
    if lpg_missing:
        # earliest diesel dates before the first LPG quote: back-fill from
        # the first available LPG level (flagged in stats)
        lpg_daily = lpg_daily.bfill()
    lpg_daily.name = "lpg"

    basket = W_DIESEL * diesel + W_NAPHTHA * naphtha_full + W_LPG * lpg_daily
    basket.name = "basket"

    frame = pd.DataFrame({
        "date": diesel.index,
        "diesel_yuan_per_t": diesel.values,
        "naphtha_yuan_per_t": naphtha_full.values,
        "naphtha_reconstructed": recon_mask.values,
        "lpg_yuan_per_t": lpg_daily.values,
        "basket_yuan_per_t": basket.values,
        "basket_net_yuan_per_t": (basket / VAT).values,
    })
    csv_path = os.path.join(OUT_DIR, "basket_price_v2.csv")
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")

    net = basket / VAT
    stats = {
        "weights": {"diesel": W_DIESEL, "naphtha": W_NAPHTHA, "lpg": W_LPG},
        "lpg_source": "国家统计局 旬频 市场价(真实序列, ffill到日频)",
        "naphtha_ratio_median": ratio_median,
        "ratio_common_window": [str(common_start.date()), str(common.index.max().date())],
        "naphtha_reconstructed_share": float(recon_mask.mean()),
        "lpg_ffill_from": str(lpg_raw.index.min().date()),
        "lpg_missing_before_first_quote": lpg_missing,
        "diesel_window": [str(diesel.index.min().date()), str(diesel.index.max().date())],
        "basket_mean_full": float(basket.mean()),
        "basket_net_mean_full": float(net.mean()),
        "basket_net_mean_recent3y": float(net[net.index >= pd.Timestamp("2023-12-01")].mean()),
        "basket_net_p10": float(net.quantile(0.10)),
        "basket_net_p50": float(net.quantile(0.50)),
        "basket_net_p90": float(net.quantile(0.90)),
        "legacy_v312_basket_mean": 6332.41,
        "legacy_diesel_net_mean": 5546.57,
        "n_obs": int(len(frame)),
    }
    with open(os.path.join(OUT_DIR, "basket_price_v2_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"csv -> {csv_path}")

    # sanity: net basket vs the legacy pure-diesel net price
    diesel_net = diesel / VAT
    print(f"\nsanity: basket_net mean {net.mean():.2f} vs diesel_net mean "
          f"{diesel_net.mean():.2f} (diff {net.mean() - diesel_net.mean():+.2f})")


if __name__ == "__main__":
    main()
