from datetime import date
from io import BytesIO
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src.simulation import stock_prices as prices


def test_price_units_and_common_random_numbers():
    path = prices.make_prices("stochastic", 30, 317)
    pd.testing.assert_frame_equal(path, prices.make_prices("stochastic", 30, 317))
    pd.testing.assert_frame_equal(path.iloc[:5], prices.make_prices("stochastic", 5, 317))
    assert not np.allclose(path.oil_index, prices.make_prices("stochastic", 30, 318).oil_index)
    assert np.all(path[["oil_index", "coal_index"]] > 0)
    np.testing.assert_allclose(path.oil_index, path.oil_usd_per_bbl / 75)
    np.testing.assert_allclose(path.oil_index, path.product_yuan_per_t / 4_200)
    np.testing.assert_allclose(path.coal_index, path.coal_yuan_per_t / 600)
    assert path.year.tolist() == list(range(1, 31))


def test_reference_and_temporary_cost_pressure_have_declared_timing():
    reference = prices.make_prices("reference", 17, 0).set_index("year")
    shock = prices.make_prices("stress_recovery", 17, 13).set_index("year")
    np.testing.assert_allclose(reference[["oil_index", "coal_index"]], 1)
    pd.testing.assert_frame_equal(shock.loc[:6], reference.loc[:6])
    pd.testing.assert_frame_equal(shock.loc[16:], reference.loc[16:])
    np.testing.assert_allclose(shock.loc[7:12, "oil_index"], 0.85)
    np.testing.assert_allclose(shock.loc[7:12, "coal_index"], 1.15)
    assert np.all(shock.loc[12:16, "oil_index"].diff().dropna() > 0)
    for scenario, years in [("missing", 2), ("reference", 0), ("reference", 1.5)]:
        with pytest.raises(ValueError):
            prices.make_prices(scenario, years, 5)


def test_replay_pairs_calendar_months_and_excludes_incomplete_edges(monkeypatch):
    months = pd.period_range("2018-12", "2021-11", freq="M")
    oil = pd.Series(75.0, index=months)
    oil.loc["2019-01"] = 87.0
    coal = pd.Series(600.0, index=months[1:])
    coal.loc["2020-12"] = 720.0

    def source(path, indicator, unit):
        return oil if path.name == prices.OIL_WORKBOOK else coal

    monkeypatch.setattr(prices, "_monthly_quotes", source)
    result = prices.load_historical_prices(".")
    assert result.calendar_year.tolist() == [2019, 2020]
    np.testing.assert_allclose(result.oil_usd_per_bbl, [76.0, 75.0])
    np.testing.assert_allclose(result.coal_yuan_per_t, [600.0, 610.0])
    assert result.year.tolist() == [1, 2]


def test_replay_rejects_an_internal_missing_year(monkeypatch):
    months = pd.period_range("2017-01", "2019-12", freq="M")
    series = pd.Series(1.0, index=months).drop(pd.Period("2018-06", freq="M"))
    monkeypatch.setattr(prices, "_monthly_quotes", lambda *args: series)
    with pytest.raises(ValueError, match="contiguous"):
        prices.load_historical_prices(".")


def test_local_xlsx_price_replay_checks_units_dates_and_truncated_sheet_dimensions(tmp_path):
    """The private exports may advertise A1 as the used range; require no private data."""
    openpyxl = pytest.importorskip("openpyxl")

    def write_export(name, indicator, unit, rows):
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.append(["指标名称", indicator])
        sheet.append(["单位", unit])
        for row in rows:
            sheet.append(row)
        sheet.append(["数据来源：示例"])
        book.create_sheet("统计").append(["平均值", 12345])
        blob = BytesIO()
        book.save(blob)
        book.close()
        with ZipFile(blob) as valid, ZipFile(tmp_path / name, "w") as export:
            for entry in valid.infolist():
                data = valid.read(entry)
                if entry.filename == "xl/worksheets/sheet1.xml":
                    data = re.sub(rb'<dimension ref="[^"]+"', b'<dimension ref="A1"', data)
                export.writestr(entry, data)

    oil_rows = [(date(2022, month, 2), 75.) for month in range(1, 13)]
    oil_rows += [(date(2022, 1, 3), 99.), (date(2022, 2, 3), None)]
    coal_rows = [(date(2022, month, 5), 600.) for month in range(1, 13)]
    write_export(prices.OIL_WORKBOOK, prices._OIL_INDICATOR, "美元/桶", oil_rows)
    write_export(prices.COAL_WORKBOOK, prices._COAL_INDICATOR, "元/吨", coal_rows)
    observed = prices.load_historical_prices(tmp_path)
    assert observed.calendar_year.tolist() == [2022]
    np.testing.assert_allclose(observed.oil_usd_per_bbl, [76.])
    np.testing.assert_allclose(observed.coal_yuan_per_t, [600.])
    write_export(prices.COAL_WORKBOOK, prices._COAL_INDICATOR, "美元/桶", coal_rows)
    with pytest.raises(ValueError, match="units"):
        prices.load_historical_prices(tmp_path)
    write_export(prices.COAL_WORKBOOK, prices._COAL_INDICATOR, "元/吨", coal_rows + [coal_rows[-1]])
    with pytest.raises(ValueError, match="Duplicate"):
        prices.load_historical_prices(tmp_path)
