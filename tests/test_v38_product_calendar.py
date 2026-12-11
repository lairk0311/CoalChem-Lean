from datetime import date
import json

import pandas as pd
import pytest

from run_v38_products import run_v38_products
from src.simulation.v38_product_calendar import CONFIG, Project, annual_shortfall, load_projects


def test_project_entry_counts_from_the_first_day_of_service():
    p = Project("test", "test", "reserve", 365., date(2033, 7, 2))
    start = date(2033, 7, 1)
    assert p.service_days(start, 1) == 0
    assert p.service_days(start, 30) == 29
    assert p.service_days(date(2033, 7, 2), 30) == 30
    assert p.service_days(date(2033, 6, 2), 30) == 0
    assert Project("t", "t", "reserve", 1., None).service_days(start, 90) == 0
    assert Project("t", "t", "incumbent", 1., None).service_days(start, 90) == 90


def test_project_counts_inputs_and_reserve_scenarios():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert annual_shortfall(config["national_balance_wan_tpy"]) == pytest.approx(4081.84)
    p = load_projects(config["reserve_opening_years"]["baseline"])
    assert len(p) == 14
    assert {group: sum(x.capacity_wan_tpy for x in p if x.group == group)
            for group in ("incumbent", "construction_approved", "reserve")} == {
                "incumbent": 859, "construction_approved": 1016, "reserve": 1100}
    assert not any(x.project_id == "ordos_reserve" for x in p)
    by_id = {x.project_id: x for x in p}
    assert by_id["hami"].entry_date == date(2027, 12, 31)
    assert by_id["shaanxi_times"].entry_date == date(2033, 12, 31)
    assert by_id["hami_reserve"].entry_date == date(2034, 12, 31)


def test_release_tables_reconcile_year_end_and_actual_crisis_days(tmp_path):
    run_v38_products(tmp_path, tables_only=True)
    annual = pd.read_csv(tmp_path / "annual_capacity.csv").set_index(["scenario", "year"])
    windows = pd.read_csv(tmp_path / "window_supply.csv").set_index(["scenario", "year", "window_days"])
    detail = pd.read_csv(tmp_path / "baseline_project_windows.csv")

    assert len(annual) == 4 * 15 and len(windows) == 4 * 15 * 2 and len(detail) == 14 * 15 * 2
    assert annual.loc[("baseline", 2027), "annual_supply_wan_t"] == pytest.approx(
        859 + (100 * 185 + 400) / 365)
    assert annual.loc[("baseline", 2028), "annual_supply_wan_t"] == pytest.approx(1359 * 366 / 365)
    assert annual.loc[("baseline", 2029), "closing_capacity_wan_tpy"] == 2175
    assert annual.loc[("baseline", 2034), "closing_capacity_wan_tpy"] == 2975
    assert annual.loc[("conservative_late", 2041), "closing_capacity_wan_tpy"] == 2775
    for year, effective in [(2027, 959), (2028, 1359), (2029, 1575), (2030, 2175),
                            (2033, 2175), (2034, 2375), (2035, 2975)]:
        for days in (30, 90):
            row = windows.loc[("baseline", year, days)]
            assert row.supply_wan_t == pytest.approx(effective * days / 365)
            assert row.gap_wan_t == pytest.approx(4081.84 * days / 365)
            assert row.remaining_wan_t == pytest.approx(row.gap_wan_t - row.supply_wan_t)
            assert row.coverage == pytest.approx(effective / 4081.84)

    pd.testing.assert_series_equal(
        detail.groupby(["year", "window_days"]).supply_wan_t.sum(),
        windows.loc["baseline"].supply_wan_t, rtol=1e-10, atol=1e-10)
