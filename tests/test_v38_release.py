"""Verify the published national balance, fiscal units, conditional denominators and paired controls."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.projects_v37 import load_projects, opening_calendar
from src.simulation.v38_experiments import CONFIG


TABLES = Path(__file__).resolve().parents[1] / "results/v38/tables"


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def test_registry_and_national_diesel_deficit_reconcile_with_experiment_inputs():
    inputs = json.loads(CONFIG.read_text(encoding="utf-8"))
    b = inputs["national_balance"]
    crude = b["domestic_crude"] + b["crude_imports"] - b["exposed_imports"]
    deficit = b["diesel_apparent_consumption"] - crude * b["product_yield"] * b["diesel_share_of_products"]
    for w in inputs["windows"]:
        assert round(deficit * w["days"] / 365, 2) * 10_000 == w["diesel_shortfall_t"]
    roster = load_projects(inputs["schedule"])
    assert (len(roster), roster.pipeline.sum(), roster.design_capacity_tpy.sum()) == (12, 5, 21_750_000)


def test_twenty_conditions_and_project_accounts_match_with_no_precommission_supply():
    summary, annual, plants = read("summary"), read("annual"), read("project_annual")
    idx = ["stage", "window_days", "design"]
    assert len(summary) == 20 and not summary.duplicated(idx).any()
    assert set(summary.groupby(["stage", "window_days"]).size()) == {5}
    np.testing.assert_allclose(summary.total_t, summary.market_t + summary.contract_t, atol=1e-4)
    np.testing.assert_allclose(summary.coverage, summary.total_t / summary.demand_t, rtol=1e-8)
    np.testing.assert_allclose(summary.certified_t, summary.certified_tpd * summary.window_days, rtol=1e-8)
    assert (summary.contract_t <= summary.certified_t + 1e-3).all()
    assert (summary.total_t <= summary.demand_t).all()
    keys = idx + ["year"]
    metrics = ["market_t", "contract_t", "total_t", "certified_tpd", "extra_vs_S0_t"]
    aggregated = plants.groupby(keys)[metrics].sum()
    np.testing.assert_allclose(aggregated, annual.set_index(keys).loc[aggregated.index, metrics], atol=1e-4)
    avg = annual.groupby(idx)[metrics].mean()
    np.testing.assert_allclose(avg, summary.set_index(idx).loc[avg.index, metrics], atol=1e-4)
    roster = load_projects()
    for year, rows in plants.groupby("year"):
        _, ready = opening_calendar(roster, year)
        pre_opening = rows.project_id.isin(roster.project_id[~ready])
        assert (rows.loc[pre_opening, ["market_t", "contract_t", "certified_tpd"]] == 0).all().all()
    frozen = summary.query("stage == 'frozen'").pivot(index="design", columns="window_days", values="certified_tpd")
    np.testing.assert_allclose(frozen[30], frozen[90], rtol=1e-9)


def test_paired_physical_effects_use_within_stage_s0_and_independent_fiscal_sample():
    summary = read("summary").set_index(["stage", "window_days", "design"])
    paired = read("paired").query("metric == 'total_t'")
    for row in paired.itertuples():
        x = summary.loc[(row.stage, row.window_days, row.design)]
        y = summary.loc[(row.stage, row.window_days, row.reference)]
        assert abs((x.total_t - y.total_t) - row.mean) < .001
        assert row.lo <= row.mean <= row.hi
        assert row.n_paths == 2048
        if row.reference == "S0":
            np.testing.assert_allclose([row.mean, row.lo, row.hi],
                                       [x.extra_vs_S0_t, x.extra_vs_S0_lo, x.extra_vs_S0_hi], atol=1e-4)
    calibration = read("calibration")
    for _, group in calibration.groupby("window_days"):
        fixed = group[group.candidate.isin(["S1", "S2", "S12"])]
        assert len(fixed) == 3 and fixed.feasible.all()
        assert fixed.annual_expected_gross_spend_yuan.between(7_990_000, 8_000_000).all()
        assert group.selected_overall.sum() == group.selected.sum() == 1
        assert group.loc[group.selected | group.selected_overall, "feasible"].all()
