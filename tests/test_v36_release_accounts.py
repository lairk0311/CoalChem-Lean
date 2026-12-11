"""Check published V3.6 figures' input accounts across independent exports."""
from pathlib import Path

import numpy as np
import pandas as pd


TABLES = Path(__file__).resolve().parents[1] / "results/v36/tables"


def test_project_stock_and_industry_account_reconcile_in_each_regime():
    annual = pd.read_csv(TABLES / "annual.csv")
    projects = pd.read_csv(TABLES / "projects.csv")
    levels = pd.read_csv(TABLES / "levels.csv").query("scenario == 'central'").set_index("policy")
    for policy, panel in annual.groupby("policy"):
        panel = panel.sort_values("year")
        plants = projects[projects.policy == policy]
        np.testing.assert_allclose(np.diff(np.r_[7., panel.alive_projects]),
                                   panel.entries - panel.closed - panel.retired, atol=1e-8)
        np.testing.assert_allclose(panel.market_t + panel.contract_t, panel.total_t, atol=1e-6)
        np.testing.assert_allclose(panel.total_t.sum(), levels.loc[policy, "total_t"], rtol=1e-8)
        np.testing.assert_allclose(plants.capacity_mty_years.sum(), panel.capacity_mty.sum(), rtol=1e-8)
        np.testing.assert_allclose(plants.entry_probability.sum(), panel.entries.sum(), atol=1e-8)


def test_last_figure_daily_account_matches_same_named_project_and_path():
    ledger = pd.read_csv(TABLES / "daily_ledger.csv")
    summary = pd.read_csv(TABLES / "daily_ledger_summary.csv").iloc[0]
    trace = pd.read_csv(TABLES / "trace.csv")
    row = trace[(trace.validation_path == summary.validation_path) &
                (trace.policy == summary.policy) & (trace.year == summary.year) &
                (trace.project_id == summary.project_id)].iloc[0]
    assert len(ledger) == summary.calendar_days
    np.testing.assert_allclose(ledger.ordinary_cash_yuan.sum(), row.ordinary_cash_yuan, rtol=1e-8)
    assert (ledger.ordinary_cash_yuan < 0).sum() == summary.negative_cash_days
