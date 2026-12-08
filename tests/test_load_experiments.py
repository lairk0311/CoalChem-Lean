"""Contracts are evaluated against the same no-call and no-contract counterfactuals."""
import numpy as np
import pandas as pd
import pytest

from src.simulation.load_experiments import BUDGET, POLICIES, run_load_experiments


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    directory = tmp_path_factory.mktemp("load35")
    return run_load_experiments(directory, n_paths=3, years=5, holdout_paths=2)


def test_budget_and_physical_decomposition(tables):
    summary = tables["policy_summary"]
    assert len(summary) == 16
    assert set(summary.policy) == set(POLICIES)
    ids = ["window_days", "demand_t"]
    assert summary.groupby(ids).market_only_t.nunique().eq(1).all()
    assert summary.groupby(ids).ordinary_diesel_t.nunique().eq(1).all()
    assert summary.loc[summary.policy == "S0", "expected_spend_yuan"].eq(0).all()
    np.testing.assert_allclose(summary.loc[summary.policy != "S0", "expected_spend_yuan"], BUDGET,
                               rtol=0, atol=.01)
    np.testing.assert_allclose(summary.market_only_t + summary.contract_extra_t, summary.total_delivery_t)
    np.testing.assert_allclose(summary.shortage_t + summary.total_delivery_t, summary.demand_t)
    baseline = summary.query("policy == 'S0'").set_index(ids).total_delivery_t
    expected_difference = summary.total_delivery_t.to_numpy() - baseline.reindex(
        pd.MultiIndex.from_frame(summary[ids])).to_numpy()
    np.testing.assert_allclose(summary.policy_extra_vs_s0_t, expected_difference, atol=1e-8)


def test_tables_reconcile_to_annual_and_project_values(tables):
    keys = ["window_days", "demand_t", "policy"]
    summary = tables["policy_summary"].set_index(keys).sort_index()
    trajectories = tables["trajectories"].groupby(keys).mean().sort_index()
    projects = tables["project_summary"].groupby(keys).sum(numeric_only=True).sort_index()
    for col in ("market_only_t", "contract_extra_t", "total_delivery_t", "certified_tpd", "policy_extra_vs_s0_t"):
        np.testing.assert_allclose(trajectories[col], summary[col], atol=1e-8)
        np.testing.assert_allclose(projects[col], summary[col], atol=1e-8)
    assert len(tables["holdout"]) == len(summary)
    holdout = tables["holdout"].set_index(keys)
    fees = ["capacity_rate_yuan_per_tpd_year", "output_rate_yuan_per_t"]
    np.testing.assert_allclose(holdout.loc[summary.index, fees], summary[fees])
    paired = tables["holdout_paired_effects"]
    assert len(paired) == 72 and paired.n_price_paths.eq(2).all()
    for row in paired.itertuples():
        values = holdout.loc[(row.window_days, row.demand_t), row.metric]
        assert row.paired_mean == pytest.approx(values[row.policy] - values[row.reference], abs=1e-8)
        assert row.conditional_ci_95_lower <= row.paired_mean <= row.conditional_ci_95_upper
    assert set(tables["sensitivity"].assumption) == {
        "price_responsive", "largest_initially_signed", "fixed_normal_load", "faster_voluntary_response",
        "shaanxi_reference_load_70pct", "largest_unavailable"}
    variants = tables["sensitivity"].set_index(["assumption", "policy"])
    healthy = variants.loc["price_responsive"]
    outage = variants.loc["largest_unavailable"]
    np.testing.assert_allclose(healthy.certified_tpd, outage.certified_tpd)
    np.testing.assert_allclose(healthy.contracted_projects, outage.contracted_projects)
    assert (outage.total_delivery_t <= healthy.total_delivery_t + 1e-8).all()
    lag = tables["response_lag"]
    assert len(lag) == 32
    assert lag.query("window_days == 7 and market_extra_days == 4").market_only_t.eq(0).all()
    assert lag.query("window_days == 7 and market_extra_days == 2").market_only_t.gt(0).all()
    assert set(tables["load_paths"].price_seed) == {34001, 34002, 34003}
    assert tables["load_paths"].normal_load.between(0, 1).all()
