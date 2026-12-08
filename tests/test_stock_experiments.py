import numpy as np
import pandas as pd
import pytest

from src.model.stock_flow import StockFlowConfig
from src.simulation.stock_experiments import (
    _design_runs, delivery_decomposition, paired_statistics, run_historical_replay,
)
from src.simulation.stock_prices import make_prices


def test_policy_differences_are_paired_by_seed_and_include_s1_vs_s2():
    # The large common price shock is eliminated in the paired standard error.
    frame = pd.DataFrame([("test", seed, policy, common + shift)
                          for seed, common in [(1, 10.), (2, 85.), (3, -200.)]
                          for policy, shift in [("S0", 0.), ("S1", 6.), ("S2", 2.)]],
                         columns=["scenario", "seed", "policy", "volume"])
    comparison = paired_statistics(frame.sample(frac=1, random_state=1), ["volume"],
                                   reference_policy="S2", compare_policies=("S1",))
    assert comparison.loc[0, ["paired_mean", "mc_se", "mc_ci95_low", "mc_ci95_high"]].tolist() == [4., 0., 4., 4.]
    with pytest.raises(ValueError, match="matched reference"):
        paired_statistics(frame.drop(frame.index[-1]), ["volume"], "S2", ("S1",))


def test_saved_delivery_attribution_allows_reverse_exits_and_joint_survivors():
    cols = ["year", "project_id", "state", "realized_delivery_t", "conditional_delivery_t"]
    s0 = pd.DataFrame([(0, "A", "X", 0., 0.), (0, "B", "M", 10., 10.), (0, "C", "M", 12., 12.),
                       (1, "A", "X", 0., 0.), (1, "B", "M", 0., 10.), (1, "C", "N", 0., 0.)], columns=cols)
    s1 = pd.DataFrame([(0, "A", "M", 8., 8.), (0, "B", "X", 0., 0.), (0, "C", "M", 16., 16.),
                       (1, "A", "N", 0., 0.), (1, "B", "X", 0., 0.), (1, "C", "M", 0., 15.)], columns=cols)
    d = delivery_decomposition(s1, s0, 85.)
    assert (d["end_saved_lines_vs_S0"], d["end_lost_lines_vs_S0"]) == (1, 1)
    assert d["end_saved_contracted_reliable_tpd_vs_S0"] == 0.  # A survives but is unsigned at end.
    assert (d["saved_project_years_vs_S0"], d["lost_project_years_vs_S0"]) == (2, 2)
    assert (d["realized_t_from_saved_lines"], d["realized_t_lost_with_exited_lines"],
            d["realized_t_change_on_shared_lines"]) == (8., 10., 4.)
    assert (d["conditional_t_from_saved_lines"], d["conditional_t_lost_with_exited_lines"],
            d["conditional_t_change_on_shared_lines"]) == (8., 20., 19.)


def test_identical_prices_and_calls_in_matched_payment_sensitivity():
    def study(support):
        reps, paths = _design_runs("test", "stochastic", support, 2, 8, None, StockFlowConfig())
        return pd.DataFrame(reps), pd.concat(paths, ignore_index=True)
    base, base_year = study(1_275_000.)
    low, low_year = study(800_000.)
    fields = ["policy","year","oil_index","coal_index","called","commissioned"]
    pd.testing.assert_frame_equal(base_year[fields], low_year[fields])
    pd.testing.assert_frame_equal(base[base.policy.eq("S0")], low[low.policy.eq("S0")])
    assert (base.total_commissionings == 2).all()
    assert np.allclose(base.end_active_projects + base.total_permanent_exits, 10.)
    for (_, g) in base.groupby("seed"):
        ref = g.set_index("policy").loc["S0"]
        assert np.allclose(g.surviving_project_years - ref.surviving_project_years,
                           g.saved_project_years_vs_S0 - g.lost_project_years_vs_S0)
        assert np.allclose(g.total_realized_delivery_t - ref.total_realized_delivery_t,
                           g.realized_t_from_saved_lines - g.realized_t_lost_with_exited_lines +
                           g.realized_t_change_on_shared_lines)


def test_optional_replay_exports_aggregates_without_source_prices(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("replay")
    prices = make_prices("reference", 3, 8)
    tables = run_historical_replay(prices, tmp_path, n_paths=2)
    assert set(tables) == {"policy_summary.csv", "paired_effects.csv"}
    assert set(tables["policy_summary.csv"].policy) == {"S0","S1","S2","S12"}
    for name, frame in tables.items():
        assert (tmp_path / name).exists()
        assert {"coal_index", "oil_index", "price", "calendar_year", "project_id"}.isdisjoint(frame.columns)
        contemporaneous = pd.read_csv(tmp_path / name).drop(columns="scenario")
        lagged = pd.read_csv(tmp_path / "lagged_information" / name).drop(columns="scenario")
        # Constant reference prices make both price-information choices identical.
        pd.testing.assert_frame_equal(contemporaneous, lagged)


def test_lagged_first_year_decisions_use_reference_even_if_actual_oil_crashes(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("lag")
    prices = make_prices("reference", 1, 0)
    prices.loc[0, "oil_index"] = 0.2
    run_historical_replay(prices, tmp_path, n_paths=4)
    current = pd.read_csv(tmp_path / "policy_summary.csv").set_index("policy")
    lagged = pd.read_csv(tmp_path / "lagged_information" / "policy_summary.csv").set_index("policy")
    assert lagged.at["S0", "end_active_projects"] > current.at["S0", "end_active_projects"]
    # The realized price makes ordinary production unprofitable for every surviving line.
    assert (lagged.idle_project_years == lagged.surviving_project_years).all()
