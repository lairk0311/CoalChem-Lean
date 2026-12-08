from shutil import copyfile

import numpy as np
import pandas as pd

from src.simulation.capacity_experiments import ROOT, shared_panel
from src.simulation.load_long_horizon import run_long_horizon


def test_long_paths_continue_original_prices_and_call_years():
    original = shared_panel(24, 15)
    extended = shared_panel(24, 60)
    np.testing.assert_array_equal(extended.calls[:, :15], original.calls)
    np.testing.assert_array_equal(extended.margins[:, :15], original.margins)
    prefix = extended.prices.loc[extended.prices.year <= 15].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix, original.prices, check_exact=True)


def test_published_prefix_state_mass_and_extra_tonne_accounting(tmp_path):
    archive = ROOT / "results/v35/tables"
    copyfile(archive / "policy_summary.csv", tmp_path / "policy_summary.csv")
    tables = run_long_horizon(tmp_path, years=16)
    annual = tables["long_annual"]
    original = pd.read_csv(archive / "trajectories.csv").query("window_days == 30 and demand_t == 20000")
    matched = annual.merge(original, on=["year","policy"], validate="one_to_one", suffixes=("_long","_published"))
    assert len(matched) == 4 * 15
    for metric in ("contracted_projects", "total_delivery_t", "certified_tpd", "expected_spend_yuan"):
        np.testing.assert_allclose(matched[metric+"_long"], matched[metric+"_published"], rtol=2e-8, atol=1e-8)
    np.testing.assert_allclose(matched.conditional_extra_vs_s0_t, matched.policy_extra_vs_s0_t, rtol=2e-8, atol=1e-8)
    np.testing.assert_allclose(annual.expected_annual_extra_vs_s0_t, .12 * annual.conditional_extra_vs_s0_t)
    np.testing.assert_allclose(annual.cumulative_expected_extra_vs_s0_t,
                               annual.groupby("policy").expected_annual_extra_vs_s0_t.cumsum())
    example = tables["long_example_path"]
    probabilities = example[[f"prob_{k}_signed" for k in range(8)]].to_numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-12)
    np.testing.assert_allclose(probabilities @ np.arange(8), example.contracted_projects, atol=1e-12)
    assert (example.contracted_projects <= example.eligible_projects + 1e-10).all()
    assert np.allclose(example.loc[example.eligible_projects == 0, "prob_0_signed"], 1.)
    initial = tables["long_initial_conditions"]
    assert (initial.initial_eligible_projects == 5).all()
    for _, subset in initial.groupby("policy"):
        # Two starting laws at the same prices encounter the same transition kernels.
        assert max(np.diff(subset.mean_total_variation)) < 1e-12
        assert subset.max_total_variation.iloc[-1] < 1e-4
