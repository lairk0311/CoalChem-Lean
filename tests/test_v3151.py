"""End-to-end checks of the V3.15.1 four-policy reproduction."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import run_v3151 as model


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("v3151")
    model.main(out)
    return {p.stem: pd.read_csv(p) for p in out.glob("*.csv")}


def test_baseline_and_stationarity(tables):
    b = tables["baseline"].set_index("regime")
    assert list(b.index) == ["S0", "S1", "S2", "S12"]
    assert b.welfare_yuan.idxmax() == "S1"
    np.testing.assert_allclose(b.share, (6 * b.regular_share + b.crisis_share) / 7)
    np.testing.assert_allclose(b.maintenance_yuan, 11_200_000 * b.share)
    np.testing.assert_allclose(b.welfare_yuan,
                               2700 * b.q_crisis_t / 7 - 11_340_000 * b.share - 0.2 * b.fiscal_yuan)
    d = tables["diagnostics"].set_index("regime")
    assert d.index.equals(b.index)
    assert (d.states == 512).all()
    assert (d.drop(columns="states").to_numpy() < 1e-10).all()


@pytest.mark.parametrize("cost,tax", [(3700, 1320), (4700, 794.3)])
def test_s0_matches_exact_marginals(cost, tax):
    case = model.Case(cost=cost, tax=tax, steps=14, pc=1 / 30)
    k = model.COHORT.capacity_t_year
    f = model.COHORT.maintenance_cost_yuan
    x = expit(-case.beta * f)
    margin = model.prices(cost, tax).p_net_mean - cost - tax
    y = expit(case.beta * ((1 - case.eta) * k * margin - f))
    q = 6 / (case.steps + 6 * (1 + case.pc))
    got = model.solve("S0", case)
    assert got["share"] == pytest.approx(k @ (x + case.pc * y) / ((1 + case.pc) * k.sum()))
    assert got["crisis_share"] == pytest.approx(k @ (y + q * (x - y)) / k.sum())


def test_same_tax_grid_vs_archived_experiment(tables):
    old = pd.read_csv(model.ROOT / "results/v3141_basket/tables/e4_policy_boundary.csv")
    grid = tables["same_tax_grid"].set_index(["cost", "tax"])
    assert len(grid) == 15
    for row in old.itertuples():
        result = grid.loc[row.c_e, row.t_e]
        assert result.winner == row.k_star
        assert result[row.regime + "_yuan"] == pytest.approx(row.welfare_corrected_yuan, rel=1e-9)


def test_welfare_crossing_is_distinct_from_delivery_margin(tables):
    roots = tables["same_tax_crossings"].set_index("cost")
    for cost, tax in ((4200, 1292.003081), (4700, 792.090645)):
        row = roots.loc[cost]
        assert row.equal_welfare_tax == pytest.approx(tax, abs=1e-6)
        assert row.equal_welfare_tax < row.margin_zero_tax
        assert row.S1_yuan == pytest.approx(row.S12_yuan, abs=0.01)
        assert row.S1_yuan > max(row.S0_yuan, row.S2_yuan)
        assert row.gap_minus_1_yuan > 0 > row.gap_plus_1_yuan


def test_entry_and_sensitivity(tables):
    entry = tables["entry_rules"].set_index(["cost", "entry", "regime"]).welfare_yuan
    for rule, gain in (("current", 70_479_911.01), ("post", 66_834_850.50)):
        base = entry.loc[3700, rule]
        assert base.S1 - base.S0 == pytest.approx(gain, abs=0.1)
        assert entry.loc[4700, rule].idxmax() == "S12"
    ratios = tables["sensitivity"].query("pc < 0.04").iloc[0]
    assert ratios.net_ratio < 1 < ratios.gross_ratio
    thresholds = tables["thresholds"].set_index("check").value
    assert thresholds.eta_zero_net == pytest.approx(0.927292415)
    assert thresholds.nu_zero_net == pytest.approx(4080.74144)
    assert thresholds.pc_zero_net < thresholds.pc_gross_ratio_one < thresholds.pc_net_ratio_one
