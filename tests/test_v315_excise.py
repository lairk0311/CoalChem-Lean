"""Excise counterfactuals against the full chain and archived V3.14.1 tables."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_v315
from src.simulation.v315_excise import (
    CREDIT, KT, REF, REGIMES, S5, Scenario, chain, relief,
)


@pytest.mark.parametrize("tax", [-0.01, REF + 0.01])
def test_infeasible_excise(tax):
    with pytest.raises(ValueError):
        relief(Scenario(), tax)
    with pytest.raises(ValueError):
        chain(Scenario(), S5, tax)


@pytest.mark.parametrize("sc,tax,regime", [
    (Scenario(), 0, S5),
    (Scenario(cost=4700), 794.26, S5),
    (Scenario(eta=0.45, steps=14, pc=1/30), 1318.25, CREDIT),
    (Scenario(cost=4700, steps=25), 953, CREDIT),
])
def test_marginal_solution_matches_512_states(sc, tax, regime):
    exact = chain(sc, regime, tax)
    result = relief(sc, tax, targeted=regime == CREDIT)
    for key in ("regular_share", "share", "crisis_share", "fiscal", "welfare"):
        assert getattr(result, key) == pytest.approx(getattr(exact, key), rel=1e-9)


def test_tax_base_and_real_costs():
    sc = Scenario()
    uniform = relief(sc, REF - 1.75)
    credit = relief(sc, REF - 1.75, targeted=True)
    assert uniform.share == pytest.approx(chain(sc, REGIMES["S0"]).share)
    assert uniform.share < chain(sc, REGIMES["S1"]).share < credit.share
    assert uniform.fiscal == pytest.approx(1.75 * (6 * KT + uniform.q_crisis) / 7)
    assert credit.tax_loss == pytest.approx(1.75 * KT * credit.share)
    assert credit.fiscal == pytest.approx(credit.tax_loss + 300_000)
    # Tax relief changes incentives but never reduces maintenance resource costs.
    for out in (credit, uniform):
        assert out.welfare == pytest.approx(
            2700 * out.q_crisis / 7 - 11_340_000 * out.share - 0.2 * out.fiscal
        )


def test_output_subsidy_equivalence_is_behavioral_only():
    sc = Scenario(cost=4700)
    s2 = chain(sc, REGIMES["S2"])
    cut = 300 / (1 - sc.eta)
    s5 = relief(sc, REF - cut)
    assert s5.share == pytest.approx(s2.share)
    assert s5.crisis_share == pytest.approx(s2.crisis_share)
    saving = cut * KT * (1 - sc.pi * (1 - sc.eta)) - 200_000
    assert s2.welfare - s5.welfare == pytest.approx(0.2 * saving)


def test_grid_reproduces_v3141(tmp_path, monkeypatch):
    monkeypatch.setattr(run_v315, "OUT", tmp_path)
    run_v315.baseline_and_grid()
    archive = Path(__file__).resolve().parents[1] / "results/v3141_basket/tables"
    old = pd.read_csv(archive / "e4_policy_boundary.csv").set_index(["c_e", "t_e", "regime"])
    new = pd.read_csv(tmp_path / "same_tax_grid.csv").set_index(["cost", "tax", "regime"])
    assert len(new) == len(old) == 60
    new = new.reindex(old.index)
    np.testing.assert_array_equal(new.best_same_tax, old.k_star)
    np.testing.assert_allclose(new.welfare, old.welfare_corrected_yuan, rtol=1e-9)
    np.testing.assert_allclose(new.share, old.mean_capacity_share, rtol=1e-9)
    np.testing.assert_allclose(new.fiscal - new.tax_loss, old.fiscal_outlay_yuan, atol=0.01)


def test_policy_crossings_at_fixed_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(run_v315, "OUT", tmp_path)
    run_v315.policy_comparisons()
    df = pd.read_csv(tmp_path / "equivalences.csv")
    base = df.query("design == 'S5' and cost == 3700").set_index("match")
    assert set(base.index) == {"benchmark", "peak", "fiscal"}
    assert base.loc["benchmark", "regime"] == "S1"
    assert base.loc["peak", "tax"] == REF
    assert base.loc["fiscal", "tax"] == pytest.approx(1318.654575, abs=1e-6)
    assert base.loc["fiscal", "welfare"] < base.loc["peak", "welfare"]
    assert base.loc["peak", "welfare"] < base.loc["benchmark", "welfare"]
    for design, cost, social, roots in [
        ("S5", 4700, 3700, [794.261828, 218.733188]),
        ("S5", 4700, 4700, [793.473270, 622.800229]),
        ("signed", 3700, 3700, [1318.257519, 1299.323642]),
    ]:
        case = df.query("design == @design and cost == @cost and social_cost == @social")
        benchmark = case[case.match == "benchmark"].iloc[0]
        matches = case[case.match == "welfare"]
        assert benchmark.tax == REF
        np.testing.assert_allclose(matches.tax, roots, atol=1e-6, rtol=0)
        np.testing.assert_allclose(matches.welfare, benchmark.welfare, rtol=1e-9)
        if design == "S5":
            assert "share" not in set(case.match)
        else:
            assert case[case.match == "share"].tax.item() == pytest.approx(1318.258470, abs=1e-6)
            cents = case[case.match == "cent_check"].set_index("tax")
            for key in ("share", "welfare"):
                assert cents.loc[1318.26, key] < benchmark[key] < cents.loc[1318.25, key]


def test_reclassification_uses_monthly_net_series():
    from src.simulation.v315_excise import prices

    est = prices(3700, REF)
    for tax in (0, 500, REF):
        np.testing.assert_array_equal(est.state_at(tax), prices(3700, tax).monthly.state)


def test_actual_entry_counts_project_once():
    from src.simulation.v315_excise import COHORT, PostEntry

    reg = PostEntry(**vars(REGIMES["S1"]))
    assert reg.capacity_fee(COHORT, 0, 2) == reg.capacity_fee(COHORT, 0, 3)
    assert reg.capacity_fee(COHORT, 0, 1) == reg.capacity_budget_yuan
    assert chain(Scenario(), reg).share == pytest.approx(0.73587382)
