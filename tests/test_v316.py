"""V3.16 numerical and accounting invariants, independent of plot rendering."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import run_v316 as r
import run_v3151 as old
from src.simulation.v316 import (
    ADMIN,
    CAPS,
    CEILING,
    ETA_BY_PROJECT,
    Case,
    Offer,
    data,
    fixed,
    geometry,
    marginals,
    match,
    matched,
    metrics,
    no_fee_marginals,
    phase_marginals,
    price_step,
    stationary,
    transition,
)
from src.simulation.v316_envelope import best
from src.simulation.v316_envelope import menu as contract_menu
from src.simulation.v316_grid import cases, labels, scenario, summarize, values
from src.simulation.v316_locked import MARGINS, margin_profiles


@pytest.mark.parametrize("entry", ["current", "post"])
def test_old_formula_is_special_case(entry):
    for cost, eta in ((3700, 0.3), (4700, 0.3), (4200, 0.8)):
        c = replace(r.LEGACY, cost=cost, eta=eta, entry=entry)
        for o in fixed():
            m = metrics(c, o)
            z = old.solve(o.policy, old.Case(cost=cost, eta=eta, entry=entry))
            assert m["regular"] == pytest.approx(z["regular_share"], abs=2e-11)
            assert m["crisis"] == pytest.approx(z["crisis_share"], abs=2e-11)
            assert m["welfare_yuan"] == pytest.approx(z["welfare_yuan"], abs=0.02)


@pytest.mark.parametrize(
    "c",
    [
        Case(),
        r.LEGACY,
        Case(steps=14, days=30, p=1 / 60),
        Case(eta=ETA_BY_PROJECT, opportunity=0.25, cost=4200),
    ],
)
def test_phase_projection_and_exact_no_fee_marginals(c):
    t = price_step(c, full=True)
    assert t.min() >= 0
    np.testing.assert_allclose(t.sum(1), 1)
    assert t[-1, -1] == pytest.approx(1 - 365 / (c.steps * c.days))
    assert c.pi_c == pytest.approx(c.p * c.days / (365 + c.p * c.days))
    for o in matched(c):
        p = transition(c, o, full=True)
        pi = stationary(c, o, full=True)
        assert p.shape == (512, 512)
        assert p.min() >= -1e-13
        np.testing.assert_allclose(pi @ p, pi, atol=1e-12)
        a = pi.reshape(4, -1)
        np.testing.assert_allclose(np.r_[a[:3].sum(0), a[3]], stationary(c, o), atol=1e-12)
        if o.capacity == 0:
            np.testing.assert_allclose(phase_marginals(c, pi), no_fee_marginals(c, o.subsidy), atol=1e-10)


def test_entry_rule_and_one_redraw_from_hand():
    """Project 0 and 1 differ in size; when 1 alone signed, 0 must count itself."""
    c = Case(caps=(4e6, 1e6), days=90, steps=50)
    k = np.asarray(c.caps)
    b = 3.2e6
    o = Offer("S1", b)
    p = transition(c, o).toarray()
    # From R mask 2 -> R mask 3. At full membership B equals total upkeep.
    assert p[2, 3] == pytest.approx((1 - c.p / c.steps) * 0.5 / 2)
    earlier = transition(replace(c, entry="current"), o).toarray()
    assert earlier[2, 3] > p[2, 3]
    # New crisis price is applied before revision.
    inc = (1 - c.eta) * k[0] * c.margin
    assert p[2, 7] == pytest.approx(c.p / c.steps * expit(c.beta * inc) / 2)
    a, _, _, post, _ = geometry(c.caps)
    np.testing.assert_allclose((post * a).sum(1), [0, 1, 1, 1])
    assert post.max() <= 1


@pytest.mark.parametrize(
    "c",
    [
        Case(),
        Case(cost=4200),
        Case(cost=4700),
        Case(p=1 / 60, days=30, cost=4700, price=5000, f0=8e6, steps=14, eta=ETA_BY_PROJECT),
    ],
)
def test_matching_uses_endogenous_deliveries(c):
    rows = list(r.compare(c, matched(c)))
    assert rows[0]["fiscal_yuan"] == 0
    for row in rows[1:]:
        assert row["fiscal_yuan"] == pytest.approx(CEILING, abs=0.01)
        assert row["delivery_yuan"] == pytest.approx(c.pi_c * row["subsidy"] * row["signed_c_t"])
    assert rows[-1]["capacity_yuan"] == pytest.approx(rows[-1]["delivery_yuan"], abs=0.01)
    assert rows[2]["delivery_yuan"] == pytest.approx(CEILING - ADMIN["S2"], abs=0.01)
    assert rows[2]["subsidy"] > (CEILING - ADMIN["S2"]) / (c.pi_c * sum(c.caps))


def test_paid_empty_set_and_hard_annual_cap_are_distinct():
    for o in matched(Case(), paid=True)[1:]:
        m = metrics(Case(), o, paid=True)
        assert m["fiscal_yuan"] == pytest.approx(CEILING, abs=0.01)
        if o.capacity:
            assert m["capacity_yuan"] < o.capacity
        if o.policy == "S12":
            assert m["capacity_yuan"] == pytest.approx(m["delivery_yuan"], abs=0.01)
    for o in matched(Case(), hard=True)[1:]:
        m = metrics(Case(), o)
        assert m["max_outlay_yuan"] == pytest.approx(CEILING, abs=0.01)
        assert m["fiscal_yuan"] <= CEILING + 0.01
    assert match(Case(), "S2", hard=True).subsidy == pytest.approx(11.3e6 / 8.59e6)


def test_annual_accounting_and_carryover():
    c = Case()
    a, b, e, d = list(r.compare(c, matched(c)))
    assert c.pi_c == pytest.approx(3 / 368)
    for x in (a, b, e, d):
        assert x["q_c_t"] == pytest.approx((0.6 + 0.4 * x["crisis"]) * sum(CAPS))
        assert x["welfare_yuan"] == pytest.approx(
            2700 * x["q_c_t"] * 3 / 368 - 11.34e6 * x["share"] - 0.2 * x["fiscal_yuan"], abs=0.001
        )
    assert (b["crisis"] - a["crisis"]) / (b["regular"] - a["regular"]) == pytest.approx(73 / 325)
    assert b["gain_yuan"] == pytest.approx(986324.193, abs=0.01)
    assert e["gain_yuan"] == pytest.approx(-2300000, abs=0.01)
    assert d["gain_yuan"] == pytest.approx(-789662.621, abs=0.01)
    gross = b["benefit_yuan"] - e["benefit_yuan"]
    delta = (b["share"] - e["share"]) * 11.34e6
    assert b["welfare_yuan"] - e["welfare_yuan"] == pytest.approx(gross - delta, abs=0.01)


def test_risk_heterogeneity_and_price_ranking():
    assert r.gain(Case(p=1 / 60)) < 0
    assert r.gain(Case(eta=ETA_BY_PROJECT)) < 0
    assert r.gain(Case(eta=float(np.average(ETA_BY_PROJECT, weights=CAPS)))) > 0
    for cost, winner in [(3700, "S1"), (4200, "S12"), (4700, "S2")]:
        c = Case(cost=cost)
        assert max(matched(c), key=lambda o: metrics(c, o)["welfare_yuan"]).policy == winner
    for h in r.threshold_rows():
        assert abs(h["residual_yuan"]) < 0.01
        assert h["below_yuan"] * h["above_yuan"] < 0


def test_series_and_shapley_reconciliation():
    x = data()
    assert (len(x), x.basket_net_yuan_per_t.count(), x.naphtha_reconstructed.sum()) == (3116, 3113, 1990)
    assert x.basket_net_yuan_per_t.mean() == pytest.approx(r.PRICE, abs=1e-9)
    s = pd.DataFrame(r.accounting_bridge())
    assert s.shapley_yuan.sum() == pytest.approx(r.gain(r.BASE) - r.gain(r.LEGACY), abs=0.001)


def test_archive_reprices_all_scenarios(tmp_path):
    df = pd.read_csv(r.OUT / "grid.csv.gz")
    assert len(df) == len(list(cases())) == 38400
    assert df.iloc[:, :7].duplicated().sum() == 0
    for k in ("S1", "S2", "S12"):
        assert abs(df[k + "_fiscal"] - CEILING).max() < 0.01
    assert (df.S2_lim_fiscal <= CEILING + 0.01).all()
    assert (df.S12_lim_fiscal <= CEILING + 0.01).all()
    summarize(df, tmp_path)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "grid_counts.csv"), pd.read_csv(r.OUT / "grid_counts.csv")
    )
    # Independently solve a high-friction corner; check all 3x3 revaluations.
    args = (60, 30, 14, "project", 8000000, 4700, 5000)
    row = pd.DataFrame([scenario(args)])
    for v, f in product((5000, 6500, 8000), (0.1, 0.2, 0.3)):
        c = Case(
            steps=14,
            days=30,
            eta=ETA_BY_PROJECT,
            f0=8e6,
            cost=4700,
            price=5000,
            p=1 / 60,
            value=v,
            funding=f,
        )
        expected = [metrics(c, o)["welfare_yuan"] for o in matched(c)]
        np.testing.assert_allclose(values(row, "equal", v, f)[0], expected, atol=0.01)
    assert labels(np.array([[0.0, 1e-5, -2.0, -1.0]]))[0] == "tie"


def test_contract_menu_and_hindsight_guard():
    results = best(Case(p=1 / 60), 5, 50)
    assert all(x["fiscal_yuan"] <= CEILING + 0.01 and x["best"] == "S0" for x in results)
    menu = pd.read_csv(r.OUT / "locked_menu.csv")
    assert menu.max_spend_yuan.max() <= CEILING + 0.01
    dense = pd.read_csv(r.OUT / "margin_menu.csv")
    assert dense.query("grid=='step1'").selected.sum() == 1
    # Check the efficient shift trick against direct solutions.
    o = Offer("S2", subsidy=140)
    _, _, profile = margin_profiles([o])[0]
    for m in (-1020, -510, -400, -1, 30, 480, 1480):
        c = Case(price=5020 + m)
        assert profile[m - MARGINS[0]] == pytest.approx(metrics(c, o)["welfare_yuan"], abs=0.01)


def test_infeasible_inputs():
    with pytest.raises(ValueError):
        Case(steps=10, days=30)
    with pytest.raises(ValueError):
        Case(eta=(0.1, 0.2))
    with pytest.raises(ValueError):
        match(Case(tax=1000), "S2")
    with pytest.raises(ValueError):
        Offer("S2", capacity=100)


def test_small_cash_rates_and_strict_annual_limits():
    c = Case(cost=4200)
    rows = list(contract_menu(c, parts=5, stride=10, hard=True))
    assert len([x for x in rows if x["policy"] == "S2"]) == 5
    assert len([x for x in rows if x["policy"] == "S12"]) == 20
    assert all(x["max_outlay_yuan"] <= CEILING + 0.01 for x in rows)
    assert min(x["subsidy"] for x in rows if x["policy"] == "S2") < 0.3


def test_independent_clock_and_expected_spell_scaling():
    for c in (
        Case(independent_clocks=True, crisis_scale=90 / 365, cost=4200),
        Case(independent_clocks=True, opportunity=0.75, steps=14, days=30, eta=ETA_BY_PROJECT),
    ):
        for o in matched(c):
            p = transition(c, o, full=True)
            assert p.min() >= -1e-13
            np.testing.assert_allclose(np.asarray(p.sum(axis=1)), 1, atol=1e-13)
            # No joint transition (regular mask 0 to crisis mask 1).
            assert p[0, 385] == 0.0
            pi = stationary(c, o, full=True)
            reduced = stationary(c, o)
            f = pi.reshape(4, -1)
            np.testing.assert_allclose(np.r_[f[:3].sum(0), f[3]], reduced, atol=1e-10)
            np.testing.assert_allclose(phase_marginals(c, pi), marginals(c, o), atol=1e-10)
            assert metrics(c, o)["fiscal_yuan"] == pytest.approx(CEILING if o.policy != "S0" else 0.0)


def test_reported_scales_and_opportunity_cost():
    results = pd.DataFrame(r.paired())
    base = results[(results.period == "2024") & (results.policy == "S1")]
    assert base[base["mode"] == "reported_scale"].iloc[0].cost == pytest.approx(561808.64 / 133.99)
    approx = base[base["mode"] == "nearest_grid"]
    assert (approx.price == 6200).all() and (approx.cost == 4200).all()
    assert approx.best.tolist() == ["S1", "S1", "S0"]
    # Pairing alone has no effect on the positive-margin saturation plateau.
    assert approx.gain_yuan.iloc[0] == pytest.approx(r.gain(r.BASE), abs=0.01)
    assert approx.gain_yuan.iloc[2] == pytest.approx(
        approx.gain_yuan.iloc[0] - 500 * approx.extra_expected_t.iloc[0], abs=0.01
    )


def test_extended_frontier_and_regret_consistency():
    frontier = pd.read_csv(r.OUT / "frontier.csv")
    assert frontier.n_valid.tolist() == [4778, 4778, 4878, 4878]
    assert (frontier.max_spend_yuan <= CEILING + 0.01).all()
    assert frontier.policy.tolist() == ["S1", "S2", "S1", "S2"]
    traces = pd.read_csv(r.OUT / "margin_regret.csv")
    assert np.array_equal(traces.margin, MARGINS)
    for k in ["step1", "step5", "pairs"]:
        np.testing.assert_allclose(
            traces[k + "_gain_yuan"] + traces[k + "_regret_yuan"], traces.best_gain_yuan, atol=0.01
        )
    assert traces.step1_regret_yuan.max() < traces.pairs_regret_yuan.max() / 10
    # Independently solve a mixed contract on both sides of its loss peak.
    dense = pd.read_csv(r.OUT / "margin_menu.csv")
    o = dense[dense.selected & (dense.grid == "pairs")].iloc[0]
    for m in (-500, -425, -250):
        c = Case(price=5020 + m)
        got = list(r.compare(c, (Offer(o.policy, o.cap_yuan, o.subsidy),)))[0]
        idx = m - MARGINS[0]
        assert traces.pairs_gain_yuan.iloc[idx] == pytest.approx(got["gain_yuan"], abs=0.01)


def test_scale_normalization_and_supply_ceilings():
    from src.simulation.v316_service import free_rate_limit

    for gamma in (0.0, 0.5, 1.0):
        c = Case(normalize_size=gamma)
        for o in (Offer("S0"), Offer("S2", subsidy=0.5)):
            np.testing.assert_allclose(
                phase_marginals(c, stationary(c, o)), no_fee_marginals(c, o.subsidy), atol=1e-11
            )
        if gamma == 1.0:
            regular, crisis = no_fee_marginals(c, 0)
            assert np.ptp(regular) < 1e-11 and np.ptp(crisis) < 1e-11
        limit = free_rate_limit(c)
        high = metrics(c, Offer("S2", subsidy=20_000))
        assert high["q_c_t"] / sum(c.caps) == pytest.approx(limit, abs=1e-11)
    assert 0.92084 < free_rate_limit(Case()) < 0.92085
    assert free_rate_limit(Case(cost=4700)) == pytest.approx(free_rate_limit(Case()))
    assert 0 < r.gain(Case(normalize_size=1.0)) < r.gain(Case())


def test_service_target_comparison_and_infeasible_cells():
    from src.simulation.v316_service import free_rate_limit

    sc = {
        "reference": Case(),
        "cost4200": Case(cost=4200),
        "cost4700": Case(cost=4700),
        "heterogeneous": Case(eta=ETA_BY_PROJECT),
        "paired2024": Case(cost=4200, price=6200),
    }
    service = pd.read_csv(r.OUT / "service.csv")
    assert len(service) == 160
    assert service[~service.feasible].fiscal_yuan.isna().all()
    for row in service[service.feasible].itertuples():
        c = sc[row.case]
        m = metrics(c, Offer(row.policy, row.cap_yuan, row.subsidy))
        assert m["fiscal_yuan"] == pytest.approx(row.fiscal_yuan, abs=0.01)
        assert m["q_c_t"] / sum(c.caps) >= row.target - 1e-9
        assert row.fiscal_yuan <= row.grid_fiscal_yuan + 0.01
        if row.policy == "S2":
            assert row.coverage <= free_rate_limit(c) + 1e-10
    assert service.groupby(["case", "target"]).best.nunique().max() == 1
    for (_, _, _), g in service.groupby(["case", "cap_step", "target"]):
        assert g.loc[g.fiscal_yuan.idxmin(), "policy"] == g.best.iloc[0]
    q = service.query("target==.95 and cap_step==100000 and best==policy").set_index("case")
    assert q.loc["reference", "fiscal_yuan"] == pytest.approx(6_992_797, abs=1)
    assert q.loc["cost4200", "fiscal_yuan"] < CEILING < q.loc["cost4700", "fiscal_yuan"]


def test_neighborhood_and_global_grid_use_the_same_cost_account():
    from src.simulation.v316_envelope import scenarios

    rows = pd.read_csv(r.OUT / "budget_local.csv")
    assert (rows.first_best == rows.best).all()
    assert (rows.gain_yuan + 0.01 >= rows.first_gain_yuan).all()
    for row in rows.itertuples():
        c = scenarios()[row.case]
        m = metrics(c, Offer(row.policy, row.cap_yuan, row.subsidy))
        assert m["fiscal_yuan"] <= CEILING + 0.01
        assert row.gain_yuan == pytest.approx(
            m["welfare_yuan"] - metrics(c, Offer("S0"))["welfare_yuan"], abs=0.01
        )
    assert rows.query("case=='cost4200' and policy==best").fraction.item() == pytest.approx(0.8475)


def test_manuscript_outline_and_figures():
    import re
    from zipfile import ZipFile

    paper = r.ROOT / "paper"
    new = paper / "V3.16"
    old_dir = paper / "V3.15.1"
    tex = (new / "CoalChem_V316_RKX.tex").read_text(encoding="utf-8")
    before = (old_dir / "CoalChem_V3151_RKX.tex").read_text(encoding="utf-8")
    outline = r"\\(?:sub)*section\*?\{[^}]+\}"
    assert re.findall(outline, tex) == re.findall(outline, before)
    assert list(map(int, re.findall(r"\\tag\{(\d+)\}", tex))) == list(range(1, 19))
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    assert len(set(labels)) == len(labels)
    assert set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex)) <= set(labels)
    unchanged = "figures/fig13_0_framework.png"
    assert (new / unchanged).read_bytes() == (old_dir / unchanged).read_bytes()
    figures = set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", tex))
    assert figures == {f.name for f in (new / "figures").glob("*.png")}
    with ZipFile(new / "CoalChem_V316_Overleaf.zip") as z:
        expected = {"CoalChem_V316_RKX.tex"} | {"figures/" + name for name in figures}
        assert set(z.namelist()) == expected
        assert all(z.read(k) == (new / k).read_bytes() for k in expected)
    assert (new / "CoalChem_V316_RKX.pdf").read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize(
    "cmd, winner",
    [
        ("", "S1"),
        ("--price 6200 --cost 4200 --social 4200", "S0"),
        ("--cost 4200", "S12"),
        ("--cost 4700", "S2"),
        ("--cost 4700 --rule hard", "S1"),
        ("--cost 4700 --rule locked", "S1"),
        ("--eta project", "S0"),
        ("--wait-years 60", "S0"),
        ("--rule posted --rate 200", "S1"),
    ],
)
def test_single_scenario_cli(cmd, winner):
    from compare_v316 import calculate, parser

    args = parser().parse_args(cmd.split())
    _, rows = calculate(args)
    eligible = [row for row in rows if row["eligible"]]
    assert max(eligible, key=lambda row: row["gain_yuan"])["policy"] == winner
    if args.rule == "posted":
        assert not rows[-1]["eligible"]
    if args.rule == "hard":
        assert all(row["max_outlay_yuan"] <= CEILING + 0.01 for row in rows)


def test_cli_rejects_mixed_rules_and_invalid_times():
    from compare_v316 import calculate, parser

    for args in (["--rate", "100"], ["--days", "2"], ["--budget", "45"], ["--wait-years", "0"]):
        with pytest.raises(ValueError):
            calculate(parser().parse_args(args))
