import numpy as np
import pandas as pd

from src.model.industry_v36 import IndustryConfig
from src.simulation.industry_experiments import Panel, POLICIES, panel_outputs, plant_arrays, summarize_delta


def test_market_redistribution_and_surviving_capacity_reconcile():
    years = np.array([2027, 2028])
    projects = pd.DataFrame({"project_id": list("abcdefgh"), "commission_year": [2016]*7 + [2028],
                             "design_capacity_tpy": [100_000]*8})
    shape = (3, 2, 8)
    panel = Panel(years, {"realized_margin": np.zeros(shape[:2])},
                  np.ones(shape[:2], dtype=bool), np.zeros(shape))
    runs = {}
    for policy in POLICIES:
        r = {name: np.zeros(shape) for name in (
            "load", "market_t", "contract_t", "potential_market_t", "potential_contract_t",
            "certificate_tpd", "capacity_payment_yuan", "delivery_payment_yuan", "ordinary_cash_yuan",
            "fixed_cost_yuan", "adjustment_cost_yuan")}
        r.update({name: np.zeros(shape, dtype=bool) for name in
                  ("alive", "signed", "eligible", "commissioned", "closed", "declined_entry", "retired")})
        r["alive"][:, :, :7] = True
        r["commissioned"][:, 1, 7] = True
        r["alive"][:, 1, 7] = True
        if policy == "S0":
            r["closed"][:, 1, 0] = True
            r["alive"][:, 1, 0] = False
            r["market_t"][:, 1, 2] = 10.
        else:
            r["contract_t"][:, 1, 0] = 8.
            r["market_t"][:, 1, 2] = 5.
        runs[policy] = r
    annual, effects, firms, *_ = panel_outputs("central", projects, panel, runs,
                                               {p: (0., 0.) for p in POLICIES}, IndustryConfig())
    delta = pd.DataFrame(effects).query("policy == 'S1' and reference == 'S0'").set_index("metric")
    assert np.isclose(delta.loc["capacity_mty_years", "mean"], .1)
    assert delta.loc["total_t", "mean"] == 3.
    assert delta.loc["retained_only_t", "mean"] == 8.
    assert delta.loc["common_stock_t", "mean"] == -5.
    assert pd.DataFrame(firms).query("policy == 'S1'").extra_total_t_vs_s0.sum() == 3.
    assert pd.DataFrame(annual).query("policy == 'S0' and year == 2028").entries.item() == 1.


def test_precision_uses_number_of_independent_histories():
    row = summarize_delta({}, "tonnes", [0., 1., 2., 3.])
    assert row["n_paths"] == 4
    assert np.isclose(row["se"], np.std([0., 1., 2., 3.], ddof=1)/2)
    assert row["lo"] < row["mean"] < row["hi"]


def test_cold_entry_first_positive_output_is_counted_once_even_after_later_restart():
    projects = pd.DataFrame({"commission_year": [2027], "design_capacity_tpy": [1e6]})
    shape = (1, 4, 1)
    r = {k: np.zeros(shape) for k in ("market_t", "contract_t", "potential_market_t", "potential_contract_t",
         "certificate_tpd", "capacity_payment_yuan", "delivery_payment_yuan")}
    r.update({k: np.zeros(shape, dtype=bool) for k in
              ("commissioned", "signed", "eligible", "closed", "declined_entry", "retired")})
    r["commissioned"][0, 0, 0] = True
    r["alive"] = np.ones(shape, dtype=bool)
    r["load"] = np.array([0., .9, 0., .9]).reshape(shape)
    z = plant_arrays(projects, r, 2027)
    assert z["entries_idle"].ravel().tolist() == [True, False, False, False]
    assert z["first_productions_after_wait"].ravel().tolist() == [False, True, False, False]
