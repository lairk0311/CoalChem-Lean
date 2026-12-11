"""Regression tests for the exact conditional phase portrait."""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from src.model.load_response import LoadResponseGame
from src.simulation.capacity_experiments import PROJECTS
from src.simulation.load_phase import phase_conditions, run_phase


@pytest.fixture(scope="module")
def phase(tmp_path_factory):
    tables = tmp_path_factory.mktemp("phase")
    published = Path(__file__).resolve().parents[1] / "results/v35/tables/policy_summary.csv"
    shutil.copyfile(published, tables / "policy_summary.csv")
    run_phase(tables)
    return pd.read_csv(tables / "phase_states.csv"), pd.read_csv(tables / "phase_incentives.csv")


def test_phase_matches_one_step_from_every_admissible_mask(phase):
    states, incentives = phase
    model = LoadResponseGame(pd.read_csv(PROJECTS))
    counts = model.signed.sum(axis=1)
    for condition, _, _, _, event in phase_conditions(model):
        for policy, rows in states[states.condition == condition].groupby("policy"):
            rate = incentives[(incentives.condition == condition) & (incentives.policy == policy)].iloc[0]
            _, probabilities = model.revision_probabilities(event, 0, rate.capacity_rate_yuan_per_tpd_year,
                                                           rate.output_rate_yuan_per_t)
            weights, stay = model.revision_weights(probabilities)
            assert len(rows) == 32
            for r in rows.itertuples():
                distribution = np.zeros((1, len(counts)))
                distribution[0, r.mask] = 1.
                next_state = model.advance_revision(distribution, weights, stay)[0]
                assert next_state.sum() == pytest.approx(1.)
                assert next_state[counts == r.n_signed + 1].sum() == pytest.approx(r.prob_join)
                assert next_state[counts == r.n_signed - 1].sum() == pytest.approx(r.prob_leave)
                assert next_state[r.mask] == pytest.approx(r.prob_stay)
                assert next_state @ counts - r.n_signed == pytest.approx(r.net_drift, abs=1e-11)


def test_market_saturation_identity_dependence_and_payoff_thresholds(phase):
    states, inc = phase
    full = states[states.condition == "reference"].pivot(index="mask", columns="policy", values="net_drift")
    np.testing.assert_allclose(full.S0, full.S2, rtol=0, atol=1e-12)
    four = states.query("condition == 'low_oil' and policy == 'S2' and n_signed == 4")
    assert four.net_drift.min() < 0 < four.net_drift.max()
    assert np.all((inc.gain_yuan_per_nameplate_tpy > 0) == (inc.prob_choose_m_if_selected > .5))
    active = inc[inc.own_contract_order_t > 0]
    delta = active.output_rate_yuan_per_t - active.output_rate_break_even_given_capacity_rate
    assert np.all((delta > 0) == (active.gain_yuan_per_nameplate_tpy > 0))
    assert inc.loc[inc.own_contract_order_t.eq(0), "output_rate_break_even_given_capacity_rate"].isna().all()
