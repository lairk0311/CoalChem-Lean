"""Tests for the V3.9 Moran-process evolution modules."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.model.enterprise_payoffs import payoff_difference
from src.model.parameters import ModelParams, build_policies
from src.model.v39_song_payoff import SongGameParams
from src.simulation.v39_moran import (
    fixation_probability_upgrade,
    run_moran_trajectories,
    stationary_detailed_balance,
    stationary_linear_system,
    transition_matrix,
    transition_probs,
)
from src.simulation.v39_policy_evolution import policy_metrics, policy_stationary_distribution


def test_transition_rows_sum_to_one():
    matrix = transition_matrix(50, beta=2.0, delta_u=0.05)
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-12)
    assert matrix[0, 1] == pytest.approx(transition_probs(0, 50, 2.0, 0.05)[0])


def test_neutral_game_stationary_is_binomial_half():
    # With delta_u = 0 the Fermi chain drifts toward the centre: the
    # detailed-balance ratios reduce to (N-i)/(i+1), i.e. Bin(N, 1/2).
    n = 20
    pi = stationary_detailed_balance(n, beta=3.0, delta_u=0.0)
    expected = np.array([math.comb(n, i) / 2 ** n for i in range(n + 1)])
    assert np.allclose(pi, expected, atol=1e-10)


def test_detailed_balance_matches_eigenvector():
    for beta in (0.5, 2.0, 10.0):
        pi = stationary_detailed_balance(50, beta, 0.05)
        eigen = stationary_linear_system(50, beta, 0.05)
        assert np.allclose(pi, eigen, atol=1e-8)
        assert pi.sum() == pytest.approx(1.0)
        assert (pi >= 0).all()


def test_positive_gap_shifts_stationary_right():
    pi = stationary_detailed_balance(50, beta=5.0, delta_u=0.05)
    mean = float(np.arange(51) @ pi)
    assert mean > 25.0


def test_fixation_probability_monotone_in_gap():
    rho_weak = fixation_probability_upgrade(50, beta=2.0, delta_u=0.02)
    rho_strong = fixation_probability_upgrade(50, beta=2.0, delta_u=0.10)
    assert rho_strong > rho_weak > 1 / 50


def test_song_payoff_matches_thesis_equations():
    params = SongGameParams()
    # eq. (6-5): U1 = dR + y(1-alpha)S1 - dC at y = 0.6
    expected_t = 0.15 + 0.6 * 0.7 * 0.25 - 0.20
    assert params.enterprise_payoff_T(0.6) == pytest.approx(expected_t)
    # eq. (6-6): U2 = y(alpha*S1 + P1) - P1
    expected_k = 0.6 * (0.3 * 0.25 + 0.10) - 0.10
    assert params.enterprise_payoff_K(0.6) == pytest.approx(expected_k)
    # with the section 6.4 calibration the y-coefficient vanishes
    assert params.enterprise_payoff_gap(0.0) == pytest.approx(params.enterprise_payoff_gap(1.0))
    assert params.enterprise_payoff_gap(0.6) == pytest.approx(0.05)


def test_moran_trajectories_stay_in_range_and_converge_to_theory():
    params = SongGameParams()
    frame = run_moran_trajectories(params, beta=5.0, n_sims=5, steps=2_000, seed=17)
    assert frame["upgrading"].between(0, params.n_firms).all()
    final_share = frame[frame["step"] == 2_000]["x"].mean()
    pi = stationary_detailed_balance(params.n_firms, 5.0, 0.05)
    theoretical = float(np.arange(params.n_firms + 1) @ pi) / params.n_firms
    assert final_share == pytest.approx(theoretical, abs=0.15)


def test_joint_enterprise_government_series_are_recorded():
    params = SongGameParams(gov_revision_period=10, initial_support_prob=0.6)
    frame = run_moran_trajectories(
        params, beta=2.0, n_sims=3, steps=100, record_every=10, seed=23
    )
    assert {"sim", "step", "x", "support_prob"}.issubset(frame.columns)
    assert frame["x"].between(0.0, 1.0).all()
    assert frame["support_prob"].between(0.0, 1.0).all()
    for _, path in frame.groupby("sim"):
        assert path.iloc[0]["support_prob"] == pytest.approx(0.6)
        # Government updates at the first review date, not at every firm step.
        assert path.loc[path["step"] == 10, "support_prob"].iloc[0] != pytest.approx(0.6)


def test_policy_stationary_and_metrics():
    params = ModelParams()
    policies = build_policies(params)
    beta = 1e-6
    for policy in policies.values():
        pi = policy_stationary_distribution(params, policy, beta)
        assert pi.sum() == pytest.approx(1.0)
        assert (pi >= 0).all()
    metrics = {pid: policy_metrics(params, pol, beta) for pid, pol in policies.items()}
    # Under S0 the retention gap is negative at every signed share:
    # market operation alone cannot compensate capability upkeep.
    gaps_s0 = [payoff_difference(i / params.n_projects, params, policies["S0"])
               for i in range(params.n_projects + 1)]
    assert max(gaps_s0) < 0
    # Paid regimes open a positive-gap window at intermediate shares
    # (demand sharing dilutes the per-project order at high x).
    for pid in ("S1", "S2", "S12"):
        gaps = [payoff_difference(i / params.n_projects, params, policies[pid])
                for i in range(params.n_projects + 1)]
        assert max(gaps) > 0
        assert metrics[pid]["stationary_mean_signed"] > metrics["S0"]["stationary_mean_signed"]
    # more support -> no less expected incremental supply
    assert metrics["S12"]["expected_incremental_t_per_year"] >= metrics["S2"]["expected_incremental_t_per_year"]
    assert metrics["S2"]["expected_incremental_t_per_year"] > metrics["S0"]["expected_incremental_t_per_year"]
