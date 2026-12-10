"""Tests for the V3.13.1 corrected project registry and calendar.

The critical test is the degenerate match: building a cohort from the OLD
eight-plant registry through the new generic builder must reproduce the
V3.13 cohort field by field, proving the fix changed the registry -- not
the accounting.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.model.parameters import ModelParams
from src.model.v311_payoff import PROJECTS as OLD_PROJECTS
from src.model.v313_payoff import (
    V313Env,
    build_v313_cohort,
    build_v313_regimes,
)
from src.model.v3131_projects import (
    OPERATING_PROJECTS,
    RESERVE_PROJECTS,
    UNDER_CONSTRUCTION,
    build_cohort_from,
    build_operating_cohort,
    calendar_periods,
    first_year_effective_capacity,
)
from src.simulation.v313_joint_chain import joint_stationary


PARAMS = ModelParams()


def test_operating_registry_has_seven_plants():
    assert len(OPERATING_PROJECTS) == 7
    ids = [row[0] for row in OPERATING_PROJECTS]
    assert "yitai_yili" not in ids, "under-construction plant must not be operating"
    total = sum(row[2] for row in OPERATING_PROJECTS)
    assert total == pytest.approx(8_590_000.0)


def test_degenerate_match_with_v313_cohort():
    """Old 8-plant registry -> generic builder == build_v313_cohort exactly."""
    old_cohort = build_cohort_from(OLD_PROJECTS, PARAMS)
    v313_cohort = build_v313_cohort(PARAMS)
    assert old_cohort.project_ids == v313_cohort.project_ids
    assert old_cohort.project_names == v313_cohort.project_names
    assert old_cohort.n_projects == v313_cohort.n_projects
    assert np.allclose(old_cohort.capacity_t_year, v313_cohort.capacity_t_year)
    assert np.allclose(old_cohort.rel_capacity, v313_cohort.rel_capacity)
    assert np.allclose(
        old_cohort.maintenance_cost_yuan, v313_cohort.maintenance_cost_yuan
    )
    assert np.allclose(
        old_cohort.maintenance_env_yuan, v313_cohort.maintenance_env_yuan
    )


def test_operating_cohort_capacity_and_budget_anchor():
    cohort = build_operating_cohort(PARAMS)
    assert cohort.total_capacity == pytest.approx(8_590_000.0)
    # B_cap = sum F_i; the identity sum(r_i) = n gives B_cap = 1.6M * n,
    # so the seven-plant fleet carries 11.2M/yr (V3.13's 8 plants: 12.8M).
    b_cap = float(cohort.maintenance_cost_yuan.sum())
    assert b_cap == pytest.approx(11_200_000.0, rel=1e-6)
    # Relative scale of the largest plant changes with the smaller mean.
    assert cohort.rel_capacity[0] == pytest.approx(
        4_000_000.0 / (8_590_000.0 / 7.0)
    )


def test_calendar_periods_capacities_monotone():
    periods = calendar_periods()
    assert [p.label for p in periods] == ["T0", "T1", "T2", "T3", "T4"]
    totals = [p.total_capacity for p in periods]
    expected = [8_590_000.0, 9_590_000.0, 13_590_000.0, 15_750_000.0, 18_750_000.0]
    for got, want in zip(totals, expected):
        assert got == pytest.approx(want)
    assert all(b > a for a, b in zip(totals, totals[1:]))


def test_calendar_membership_matches_registry():
    periods = calendar_periods()
    final = periods[-1]
    assert len(final.project_rows) == len(OPERATING_PROJECTS) + len(UNDER_CONSTRUCTION)
    registry_ids = {row[0] for row in OPERATING_PROJECTS} | {
        p.project_id for p in UNDER_CONSTRUCTION
    }
    assert {row[0] for row in final.project_rows} == registry_ids
    entered_all = [pid for p in periods for pid in p.entered]
    assert sorted(entered_all) == sorted(registry_ids - {
        row[0] for row in OPERATING_PROJECTS
    })


def test_hami_year_shift_keeps_membership_fixed():
    base = calendar_periods(2028.0)
    early = calendar_periods(2027.75)
    late = calendar_periods(2028.5)
    for a, b, c in zip(base, early, late):
        assert a.project_rows == b.project_rows == c.project_rows
    # Only the T2 year label moves.
    assert base[2].year == 2028.0
    assert early[2].year == 2027.75
    assert late[2].year == 2028.5


def test_first_year_ramp_discounts_new_entries():
    t2 = calendar_periods()[2]  # hami enters: 13.59 - 0.3 * 4.0 = 12.39 Mt
    assert first_year_effective_capacity(t2) == pytest.approx(12_390_000.0)
    t0 = calendar_periods()[0]  # no entries: full fleet
    assert first_year_effective_capacity(t0) == pytest.approx(8_590_000.0)


def test_reserve_projects_never_enter_calendar():
    reserve_ids = {p.project_id for p in RESERVE_PROJECTS}
    for period in calendar_periods():
        for row in period.project_rows:
            assert row[0] not in reserve_ids


def test_reserve_totals_for_stress_test():
    reserve_total = sum(p.capacity_t_year for p in RESERVE_PROJECTS)
    assert reserve_total == pytest.approx(11_000_000.0)
    fleet_full = calendar_periods()[-1].total_capacity + reserve_total
    assert fleet_full == pytest.approx(29_750_000.0)


def _synthetic_annual_matrix() -> np.ndarray:
    """4x4 annual matrix: symmetric P_norm, p_c = 1/6, uniform re-entry."""
    p_c = 1.0 / 6.0
    p_norm = np.full((3, 3), 0.3)
    np.fill_diagonal(p_norm, 0.4)
    top = np.hstack([(1.0 - p_c) * p_norm, np.full((3, 1), p_c)])
    bottom = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]])
    return np.vstack([top, bottom])


@pytest.mark.parametrize("n_plants", [7, 11])
def test_joint_stationary_scales_with_fleet(n_plants: int):
    if n_plants == 7:
        rows = OPERATING_PROJECTS
    else:
        rows = calendar_periods()[-1].project_rows
    cohort = build_cohort_from(tuple(rows), PARAMS)
    regime = build_v313_regimes(
        b_cap=float(cohort.maintenance_cost_yuan.sum()), s_rate=300.0
    )["S1"]
    env = V313Env(p_net_yuan_per_t=5546.57, crisis_premium=0.0,
                  restart_rate=0.3, crisis_probability=1.0 / 6.0)
    pi = joint_stationary(
        cohort, regime, env, _synthetic_annual_matrix(), 1e-6, 1320.0, 3700.0
    )
    size = (1 << cohort.n_projects) * 4
    assert pi.shape == (size,)
    assert pi.min() >= -1e-12
    assert pi.sum() == pytest.approx(1.0, abs=1e-8)
