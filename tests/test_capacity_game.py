import numpy as np
import pytest
from scipy.special import expit

from src.model.capacity_game import CapacityGame


def test_congestion_and_unannounced_outage_redispatch():
    game = CapacityGame([1200, 2200], [1., .5], [.5, 0.], [0, 1], operating_days=100)
    normal = game.physical(3, 30)
    # Both signed: 6 t/day for 3 days, and 11 t/day for 2 days.
    np.testing.assert_allclose(normal.offer[-1], [18., 22.])
    np.testing.assert_allclose(normal.allocated[-1], [13.5, 16.5])
    outage = game.physical(3, 30, unavailable=1)
    np.testing.assert_allclose(outage.allocated[-1], [18., 0.])
    np.testing.assert_array_equal(outage.certified_daily, normal.certified_daily)
    np.testing.assert_array_equal(outage.signed, normal.signed)
    np.testing.assert_allclose(normal.allocated.sum(axis=1), [0., 18., 22., 30.])


def test_ineligible_plants_never_sign():
    game = CapacityGame([1, 2, 3, 4], [0., 1., .5, 1.], [0., 1., 0., 0.], [0, 0, 5, 0])
    dispatch = game.physical(5, 3.)
    probabilities = game.simulate(dispatch, [[200., -700.]], 1e5, 500.)
    np.testing.assert_array_equal(probabilities @ game.signed[:, :3], np.zeros((1, 2, 3)))
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.)
    assert not game.physical(5, 0.).allocated.any()


def test_one_project_solution_includes_own_order_and_annual_subsidies():
    game = CapacityGame([1000.], [1.], [.5], [2], operating_days=100,
                        maintenance_cost=.5, choice_scale=.2, call_probability=.1)
    dispatch = game.physical(12, 15.)
    margins = np.array([[40., -10.], [60., 2.]])
    probability = game.simulate(dispatch, margins, 90., 55.)
    daily_fee = 5. * 90.
    called_margin = .1 * 15. * (margins + 55.)
    expected = expit(((daily_fee + called_margin) / 1000. - .5) / .2)
    np.testing.assert_allclose(probability[:, :, 1], expected)
    np.testing.assert_allclose(probability[:, :, 0], 1 - expected)


def test_two_project_kernel_matches_explicit_probability_tree():
    game = CapacityGame([1200, 600], [.8, .6], [.4, .65], [1., 3.],
                        operating_days=100, choice_scale=.5, call_probability=.2)
    dispatch = game.physical(10., 38.)
    margins = [13., -90., 30.]
    actual = game.simulate(dispatch, [margins], 140., 80.)[0]
    probabilities = np.array([1., 0., 0., 0.])
    for year, margin in enumerate(margins):
        for _ in range(2):
            updated = np.zeros(4)
            for mask, mass in enumerate(probabilities):
                for project in range(2):
                    signed = mask | (1 << project)
                    unsigned = mask & ~(1 << project)
                    revenue = (140. * dispatch.certified_daily[signed, project]
                               + .2 * (margin + 80.) * dispatch.allocated[signed, project])
                    sign = expit((revenue / game.capacities[project] - 2.) / .5)
                    updated[signed] += mass * .5 * sign
                    updated[unsigned] += mass * .5 * (1 - sign)
            probabilities = updated
        np.testing.assert_allclose(actual[year], probabilities)


def test_units_do_not_change_participation_when_capacities_and_gap_scale_together():
    def run(factor):
        game = CapacityGame(np.array([2., 3.]) * factor, [.6, .8], [.5, .6], [1, 1])
        dispatch = game.physical(14, .025 * factor)
        return game.simulate(dispatch, [[120, 490]], 1250, 100)
    np.testing.assert_allclose(run(1.), run(1e6))


def test_seven_identical_projects_match_a_count_based_birth_death_chain():
    game = CapacityGame([1000.] * 7, [1.] * 7, [.5] * 7, [2.] * 7, operating_days=100)
    margins = [-300., 500.]
    actual = game.simulate(game.physical(12, 120.), [margins], 250., 400.)[0]
    counts = np.arange(8)
    count_of_mask = game.signed.sum(axis=1)
    number_of_masks = np.bincount(count_of_mask)
    probability = np.eye(8)[0]
    for year, margin in enumerate(margins):
        # Each signer can deliver 5 t/day for ten days. Three or more share the gap.
        orders = np.minimum(50., 120. / counts[1:])
        signed_value = 250. * 5. + .12 * (margin + 400.) * orders
        choose_m = expit((signed_value / 1000. - 2.) / .8)
        births = (7 - counts[:-1]) / 7 * choose_m
        deaths = counts[1:] / 7 * (1. - choose_m)
        transition = np.diag(births, 1) + np.diag(deaths, -1)
        np.fill_diagonal(transition, 1. - transition.sum(axis=1))
        probability = probability @ np.linalg.matrix_power(transition, 7)
        # Exchangeability gives the same probability to every mask of a given size.
        np.testing.assert_allclose(actual[year], (probability / number_of_masks)[count_of_mask],
                                   rtol=1e-12, atol=1e-15)


def test_invalid_vectors_and_unknown_outage():
    with pytest.raises(ValueError):
        CapacityGame([100, 200], [.5], [.9], [1])
    game = CapacityGame([1], [.2], [.8], [2])
    with pytest.raises(ValueError):
        game.physical(15, 1, unavailable=-1)
    with pytest.raises(ValueError):
        game.simulate(game.physical(15, 1), [[np.nan]], 0., 0.)

