import numpy as np
import pandas as pd
import pytest

from src.simulation.stock_hjb_check import review_values, run_hjb_checks


def test_values_distinguish_current_mode_from_review_decision():
    v, _ = review_values(-1., 2., .25, .75)
    assert v == pytest.approx([5., 8.])  # A loss-making current mode can benefit from its next review.
    v, _ = review_values(-2., -1., .25, .75)
    assert v == pytest.approx([-2., -1.])  # Losses accrue until exit is permitted.
    v, _ = review_values(-1., 2., .25, 0.)
    assert v == pytest.approx([-4., 8.])


def test_ties_and_unit_changes(tmp_path):
    checks = run_hjb_checks(tmp_path).set_index("case")
    assert (checks.max_absolute_HJB_residual < 1e-11).all()
    assert (checks.max_absolute_value_error < 1e-11).all()
    values = checks[["numerical_N", "numerical_M"]]
    assert np.allclose(values.loc["equal_profitable_modes"], [8., 8.])
    assert np.allclose(values.loc["all_tied_zero"], [0., 0.])
    base = values.loc["M_preferred_negative_N_flow"]
    assert np.allclose(values.loc["both_flows_times_10"], 10. * base)
    assert np.allclose(values.loc["flows_and_rates_times_2"], base)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "hjb_checks.csv").set_index("case"), checks)


@pytest.mark.parametrize("flow,discount,review", [(0., 0., 1.), (0., .2, -1.), (np.nan, .2, 1.)])
def test_invalid_hjb_data(flow, discount, review):
    with pytest.raises(ValueError):
        review_values(flow, 1., discount, review)
