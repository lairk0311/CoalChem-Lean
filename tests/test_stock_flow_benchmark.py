import numpy as np

from src.simulation.stock_flow_benchmark import run_flow_benchmark


def test_commissioning_and_turnover_match_exact_finite_cohort_control(tmp_path):
    result = run_flow_benchmark(tmp_path)
    by_period = result.pivot(index="period", columns="metric", values="expected_count")
    np.testing.assert_allclose(by_period.retained.diff().dropna(),
                               (by_period.new_contracts - by_period.contract_drops).iloc[1:])
    p = result.stationary_signed_probability.iloc[0]
    a = result.incumbent_N_to_M_probability.iloc[0]
    b = result.incumbent_M_to_N_probability.iloc[0]
    assert np.isclose(p, a / (a + b))
    assert np.isclose(by_period.loc[1, "retained"], 1 + a - b)
    # Both original lines approach stationarity; the third always reviews at commissioning.
    assert np.isclose(by_period.loc[4, "retained"], 3 * p + (1 - 2 * p) * (1 - a - b)**4)
