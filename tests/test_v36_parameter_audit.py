import numpy as np
import pandas as pd

from src.simulation.v36_parameter_audit import _market_attribution


def test_market_attribution_accounts_for_changes_in_load_and_active_projects():
    plants = pd.DataFrame({"project_id": ["changed_load", "closed_by_stress", "retained_by_stress"]})
    baseline = {
        "alive": np.array([[[True, True, False]]]),
        "load": np.array([[[.9, .9, 0.]]]),
        "market_t": np.array([[[1., 2., 0.]]]),
    }
    higher_cost = {
        "alive": np.array([[[True, False, True]]]),
        "load": np.array([[[.63, 0., .9]]]),
        "market_t": np.array([[[4., 0., 3.]]]),
    }
    by_project = _market_attribution(plants, baseline, higher_cost).set_index("project_id")
    assert by_project.loc["changed_load", "common_stock_load_changed"] == 3
    assert by_project.loc["closed_by_stress", "only_base_stock"] == -2
    assert by_project.loc["retained_by_stress", "only_higher_cost_stock"] == 3
    np.testing.assert_allclose(by_project.sum(axis=1), [3, -2, 3])
