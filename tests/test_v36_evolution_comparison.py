import numpy as np
import pytest

from src.model.industry_v36 import load_projects, simulate_industry
from src.simulation.v36_evolution_comparison import DIAGNOSTIC_MARGIN, _startup_roster


def test_initial_contract_declarations_change_rival_quote_without_presetting_choice():
    projects = load_projects()
    n = len(projects)
    masks = np.zeros((3, n), dtype=bool)
    masks[1, 1] = True
    masks[2, 3] = True
    margin = np.full((3, 1), DIAGNOSTIC_MARGIN)
    inputs = (projects, [2027], margin, margin, margin, np.zeros_like(margin),
              np.full((3, 1, n), .5), 0., 40_000.)
    initial = simulate_industry(*inputs, initial_signed=masks)
    baseline = simulate_industry(*inputs)
    # Projects 1 and 3 alter the first eligible project's quote by different amounts.
    gains = initial["gain_M_minus_N"][:, 0, 0]
    assert gains[0] > gains[2] > gains[1] > 0.
    np.testing.assert_allclose(gains[0], baseline["gain_M_minus_N"][0, 0, 0])
    assert initial["signed"][:, 0, 0].all() and not masks[:, 0].any()


def test_initial_contracts_validate_incumbency_and_diesel_capability():
    projects = load_projects()
    m = np.zeros((1, 1))
    args = (projects, [2027], m, m, m, m, np.full((1, 1, len(projects)), .5), 0., 0.)
    incumbent, eligible = _startup_roster(projects)
    assert incumbent.sum() == 7 and eligible.sum() == 5
    for i in (2, 7):
        mask = np.zeros(len(projects))
        mask[i] = 1
        with pytest.raises(ValueError, match="Only incumbent plants"):
            simulate_industry(*args, initial_signed=mask)
