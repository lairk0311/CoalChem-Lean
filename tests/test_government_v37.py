from dataclasses import replace

import numpy as np
import pytest

from src.model.government_v37 import WelfareConfig, government_accounts


def test_fiscal_and_welfare_accounts_distinguish_contract_tonnes_and_financing():
    result = {k: np.array([[v], [v]], dtype=float) for k, v in {
        "capacity_payment_yuan": 100, "potential_contract_t": 2, "potential_market_t": 3,
        "delivery_payment_yuan": 60, "contract_t": 2, "market_t": 3,
        "readiness_cost_yuan": 15,
    }.items()}
    cfg = WelfareConfig(avoided_loss_per_t=100., emergency_resource_cost_per_t=20.,
                        finance_cost_share=.25, switch_cost=25.)
    net = government_accounts(result, np.array([0, -1]), 1, (10., 30.), .2, cfg)
    np.testing.assert_allclose(net.expected_spend, [112., 112.])
    np.testing.assert_allclose(net.realized_spend, [160., 160.])
    np.testing.assert_allclose(net.expected_delivery, [1., 1.])
    np.testing.assert_allclose(net.realized_delivery, [5., 5.])
    np.testing.assert_allclose(net.expected_welfare, [12., 37.])
    np.testing.assert_allclose(net.realized_welfare, [320., 345.])


def test_welfare_validates_assumptions():
    with pytest.raises(ValueError):
        replace(WelfareConfig(), finance_cost_share=-.2)
