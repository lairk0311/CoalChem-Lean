"""One-dimensional replicator dynamics."""
from __future__ import annotations

from typing import Callable
import numpy as np
from src.model.parameters import ModelParams, PolicySpec
from src.model.enterprise_payoffs import payoff_difference


def replicator_rhs(t: float, state, params: ModelParams, policy: PolicySpec):
    x_raw = float(np.asarray(state).reshape(-1)[0])
    x = float(np.clip(x_raw, 0.0, 1.0))
    delta = payoff_difference(x, params, policy)
    dx = params.kappa_per_yuan * x * (1.0 - x) * delta
    return [dx]


def replicator_field(x: float, params: ModelParams, policy: PolicySpec) -> float:
    return float(replicator_rhs(0.0, [x], params, policy)[0])


def payoff_difference_function(params: ModelParams, policy: PolicySpec) -> Callable[[float], float]:
    return lambda x: payoff_difference(x, params, policy)
