"""Two-population enterprise-government evolutionary game from the user's whiteboard.

Source equations: China Soft Science (2022), pp. 156-158, equations (1)-(9).
x = share of enterprises choosing imported oil; 1-x = share choosing CTL.
y = share/probability of government units choosing support; 1-y = no support.

The deterministic replicator equations are retained exactly. A separate
two-state Bellman layer converts disruption-contingent government flow payoffs
into continuation-value payoffs without replacing the evolutionary dynamics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class TwoPopulationGameParams:
    # Paper's G1(0,1) numerical example (pp. 157-158).
    R1: float = 15.0
    R2: float = 15.0
    C1: float = 16.0
    C2: float = 12.0
    L: float = 2.0
    D: float = 4.0
    E: float = 6.0
    R: float = 4.0

    # The G1 example does not restate pi and T in its parameter list.
    # Defaults below use the paper's later explicit pi=0.5, T=6 scenario
    # solely to reproduce the transient dip in the government trajectory.
    pi: float = 0.5
    T: float = 6.0

    # These terms appear in the full payoff matrix but cancel from the
    # replicator payoff differences; zero is a normalization for reporting.
    I: float = 0.0
    H: float = 0.0
    G: float = 0.0

    def __post_init__(self) -> None:
        values = (self.R1, self.R2, self.C1, self.C2, self.L, self.D,
                  self.E, self.R, self.pi, self.T, self.I, self.H, self.G)
        if not np.isfinite(values).all():
            raise ValueError("All payoff parameters must be finite.")
        if not 0.0 <= self.pi <= 1.0:
            raise ValueError("pi must lie in [0,1].")
        if self.T < 0:
            raise ValueError("T must be non-negative.")

    def enterprise_payoff_matrix(self) -> np.ndarray:
        """Rows: import oil / produce CTL; columns: support / no support."""
        return np.array([
            [self.R1 - self.C1 + self.I, self.R1 - self.C1 - self.D],
            [self.R2 - self.C2 + self.I, self.R2 - self.C2 - self.L],
        ], dtype=float)

    def government_payoff_matrix(self, *, expected_disruption: bool = True,
                                 disrupted: bool = False) -> np.ndarray:
        """Rows: import oil / produce CTL; columns: support / no support."""
        risk_loss = self.pi * self.T if expected_disruption else (self.T if disrupted else 0.0)
        return np.array([
            [-self.R - self.H - risk_loss, self.D - self.H],
            [-self.R + self.G + self.E, self.G],
        ], dtype=float)

    def payoff_differences(self, x: float, y: float, *,
                           enterprise_matrix: np.ndarray | None = None,
                           government_matrix: np.ndarray | None = None) -> tuple[float, float]:
        """Return (import-oil minus CTL, government-support minus no-support)."""
        x = _share(x, "x")
        y = _share(y, "y")
        a = self.enterprise_payoff_matrix() if enterprise_matrix is None else np.asarray(enterprise_matrix)
        b = self.government_payoff_matrix() if government_matrix is None else np.asarray(government_matrix)
        delta_enterprise = y * (a[0, 0] - a[1, 0]) + (1.0 - y) * (a[0, 1] - a[1, 1])
        delta_government = x * (b[0, 0] - b[0, 1]) + (1.0 - x) * (b[1, 0] - b[1, 1])
        return float(delta_enterprise), float(delta_government)


def _share(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0,1].")
    return value


def replicator_rhs(t: float, state, params: TwoPopulationGameParams,
                   enterprise_matrix: np.ndarray | None = None,
                   government_matrix: np.ndarray | None = None):
    """Two-population replicator system, matching source equations (4) and (8)."""
    x, y = np.asarray(state, dtype=float).reshape(-1)[:2]
    x = float(np.clip(x, 0.0, 1.0))
    y = float(np.clip(y, 0.0, 1.0))
    delta_e, delta_g = params.payoff_differences(
        x, y, enterprise_matrix=enterprise_matrix, government_matrix=government_matrix
    )
    return [x * (1.0 - x) * delta_e, y * (1.0 - y) * delta_g]


def simulate_replicator(params: TwoPopulationGameParams, *, x0: float = 0.5,
                        y0: float = 0.5, horizon: float = 10.0, points: int = 1001,
                        enterprise_matrix: np.ndarray | None = None,
                        government_matrix: np.ndarray | None = None) -> pd.DataFrame:
    x0, y0 = _share(x0, "x0"), _share(y0, "y0")
    if horizon <= 0 or points < 2:
        raise ValueError("horizon must be positive and points must be at least two.")
    times = np.linspace(0.0, horizon, points)
    sol = solve_ivp(
        lambda t, z: replicator_rhs(t, z, params, enterprise_matrix, government_matrix),
        (0.0, horizon), [x0, y0], t_eval=times, rtol=1e-10, atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"Two-population replicator integration failed: {sol.message}")
    return pd.DataFrame({"time": sol.t, "x": np.clip(sol.y[0], 0.0, 1.0),
                         "y": np.clip(sol.y[1], 0.0, 1.0)})


def interior_equilibrium(params: TwoPopulationGameParams) -> tuple[float, float] | None:
    """Interior equilibrium G5=(x*,y*) from the paper, if both shares are feasible."""
    denominator_x = params.D + params.E + params.pi * params.T
    denominator_y = params.L - params.D
    if abs(denominator_x) < 1e-12 or abs(denominator_y) < 1e-12:
        return None
    x_star = (params.E - params.R) / denominator_x
    y_star = (params.L - params.D - params.R2 + params.C2
              + params.R1 - params.C1) / denominator_y
    if 0.0 < x_star < 1.0 and 0.0 < y_star < 1.0:
        return float(x_star), float(y_star)
    return None


@dataclass(frozen=True)
class TwoStateRiskConfig:
    """Markov disruption process used by the Bellman continuation-value layer."""

    stationary_disruption_probability: float = 0.5
    recovery_probability: float = 0.5
    discount_rate: float = 0.06

    def __post_init__(self) -> None:
        p = self.stationary_disruption_probability
        mu = self.recovery_probability
        if not 0.0 < p < 1.0 or not 0.0 < mu <= 1.0:
            raise ValueError("Use disruption probability in (0,1) and recovery in (0,1].")
        if mu > (1.0 - p) / p:
            raise ValueError("These values imply an invalid normal-to-disruption probability.")
        if not 0.0 < self.discount_rate < 1.0:
            raise ValueError("discount_rate must lie in (0,1).")


@dataclass(frozen=True)
class BellmanPayoffValues:
    transition: np.ndarray
    stationary_distribution: np.ndarray
    enterprise_values: np.ndarray
    government_values: np.ndarray
    enterprise_annualized: np.ndarray
    government_annualized: np.ndarray
    discount_factor: float


def solve_bellman_payoff_values(params: TwoPopulationGameParams,
                                risk: TwoStateRiskConfig = TwoStateRiskConfig()) -> BellmanPayoffValues:
    """Solve four-cell Bellman values under normal/disruption Markov states.

    The government payoff for importing oil under support is -R-H in the normal
    state and -R-H-T during disruption. The stationary disruption probability
    is pi, so its long-run expected flow recovers the source's -pi*T term.
    The Bellman values are annualized by (1-delta) before entering the
    replicator/Moran payoff differences, preserving payoff scale.
    """
    p = risk.stationary_disruption_probability
    mu = risk.recovery_probability
    p01 = p * mu / (1.0 - p)
    transition = np.array([[1.0 - p01, p01], [mu, 1.0 - mu]], dtype=float)
    stationary = np.array([1.0 - p, p], dtype=float)
    delta = 1.0 / (1.0 + risk.discount_rate)
    system = np.eye(2) - delta * transition

    enterprise_flow = params.enterprise_payoff_matrix()
    government_normal = params.government_payoff_matrix(expected_disruption=False, disrupted=False)
    government_disruption = params.government_payoff_matrix(expected_disruption=False, disrupted=True)
    government_flow = np.stack([government_normal, government_disruption], axis=0)

    enterprise_values = np.empty((2, 2, 2), dtype=float)
    government_values = np.empty((2, 2, 2), dtype=float)
    for row in range(2):
        for col in range(2):
            enterprise_values[:, row, col] = np.linalg.solve(
                system, np.full(2, enterprise_flow[row, col], dtype=float)
            )
            government_values[:, row, col] = np.linalg.solve(
                system, government_flow[:, row, col]
            )

    annualized_enterprise = (1.0 - delta) * enterprise_values
    annualized_government = (1.0 - delta) * government_values
    return BellmanPayoffValues(
        transition=transition, stationary_distribution=stationary,
        enterprise_values=enterprise_values, government_values=government_values,
        enterprise_annualized=annualized_enterprise,
        government_annualized=annualized_government, discount_factor=delta,
    )


def bellman_replicator_rhs(t: float, state, params: TwoPopulationGameParams,
                           values: BellmanPayoffValues, risk_state: int = 0):
    """Replicator dynamics using Bellman continuation-value payoff matrices.

    risk_state=0 is normal supply; risk_state=1 is an active disruption.
    """
    if risk_state not in (0, 1):
        raise ValueError("risk_state must be 0 (normal) or 1 (disruption).")
    a = values.enterprise_annualized[:, :, risk_state]
    b = values.government_annualized[:, :, risk_state]
    return replicator_rhs(t, state, params, a, b)


def simulate_bellman_replicator(params: TwoPopulationGameParams,
                                risk: TwoStateRiskConfig = TwoStateRiskConfig(),
                                *, x0: float = 0.5, y0: float = 0.5,
                                risk_state: int = 0, horizon: float = 10.0,
                                points: int = 1001) -> pd.DataFrame:
    values = solve_bellman_payoff_values(params, risk)
    path = simulate_replicator(
        params, x0=x0, y0=y0, horizon=horizon, points=points,
        enterprise_matrix=values.enterprise_annualized[:, :, risk_state],
        government_matrix=values.government_annualized[:, :, risk_state],
    )
    path["risk_state"] = risk_state
    path["bellman_value_layer"] = True
    return path
