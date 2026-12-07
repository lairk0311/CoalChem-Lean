"""ODE integration and discounted welfare along the transition path."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp, trapezoid
from src.model.parameters import ModelParams, PolicySpec
from src.model.government_welfare import welfare_components
from src.dynamics.replicator import replicator_rhs


def simulate_policy(params: ModelParams, policy: PolicySpec, x0: float | None = None,
                    horizon_years: float | None = None) -> pd.DataFrame:
    initial = params.initial_retention_share if x0 is None else float(x0)
    horizon = params.horizon_years if horizon_years is None else float(horizon_years)
    if not 0.0 <= initial <= 1.0:
        raise ValueError("Initial x must lie in [0,1].")
    t_eval = np.linspace(0.0, horizon, params.n_time_points)
    sol = solve_ivp(
        fun=lambda t, y: replicator_rhs(t, y, params, policy),
        t_span=(0.0, horizon), y0=[initial], method="RK45", t_eval=t_eval,
        rtol=1e-9, atol=1e-11, max_step=params.max_step_years,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed for {policy.policy_id}: {sol.message}")
    return pd.DataFrame({"time_years": sol.t, "x": np.clip(sol.y[0], 0.0, 1.0)})


def integrate_discounted_welfare(trajectory: pd.DataFrame, params: ModelParams,
                                 policy: PolicySpec) -> float:
    t = trajectory["time_years"].to_numpy(dtype=float)
    x = trajectory["x"].to_numpy(dtype=float)
    annual = np.array([welfare_components(float(xi), params, policy)["annual_welfare"] for xi in x])
    return float(trapezoid(np.exp(-params.discount_rate_per_year * t) * annual, t))


def welfare_path(trajectory: pd.DataFrame, params: ModelParams, policy: PolicySpec) -> pd.DataFrame:
    rows = []
    for _, row in trajectory.iterrows():
        rows.append({"time_years": row["time_years"],
                     **welfare_components(float(row["x"]), params, policy)})
    return pd.DataFrame(rows)
