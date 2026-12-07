"""Independent numerical controls for the published calibration."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.special import expit, logit

from src.model.parameters import build_matched_policies
from src.model.two_type import make_types, simulate_types
from src.simulation.solve_ode import simulate_policy, integrate_discounted_welfare


def write_validation(params, paired_design, output_dir: Path):
    """Recompute nested and independent controls; abort if a numerical bound fails."""
    rows = []

    def record(policy_id, case, metric, error, tolerance):
        maximum = float(np.max(np.abs(error)))
        rows.append({"policy_id": policy_id, "case": case, "metric": metric,
                     "maximum_absolute_error": maximum, "absolute_tolerance": tolerance,
                     "passed": maximum <= tolerance})

    def present_value(path, config):
        t = path.time_years.to_numpy()
        return trapezoid(np.exp(-config.discount_rate_per_year * t) * path.annual_welfare, t)

    paired_params, h, spread = paired_design
    for pid, policy in build_matched_policies(params).items():
        homogeneous = simulate_policy(params, policy)
        nested = simulate_types(params, policy, make_types(params), "proportional")
        record(pid, "V3.1_nested", "type_share_vs_scalar", nested[["retention_low", "retention_high"]].to_numpy()
               - homogeneous.x.to_numpy()[:, None], 2e-6)
        record(pid, "V3.1_nested", "discounted_welfare_yuan", present_value(nested, params)
               - integrate_discounted_welfare(homogeneous, params, policy), 100.)

        # Under the published 5% example, the low group on its own, plus the initial
        # high group, cannot fill the gap. Both branches therefore remain logistic.
        types = make_types(params, 0.05)
        qe = params.emergency_quantity_tonnes_per_event
        gaps = np.array([-group.readiness_cost + policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day
                         + params.annual_call_probability * qe *
                         (params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate)
                         for group in types])
        x0 = params.initial_retention_share
        upper_shares = np.where(gaps > 0, 1., x0)
        maximum_dispatch = sum(g.count * x for g, x in zip(types, upper_shares)) * qe
        if 0 < x0 < 1 and maximum_dispatch <= params.demand_gap_tonnes_per_event:
            path = simulate_types(params, policy, types, "proportional")
            expected = expit(logit(x0) + params.kappa_per_yuan * path.time_years.to_numpy()[:, None] * gaps)
            record(pid, "5pct_closed_form", "type_share_vs_logistic",
                   path[["retention_low", "retention_high"]].to_numpy() - expected, 1e-7)

        paired_types = make_types(paired_params, h, spread)
        for rule in ("proportional", "merit"):
            primary = simulate_types(paired_params, policy, paired_types, rule)
            finer = replace(paired_params, max_step_years=paired_params.max_step_years / 2,
                            n_time_points=2 * (paired_params.n_time_points - 1) + 1)
            refined = simulate_types(finer, policy, paired_types, rule)
            checked_shares = refined[["retention_low", "retention_high"]].to_numpy()[::2]
            case = f"dispatch_{rule}"
            record(pid, case, "type_share_vs_half_step", primary[["retention_low", "retention_high"]].to_numpy()
                   - checked_shares, 2e-6)
            # This combines ODE error and quadrature error on both output grids.
            record(pid, case, "discounted_welfare_yuan_vs_half_step",
                   present_value(primary, paired_params) - present_value(refined, finer), 2500.)
            record(pid, case, "delivery_conservation_tonnes", primary.delivery_low + primary.delivery_high
                   - primary.aggregate_supply, 1e-7)
    checks = pd.DataFrame(rows)
    checks.to_csv(output_dir / "validation.csv", index=False, lineterminator="\n")
    failed = checks[~checks.passed]
    if not failed.empty:
        raise ArithmeticError(f"V3.2 numerical controls failed:\n{failed.to_string(index=False)}")
