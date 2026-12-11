"""Continuous-time HJB benchmark for a line that can switch or retire only at reviews."""
from pathlib import Path

import numpy as np
import pandas as pd


def review_values(flow_n, flow_m, discount_rate, review_rate):
    """Solve by policy iteration with permanent exit paying zero.

    Each component is the value *between* reviews in that mode. At a Poisson
    review, management may choose X, N or M, irrespective of the current mode.
    """
    if not np.isfinite([flow_n, flow_m, discount_rate, review_rate]).all() or discount_rate <= 0 or review_rate < 0:
        raise ValueError("Flows must be finite, the discount rate positive and the review rate nonnegative.")
    flow = np.array([flow_n, flow_m], dtype=float)
    action = 0  # Start with exit on the next review; 1 = N and 2 = M.
    for iterations in range(1, 5):
        matrix = (discount_rate + review_rate) * np.eye(2)
        if action:
            matrix[:, action - 1] -= review_rate
        value = np.linalg.solve(matrix, flow)
        review_options = np.r_[0., value]
        # Preserve the current action when tied. Evaluating all controls also
        # detects cases where a between-reviews value is negative but M or N wins.
        roundoff = 8 * np.spacing(max(1., np.max(np.abs(value))))
        if review_options.max() - review_options[action] <= roundoff:
            return value, iterations
        action = int(np.argmax(review_options))
    raise ArithmeticError("HJB policy iteration failed to stabilize.")


def run_hjb_checks(output_dir: Path):
    """Reproduce analytic values and independent Bellman residuals in normalized units."""
    cases = (
        ("N_preferred", 2., .5, .25, .75),
        ("M_preferred_negative_N_flow", -1., 2., .25, .75),
        ("exit_on_review", -2., -1., .25, .75),
        ("equal_profitable_modes", 2., 2., .25, .75),
        ("all_tied_zero", 0., 0., .25, .75),
        ("no_review", -1., 2., .25, 0.),
        ("both_flows_times_10", -10., 20., .25, .75),
        ("flows_and_rates_times_2", -2., 4., .5, 1.5),
        ("nonbinary_rates", -.7, 1.1, .09, .63),
    )
    rows = []
    for case, g_n, g_m, r, gamma in cases:
        numerical, steps = review_values(g_n, g_m, r, gamma)
        flow = np.array([g_n, g_m])
        outside_or_best_stream = max(0., g_n / r, g_m / r)
        exact = (flow + gamma * outside_or_best_stream) / (r + gamma)
        residual = r * numerical - flow - gamma * (max(0., *numerical) - numerical)
        err = np.max(np.abs(numerical - exact))
        residual_norm = np.max(np.abs(residual))
        if err > 1e-11 or residual_norm > 1e-11:
            raise ArithmeticError(f"Analytical HJB control failed for {case}.")
        rows.append(dict(case=case, flow_N=g_n, flow_M=g_m, discount_rate=r, review_rate=gamma,
                         numerical_N=numerical[0], numerical_M=numerical[1], exact_N=exact[0], exact_M=exact[1],
                         max_absolute_value_error=err, max_absolute_HJB_residual=residual_norm,
                         policy_evaluations=steps))
    frame = pd.DataFrame(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "hjb_checks.csv", index=False, lineterminator="\n")
    return frame
