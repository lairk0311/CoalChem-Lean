"""Exact finite-population flow control at constant prices and slack event demand."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.model.parameters import ModelParams, build_matched_policies
from src.model.stock_flow import Line, StockFlowConfig, simulate_stock_flow


def run_flow_benchmark(tables_dir: Path):
    """Compare the simulator's stock and both gross contract flows to closed-form means."""
    params = ModelParams()
    config = StockFlowConfig()
    policy = build_matched_policies(params)["S1"]
    projects = (Line("opening_M", -1, 0., 1., True), Line("opening_N", -1, 0., 1.),
                Line("new_N", 3, 0., 1.))
    horizon, repeats = 10, 256
    price = np.ones(horizon)
    qe = params.emergency_quantity_tonnes_per_event
    if len(projects) * qe > params.demand_gap_tonnes_per_event:
        raise ValueError("The constant-rate control requires sufficient unrationed demand.")
    cash_n = config.normal_output_tonnes * params.emergency_unit_margin_yuan_per_tonne
    gap = (policy.capacity_payment_rate * params.reliable_daily_capacity_t_per_day
           + params.annual_call_probability * qe
           * (params.emergency_unit_margin_yuan_per_tonne + policy.output_subsidy_rate)
           + params.base_payoff_advantage_yuan_per_year)
    if min(cash_n, cash_n + gap) <= 0 or config.salvage_yuan != 0:
        raise ValueError("Both continuing strategies must be viable for the constant-rate control.")
    choose_m = float(expit(gap / config.choice_scale_yuan))
    a = config.review_probability * choose_m
    b = config.review_probability * (1 - choose_m)

    counts = np.zeros((horizon, 3))
    for seed in range(91000, 91000 + repeats):
        path, _ = simulate_stock_flow(price, price, policy, seed, config=config, projects=projects, params=params)
        counts += path[["retained", "new_contracts", "contract_drops"]].to_numpy()
        if path.new_exits.sum() != 0 or path.commissioned.sum() != 1:
            raise ArithmeticError("The frozen-market control unexpectedly lost or gained a line.")

    prob_m = np.array([1., 0., 0.])
    rows = []
    for year in range(horizon):
        joining = np.zeros(len(projects))
        dropping = np.zeros(len(projects))
        for i, project in enumerate(projects):
            if project.commission_year < year:
                joining[i] = (1 - prob_m[i]) * a
                dropping[i] = prob_m[i] * b
            elif project.commission_year == year:
                joining[i] = choose_m
        prob_m = prob_m + joining - dropping
        for j, (metric, probabilities) in enumerate(zip(
                ("retained", "new_contracts", "contract_drops"), (prob_m, joining, dropping))):
            expected = probabilities.sum()
            # Independent line outcomes in this special case with ample orders and no price shock.
            se = np.sqrt(np.sum(probabilities * (1 - probabilities)) / repeats)
            observed = counts[year, j] / repeats
            if abs(observed - expected) > 6 * se + 1e-12:
                raise ArithmeticError(f"Exact flow control failed for {metric} in year {year}.")
            rows.append(dict(period=year + 1, metric=metric, expected_count=expected,
                             simulated_mean_count=observed, theoretical_mc_se=se,
                             incumbent_N_to_M_probability=a, incumbent_M_to_N_probability=b,
                             stationary_signed_probability=choose_m, replicates=repeats))
    frame = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(tables_dir / "flow_benchmark.csv", index=False, lineterminator="\n")
    return frame
