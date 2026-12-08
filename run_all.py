"""Reproduce the published CoalChem-Lean experiments through V3.4."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pandas as pd

from run_v32 import run_v32
from run_v33 import run_v33
from run_v34 import run_v34

from src.model.parameters import ModelParams, build_matched_policies, build_policies, policy_design_diagnostics
from src.model.emergency_supply import saturation_threshold
from src.model.government_welfare import welfare_components
from src.dynamics.equilibrium import find_equilibria, long_run_from_initial
from src.simulation.solve_ode import simulate_policy, integrate_discounted_welfare, welfare_path
from src.simulation.sensitivity import capacity_payment_sensitivity, output_subsidy_sensitivity
from src.visualization.trajectories import plot_trajectories
from src.visualization.phase_line import plot_payoff_differences, plot_phase_lines
from src.visualization.policy_comparison import plot_policy_comparison, plot_sensitivity
from src.visualization.contract_comparison import plot_release_figures

ROOT = Path(__file__).resolve().parent


def evaluate_design(params, policies, experiment_dir=None):
    paths, rows, welfare_rows, equilibrium_rows = {}, [], [], []
    for pid, policy in policies.items():
        path = simulate_policy(params, policy)
        paths[pid] = path
        annual = welfare_path(path, params, policy)
        if experiment_dir is not None:
            out = experiment_dir / pid
            out.mkdir(parents=True, exist_ok=True)
            path.to_csv(out / "trajectory.csv", index=False, lineterminator="\n")
            annual.to_csv(out / "welfare_path.csv", index=False, lineterminator="\n")
            scenario = {
                "policy_id": pid,
                "capacity_payment_rate": policy.capacity_payment_rate,
                "output_subsidy_rate": policy.output_subsidy_rate,
                "annual_admin_cost_yuan": policy.annual_admin_cost_yuan,
            }
            (out / "scenario.json").write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8", newline="\n")

        x_final = float(path["x"].iloc[-1])
        x_star = long_run_from_initial(params, policy)
        welfare = welfare_components(x_star, params, policy)
        welfare_rows.append({"policy_id": pid, **welfare})
        for eq in find_equilibria(params, policy):
            equilibrium_rows.append({
                "policy_id": pid, "equilibrium_x": eq.x, "kind": eq.kind,
                "stability": eq.stability, "interval_start": eq.interval_start,
                "interval_end": eq.interval_end, "note": eq.note,
            })

        # The scalar trajectory is monotone. Gross outlay and damage are
        # piecewise affine in x, so endpoints and any crossed kink give their extrema.
        shares = [params.initial_retention_share, x_final]
        xc = saturation_threshold(params)
        if min(shares) < xc < max(shares):
            shares.append(xc)
        constraints = [welfare_components(x, params, policy) for x in shares]
        budget_breaches = annual.loc[~annual["budget_feasible"], "time_years"]
        environment_breaches = annual.loc[~annual["environment_feasible"], "time_years"]
        rows.append({
            "policy_id": pid, "capacity_payment_rate": policy.capacity_payment_rate,
            "output_subsidy_rate": policy.output_subsidy_rate,
            "terminal_retention_share": x_final, "long_run_retention_share": x_star,
            "aggregate_emergency_supply_tonnes": welfare["aggregate_emergency_supply"],
            "saturation_threshold_xc": xc,
            "gross_support_outlay_yuan": welfare["gross_support_outlay"],
            "net_fiscal_requirement_yuan": welfare["net_fiscal_requirement"],
            "annual_welfare_at_long_run_yuan": welfare["annual_welfare"],
            "discounted_transition_welfare_yuan": integrate_discounted_welfare(path, params, policy),
            "peak_gross_outlay_yuan_per_year": max(c["gross_support_outlay"] for c in constraints),
            "peak_environmental_damage_yuan_per_year": max(c["total_environmental_damage"] for c in constraints),
            "budget_feasible_on_path": all(c["budget_feasible"] for c in constraints),
            "environment_feasible_on_path": all(c["environment_feasible"] for c in constraints),
            "first_budget_breach_year_on_output_grid": None if budget_breaches.empty else budget_breaches.iloc[0],
            "first_environment_breach_year_on_output_grid": None if environment_breaches.empty else environment_breaches.iloc[0],
        })

    summary = pd.DataFrame(rows)
    objective = "discounted_transition_welfare_yuan"
    baseline = summary.loc[summary["policy_id"] == "S0", objective].iloc[0]
    summary["discounted_welfare_gain_vs_S0_yuan"] = summary[objective] - baseline
    feasible = summary["budget_feasible_on_path"] & summary["environment_feasible_on_path"]
    summary["preferred_among_feasible"] = feasible & summary[objective].eq(summary.loc[feasible, objective].max())
    return paths, summary, pd.DataFrame(welfare_rows), pd.DataFrame(equilibrium_rows)


def main() -> None:
    params = ModelParams()
    policies = build_matched_policies(params)
    original = build_policies(params)
    results_tables = ROOT / "results" / "tables"
    results_figures = ROOT / "results" / "figures"
    results_tables.mkdir(parents=True, exist_ok=True)
    results_figures.mkdir(parents=True, exist_ok=True)

    paths, policy_df, welfare, equilibria = evaluate_design(params, policies, ROOT / "experiments")
    _, original_df, _, _ = evaluate_design(params, original)
    policy_df.to_csv(results_tables / "policy_summary.csv", index=False, lineterminator="\n")
    original_df.to_csv(results_tables / "policy_summary_original_rates.csv", index=False, lineterminator="\n")
    equilibria.to_csv(results_tables / "equilibrium_summary.csv", index=False, lineterminator="\n")
    welfare.to_csv(results_tables / "welfare_summary.csv", index=False, lineterminator="\n")
    diagnostics = [
        {"design": label, "policy_id": pid, **policy_design_diagnostics(params, policy)}
        for label, regimes in [("matched", policies), ("original_rates", original)]
        for pid, policy in regimes.items()
    ]
    pd.DataFrame(diagnostics).to_csv(results_tables / "contract_design.csv", index=False, lineterminator="\n")

    parameter_rows = [
        {"parameter": "n_projects", "value": params.n_projects, "unit": "projects"},
        {"parameter": "daily_net_incremental_capacity", "value": params.daily_net_incremental_capacity_t_per_day, "unit": "tonnes/day/project"},
        {"parameter": "availability_rate", "value": params.availability_rate, "unit": "share"},
        {"parameter": "reliable_daily_capacity", "value": params.reliable_daily_capacity_t_per_day, "unit": "tonnes/day/project"},
        {"parameter": "emergency_window_days", "value": params.emergency_window_days, "unit": "days"},
        {"parameter": "response_time_days", "value": params.response_time_days, "unit": "days"},
        {"parameter": "q_emergency", "value": params.emergency_quantity_tonnes_per_event, "unit": "tonnes/event/project"},
        {"parameter": "demand_gap", "value": params.demand_gap_tonnes_per_event, "unit": "tonnes/event"},
        {"parameter": "saturation_threshold", "value": saturation_threshold(params), "unit": "share"},
        {"parameter": "annual_call_probability", "value": params.annual_call_probability, "unit": "probability/year"},
        {"parameter": "normal_payoff_M", "value": params.normal_payoff_M_yuan_per_year, "unit": "yuan/project-year"},
        {"parameter": "normal_payoff_N", "value": params.normal_payoff_N_yuan_per_year, "unit": "yuan/project-year"},
        {"parameter": "fixed_maintenance_cost", "value": params.fixed_maintenance_cost_yuan_per_project_year, "unit": "yuan/project-year"},
        {"parameter": "base_payoff_advantage", "value": params.base_payoff_advantage_yuan_per_year, "unit": "yuan/project-year"},
        {"parameter": "emergency_sale_price", "value": params.emergency_sale_price_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "emergency_variable_cost", "value": params.emergency_variable_cost_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "effective_excise_tax", "value": params.effective_excise_tax_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "emergency_unit_margin", "value": params.emergency_unit_margin_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "original_capacity_payment_standard", "value": params.capacity_payment_yuan_per_tonne_day_year, "unit": "yuan/(tonne/day-year)"},
        {"parameter": "original_output_subsidy_standard", "value": params.emergency_output_subsidy_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "kappa_per_yuan", "value": params.kappa_per_yuan, "unit": "1/yuan"},
        {"parameter": "initial_retention_share", "value": params.initial_retention_share, "unit": "share"},
        {"parameter": "horizon_years", "value": params.horizon_years, "unit": "years"},
        {"parameter": "discount_rate", "value": params.discount_rate_per_year, "unit": "1/year"},
        {"parameter": "social_variable_cost", "value": params.social_variable_cost_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "real_maintenance_cost", "value": params.real_maintenance_cost_yuan_per_project_year, "unit": "yuan/project-year"},
        {"parameter": "maintenance_environmental_damage", "value": params.maintenance_environmental_damage_yuan_per_project_year, "unit": "yuan/project-year"},
        {"parameter": "emergency_environmental_damage", "value": params.emergency_environmental_damage_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "shortage_loss_linear", "value": params.shortage_loss_linear_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "shortage_loss_quadratic", "value": params.shortage_loss_quadratic_yuan_per_tonne2, "unit": "yuan/tonne^2"},
        {"parameter": "reference_call_probability", "value": params.reference_call_probability, "unit": "annual probability"},
        {"parameter": "reference_call_quantity", "value": params.reference_call_quantity_tonnes, "unit": "tonnes/event/project"},
        {"parameter": "reference_reliable_daily_capacity", "value": params.reference_reliable_daily_capacity_t_per_day, "unit": "tonnes/day/project"},
        {"parameter": "reference_annual_support", "value": params.reference_annual_support_yuan_per_project, "unit": "yuan/project-year"},
        {"parameter": "combined_capacity_payment_share", "value": params.combined_capacity_payment_share, "unit": "share"},
        {"parameter": "annual_fiscal_budget", "value": params.annual_fiscal_budget_yuan, "unit": "yuan/year"},
        {"parameter": "annual_environmental_damage_cap", "value": params.annual_environmental_damage_cap_yuan, "unit": "yuan/year (blank = uncapped)"},
        {"parameter": "displaced_excise_revenue", "value": params.displaced_excise_revenue_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "fiscal_shadow_cost", "value": params.fiscal_shadow_cost, "unit": "dimensionless"},
    ]
    pd.DataFrame(parameter_rows).to_csv(results_tables / "parameter_summary.csv", index=False, lineterminator="\n")

    # Apply the signed matched contracts to two changes in the operating environment.
    # Each scenario is conditional and has its own S0 counterfactual.
    scenario_results = []
    for label, scenario in (
        ("baseline", params),
        ("half_call_probability", replace(params, annual_call_probability=0.5 * params.annual_call_probability)),
        ("larger_gap", replace(params, demand_gap_tonnes_per_event=1.5 * params.demand_gap_tonnes_per_event)),
    ):
        scenario_df = policy_df if label == "baseline" else evaluate_design(scenario, policies)[1]
        scenario_results.append(scenario_df.assign(scenario=label, call_probability=scenario.annual_call_probability,
                                                   demand_gap_tonnes=scenario.demand_gap_tonnes_per_event))
    pd.concat(scenario_results, ignore_index=True).to_csv(results_tables / "fixed_rate_scenarios.csv",
                                                           index=False, lineterminator="\n")

    capacity_df = capacity_payment_sensitivity(params, policies["S1"])
    subsidy_df = output_subsidy_sensitivity(params, policies["S2"])
    capacity_df.to_csv(results_tables / "capacity_sensitivity.csv", index=False, lineterminator="\n")
    subsidy_df.to_csv(results_tables / "output_subsidy_sensitivity.csv", index=False, lineterminator="\n")

    plot_trajectories(paths, results_figures / "figure_01_trajectories.png")
    plot_payoff_differences(params, policies, results_figures / "figure_02_payoff_differences.png")
    plot_phase_lines(params, policies, results_figures / "figure_03_phase_lines.png")
    plot_policy_comparison(policy_df, results_figures / "figure_04_policy_comparison.png")
    plot_sensitivity(capacity_df, subsidy_df, results_figures / "figure_05_sensitivity.png")

    plot_release_figures(params, policies, paths, policy_df, original_df, results_figures)

    print("\nCoalChem-Lean V3.1 run completed.")
    print(f"Emergency quantity per project/event: {params.emergency_quantity_tonnes_per_event:,.2f} tonnes")
    print(f"Saturation threshold x_c: {saturation_threshold(params):.4f}")
    print("\nPolicy summary:")
    print(policy_df.to_string(index=False))
    print(f"\nTables: {results_tables}")
    print(f"Figures: {results_figures}")
    run_v32(params, ROOT / "results" / "v32")
    run_v33(ROOT / "results" / "v33")
    run_v34(ROOT / "results" / "v34")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--all-versions", action="store_true", help="Also reproduce earlier releases.")
    if parser.parse_args().all_versions:
        main()
    else:
        run_v34()
