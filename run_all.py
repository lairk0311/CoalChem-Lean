"""Run all V3.0 experiments and generate tables and figures."""
from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.parameters import ModelParams, build_policies
from src.model.emergency_supply import aggregate_emergency_supply, saturation_threshold
from src.model.government_welfare import welfare_components, fiscal_components
from src.dynamics.equilibrium import find_equilibria, stable_isolated_equilibria
from src.simulation.solve_ode import simulate_policy, integrate_discounted_welfare, welfare_path
from src.simulation.sensitivity import capacity_payment_sensitivity, output_subsidy_sensitivity
from src.visualization.trajectories import plot_trajectories
from src.visualization.phase_line import plot_payoff_differences, plot_phase_lines
from src.visualization.policy_comparison import plot_policy_comparison, plot_sensitivity


def main() -> None:
    params = ModelParams()
    policies = build_policies(params)

    results_tables = ROOT / "results" / "tables"
    results_figures = ROOT / "results" / "figures"
    results_tables.mkdir(parents=True, exist_ok=True)
    results_figures.mkdir(parents=True, exist_ok=True)

    paths = {}
    equilibrium_rows = []
    policy_rows = []
    welfare_rows = []

    for policy_id, policy in policies.items():
        path = simulate_policy(params, policy)
        paths[policy_id] = path
        path.to_csv(ROOT / "experiments" / policy_id / "trajectory.csv", index=False)
        welfare_path(path, params, policy).to_csv(
            ROOT / "experiments" / policy_id / "welfare_path.csv", index=False
        )

        equilibria = find_equilibria(params, policy)
        for eq in equilibria:
            equilibrium_rows.append({
                "policy_id": policy_id,
                "equilibrium_x": eq.x,
                "kind": eq.kind,
                "stability": eq.stability,
                "interval_start": eq.interval_start,
                "interval_end": eq.interval_end,
                "note": eq.note,
            })

        x_final = float(path["x"].iloc[-1])
        x_star = x_final
        stable = stable_isolated_equilibria(params, policy)
        if stable:
            x_star = min(stable, key=lambda e: abs(float(e.x) - x_final)).x

        welfare_at_star = welfare_components(float(x_star), params, policy)
        fiscal_at_star = fiscal_components(float(x_star), params, policy)
        q_star = aggregate_emergency_supply(float(x_star), params)
        discounted_welfare = integrate_discounted_welfare(path, params, policy)

        policy_rows.append({
            "policy_id": policy_id,
            "long_run_retention_share": float(x_star),
            "aggregate_emergency_supply_tonnes": q_star,
            "saturation_threshold_xc": saturation_threshold(params),
            "gross_support_outlay_yuan": fiscal_at_star["gross_support_outlay"],
            "net_fiscal_requirement_yuan": fiscal_at_star["net_fiscal_requirement"],
            "annual_welfare_at_long_run_yuan": welfare_at_star["annual_welfare"],
            "discounted_transition_welfare_yuan": discounted_welfare,
        })
        welfare_rows.append({"policy_id": policy_id, **welfare_at_star})

    pd.DataFrame(equilibrium_rows).to_csv(results_tables / "equilibrium_summary.csv", index=False)
    policy_df = pd.DataFrame(policy_rows)
    policy_df.to_csv(results_tables / "policy_summary.csv", index=False)
    pd.DataFrame(welfare_rows).to_csv(results_tables / "welfare_summary.csv", index=False)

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
        {"parameter": "capacity_payment_standard", "value": params.capacity_payment_yuan_per_tonne_day_year, "unit": "yuan/(tonne/day-year)"},
        {"parameter": "output_subsidy_standard", "value": params.emergency_output_subsidy_yuan_per_tonne, "unit": "yuan/tonne"},
        {"parameter": "kappa_per_yuan", "value": params.kappa_per_yuan, "unit": "1/yuan"},
        {"parameter": "initial_retention_share", "value": params.initial_retention_share, "unit": "share"},
        {"parameter": "horizon_years", "value": params.horizon_years, "unit": "years"},
        {"parameter": "discount_rate", "value": params.discount_rate_per_year, "unit": "1/year"},
        {"parameter": "fiscal_shadow_cost", "value": params.fiscal_shadow_cost, "unit": "dimensionless"},
    ]
    pd.DataFrame(parameter_rows).to_csv(results_tables / "parameter_summary.csv", index=False)

    capacity_df = capacity_payment_sensitivity(params, policies["S1"])
    subsidy_df = output_subsidy_sensitivity(params, policies["S2"])
    capacity_df.to_csv(results_tables / "capacity_sensitivity.csv", index=False)
    subsidy_df.to_csv(results_tables / "output_subsidy_sensitivity.csv", index=False)

    plot_trajectories(paths, results_figures / "figure_01_trajectories.png")
    plot_payoff_differences(params, policies, results_figures / "figure_02_payoff_differences.png")
    plot_phase_lines(params, policies, results_figures / "figure_03_phase_lines.png")
    plot_policy_comparison(policy_df, results_figures / "figure_04_policy_comparison.png")
    plot_sensitivity(capacity_df, subsidy_df, results_figures / "figure_05_sensitivity.png")

    print("\nCoalChem-Lean V3.0 run completed.")
    print(f"Emergency quantity per project/event: {params.emergency_quantity_tonnes_per_event:,.2f} tonnes")
    print(f"Saturation threshold x_c: {saturation_threshold(params):.4f}")
    print("\nPolicy summary:")
    print(policy_df.to_string(index=False))
    print(f"\nTables: {results_tables}")
    print(f"Figures: {results_figures}")


if __name__ == "__main__":
    main()
