"""Run the V3.8 experiments and retain the historical evaluation API. See run_v3151.py for V3.15.1."""
import json
import pandas as pd

from src.dynamics.equilibrium import find_equilibria, long_run_from_initial
from src.model.emergency_supply import saturation_threshold
from src.model.government_welfare import welfare_components
from src.simulation.solve_ode import integrate_discounted_welfare, simulate_policy, welfare_path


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


if __name__ == "__main__":
    from run_v38 import main

    main()
