"""Paired finite-stock policy experiments. Monetary values are yuan; time steps are years."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.model.parameters import ModelParams, build_matched_policies
from src.model.stock_flow import StockFlowConfig, default_projects, simulate_stock_flow
from src.simulation.stock_prices import make_prices


N_PATHS = 96
YEARS = 30
FIRST_SEED = 330001
# Both stochastic sensitivities reuse the baseline price and decision draws.
DESIGNS = {
    "reference": ("reference", 1_275_000.0),
    "stress_recovery": ("stress_recovery", 1_275_000.0),
    "stochastic": ("stochastic", 1_275_000.0),
    "stochastic_50pct_cost": ("stochastic", 800_000.0),
    "stochastic_anchored": ("stochastic", 1_275_000.0),
}


def delivery_decomposition(panel, baseline, reliable_tpd):
    """Compare each project with the same project in the same seed's S0 path.

    A saved line is alive under the policy and already permanently exited under
    S0 in that year. Shared suppliers include all projects alive in both worlds.
    """
    keys = ["year", "project_id"]
    projected = ["state", "realized_delivery_t", "conditional_delivery_t"]
    left = panel.set_index(keys)[projected].sort_index()
    right = baseline.set_index(keys)[projected].sort_index()
    if not left.index.is_unique or not left.index.equals(right.index):
        raise ValueError("Policy and baseline must contain the same unique year/project rows.")
    alive = left.state.isin(["M", "N"])
    base_alive = right.state.isin(["M", "N"])
    if not left.state.eq("C").equals(right.state.eq("C")):
        raise ValueError("Commissioning schedules differ in a paired comparison.")
    saved = alive & right.state.eq("X")
    lost = left.state.eq("X") & base_alive
    common = alive & base_alive

    final_year = left.index.get_level_values("year").max()
    last = left.index.get_level_values("year") == final_year
    result = {
        "end_saved_lines_vs_S0": int(saved[last].sum()),
        "end_lost_lines_vs_S0": int(lost[last].sum()),
        "saved_project_years_vs_S0": int(saved.sum()),
        "lost_project_years_vs_S0": int(lost.sum()),
        "end_saved_contracted_reliable_tpd_vs_S0": float((saved & left.state.eq("M"))[last].sum() * reliable_tpd),
    }
    for col, label in (("realized_delivery_t", "realized"), ("conditional_delivery_t", "conditional")):
        saved_t = left.loc[saved, col].sum()
        lost_t = right.loc[lost, col].sum()
        common_change_t = (left.loc[common, col] - right.loc[common, col]).sum()
        net_t = left[col].sum() - right[col].sum()
        if not np.isclose(net_t, saved_t - lost_t + common_change_t, rtol=1e-10, atol=1e-7):
            raise AssertionError("Project-level delivery attribution does not add to the policy effect.")
        result[f"{label}_t_from_saved_lines"] = saved_t
        result[f"{label}_t_lost_with_exited_lines"] = lost_t
        result[f"{label}_t_change_on_shared_lines"] = common_change_t
    return result


def paired_statistics(replications, metrics, reference_policy="S0", compare_policies=("S1", "S2", "S12")):
    """Estimate policy minus reference means and two-sided pointwise 95% t intervals.

    The unit of replication is a complete independently seeded path. Never treat
    projects, years or the two policies of a pair as independent observations.
    """
    keys = ["scenario", "seed"]
    if replications.duplicated(keys + ["policy"]).any():
        raise ValueError("One replication per scenario, seed and policy is required.")
    reference = replications.loc[replications.policy.eq(reference_policy), keys + list(metrics)]
    lines = replications.loc[replications.policy.isin(compare_policies)]
    paired = lines.merge(reference, on=keys, how="left", validate="many_to_one",
                         suffixes=("", "_reference"))
    if paired[[c + "_reference" for c in metrics]].isna().any().any():
        raise ValueError("Every replication must have a matched reference policy.")
    records = []
    for (scenario, policy), group in paired.groupby(["scenario", "policy"], sort=False):
        count = len(group)
        if count < 2 or count != len(reference[reference.scenario.eq(scenario)]):
            raise ValueError("Matched intervals require at least two seeds and complete policy pairs.")
        critical = student_t.ppf(0.975, count - 1)
        for metric in metrics:
            delta = group[metric] - group[metric + "_reference"]
            mean = float(delta.mean())
            se = float(delta.std(ddof=1) / np.sqrt(count))
            records.append({"scenario": scenario, "policy": policy, "reference_policy": reference_policy, "metric": metric,
                            "n_paths": count, "mean_policy": group[metric].mean(),
                            "mean_reference": group[metric + "_reference"].mean(), "paired_mean": mean,
                            "mc_se": se, "mc_ci95_low": mean - critical * se,
                            "mc_ci95_high": mean + critical * se})
    return pd.DataFrame(records)


def _one_path_metrics(annual, p):
    end = annual.iloc[-1]
    return {
        "end_active_projects": end.active,
        "surviving_project_years": annual.active.sum(),
        "contracted_project_years": annual.retained.sum(),
        "end_contracted_projects": end.retained,
        "end_contracted_reliable_tpd": end.retained * p.reliable_daily_capacity_t_per_day,
        "total_commissionings": annual.commissioned.sum(),
        "total_permanent_exits": annual.new_exits.sum(),
        "total_contract_signings": annual.new_contracts.sum(),
        "total_contract_drops": annual.contract_drops.sum(),
        "total_permanent_exits_from_M": annual.contract_exits.sum(),
        "idle_project_years": annual.idle.sum(),
        "event_years": annual.called.sum(),
        "mean_conditional_supply_t_per_event": annual.conditional_supply_t.mean(),
        "mean_conditional_shortage_t_per_event": annual.conditional_shortage_t.mean(),
        "total_realized_delivery_t": annual.realized_supply_t.sum(),
        "total_realized_gross_support_yuan": annual.gross_support_yuan.sum(),
        "total_expected_gross_support_yuan": annual.expected_gross_support_yuan.sum(),
        "pv_emergency_welfare_yuan": np.dot(annual.emergency_welfare_yuan,
                                            (1. + p.discount_rate_per_year) ** -(annual.year + 1)),
    }


FLOW_COLUMNS = [
    "active_opening", "retained_opening", "commissioned", "new_exits", "contract_exits",
    "new_contracts", "contract_drops", "active", "normal", "retained", "not_yet", "exited_total",
    "idle", "called", "conditional_supply_t", "realized_supply_t", "conditional_shortage_t",
    "expected_gross_support_yuan", "gross_support_yuan",
]

EFFECT_METRICS = [
    "end_active_projects", "end_contracted_projects", "end_contracted_reliable_tpd", "total_permanent_exits",
    "surviving_project_years", "contracted_project_years",
    "mean_conditional_supply_t_per_event", "total_realized_delivery_t",
    "total_expected_gross_support_yuan", "total_realized_gross_support_yuan", "pv_emergency_welfare_yuan",
]
ATTRIBUTION_METRICS = [
    "end_saved_lines_vs_S0", "end_lost_lines_vs_S0", "end_saved_contracted_reliable_tpd_vs_S0",
    "saved_project_years_vs_S0", "lost_project_years_vs_S0",
    "realized_t_from_saved_lines", "realized_t_lost_with_exited_lines", "realized_t_change_on_shared_lines",
]


def _validate_annual(annual, p, n_projects):
    """Check both stock identities and the difference between event and standby tonnage."""
    checks = (
        annual.active == annual.active_opening + annual.commissioned - annual.new_exits,
        annual.retained == annual.retained_opening + annual.new_contracts - annual.contract_drops - annual.contract_exits,
        annual.active == annual.normal + annual.retained,
        annual.active + annual.exited_total + annual.not_yet == n_projects,
        annual.conditional_supply_t >= 0,
        annual.conditional_supply_t <= p.demand_gap_tonnes_per_event + 1e-7,
        annual.conditional_supply_t <= annual.retained * p.emergency_quantity_tonnes_per_event + 1e-7,
        np.isclose(annual.conditional_shortage_t + annual.conditional_supply_t, p.demand_gap_tonnes_per_event),
        np.isclose(annual.realized_supply_t, annual.called * annual.conditional_supply_t),
    )
    if not all(np.all(check) for check in checks):
        raise AssertionError("Annual participation, call or delivery accounts failed to close.")


def _design_runs(design, process, reference_support, n_paths, years, historical_prices, config,
                 *, lagged_information=False):
    projects = default_projects()
    p = replace(ModelParams(), reference_annual_support_yuan_per_project=reference_support)
    policies = build_matched_policies(p)
    paths, summaries = [], []
    for seed in range(FIRST_SEED, FIRST_SEED + n_paths):
        price_stream, behavior_stream = np.random.SeedSequence(seed).spawn(2)
        price_seed = int(price_stream.generate_state(1)[0])
        behavior_seed = int(behavior_stream.generate_state(1)[0])
        prices = historical_prices if historical_prices is not None else make_prices(process, years, price_seed)
        oil = prices.oil_index.to_numpy()
        coal = prices.coal_index.to_numpy()
        decision_signals = {}
        if lagged_information:
            # Before the first observed year, the only available signal is the
            # predeclared reference. Actual output uses this year's realized prices.
            decision_signals = {"decision_oil_index": np.r_[1., oil[:-1]],
                                "decision_coal_index": np.r_[1., coal[:-1]]}
        # Compute S0 first; its project IDs and event years are the paired counterfactual.
        baseline_panel = None
        baseline_called = None
        for policy_id in ("S0", "S1", "S2", "S12"):
            annual, panel = simulate_stock_flow(oil, coal, policies[policy_id], behavior_seed,
                                               config=config, projects=projects, params=p, **decision_signals)
            _validate_annual(annual, p, len(projects))
            if policy_id == "S0":
                baseline_panel = panel
                baseline_called = annual.called.to_numpy()
            elif not np.array_equal(annual.called, baseline_called):
                raise AssertionError("The same seed gave different event dates across contracts.")
            attrib = delivery_decomposition(panel, baseline_panel, p.reliable_daily_capacity_t_per_day)
            summaries.append({"scenario": design, "seed": seed, "policy": policy_id,
                              **_one_path_metrics(annual, p), **attrib})
            if historical_prices is None:
                path = annual[FLOW_COLUMNS].copy()
                path.insert(0, "year", annual.year.to_numpy() + 1)
                path.insert(0, "policy", policy_id)
                path.insert(0, "scenario", design)
                path["oil_index"] = oil
                path["coal_index"] = coal
                paths.append(path)
    return summaries, paths


def _summarize(replications):
    metrics = [c for c in replications if c not in ("scenario", "seed", "policy")]
    means = replications.groupby(["scenario", "policy"], sort=False)[metrics].mean().reset_index()
    means.insert(2, "n_paths", replications.seed.nunique())
    estimates = pd.concat([
        paired_statistics(replications, EFFECT_METRICS + ATTRIBUTION_METRICS),
        paired_statistics(replications, EFFECT_METRICS, reference_policy="S2", compare_policies=("S1",)),
    ], ignore_index=True)
    return means, estimates


def _write_tables(tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for filename, data in tables.items():
        data.to_csv(directory / filename, index=False, lineterminator="\n", float_format="%.10g")


def run_stock_experiments(output_dir, *, n_paths=N_PATHS, years=YEARS):
    """Rebuild portable synthetic scenarios, path means, paired comparisons and both SVGs."""
    from src.visualization.stock_figures import plot_stock_figures

    if n_paths < 2 or years < 1:
        raise ValueError("At least two replication seeds and one model year are required.")
    records, paths = [], []
    inventory = []
    for design, (process, support) in DESIGNS.items():
        config = StockFlowConfig(expectation_gain=0.) if design == "stochastic_anchored" else StockFlowConfig()
        summaries, annual = _design_runs(design, process, support, n_paths, years, None, config)
        records.extend(summaries)
        paths.extend(annual)
        inventory.append({"scenario": design, "price_process": process, "years": years,
                          "n_paths": n_paths, "first_seed": FIRST_SEED, "last_seed": FIRST_SEED + n_paths - 1,
                          "reference_support_yuan_per_project_year": support,
                          "expectation_gain": config.expectation_gain,
                          "uncertainty": "joint price, revision and call draws" if process == "stochastic"
                                          else "revision and call draws conditional on fixed prices"})
    replications = pd.DataFrame(records)
    means, effects = _summarize(replications)
    yearly = pd.concat(paths, ignore_index=True).groupby(["scenario", "policy", "year"], sort=False).mean().reset_index()
    # Keep exact topology of each pairing. Full annual ID panels can be regenerated from the seed.
    archive_cols = ["scenario", "seed", "policy", *EFFECT_METRICS, *ATTRIBUTION_METRICS]
    tables = {"designs.csv": pd.DataFrame(inventory), "policy_summary.csv": means,
              "paired_effects.csv": effects, "mean_paths.csv": yearly,
              "paired_replications.csv": replications[archive_cols]}
    output_dir = Path(output_dir)
    _write_tables(tables, output_dir / "tables")
    plot_stock_figures(output_dir / "tables", output_dir / "figures")
    return tables


def run_historical_replay(prices, output_dir, *, n_paths=N_PATHS):
    """Replay one observed history under contemporaneous and prior-year price information.

    Return the contemporaneous summary tables. The matched lagged-information
    tables are written beneath the same output directory in lagged_information/.
    """
    if n_paths < 2 or len(prices) < 1:
        raise ValueError("At least two replication seeds and one historical observation are required.")
    support = DESIGNS["reference"][1]
    destination = Path(output_dir)
    def replay(label, folder, *, lagged):
        records, _ = _design_runs(label, "historical", support, n_paths, len(prices), prices,
                                  StockFlowConfig(), lagged_information=lagged)
        means, effects = _summarize(pd.DataFrame(records))
        tables = {"policy_summary.csv": means, "paired_effects.csv": effects}
        _write_tables(tables, folder)
        return tables

    contemporaneous = replay("historical_replay", destination, lagged=False)
    replay("historical_replay_lagged", destination / "lagged_information", lagged=True)
    return contemporaneous
