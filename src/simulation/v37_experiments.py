"""Annual government procurement under dated Chinese CTL commissioning schedules."""
from dataclasses import asdict, replace
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.government_v37 import WelfareConfig
from src.model.industry_v36 import IndustryConfig, prepare_industry
from src.model.projects_v37 import SCHEDULES, load_projects
from src.model.v36_prices import margin_chain
from src.simulation.government_bellman import GovernmentBellman
from src.simulation.industry_experiments import (
    POLICIES, TRAINING_PATHS, TRAIN_SEED, VALIDATION_PATHS, VALIDATION_SEED, YEARS, draw_panel,
    summarize_delta,
)
from src.simulation.v37_reporting import report_experiments


ROOT = Path(__file__).resolve().parents[2]
V36_TABLES = ROOT / "results/v36/tables"
CALIBRATION_SEED = 360117


def _check_prices(panel):
    recorded = pd.read_csv(V36_TABLES / "prices.csv")
    np.testing.assert_array_equal(panel.years, recorded.year)
    for key in ("oil_mean", "coal_mean", "expected_margin", "realized_margin"):
        match = panel.prices[key]
        np.testing.assert_allclose(match[0], recorded[f"{key}_example"], rtol=1e-8, atol=1e-7)
        np.testing.assert_allclose(match.mean(axis=0), recorded[f"{key}_mean"], rtol=1e-8, atol=1e-7)


def draw_registered_panel(years, n_paths, seed, projects, call_probability, opening_dates):
    # Preserve the original ten projects' random numbers even after adding two firms.
    panel = draw_panel(years, n_paths, seed, 10, call_probability, opening_dates=opening_dates)
    shocks = []
    for slot in projects.review_slot:
        if slot < 10:
            shocks.append(panel.uniforms[:, :, slot])
        else:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 370812, int(slot)]))
            shocks.append(rng.random(panel.called.shape))
    return replace(panel, uniforms=np.stack(shocks, axis=2))


def _run_schedule(projects, panels, rates, industry, welfare, chain, dest):
    train, calibration, validation = [
        replace(panel, uniforms=panel.uniforms[:, :, projects.review_slot.to_numpy()])
        for panel in panels
    ]
    prepared = prepare_industry(projects, YEARS[0], rates, industry, margin_chain=chain)
    solver = GovernmentBellman(prepared, rates, industry, welfare)
    selection = solver.select(solver.explore(train), calibration)
    designs = {policy: solver.evaluate_fixed(validation, k) for k, policy in enumerate(POLICIES)}
    designs["adaptive"] = solver.evaluate(validation, selection.policy)
    tables = report_experiments(dest, validation, projects, designs, rates, industry, welfare)
    diagnostics = pd.DataFrame(selection.diagnostics)
    lifetimes = {name: (result["market_t"] + result["contract_t"]).sum(axis=(1, 2))
                 for name, (result, _) in designs.items()}
    return tables, diagnostics, lifetimes


def _write_csv(dest, name, frame):
    frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


def select_feasible_design(diagnostics):
    """Choose between the fitted feedback rule and keeping a fixed tariff, on calibration only."""
    choices = diagnostics.loc[diagnostics.feasible &
                              (diagnostics.selected | diagnostics.candidate.isin(POLICIES))]
    winner = choices.loc[choices.expected_welfare_npv_yuan.idxmax(), "candidate"]
    return "adaptive" if winner == "fitted" else winner


def run_experiments(tables_dir, *, training_paths=TRAINING_PATHS, calibration_paths=TRAINING_PATHS,
                    validation_paths=VALIDATION_PATHS):
    """Refit each public schedule on the same price, call and plant-specific histories."""
    if min(training_paths, calibration_paths, validation_paths) < 2:
        raise ValueError("Each simulation sample needs at least two paths.")
    assets = {name: load_projects(name) for name in SCHEDULES}
    primary = "table_targets"
    dates = sorted({date.fromisoformat(s) for roster in assets.values() for s in roster.target_date.dropna()
                    if not s.endswith("-01-01")})
    industry, welfare = IndustryConfig(), WelfareConfig()
    rate_table = pd.read_csv(V36_TABLES / "rates.csv").query("scenario == 'central'").set_index("policy")
    rates = rate_table.loc[list(POLICIES), ["capacity_rate", "delivery_rate"]].to_numpy()
    samples = ((training_paths, TRAIN_SEED), (calibration_paths, CALIBRATION_SEED),
               (validation_paths, VALIDATION_SEED))
    panels = [draw_registered_panel(YEARS, paths, seed, assets[primary], industry.call_probability, dates)
              for paths, seed in samples]
    if validation_paths == VALIDATION_PATHS:
        _check_prices(panels[-1])
    chain = margin_chain(process=panels[0].process, margin_basis=panels[0].margin_basis)
    out = Path(tables_dir)
    out.mkdir(parents=True, exist_ok=True)
    across = {k: [] for k in ("summary", "annual", "budget_calibration", "projects")}
    effects = []
    decisions = []
    for schedule, projects in assets.items():
        tables, calibration, deliveries = _run_schedule(
            projects, panels, rates, industry, welfare, chain, out if schedule == primary else None,
        )
        if schedule == primary:
            primary_tables = tables
            reference = deliveries
            _write_csv(out, "budget_calibration", calibration)
        for name in across:
            frame = calibration if name == "budget_calibration" else tables[name]
            across[name].append(frame.assign(schedule=schedule))
        winner = select_feasible_design(calibration)
        validation = tables["summary"].set_index("design").loc[winner]
        decisions.append({"schedule": schedule, "selected_design": winner,
                          "validation_actual_diesel_t": validation.actual_total_t,
                          "validation_expected_annual_spend_yuan": validation.expected_annual_spend_yuan,
                          "validation_expected_welfare_npv_yuan": validation.expected_welfare_npv_yuan})
        if schedule != primary:
            for design, delivered in deliveries.items():
                effects.append(summarize_delta({"schedule": schedule, "reference": primary, "design": design},
                                               "actual_total_t", delivered - reference[design]))
        print(f"{schedule}: {len(projects)} projects, {validation_paths} validation paths", flush=True)

    for name, parts in across.items():
        _write_csv(out, f"schedule_{name}", pd.concat(parts, ignore_index=True))
    _write_csv(out, "schedule_effects", pd.DataFrame(effects))
    _write_csv(out, "schedule_decision", pd.DataFrame(decisions))
    multipliers = {
        r.schedule: (float(r.multiplier) if pd.notna(r.multiplier) else None)
        for r in pd.concat(across["budget_calibration"]).query("selected").itertuples()
    }
    (out / "assumptions.json").write_text(json.dumps({
        "base_commit": "a1f9f003a31de75895f790baf3061c786ba1d57e",
        "previous_v37_commit": "88cab67ac4c8e058a3a59bccd7d5c4f6629cbf05",
        "project_register_as_of": "2026-11-30", "primary_schedule": primary,
        "schedules": {name: {a.project_id: a.target_date for a in roster.itertuples() if a.pipeline}
                      for name, roster in assets.items()},
        "yili_blend_share_of_nameplate": .3724, "no_yili_blending_share": 0.,
        "event_tender": "July 1, conditional on already in service; annual payments prorated",
        "years": YEARS.tolist(),
        "paths": {name: {"n": n, "seed": seed}
                  for name, (n, seed) in zip(("training", "budget_calibration", "validation"), samples)},
        "welfare": asdict(welfare), "industry": asdict(industry),
        "rate_menu": dict(zip(POLICIES, rates.tolist())), "terminal_government_value": 0,
        "selected_budget_multiplier": multipliers[primary],
        "schedule_budget_multipliers": multipliers,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return primary_tables
