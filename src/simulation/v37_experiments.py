"""Run the annual government policy and four permanent-policy controls."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.government_v37 import WelfareConfig
from src.model.industry_v36 import IndustryConfig, load_projects, prepare_industry
from src.model.v36_prices import margin_chain
from src.simulation.industry_experiments import (
    POLICIES, TRAINING_PATHS, TRAIN_SEED, VALIDATION_PATHS, VALIDATION_SEED, YEARS, draw_panel, run_panel,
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


def run_experiments(tables_dir, *, training_paths=TRAINING_PATHS, calibration_paths=TRAINING_PATHS,
                    validation_paths=VALIDATION_PATHS):
    """Use V3.6 physical and policy parameters and distinct fit/tune/test histories."""
    from src.simulation.government_bellman import GovernmentBellman

    if min(training_paths, calibration_paths, validation_paths) < 2:
        raise ValueError("Each simulation sample needs at least two paths.")
    projects = load_projects()
    industry = IndustryConfig()
    welfare = WelfareConfig()
    rate_table = pd.read_csv(V36_TABLES / "rates.csv").query("scenario == 'central'").set_index("policy")
    rates = rate_table.loc[list(POLICIES), ["capacity_rate", "delivery_rate"]].to_numpy()

    def panel(paths, seed):
        return draw_panel(YEARS, paths, seed, len(projects), industry.call_probability)

    train = panel(training_paths, TRAIN_SEED)
    calibration = panel(calibration_paths, CALIBRATION_SEED)
    validation = panel(validation_paths, VALIDATION_SEED)
    prepared = prepare_industry(projects, YEARS[0], rates, industry,
                                margin_chain=margin_chain(process=train.process, margin_basis=train.margin_basis))
    solver = GovernmentBellman(prepared, rates, industry, welfare)
    exploration = solver.explore(train)
    selection = solver.select(exploration, calibration)
    adaptive, actions = solver.evaluate(validation, selection.policy)
    designs = {policy: (run_panel(validation, projects, rates[k], industry),
                        np.full(validation.called.shape, k, dtype=int))
               for k, policy in enumerate(POLICIES)}
    designs["adaptive"] = adaptive, actions
    archived = None
    if validation_paths == VALIDATION_PATHS:
        _check_prices(validation)
        archived = pd.read_csv(V36_TABLES / "levels.csv")
    out = Path(tables_dir)
    tables = report_experiments(out, validation, projects, designs, rates, industry, welfare,
                                published_levels=archived)
    pd.DataFrame(selection.diagnostics).to_csv(out / "budget_calibration.csv", index=False,
                                               float_format="%.10g", lineterminator="\n")
    multiplier = selection.multiplier
    (out / "assumptions.json").write_text(json.dumps({
        "base_commit": "a1f9f003a31de75895f790baf3061c786ba1d57e",
        "years": YEARS.tolist(),
        "paths": {
            "training": {"n": training_paths, "seed": TRAIN_SEED},
            "budget_calibration": {"n": calibration_paths, "seed": CALIBRATION_SEED},
            "validation": {"n": validation_paths, "seed": VALIDATION_SEED},
        },
        "welfare": asdict(welfare), "industry": asdict(industry),
        "rate_menu": dict(zip(POLICIES, rates.tolist())), "terminal_government_value": 0,
        "selected_budget_multiplier": (float(multiplier) if multiplier is not None and np.isfinite(multiplier) else None),
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return tables
