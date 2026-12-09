"""National diesel shortage under frozen and prospectively redesigned CTL contracts."""
from dataclasses import asdict, replace
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.government_v37 import WelfareConfig
from src.model.industry_v36 import IndustryConfig
from src.model.projects_v37 import load_projects
from src.model.v36_prices import margin_chain
from src.simulation.industry_experiments import (
    POLICIES, TRAINING_PATHS, TRAIN_SEED, VALIDATION_PATHS, VALIDATION_SEED, YEARS,
)
from src.simulation.v37_experiments import CALIBRATION_SEED, _check_prices, draw_registered_panel
from src.simulation.v38_dispatch import frozen_dispatch, frozen_v37_designs
from src.simulation.v38_procurement import prepare_procurement
from src.simulation.v38_reporting import record_case


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/v38/hormuz.json"


def run_experiments(tables_dir, *, training_paths=TRAINING_PATHS, calibration_paths=TRAINING_PATHS,
                    validation_paths=VALIDATION_PATHS):
    if min(training_paths, calibration_paths, validation_paths) < 2:
        raise ValueError("Require at least two paths per independent sample.")
    plan = json.loads(CONFIG.read_text(encoding="utf-8"))
    industry, welfare = IndustryConfig(), WelfareConfig()
    projects = load_projects(plan["schedule"])
    dates = sorted({date.fromisoformat(s) for s in projects.target_date.dropna() if not s.endswith("-01-01")})
    samples = [(training_paths, TRAIN_SEED), (calibration_paths, CALIBRATION_SEED),
               (validation_paths, VALIDATION_SEED)]
    panels = [draw_registered_panel(YEARS, n, seed, projects, industry.call_probability, dates)
              for n, seed in samples]
    train, calibration, validation = panels
    if validation_paths == VALIDATION_PATHS:
        _check_prices(validation)
    chain = margin_chain(process=train.process, margin_basis=train.margin_basis)
    ref = ROOT / "results/v37/tables"
    prior = json.loads((ref / "assumptions.json").read_text(encoding="utf-8"))
    rates = np.array([prior["rate_menu"][name] for name in POLICIES])
    cases = [replace(industry, window_days=w["days"], demand_t=w["diesel_shortfall_t"])
             for w in plan["windows"]]
    tables = {key: [] for key in ("summary", "annual", "project_annual", "choices", "calibration", "rates", "paired")}
    references = {}
    comparisons = {cfg.window_days: {} for cfg in cases}
    official = ((training_paths, calibration_paths, validation_paths)
                == (TRAINING_PATHS, TRAINING_PATHS, VALIDATION_PATHS))
    for design, result, actions in frozen_v37_designs(projects, train, calibration, validation, rates,
                                                       industry, welfare, chain,
                                                       reference_dir=ref if official else None):
        for cfg in cases:
            stress = frozen_dispatch(projects, validation, result, cfg)
            references[cfg.window_days] = record_case(tables, "frozen", design, validation, projects,
                                                       result, stress, actions, rates, cfg, welfare,
                                                       references.get(cfg.window_days), comparisons[cfg.window_days])
            del stress
    del result, references
    print("Frozen contracts replayed at both horizons.", flush=True)
    for cfg in cases:
        for name, (a, s) in zip(POLICIES, rates):
            tables["rates"].append(dict(stage="frozen", window_days=cfg.window_days, design=name,
                                        capacity_rate=a, delivery_rate=s))
        menu, diagnostics, runs = prepare_procurement(projects, train, calibration, validation,
                                                      cfg, welfare, chain)
        for name, (a, s) in zip(POLICIES, menu):
            tables["rates"].append(dict(stage="redesigned", window_days=cfg.window_days, design=name,
                                        capacity_rate=a, delivery_rate=s))
        tables["calibration"].extend(diagnostics.assign(window_days=cfg.window_days).to_dict("records"))
        baseline, paired_paths = None, {}
        for design, result, actions in runs:
            baseline = record_case(tables, "redesigned", design, validation, projects, result, result,
                                   actions, menu, cfg, welfare, baseline, paired_paths)
        del result, baseline
        print(f"Redesigned {cfg.window_days}-day procurement validated.", flush=True)
    out = Path(tables_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    metadata = {**plan, "paths": {name: {"n": n, "seed": seed} for name, (n, seed) in
                                  zip(("training", "calibration", "validation"), samples)},
                "industry_reference": asdict(industry), "welfare": asdict(welfare),
                "years": YEARS.tolist(), "validation_call_draws": int(validation.called.sum())}
    (out / "assumptions.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
