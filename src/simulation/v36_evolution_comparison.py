"""Compare initial contract states using the actual annual V3.6 review rule."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.industry_v36 import IndustryConfig, load_projects, simulate_industry
from src.simulation.industry_experiments import (
    POLICIES, VALIDATION_PATHS, VALIDATION_SEED, YEARS, draw_panel, run_panel,
)


DIAGNOSTIC_MARGIN = -100.
DIAGNOSTIC_DRAWS = 2048
DIAGNOSTIC_SEED = 360941
INTERMEDIATE_START = ("ningmei", "yk_future")


def _startup_roster(projects):
    eligible = (projects.commission_year.to_numpy() < YEARS[0]) & (
        YEARS[0] < projects.first_unavailable_year.to_numpy()
    )
    can_declare = eligible & (projects.diesel_share.to_numpy() > 0)
    return eligible, can_declare


def _signed_fraction(alive, signed):
    counts = alive.sum(axis=-1)
    return np.divide(signed.sum(axis=-1), counts, out=np.zeros_like(counts, dtype=float), where=counts > 0)


def comparison_starts(projects, cfg, rates, validation_paths):
    """Stochastic annual participation for named initial declarations."""
    alive_initial, can_declare = _startup_roster(projects)
    declarations = {
        "none": np.zeros(len(projects), dtype=bool),
        "two": projects.project_id.isin(INTERMEDIATE_START).to_numpy(),
        "all_potential": can_declare,
    }
    panel = draw_panel(YEARS, validation_paths, VALIDATION_SEED, len(projects), cfg.call_probability)
    rows = []
    initial_count = int(alive_initial.sum())
    for start, chosen in declarations.items():
        chosen_ids = ";".join(projects.project_id[chosen])
        for policy, fees in rates.items():
            r = run_panel(panel, projects, fees, cfg, initial_signed=chosen)
            x = _signed_fraction(r["alive"], r["signed"])
            n_alive = r["alive"].sum(axis=2)
            n_signed = r["signed"].sum(axis=2)
            delta = r["commissioned"] & r["alive"]
            rows.append({
                "policy": policy, "start": start, "initial_declared_ids": chosen_ids,
                "year": int(YEARS[0]) - 1, "paths": validation_paths,
                "signed_share_mean": chosen.sum() / initial_count, "alive_mean": initial_count,
                "signed_mean": chosen.sum(), "economic_exit_mean": 0., "entry_mean": 0.,
            })
            for j, year in enumerate(YEARS):
                rows.append({
                    "policy": policy, "start": start, "initial_declared_ids": chosen_ids,
                    "year": int(year), "paths": validation_paths, "signed_share_mean": x[:, j].mean(),
                    "alive_mean": n_alive[:, j].mean(), "signed_mean": n_signed[:, j].mean(),
                    "economic_exit_mean": r["closed"][:, j].sum(axis=1).mean(),
                    "entry_mean": delta[:, j].sum(axis=1).mean(),
                })
    return pd.DataFrame(rows)


def conditional_drift(projects, cfg, rates):
    """Hold the current review margin fixed and enumerate initial plant identities."""
    alive_initial, can_declare = _startup_roster(projects)
    choices = np.asarray(list(product((False, True), repeat=int(can_declare.sum()))))
    masks = np.zeros((len(choices), len(projects)), dtype=bool)
    masks[:, can_declare] = choices
    count_initial = np.repeat(masks.sum(axis=1), DIAGNOSTIC_DRAWS)
    initial_share = count_initial / alive_initial.sum()
    hypothetical = np.repeat(masks, DIAGNOSTIC_DRAWS, axis=0)
    draws = np.random.default_rng(DIAGNOSTIC_SEED).random((DIAGNOSTIC_DRAWS, 1, len(projects)))
    uniforms = np.tile(draws, (len(masks), 1, 1))
    margins = np.full((len(hypothetical), 1), DIAGNOSTIC_MARGIN)
    call = np.zeros_like(margins, dtype=bool)
    shape = (len(masks), DIAGNOSTIC_DRAWS)
    rows = []
    for policy, fees in rates.items():
        r = simulate_industry(projects, YEARS[:1], margins, margins, margins, call, uniforms,
                              *fees, cfg, initial_signed=hypothetical)
        next_share = _signed_fraction(r["alive"], r["signed"])[:, 0]
        drift = (next_share - initial_share).reshape(shape)
        for j, mask in enumerate(masks):
            rows.append({
                "policy": policy, "year": int(YEARS[0]), "margin_yuan_per_t": DIAGNOSTIC_MARGIN,
                "initial_signed": int(mask.sum()), "initial_declared_ids": ";".join(projects.project_id[mask]),
                "initial_signed_share": mask.sum() / alive_initial.sum(), "draws": DIAGNOSTIC_DRAWS,
                "next_signed_share_mean": next_share.reshape(shape)[j].mean(),
                "drift_share": drift[j].mean(), "drift_mc_se": drift[j].std(ddof=1) / np.sqrt(DIAGNOSTIC_DRAWS),
                "alive_mean": r["alive"][:, 0].sum(axis=1).reshape(shape)[j].mean(),
                "eligible_mean": r["eligible"][:, 0].sum(axis=1).reshape(shape)[j].mean(),
                "potential_market_t_mean": r["potential_market_t"][:, 0].sum(axis=1).reshape(shape)[j].mean(),
            })
    return pd.DataFrame(rows)


def write_evolution_comparison(tables_dir, *, validation_paths=VALIDATION_PATHS):
    """Use the current central policy rates and the usual release output folder."""
    folder = Path(tables_dir)
    central = pd.read_csv(folder / "rates.csv").query("scenario == 'central'").set_index("policy")
    rates = {policy: tuple(central.loc[policy, ["capacity_rate", "delivery_rate"]]) for policy in POLICIES}
    projects = load_projects()
    cfg = IndustryConfig()
    frames = {
        "evolution_starts.csv": comparison_starts(projects, cfg, rates, validation_paths),
        "evolution_drift.csv": conditional_drift(projects, cfg, rates),
    }
    for name, table in frames.items():
        table.to_csv(folder / name, index=False, float_format="%.10g", lineterminator="\n")
    return frames
