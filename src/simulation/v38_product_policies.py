"""Annual procurement for the dated finished-product fleet, with disjoint policy samples."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.government_v37 import WelfareConfig
from src.model.v36_prices import margin_chain
from src.model.v38_product_operations import ProductOperations, ProductConfig
from src.simulation.industry_experiments import (
    POLICIES,
    YEARS,
    TRAIN_SEED,
    TRAINING_PATHS,
    VALIDATION_SEED,
    VALIDATION_PATHS,
    draw_panel,
)
from src.simulation.v37_experiments import CALIBRATION_SEED, _check_prices
from src.simulation.v38_product_calendar import CONFIG, load_projects, annual_shortfall


WELFARE = WelfareConfig()
MILLION = 1e6
# Multipliers price the annual expected budget, in yuan per yuan spent.
MULTIPLIERS = (0.0, 2.0, 8.0, 32.0, 128.0, 512.0)


def accounts(row, call_probability):
    cost = row["expected_spend_yuan"].sum(axis=1)
    marginal_supply = (row["market_t"] + row["contract_t"]).sum(axis=1)
    reward = (
        call_probability
        * (
            WELFARE.avoided_loss_per_t * row["total_t"].sum(axis=1)
            - WELFARE.emergency_resource_cost_per_t * marginal_supply
        )
        - row["readiness_cost_yuan"].sum(axis=1)
        - WELFARE.finance_cost_share * cost
    )
    return reward, cost


def trajectory(engine, panel, rates, policy):
    n = panel.called.shape[0]
    state = engine.start(n)
    previous = np.full(n, -1, dtype=int)
    for t in range(len(panel.years)):
        action = (
            np.full(n, policy, dtype=int)
            if isinstance(policy, (int, np.integer))
            else policy(t, state, panel, previous)
        )
        next_state, row = engine.step(state, t, panel, rates[action, 0], rates[action, 1])
        reward, cost = accounts(row, engine.cfg.call_probability)
        switched = (previous >= 0) & (action != previous)
        yield state, row, action, reward - WELFARE.switch_cost * switched, cost, switched
        previous, state = action, next_state


def fixed_spend(engine, panel, terms):
    rates = np.asarray(terms).reshape(1, 2)
    return np.mean([cost.mean() for _, _, _, _, cost, _ in trajectory(engine, panel, rates, 0)])


def fit_menu(engine, panel):
    """Bracket the tariff and retain an independently calibrated affordable trial."""
    menu = np.zeros((4, 2))
    for k in (1, 2, 3):
        if k == 3:
            direction = (menu[1] + menu[2]) / 2
        else:
            direction = np.array([4000.0, 0.0]) if k == 1 else np.array([0.0, 2000.0])
        lo, hi = 0.0, 1.0
        for _ in range(24):
            if fixed_spend(engine, panel, hi * direction) >= WELFARE.gross_budget_per_year:
                break
            lo, hi = hi, hi * 2
        else:
            raise RuntimeError("Unable to bracket the procurement budget.")
        for _ in range(18):
            mid = (lo + hi) / 2
            if fixed_spend(engine, panel, mid * direction) <= WELFARE.gross_budget_per_year:
                lo = mid
            else:
                hi = mid
        menu[k] = lo * direction
    return menu


def features(t, state, panel, capacity):
    """Only information observable at the start of the year is admissible."""
    m = np.clip(panel.prices["expected_margin"][:, t] / 1500.0, -6.0, 6.0)
    closed = np.einsum("ij,j->i", state.closed, capacity)
    loss = np.einsum("ij,j->i", state.loss, capacity)
    load = np.einsum("ij,j->i", state.load, capacity)
    return np.column_stack(
        (np.ones_like(m), m, m * m, np.maximum(-m, 0), closed, load, loss, m * closed, m * load, m * loss)
    )


def explore(engine, panel, rates, capacity):
    """Off-policy trajectory plus one-year paired counterfactual transitions at every state."""
    n = len(panel.called)
    state = engine.start(n)
    rng = np.random.default_rng(381901)
    bank = []
    for t in range(len(panel.years)):
        x = features(t, state, panel, capacity)
        # Store a projection operator, shared across actions and budget multipliers.
        projector = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.01, x.T)
        steps = []
        for k in range(4):
            after, row = engine.step(state, t, panel, *rates[k])
            reward, spend = accounts(row, engine.cfg.call_probability)
            nx = features(t + 1, after, panel, capacity) if t + 1 < len(panel.years) else None
            steps.append((reward / MILLION, spend / MILLION, nx))
        bank.append((projector, steps))
        actions = rng.integers(4, size=n)
        actions[: n // 2] = np.arange(n // 2) % 4
        state, _ = engine.step(state, t, panel, rates[actions, 0], rates[actions, 1])
    return bank


def fit_feedback(bank, multiplier, capacity):
    beta = [None] * len(bank)
    change = WELFARE.switch_cost / MILLION
    for t in reversed(range(len(bank))):
        projector, steps = bank[t]
        targets = []
        for k, (reward, spend, nx) in enumerate(steps):
            # The budget is undiscounted, whereas operating welfare is discounted.
            target = reward - multiplier * spend / WELFARE.discount**t
            if nx is not None:
                follow = nx @ beta[t + 1] - change * (np.arange(4) != k)
                target = target + WELFARE.discount * np.max(follow, axis=1)
            targets.append(target)
        beta[t] = projector @ np.column_stack(targets)

    def choose(t, state, panel, previous):
        values = features(t, state, panel, capacity) @ beta[t]
        switches = (previous[:, None] >= 0) & (previous[:, None] != np.arange(4))
        return (values - change * switches).argmax(axis=1)

    return choose


def score(engine, panel, rates, policy):
    spend, welfare = 0.0, 0.0
    for t, (_, _, _, reward, cost, _) in enumerate(trajectory(engine, panel, rates, policy)):
        spend += cost.mean()
        welfare += WELFARE.discount**t * reward.mean()
    return spend / len(panel.years), welfare


def designs(engine, train, calibration, capacity):
    rates = fit_menu(engine, calibration)
    bank = explore(engine, train, rates, capacity)
    candidates = [(name, i, None) for i, name in enumerate(POLICIES)]
    candidates += [("feedback", fit_feedback(bank, m, capacity), m) for m in MULTIPLIERS]
    diagnostics = []
    highest = -np.inf
    selected = 0
    for index, (name, candidate, multiplier) in enumerate(candidates):
        cost, value = score(engine, calibration, rates, candidate)
        feasible = cost <= WELFARE.gross_budget_per_year + 0.01
        # Report the annual feedback candidate separately from the ex ante commitment winner.
        if name == "feedback" and feasible and value > highest:
            highest, selected = value, index
        fixed = name in POLICIES
        diagnostics.append(
            dict(
                design=name,
                multiplier=multiplier,
                expected_spend_yuan=cost,
                welfare_npv_yuan=value,
                feasible=feasible,
                capacity_rate=rates[index, 0] if fixed else None,
                delivery_rate=rates[index, 1] if fixed else None,
            )
        )
    winner = max(
        (i for i, d in enumerate(diagnostics) if d["feasible"]),
        key=lambda i: diagnostics[i]["welfare_npv_yuan"],
    )
    for i, item in enumerate(diagnostics):
        item["selected"] = i == selected
        item["selected_overall"] = i == winner
    return rates, candidates[selected][1], diagnostics


def run_experiments(dest):
    from .v38_product_reporting import record

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    projects = load_projects(cfg["reserve_opening_years"]["baseline"])
    annual_gap = annual_shortfall(cfg["national_balance_wan_tpy"]) * 10_000
    weights = np.asarray([p.capacity_wan_tpy for p in projects])
    weights /= weights.sum()
    dates = sorted({p.entry_date for p in projects if p.entry_date})
    samples = (
        (TRAINING_PATHS, TRAIN_SEED),
        (TRAINING_PATHS, CALIBRATION_SEED),
        (VALIDATION_PATHS, VALIDATION_SEED),
    )
    config = ProductConfig()
    panels = [
        draw_panel(YEARS, n, seed, len(projects), config.call_probability, opening_dates=dates)
        for n, seed in samples
    ]
    train, calibration, validation = panels
    _check_prices(validation)
    tables = {
        name: [] for name in ("annual", "projects", "summary", "choices", "budget", "prices", "exit_example")
    }
    for t, year in enumerate(YEARS):
        row = {"year": year}
        for commodity in ("oil", "coal"):
            price = validation.prices[commodity + "_mean"][:, t]
            row[commodity + "_mean"] = price.mean()
            row[commodity + "_p10"], row[commodity + "_p90"] = np.quantile(price, [0.1, 0.9])
        tables["prices"].append(row)
    chain = margin_chain()
    for days in (30, 90):
        print(f"Calibrating {days}-day finished-product contracts.", flush=True)
        engine = ProductOperations(projects, YEARS, days, chain, config)
        rates, feedback, budget = designs(engine, train, calibration, weights)
        tables["budget"].extend(dict(window_days=days, **r) for r in budget)
        reference = []
        for name, rule in [*zip(POLICIES, range(4)), ("adaptive", feedback)]:
            record(
                name,
                engine,
                validation,
                projects,
                rates,
                rule,
                days,
                annual_gap * days / 365,
                reference,
                tables,
            )
        print(f"Validated {days}-day contracts on {len(validation.called)} paths.", flush=True)
    for name, rows in tables.items():
        if name == "exit_example" and not rows:
            frame = pd.DataFrame(
                columns=[
                    "window_days",
                    "design",
                    "year",
                    "event",
                    "path_index",
                    "project_id",
                    "policy",
                    "prior_cash_yuan",
                    "prior_ordinary_cash_yuan",
                    "prior_payment_yuan",
                    "S0_prior_cash_yuan",
                    "alive",
                    "S0_alive",
                    "continuation_over_exit_per_tpy",
                ]
            )
        else:
            frame = pd.DataFrame(rows)
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    used = (
        "product_share",
        "reference_margin",
        "low_factor",
        "switch_cost",
        "restart_cost",
        "cold_restart_days",
        "market_extra_days",
        "event_switch_cost",
        "event_restart_cost",
        "active_fixed_cost",
        "idle_fixed_cost",
        "salvage",
        "discount",
        "maintenance_cost",
        "call_probability",
    )
    metadata = dict(
        years=YEARS.tolist(),
        samples=dict(zip(("training", "calibration", "validation"), samples)),
        welfare=asdict(WELFARE),
        operations={key: getattr(config, key) for key in used},
        annual_gap_t=annual_gap,
        window_days=[30, 90],
        reserve_calendar="baseline",
        multipliers=MULTIPLIERS,
        regression_ridge=0.01,
        exploration_seed=381901,
        prices="V3.6 anchored process, historical validation mean and path 0 reconciled.",
        common_outcomes="Shared price and call paths. Physical volumes assume a call in each counterfactual year. Cash and subsequent losses settle only the actual annual Bernoulli draw.",
        dynamic="Ridge fitted finite-horizon Bellman; candidate actions share a common explorer state and realized prices. Each next-action fit uses only information available at its decision. Four fixed and multiple feedback candidates are evaluated on independent calibration paths. The best affordable feedback is reported as adaptive (fallback S0); selected_overall additionally admits fixed commitments.",
        welfare_scope="Planning-weighted value of all domestic product delivered against the gap, less real emergency costs on extra tonnes, readiness cost, financing friction and switching cost. Sectoral emergency-procurement objective; no separate valuation of the entire national economy.",
    )
    (dest / "assumptions.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
