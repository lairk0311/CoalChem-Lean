"""Ex ante calibration of contracts for a specified emergency service requirement."""
import numpy as np
import pandas as pd

from src.model.industry_v36 import prepare_industry
from src.simulation.government_bellman import GovernmentBellman, MULTIPLIERS
from src.simulation.industry_experiments import POLICIES, expected_payments, run_panel


# Include higher shadow prices for a large national shortage. All candidates use
# the same training bank and independent budget-calibration sample.
BUDGET_MULTIPLIERS = (*MULTIPLIERS, 2., 4., 8., 16., 32., 64., 128., 256.)


def _budget_scale(spend, budget):
    """Fit a nonnegative tariff from the feasible side of a participation jump."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Expected a finite nonnegative procurement ceiling.")
    if budget == 0:
        return 0.
    lower, upper = 0., 1.
    for _ in range(25):
        outlay = spend(upper)
        if outlay >= budget:
            if outlay == budget:
                return upper
            break
        lower, upper = upper, 2 * upper
    else:
        raise ValueError("The calibration paths cannot bracket the requested procurement budget.")
    # Spend changes discretely when another plant signs. Keep the affordable
    # tariff even if the other side of that jump happens to be closer in yuan.
    for _ in range(24):
        midpoint = (lower + upper) / 2
        outlay = spend(midpoint)
        if outlay <= budget:
            lower = midpoint
            if budget - outlay <= .0001 * budget:
                break
        else:
            upper = midpoint
    return lower


def _calibrate_menu(projects, panel, industry, welfare):
    rates = np.zeros((len(POLICIES), 2))
    for index, direction in enumerate(((4000., 0.), (0., 22000.), None), start=1):
        # The mix follows the V3.6 recipe: half of each single instrument
        # defines a ray, then the total scale accounts for endogenous take-up.
        direction = (rates[1] + rates[2]) / 2 if direction is None else np.asarray(direction)

        def spending(scale):
            terms = scale * direction
            result = run_panel(panel, projects, terms, industry)
            capacity, delivery = expected_payments(result, terms, industry.call_probability)
            return float((capacity + delivery).mean())

        scale = _budget_scale(spending, welfare.gross_budget_per_year)
        rates[index] = direction * scale
    return rates


def prepare_procurement(projects, train, calibration, validation, industry, welfare, chain):
    """Return the tariff menu, ex ante diagnostics and five held-out fleet simulations.

    All menus use the same budget sample. S0 costs zero; every active fixed
    tariff approaches the budget from below. The government's fitted rule can
    leave budget unused. No held-out outcome prices a contract or selects a rule.
    Conditional event volumes are potential_market_t and potential_contract_t on
    every path-year, including paths without an ordinary annual call draw.
    """
    rates = _calibrate_menu(projects, calibration, industry, welfare)
    engine = prepare_industry(projects, train.years[0], rates, industry, margin_chain=chain)
    solver = GovernmentBellman(engine, rates, industry, welfare)
    selection = solver.select(solver.explore(train), calibration, multipliers=BUDGET_MULTIPLIERS)
    diagnostics = pd.DataFrame(selection.diagnostics)
    diagnostics["capacity_rate"] = np.nan
    diagnostics["delivery_rate"] = np.nan
    diagnostics["train_expected_spend_yuan"] = np.nan
    for action, name in enumerate(POLICIES):
        fixed = diagnostics.candidate.eq(name)
        diagnostics.loc[fixed, ["capacity_rate", "delivery_rate"]] = rates[action]
        result, _ = solver.evaluate_fixed(train, action)
        capacity, delivery = expected_payments(result, rates[action], industry.call_probability)
        diagnostics.loc[fixed, "train_expected_spend_yuan"] = (capacity + delivery).mean()
    diagnostics["budget_yuan"] = welfare.gross_budget_per_year
    diagnostics["calibration_budget_gap_yuan"] = welfare.gross_budget_per_year - diagnostics.annual_expected_gross_spend_yuan
    candidates = diagnostics[diagnostics.feasible & (diagnostics.selected | diagnostics.candidate.isin(POLICIES))]
    winner = candidates.expected_welfare_npv_yuan.idxmax()
    diagnostics["selected_overall"] = diagnostics.index == winner

    def held_out_designs():
        for action, name in enumerate(POLICIES):
            result, chosen = solver.evaluate_fixed(validation, action)
            yield name, result, chosen
        result, chosen = solver.evaluate(validation, selection.policy)
        yield "adaptive", result, chosen

    return rates, diagnostics, held_out_designs()

