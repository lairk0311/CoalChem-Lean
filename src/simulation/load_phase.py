"""Conditional one-revision drift and private incentives in the V3.5 game."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.load_response import LoadResponseGame
from src.model.parameters import ModelParams
from src.model.stock_flow import StockFlowConfig, _unit_margin
from src.simulation.capacity_experiments import POLICIES, PROJECTS
from src.simulation.stock_prices import COAL_REFERENCE_YUAN_PER_T, OIL_REFERENCE_USD_PER_BBL


WINDOW_DAYS = 30
DEMAND_T = 20_000.


def phase_tariffs(tables_dir):
    """Central 30-day, 20,000-tonne posted rates, fixed across dynamic diagnostics."""
    tariffs = pd.read_csv(Path(tables_dir) / "policy_summary.csv")
    selected = tariffs.loc[tariffs.window_days.eq(WINDOW_DAYS) & tariffs.demand_t.eq(DEMAND_T)].set_index("policy")
    return {policy: (selected.at[policy, "capacity_rate_yuan_per_tpd_year"],
                     selected.at[policy, "output_rate_yuan_per_t"]) for policy in POLICIES}


def phase_conditions(model):
    """Two fixed price environments; each starts at the ordinary reference loads."""
    coal = COAL_REFERENCE_YUAN_PER_T
    for condition, oil in (("reference", OIL_REFERENCE_USD_PER_BBL), ("low_oil", 65.)):
        margin = _unit_margin(oil / OIL_REFERENCE_USD_PER_BBL, coal / COAL_REFERENCE_YUAN_PER_T,
                              StockFlowConfig(), ModelParams())
        margin_panel = np.array([[margin]], dtype=float)
        base = model.normal_loads(margin_panel)
        yield condition, oil, coal, margin, model.event(margin_panel, base, WINDOW_DAYS, DEMAND_T)


def run_phase(tables_dir):
    """Use posted tariffs from the archived calibration and enumerate all admissible masks."""
    folder = Path(tables_dir)
    projects = pd.read_csv(PROJECTS)
    model = LoadResponseGame(projects)
    tariffs = phase_tariffs(folder)
    states, incentives = [], []
    for condition, oil, coal, margin, event in phase_conditions(model):
        cert = event.certified_full_tpd[0, 0]
        eligible = cert > 0
        eligible_mask = int(np.dot(eligible, 1 << np.arange(len(eligible))))
        market = event.market_delivery_t.sum()
        context = dict(condition=condition, oil_usd_per_bbl=oil, coal_yuan_per_t=coal,
                       unit_margin_yuan_t=margin, window_days=WINDOW_DAYS, demand_t=DEMAND_T,
                       market_delivery_t=market, eligible_mask=eligible_mask)
        for policy, (a, s) in tariffs.items():
            gain, choice = model.revision_probabilities(event, 0, a, s)
            for mask in np.flatnonzero(~(model.signed & ~eligible).any(axis=1)):
                signed = model.signed[mask]
                join = np.where(signed, 0., choice[0, mask]).sum() / len(signed)
                leave = np.where(signed, 1. - choice[0, mask], 0.).sum() / len(signed)
                common = dict(**context, policy=policy, mask=mask, n_signed=signed.sum())
                states.append({**common, "prob_join": join, "prob_leave": leave,
                               "prob_stay": 1. - join - leave, "net_drift": join - leave})
                # The same rivals define the incentive to join or to renew.
                for i in np.flatnonzero(eligible & ~signed):
                    project_id = projects.project_id.iat[i]
                    q = event.extra_by_plant[0, 0, mask | (1 << i), i]
                    net_gain = gain[0, mask, i]
                    # Algebraic break-even tariffs, holding the other posted rate and rivals fixed.
                    gap_yuan = -net_gain * model.capacities[i]
                    a_star = a + gap_yuan / cert[i]
                    s_star = s + gap_yuan / (model.call_probability * q) if q > 0 else np.nan
                    incentives.append({**common, "project_id": project_id, "own_contract_order_t": q,
                                       "own_certificate_tpd": cert[i], "normal_load": event.normal_load[0, 0, i],
                                       "gain_yuan_per_nameplate_tpy": net_gain,
                                       "prob_choose_m_if_selected": choice[0, mask, i],
                                       "capacity_rate_yuan_per_tpd_year": a, "output_rate_yuan_per_t": s,
                                       "capacity_rate_break_even_given_output_rate": a_star,
                                       "output_rate_break_even_given_capacity_rate": s_star})
    for name, records in (("phase_states", states), ("phase_incentives", incentives)):
        pd.DataFrame(records).to_csv(folder / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")
