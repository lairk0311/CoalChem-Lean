"""Trace the daily ordinary operating ledger of an actual simulated decision."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.v36_prices import simulate_prices, unit_contribution


def write_example_ledger(tables_dir, projects, baseline_s0, config, n_paths, price_seed):
    """Recreate S0 validation path zero; draw the original ensemble width every weekday."""
    project_id = "yk_future"
    ids = projects.project_id.to_list()
    chosen = [ids.index(project_id)]
    active = baseline_s0["alive"][0, 0]
    if not active[chosen[0]] and active.any():
        chosen.append(int(np.flatnonzero(active)[0]))
    day = simulate_prices([2027], n_paths, price_seed, trace_path=0)
    size = len(day["daily_dates"])
    oil, coal = day["trace_oil"], day["trace_coal"]
    margin = unit_contribution(oil, coal)
    frames, records = [], []
    for i in chosen:
        p = projects.iloc[i]
        k = float(p.design_capacity_tpy)
        u = baseline_s0["load"][0, 0, i]
        fixed = k * (config.idle_fixed_cost if u == 0 else config.active_fixed_cost) * active[i]
        prior = p.normal_load if p.commission_year < 2027 else 0.
        adjust = k * (config.switch_cost * abs(u-prior) + config.restart_cost * (prior == 0 and u > 0)) * active[i]
        np.testing.assert_allclose(fixed, baseline_s0["fixed_cost_yuan"][0, 0, i])
        np.testing.assert_allclose(adjust, baseline_s0["adjustment_cost_yuan"][0, 0, i])
        daily_variable = k / size * (u * margin - .5 * config.reference_margin / p.normal_load * u**2)
        cash = daily_variable - fixed / size
        cash[0] -= adjust
        cumulative = np.cumsum(cash)
        peak = np.maximum.accumulate(np.r_[0., cumulative])[1:]
        drawdown = peak - cumulative
        annual = baseline_s0["ordinary_cash_yuan"][0, 0, i]
        np.testing.assert_allclose(cumulative[-1], annual, atol=.001, rtol=1.e-11)
        frames.append(pd.DataFrame({
            "date": day["daily_dates"], "project_id": p.project_id, "oil_usd_per_bbl": oil,
            "coal_yuan_per_t": coal, "margin_yuan_per_t": margin, "load": u,
            "ordinary_output_t": k * u / size, "variable_contribution_yuan": daily_variable,
            "fixed_cost_yuan": fixed / size, "adjustment_cost_yuan": np.r_[adjust, np.zeros(size-1)],
            "ordinary_cash_yuan": cash, "cumulative_cash_yuan": cumulative, "drawdown_yuan": drawdown,
        }))
        records.append(dict(validation_path=0, price_seed=price_seed, validation_paths=n_paths,
                            policy="S0", year=2027, project_id=p.project_id, alive=bool(active[i]),
                            load=u, calendar_days=size, negative_cash_days=int((cash < 0.).sum()),
                            max_drawdown_yuan=drawdown.max(), fixed_cost_yuan=fixed,
                            adjustment_cost_yuan=adjust, ledger_ordinary_cash_yuan=cumulative[-1],
                            engine_ordinary_cash_yuan=annual, reconciliation_gap_yuan=cumulative[-1] - annual))
    target = Path(tables_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily_ledger", pd.concat(frames)), ("daily_ledger_summary", pd.DataFrame(records))):
        frame.to_csv(target / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")
