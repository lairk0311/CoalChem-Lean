"""Enumerate eight-project configurations and test individual contract deviations."""

from pathlib import Path

import pandas as pd

from src.model.parameters import build_matched_policies
from src.model.two_type import make_types, state_accounts


def integer_incentives(params, policy, types, rule):
    """Evaluate operating-state deliveries and annual gains from one entry or exit.

    Each entrant takes its own effect on dispatch into account. Forgoing M yields
    the type's normal N payoff, which is independent of other firms' choices.
    """
    n_low, n_high = (group.count for group in types)
    states = {
        (k_low, k_high): state_accounts(params, policy, types, (k_low / n_low, k_high / n_high), rule)
        for k_low in range(n_low + 1) for k_high in range(n_high + 1)
    }
    rows = []
    for (k_low, k_high), state in states.items():
        gains = {
            "entry_gain_low": states[k_low + 1, k_high]["payoff_gap_low"] if k_low < n_low else None,
            "entry_gain_high": states[k_low, k_high + 1]["payoff_gap_high"] if k_high < n_high else None,
            "exit_gain_low": -state["payoff_gap_low"] if k_low else None,
            "exit_gain_high": -state["payoff_gap_high"] if k_high else None,
        }
        best_gain = max(value for value in gains.values() if value is not None)
        # Absolute numeric tolerance, in yuan per project-year, for indifference.
        rows.append({
            "policy_id": policy.policy_id, "rule": rule, "k_low": k_low, "k_high": k_high,
            "delivery_low": state["delivery_low"], "delivery_high": state["delivery_high"],
            "supply_tonnes": state["aggregate_supply"], "shortage_tonnes": state["shortage"],
            **gains, "best_deviation_gain_yuan_per_year": best_gain,
            "no_profitable_switch": best_gain <= 1e-7, "strict_equilibrium": best_gain < -1e-7,
        })
    return pd.DataFrame(rows)


def export_integer_incentives(params, paired_design, output_dir: Path):
    paired_params, paired_h, variable_spread = paired_design
    cases = [
        ("homogeneous", params, 0.0, 0.0, "proportional"),
        ("cost_dispersion_5pct", params, 0.05, 0.0, "proportional"),
        ("paired_dispatch", paired_params, paired_h, variable_spread, "proportional"),
        ("paired_dispatch", paired_params, paired_h, variable_spread, "merit"),
    ]
    frames = []
    for case, config, h, spread, rule in cases:
        types = make_types(config, h, spread)
        for policy in build_matched_policies(params).values():
            frame = integer_incentives(config, policy, types, rule)
            frames.append(frame.assign(case=case, h=h, variable_cost_spread=spread,
                                       demand_tonnes=config.demand_gap_tonnes_per_event))
    pd.concat(frames, ignore_index=True).to_csv(output_dir / "integer_incentives.csv",
                                                index=False, lineterminator="\n")
