"""Conditional event deliveries and paired comparisons, with an independent path as sampling unit."""
import numpy as np

from src.simulation.industry_experiments import POLICIES, summarize_delta


def record_case(tables, scenario, design, panel, projects, original, stress, actions, rates,
                industry, welfare, baseline, comparisons):
    """Append statistics; return S0's site deliveries for comparisons on identical paths and years."""
    days, demand = industry.window_days, industry.demand_t
    tags = {"stage": scenario, "window_days": int(days), "demand_t": demand, "design": design}
    cert = stress["certificate_tpd"]
    market, contract = stress["potential_market_t"], stress["potential_contract_t"]
    delivered = market + contract
    if (any(not np.isfinite(x).all() or (x < -1e-8).any() for x in (cert, market, contract))
            or (delivered.sum(axis=2) > demand + 1e-7).any()
            or (contract > cert * days + 1e-7).any()
            or (delivered[~original["alive"]] > 1e-8).any()):
        raise ArithmeticError("Deliveries must be feasible, within the shortage and the certified contract ceiling.")
    if design == "S0":
        baseline = delivered
    elif baseline is None:
        raise ValueError("Record the paired S0 first.")
    difference = delivered - baseline
    projected = {name: values.sum(axis=2) for name, values in {
        "certified_tpd": cert, "market_t": market, "contract_t": contract, "total_t": delivered,
        "alive_projects": original["alive"], "signed_projects": original["signed"],
        "entries": original["commissioned"] & original["alive"],
        "closed": original["closed"], "retired": original["retired"],
    }.items()}
    total = projected["total_t"]
    projected["certified_t"] = days * projected["certified_tpd"]
    projected["coverage"] = total / demand
    projected["shortfall_t"] = np.maximum(demand - total, 0.)
    projected["full_delivery_share"] = total >= demand - 1e-6
    projected["zero_delivery_share"] = total <= 1e-6
    annual_fee = original["capacity_payment_yuan"].sum(axis=2)
    event_payment = rates[actions, 1] * projected["contract_t"]
    projected["capacity_payment_yuan"] = annual_fee
    projected["if_called_spend_yuan"] = annual_fee + event_payment
    projected["stress_expected_spend_yuan"] = annual_fee + industry.call_probability * event_payment
    projected["original_expected_spend_yuan"] = (annual_fee + industry.call_probability * rates[actions, 1]
                                                   * original["potential_contract_t"].sum(axis=2))
    settled = annual_fee + panel.called * event_payment
    projected["sampled_spend_yuan"] = settled
    paired = difference.sum(axis=2)
    switched = np.zeros_like(actions, dtype=bool)
    switched[:, 1:] = actions[:, 1:] != actions[:, :-1]
    net = (industry.call_probability * (welfare.avoided_loss_per_t - welfare.emergency_resource_cost_per_t)
           * total - original["readiness_cost_yuan"].sum(axis=2) - welfare.switch_cost * switched
           - welfare.finance_cost_share * projected["stress_expected_spend_yuan"])
    path_metrics = {k: projected[k].mean(axis=1) for k in (
        "total_t", "certified_tpd", "contract_t", "stress_expected_spend_yuan",
    )}
    path_metrics["stress_welfare_npv_yuan"] = net @ (welfare.discount ** np.arange(total.shape[1]))
    for reference, other in comparisons.items():
        for key, value in path_metrics.items():
            tables["paired"].append(summarize_delta({**tags, "reference": reference},
                                                    key, value - other[key]))
    comparisons[design] = path_metrics

    def row(values, deltas):
        estimate = summarize_delta({}, "extra", deltas)
        return {**tags, **{k: float(v.mean()) for k, v in values.items()},
                "extra_vs_S0_t": estimate["mean"], "extra_vs_S0_lo": estimate["lo"],
                "extra_vs_S0_hi": estimate["hi"]}

    summary = row(projected, paired.mean(axis=1))
    # Equal-weight path-years. Average exactly the largest ceil(5%) observations including ties.
    upper_n = max(1, int(np.ceil(.05 * settled.size)))
    summary.update(validation_paths=len(total), years=len(panel.years),
                   stress_welfare_npv_yuan=path_metrics["stress_welfare_npv_yuan"].mean(),
                   sampled_over_budget_share=float(np.mean(settled > welfare.gross_budget_per_year)),
                   sampled_worst5pct_spend_yuan=float(np.partition(settled.ravel(), -upper_n)[-upper_n:].mean()))
    tables["summary"].append(summary)
    for t, year in enumerate(panel.years):
        annual = row({k: v[:, t] for k, v in projected.items()}, paired[:, t])
        annual["year"] = int(year)
        tables["annual"].append(annual)
        if design == "adaptive":
            previous = actions[:, t-1] if t else actions[:, 0]
            for code, name in enumerate(POLICIES):
                tables["choices"].append({**tags, "year": int(year), "policy": name,
                                          "share": float((actions[:, t] == code).mean()),
                                          "switched_share": float((actions[:, t] != previous).mean())})

    site_metrics = {
        "alive_share": original["alive"], "signed_share": original["signed"], "certified_tpd": cert,
        "market_t": market, "contract_t": contract, "total_t": delivered, "extra_vs_S0_t": difference,
    }
    means = {k: a.mean(axis=0) for k, a in site_metrics.items()}
    for t, year in enumerate(panel.years):
        for i, site in enumerate(projects.itertuples(index=False)):
            tables["project_annual"].append({**tags, "year": int(year), "project_id": site.project_id,
                                            **{k: a[t, i] for k, a in means.items()}})
    return baseline
