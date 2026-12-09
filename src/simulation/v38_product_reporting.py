"""Matched path-year and site accounts for government and enterprise outcomes."""

import numpy as np
from scipy.stats import t as student_t

from src.simulation.industry_experiments import POLICIES


def paired(values):
    n = len(values)
    avg = float(values.mean())
    width = student_t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return {"extra_vs_S0_t": avg, "extra_vs_S0_lo": avg - width, "extra_vs_S0_hi": avg + width}


def record(design, engine, panel, projects, rates, rule, days, gap, baseline, tables):
    from .v38_product_policies import trajectory, WELFARE

    cap = np.asarray([p.capacity_wan_tpy * 10000 for p in projects])
    diff, coverages, values = [], [], []
    path_pv = np.zeros(len(panel.called))
    key = {"window_days": days, "design": design}
    cases = set()
    closest = None
    previous_cash = np.zeros((len(path_pv), len(cap)))
    previous_ordinary = previous_cash.copy()
    previous_payment = previous_cash.copy()
    for t, (_, r, actions, reward, expected_cost, switched) in enumerate(
        trajectory(engine, panel, rates, rule)
    ):
        year = panel.years[t]
        alive = r["alive"].astype(bool)
        built = r["built"].astype(bool)
        if design == "S0":
            baseline.append((alive.copy(), r["total_t"].copy(), previous_cash.copy()))
        ref_alive, ref_delivery, ref_cash = baseline[t]
        kept = alive & ~ref_alive
        lost = ref_alive & ~alive
        delta = r["total_t"] - ref_delivery
        delta_path = delta.sum(axis=1)
        total = r["total_t"].sum(axis=1)
        coverage = total / gap
        if (coverage > 1.00000001).any() or (total < 0).any():
            raise ArithmeticError("National capacity accounting failed.")
        metrics = dict(
            built_capacity_tpy=built * cap,
            alive_capacity_tpy=alive * cap,
            operating_capacity_tpy=(alive & ~r["idle"]) * cap,
            idle_capacity_tpy=r["idle"] * cap,
            exited_capacity_tpy=(built & ~alive) * cap,
            kept_capacity_tpy=kept * cap,
            lost_capacity_tpy=lost * cap,
            signed_capacity_tpy=r["signed"] * cap,
            built_projects=built,
            alive_projects=alive,
            idle_projects=r["idle"],
            entries=r["entered"],
            exits=r["exited"],
            signed_projects=r["signed"],
            ordinary_t=r["regular_t"],
            market_t=r["market_t"],
            contract_t=r["contract_t"],
            total_t=r["total_t"],
            annual_cash_yuan=r["cash_yuan"],
            ordinary_cash_yuan=r["ordinary_cash_yuan"],
            realized_spend_yuan=(r["capacity_payment_yuan"] + r["delivery_payment_yuan"]),
        )
        levels = {name: a.sum(axis=1).mean() for name, a in metrics.items()}
        levels.update(
            expected_spend_yuan=expected_cost.mean(),
            welfare_yuan=reward.mean(),
            emergency_t=levels["market_t"] + levels["contract_t"],
            coverage=coverage.mean(),
            remaining_t=gap - total.mean(),
            window_gap_t=gap,
            switches=switched.mean(),
            coverage_half_share=np.mean(coverage >= 0.5),
            coverage_p10=np.quantile(coverage, 0.1),
        )
        tables["annual"].append({**key, "year": year, **levels, **paired(delta_path)})
        for i, p in enumerate(projects):
            tables["projects"].append(
                {
                    **key,
                    "year": year,
                    "project_id": p.project_id,
                    "project_name": p.project_name,
                    "capacity_tpy": cap[i],
                    "built_share": built[:, i].mean(),
                    "alive_share": alive[:, i].mean(),
                    "idle_share": r["idle"][:, i].mean(),
                    "exit_share": r["exited"][:, i].mean(),
                    "kept_share": kept[:, i].mean(),
                    "lost_share": lost[:, i].mean(),
                    "signed_share": r["signed"][:, i].mean(),
                    "ordinary_t": r["regular_t"][:, i].mean(),
                    "total_t": r["total_t"][:, i].mean(),
                    "extra_vs_S0_t": delta[:, i].mean(),
                    "annual_cash_yuan": r["cash_yuan"][:, i].mean(),
                }
            )
        for code, name in enumerate(POLICIES):
            tables["choices"].append({**key, "year": year, "policy": name, "share": (actions == code).mean()})
        for kind, mask in (("new_exit", r["exited"]), ("kept_vs_S0", kept), ("lost_vs_S0", lost)):
            if kind not in cases and mask.any():
                path, i = np.argwhere(mask)[0]
                item = {
                    **key,
                    "year": year,
                    "event": kind,
                    "path_index": path,
                    "project_id": projects[i].project_id,
                    "policy": POLICIES[actions[path]],
                    "prior_cash_yuan": previous_cash[path, i],
                    "prior_ordinary_cash_yuan": previous_ordinary[path, i],
                    "prior_payment_yuan": previous_payment[path, i],
                    "S0_prior_cash_yuan": ref_cash[path, i],
                    "alive": alive[path, i],
                    "S0_alive": ref_alive[path, i],
                }
                item["continuation_over_exit_per_tpy"] = r["continuation_over_exit_per_tpy"][path, i]
                tables["exit_example"].append(item)
                cases.add(kind)
        gap_to_exit = r["continuation_over_exit_per_tpy"]
        candidates = r["prior_loss"] & alive & np.isfinite(gap_to_exit)
        if candidates.any():
            mask_gaps = np.where(candidates, gap_to_exit, np.inf)
            path, i = np.unravel_index(mask_gaps.argmin(), mask_gaps.shape)
            if closest is None or gap_to_exit[path, i] < closest["continuation_over_exit_per_tpy"]:
                closest = {
                    **key,
                    "year": year,
                    "event": "closest_retained_after_loss",
                    "path_index": path,
                    "project_id": projects[i].project_id,
                    "policy": POLICIES[actions[path]],
                    "prior_cash_yuan": previous_cash[path, i],
                    "prior_ordinary_cash_yuan": previous_ordinary[path, i],
                    "prior_payment_yuan": previous_payment[path, i],
                    "S0_prior_cash_yuan": ref_cash[path, i],
                    "alive": alive[path, i],
                    "S0_alive": ref_alive[path, i],
                    "continuation_over_exit_per_tpy": gap_to_exit[path, i],
                }
        previous_cash, previous_ordinary = r["cash_yuan"], r["ordinary_cash_yuan"]
        previous_payment = metrics["realized_spend_yuan"]
        path_pv += WELFARE.discount**t * reward
        diff.append(delta_path)
        coverages.append(coverage)
        values.append(levels)
    if closest is not None:
        tables["exit_example"].append(closest)
    summary = {k: np.mean([v[k] for v in values]) for k in values[0]}
    summary["coverage_p10"] = np.quantile(coverages, 0.1)
    summary["welfare_npv_yuan"] = path_pv.mean()
    tables["summary"].append({**key, **summary, **paired(np.mean(diff, axis=0))})
