"""V3.13.1 driver: corrected seven-plant baseline + construction calendar.

Fixes the turn-49 audit error -- V3.11/V3.13 listed the Yitai Yili plant
(under construction, first output planned 2027-H1) as the 8th OPERATING
project.  Three experimental layers, as approved by the user:

* E0  corrected baseline: full V3.13 suite re-run on the SEVEN-plant
      operating cohort (8.59 Mt/yr, B_cap = 11.2 M/yr), reusing run_v313's
      parameterised figure functions with output directories redirected to
      results/v3131/ (published V3.13 results in results/v313/ stay
      byte-identical).
* E1  construction-calendar segmented stationary states: T0..T4
      (859 -> 959 -> 1359 -> 1575 -> 1875万吨) solved exactly per period;
      the security-rate evolution path is the new headline figure 13-11.
* E2  hami delay sensitivity (optimistic / baseline / conservative):
      period membership is schedule-fixed, so the steady state per period
      is invariant -- the delay only shifts the arrival calendar year.
* E3  reserve stress test: reserves never enter the game; coverage of the
      Hormuz gap under three fleet layers (8.59 / 18.75 / 29.75 Mt).
* E4  pi_L fiscal symmetry re-check on the corrected cohort (the
      s0_premium account fix ships with this version).

Figure/table style follows the approved V3.9/V3.11/V3.12/V3.13 standards.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import the V3.13 driver as a module and redirect its output directories
# BEFORE any figure function runs.
import run_v313 as base

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/v3131/tables"
FIGURES = ROOT / "results/v3131/figures"
EXP_DIR = ROOT / "experiments/v3131"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
EXP_DIR.mkdir(parents=True, exist_ok=True)

base.TABLES = TABLES
base.FIGURES = FIGURES
base.EXP_DIR = EXP_DIR

from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Env, build_v313_regimes
from src.model.v3131_projects import (
    OPERATING_PROJECTS,
    RESERVE_PROJECTS,
    UNDER_CONSTRUCTION,
    build_cohort_from,
    build_operating_cohort,
    calendar_periods,
    first_year_effective_capacity,
)
from src.simulation.v313_government import regime_metrics

COLORS = base.COLORS
F_UNIT_M = 1.6  # F_i = 1.6 M yuan/yr * r_i (ModelParams maintenance unit)


def log(message: str) -> None:
    print(f"[v3131] {message}", flush=True)


# --- Appendix-B replacement tables -------------------------------------------

def save_registry_audit(cohort) -> None:
    """Corrected operating registry, audit comparison, calendar, reserves."""
    rows = []
    for i, (pid, name, cap) in enumerate(OPERATING_PROJECTS):
        rows.append({
            "project_id": pid,
            "name": name,
            "capacity_t_year": cap,
            "rel_capacity": float(cohort.rel_capacity[i]),
            "maintenance_cost_yuan_per_year": float(cohort.maintenance_cost_yuan[i]),
            "status": "在产",
        })
    pd.DataFrame(rows).to_csv(TABLES / "operating_registry.csv",
                              index=False, encoding="utf-8-sig")

    # Old (wrong) 8-plant scale vs the corrected 7-plant scale, per project.
    from src.model.v311_payoff import PROJECTS as OLD_PROJECTS
    old_mean = float(np.mean([cap for _, _, cap in OLD_PROJECTS]))
    new_mean = float(np.mean([cap for _, _, cap in OPERATING_PROJECTS]))
    comp = []
    for pid, name, cap in OPERATING_PROJECTS:
        comp.append({
            "project_id": pid,
            "capacity_t_year": cap,
            "r_old_8plant": cap / old_mean,
            "F_old_M_yuan": F_UNIT_M * cap / old_mean,
            "r_new_7plant": cap / new_mean,
            "F_new_M_yuan": F_UNIT_M * cap / new_mean,
            "status": "在产",
        })
    comp.append({
        "project_id": "yitai_yili",
        "capacity_t_year": 1_000_000.0,
        "r_old_8plant": 1_000_000.0 / old_mean,
        "F_old_M_yuan": F_UNIT_M * 1_000_000.0 / old_mean,
        "r_new_7plant": float("nan"),
        "F_new_M_yuan": float("nan"),
        "status": "在建（2027H1投料；V3.11-V3.13误列为在产，已移出）",
    })
    pd.DataFrame(comp).to_csv(TABLES / "audit_comparison.csv",
                              index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "project_id": p.project_id,
        "name": p.name,
        "capacity_t_year": p.capacity_t_year,
        "baseline_year": p.entry_year,
        "optimistic_year": p.optimistic_year,
        "conservative_year": p.conservative_year,
        "first_year_load": p.first_year_load,
        "note": p.note,
    } for p in UNDER_CONSTRUCTION]).to_csv(TABLES / "construction_calendar.csv",
                                           index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "period": p.label,
        "year": p.year,
        "n_projects": len(p.project_rows),
        "fleet_capacity_t_year": p.total_capacity,
        "first_year_effective_t_year": first_year_effective_capacity(p),
        "entered": "+".join(p.entered) or "-",
    } for p in calendar_periods()]).to_csv(TABLES / "calendar_periods.csv",
                                           index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "project_id": p.project_id,
        "name": p.name,
        "capacity_t_year": p.capacity_t_year,
        "baseline_year": p.baseline_year,
        "optimistic_year": p.optimistic_year,
        "conservative_year": p.conservative_year,
        "note": p.note,
    } for p in RESERVE_PROJECTS]).to_csv(TABLES / "reserve_projects.csv",
                                         index=False, encoding="utf-8-sig")
    log("registry audit tables saved (operating / comparison / calendar / reserve)")


# --- E0: corrected baseline ---------------------------------------------------

def e0_baseline():
    params = ModelParams()
    cohort = build_operating_cohort(params)
    regimes = build_v313_regimes(
        b_cap=float(cohort.maintenance_cost_yuan.sum()), s_rate=300.0
    )
    diesel = base.read_diesel_series(base.DIESEL_FILE)
    est = base.estimate_price_states(base.C_E_BASE, base.TAX_BASE, diesel=diesel)
    base.save_price_states(est, diesel)
    annual_matrix = est.annual_transition(base.P_CRISIS)
    env_base = V313Env(
        p_net_yuan_per_t=est.p_net_mean,
        crisis_premium=base.PI_L_BASE,
        restart_rate=base.ETA_BASE,
        crisis_probability=base.P_CRISIS,
    )
    log(f"E0 fleet {cohort.total_capacity / 1e4:.2f} Mt/yr (7 plants), "
        f"B_cap = {float(cohort.maintenance_cost_yuan.sum()) / 1e6:.1f} M/yr, "
        f"P_net = {est.p_net_mean:.0f}, loss share = {est.loss_state_frequency:.3f}")
    save_registry_audit(cohort)
    base.fig13_1_gap_scale(cohort)
    base.fig13_2_price_states(est)
    base.fig13_4_regime_metrics(params, cohort, regimes, env_base, annual_matrix)
    base.fig13_3_beta_trajectories(params, cohort, regimes, est, env_base)
    base.fig13_5_eta_boundary(params, cohort, regimes, env_base, annual_matrix)
    base.fig13_6_project_level(params, cohort, regimes, env_base, annual_matrix, est)
    base.fig13_7_tax_dual_channel(params, cohort, regimes, diesel, est)
    base.fig13_8_stationary_shapes(params, cohort, regimes, env_base, annual_matrix)
    base.sensitivity_matrix(params, cohort, regimes, est, env_base, annual_matrix)
    log("E0 baseline suite done")
    return params, cohort, regimes, est, env_base, annual_matrix


# --- E1: calendar segmented stationary states ---------------------------------

def e1_calendar(params, est, env_base, annual_matrix) -> pd.DataFrame:
    rows = []
    for period in calendar_periods():
        cohort = build_cohort_from(period.project_rows, params)
        regimes = build_v313_regimes(
            b_cap=float(cohort.maintenance_cost_yuan.sum()), s_rate=300.0
        )
        metrics = base.government_enumeration(
            cohort, params, regimes, env_base, annual_matrix, [base.MAIN_BETA],
            base.TAX_BASE, base.C_E_BASE, base.NU_BASE, base.TAX_REFERENCE,
        )
        for _, m in metrics.iterrows():
            rows.append({
                "period": period.label,
                "year": period.year,
                "entered": "+".join(period.entered) or "-",
                "fleet_capacity_t_year": period.total_capacity,
                "first_year_effective_t_year": first_year_effective_capacity(period),
                "regime": m["regime"],
                "mean_capacity_share": m["mean_capacity_share"],
                "crisis_year_capacity_share": m["crisis_year_capacity_share"],
                "fiscal_outlay_yuan_per_year": m["fiscal_outlay_yuan_per_year"],
                "net_welfare_yuan_per_year": m["net_welfare_yuan_per_year"],
            })
        s1 = metrics[metrics["regime"] == "S1"].iloc[0]
        s0 = metrics[metrics["regime"] == "S0"].iloc[0]
        log(f"E1 {period.label} ({period.year:.2f}, "
            f"{period.total_capacity / 1e4:.2f} Mt, "
            f"{len(period.project_rows)} plants): "
            f"S0 share={s0['mean_capacity_share']:.3f}, "
            f"S1 share={s1['mean_capacity_share']:.3f}, "
            f"S1 W={s1['net_welfare_yuan_per_year'] / 1e8:.2f} yi")
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "calendar_regimes.csv", index=False, encoding="utf-8-sig")
    return frame


def fig13_11_calendar_path(cal_frame: pd.DataFrame) -> None:
    """Headline new figure: security rate along the construction calendar."""
    periods = ["T0", "T1", "T2", "T3", "T4"]
    sub_all = (cal_frame[cal_frame["regime"] == "S0"]
               .set_index("period").loc[periods])
    x = np.arange(len(periods))
    labels = [
        f"{p}\n{yr:.1f}年\n{fleet / 1e4:.0f}万吨"
        for p, yr, fleet in zip(periods, sub_all["year"],
                                sub_all["fleet_capacity_t_year"])
    ]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0]},
    )
    for rid in ("S0", "S1", "S2", "S12"):
        sub = (cal_frame[cal_frame["regime"] == rid]
               .set_index("period").loc[periods])
        # S0 coincides with S2 in steady state (crisis-windfall saturation):
        # dash the S0 solid line so both are visible.
        ls = "--" if rid == "S0" else "-"
        ax.plot(x, sub["mean_capacity_share"], marker="o", color=COLORS[rid],
                linestyle=ls, label=f"{rid} 稳态保障率")
        ax.plot(x, sub["crisis_year_capacity_share"], marker="s",
                linestyle=":", color=COLORS[rid], alpha=0.55,
                label=f"{rid} 危机条件保障率")
    ax.text(0.02, 0.30, "S0 与 S2 稳态重合：危机暴利饱和使按量补贴\n不影响常态收益差（与 V3.13 机制一致）",
            transform=ax.transAxes, fontsize=8.5, color="dimgray", va="bottom")
    for xx, yy in zip(x, sub_all["fleet_capacity_t_year"] / 1e4):
        ax.axvline(xx - 0.5, color="grey", lw=0.5, alpha=0.4)
    ax.set_ylabel("保障率（签约产能 / 当期总产能）")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=4, loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"图13-11 保障率随建设日历的演化路径（β={base.MAIN_BETA:g}，"
                 f"η={base.ETA_BASE:g}，ν={base.NU_BASE:.0f}）", fontsize=12)

    fleet = sub_all["fleet_capacity_t_year"] / 1e4
    first = sub_all["first_year_effective_t_year"] / 1e4
    ax2.bar(x, fleet, width=0.55, color="lightsteelblue",
            edgecolor="steelblue", label="当期满产产能")
    ax2.bar(x, first, width=0.55, color="white", alpha=0.65,
            edgecolor="steelblue", hatch="///", label="进入首年有效产能（爬坡）")
    for xx, fv in zip(x, fleet):
        ax2.text(xx, fv, f"{fv:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("产能（百万吨/年）")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_11_calendar_path.png", dpi=200)
    plt.close(fig)
    log("fig13_11 calendar path saved")


# --- E2: hami delay sensitivity -----------------------------------------------

def e2_hami_delay(params, est, env_base, annual_matrix) -> None:
    rows = []
    for tag, year in (("乐观", 2027.75), ("基准", 2028.0), ("保守", 2028.5)):
        t2 = calendar_periods(hami_year=year)[2]
        cohort = build_cohort_from(t2.project_rows, params)
        regimes = build_v313_regimes(
            b_cap=float(cohort.maintenance_cost_yuan.sum()), s_rate=300.0
        )
        m = regime_metrics(cohort, params, regimes["S1"], env_base, annual_matrix,
                           base.MAIN_BETA, base.TAX_BASE, base.C_E_BASE,
                           base.NU_BASE)
        rows.append({
            "scenario": tag,
            "hami_entry_year": year,
            "t2_calendar_year": t2.year,
            "t2_fleet_capacity_t_year": t2.total_capacity,
            "t2_first_year_effective_t_year": first_year_effective_capacity(t2),
            "t2_s1_capacity_share": m["mean_capacity_share"],
            "t2_s1_net_welfare_yuan_per_year": m["net_welfare_yuan_per_year"],
        })
        log(f"E2 hami {tag} @{year}: T2 arrives {t2.year:.2f}, "
            f"S1 share={m['mean_capacity_share']:.3f} (membership fixed -> "
            f"steady state invariant)")
    pd.DataFrame(rows).to_csv(TABLES / "hami_delay_sensitivity.csv",
                              index=False, encoding="utf-8-sig")


# --- E3: reserve stress test ---------------------------------------------------

def e3_reserve_stress() -> None:
    layers = (
        ("在产（7家）", 8_590_000.0),
        ("在产+在建（T4）", 18_750_000.0),
        ("在产+在建+储备（全口径）", 29_750_000.0),
    )
    rows = []
    for theta in (0.25, 0.30, 0.33):
        gap = base.national_gap(theta)
        for name, cap in layers:
            rows.append({
                "theta": theta,
                "national_gap_t_year": gap,
                "layer": name,
                "capacity_t_year": cap,
                "coverage_ratio": cap / gap,
            })
    pd.DataFrame(rows).to_csv(TABLES / "reserve_stress_test.csv",
                              index=False, encoding="utf-8-sig")
    gap30 = base.national_gap(0.30)
    log("E3 coverage @theta=30% (gap "
        f"{gap30 / 1e4:.0f}万吨): "
        + ", ".join(f"{name}={cap / gap30:.1%}" for name, cap in layers))


# --- E4: pi_L fiscal symmetry on the corrected cohort --------------------------

def e4_pi_L_symmetry(params, cohort, regimes, est, annual_matrix) -> None:
    rows = []
    for pi_l in (0.0, 0.10, 0.20):
        env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=pi_l,
                      restart_rate=base.ETA_BASE,
                      crisis_probability=base.P_CRISIS)
        m0 = regime_metrics(cohort, params, regimes["S0"], env, annual_matrix,
                            base.MAIN_BETA, base.TAX_BASE, base.C_E_BASE,
                            base.NU_BASE)
        m1 = regime_metrics(cohort, params, regimes["S1"], env, annual_matrix,
                            base.MAIN_BETA, base.TAX_BASE, base.C_E_BASE,
                            base.NU_BASE)
        rows.append({
            "pi_L": pi_l,
            "s0_premium_outlay_yuan": m0["s0_crisis_premium_outlay_yuan"],
            "W_S0_corrected_yuan": m0["net_welfare_yuan_per_year"],
            "W_S1_yuan": m1["net_welfare_yuan_per_year"],
            "gap_yuan": (m1["net_welfare_yuan_per_year"]
                         - m0["net_welfare_yuan_per_year"]),
        })
        log(f"E4 pi_L={pi_l:.2f}: W_S0={rows[-1]['W_S0_corrected_yuan'] / 1e8:.3f} yi, "
            f"gap={rows[-1]['gap_yuan'] / 1e8:.3f} yi")
    pd.DataFrame(rows).to_csv(TABLES / "pi_L_corrected_sensitivity.csv",
                              index=False, encoding="utf-8-sig")


def main() -> None:
    t0 = time.time()
    log("V3.13.1: corrected 7-plant baseline + construction calendar")
    params, cohort, regimes, est, env_base, annual_matrix = e0_baseline()
    cal = e1_calendar(params, est, env_base, annual_matrix)
    fig13_11_calendar_path(cal)
    e2_hami_delay(params, est, env_base, annual_matrix)
    e3_reserve_stress()
    e4_pi_L_symmetry(params, cohort, regimes, est, annual_matrix)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
