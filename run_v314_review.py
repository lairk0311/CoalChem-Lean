"""V3.14 review-response experiments (experiment-only, no commit, no push).

Three referee reports (turns 65-66) merged into seven experiment blocks:

  E1  reconciliation: three-column signing decomposition (overall /
      crisis-conditional / regular-conditional) at regime AND project level;
      pi_C numeric-vs-analytic check; the referee's (6/7)sigma + 1/7
      coincidence decomposition.
  E2  lambda (steps_per_year) sensitivity -- the update-frequency parameter
      flagged as the hidden driver of the S1 advantage.
  E3  budget-strength grid kappa * sum(F_i).
  E3b beta sweep up to the saturated limit (weak-dominance critique).
  E4  policy boundary over (c_e, t_e): argmax_k W per grid cell -- the
      excise-vs-output-subsidy substitution threshold.
  E5  corrected welfare accounting: maintenance cost F_i enters social cost
      as a real resource flow (referee point 6); dual benefit-cost ratios.
  E6  welfare gap and net-welfare/fiscal ratio as functions of eta.
  E7  trajectory resimulation at lambda = 100 (aligns the trace figure with
      the stationary chain's update frequency).

All outputs -> results/v314_review/ (tables + figures + run log).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_v313 as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v314_review"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Env, build_v313_regimes
from src.model.v313_price_states import STATE_C
from src.model.v3131_projects import build_operating_cohort
from src.simulation.v313_government import regime_metrics
from src.simulation.v313_joint_chain import (
    conditional_signed_capacity,
    expected_maintaining_projects_env,
    expected_signed_capacity,
    joint_stationary,
    pi_matrix,
    project_sign_probability,
    simulate_trajectories,
    state_marginal,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BETA = 1e-6
NU = 6500.0
ETA = 0.3
PI_L = 0.0
P_C = 1.0 / 6.0
PI_C_ANALYTIC = P_C / (1.0 + P_C)
COLORS = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red"}
NAMES = {"S0": "S0 无政策", "S1": "S1 容量补偿", "S2": "S2 按量补贴", "S12": "S12 组合"}

LOG_LINES: list[str] = []


def log(msg: str) -> None:
    line = f"[v314] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def save_log() -> None:
    (OUT / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")


# --- shared helpers -----------------------------------------------------------

def maint_cost_expectation(pi: np.ndarray, cohort) -> float:
    """E[sum_{i in A} F_i] -- the real-resource maintenance flow (new account)."""
    probs = pi_matrix(pi).sum(axis=1)
    n = cohort.n_projects
    totals = np.zeros(1 << n)
    for s in range(1 << n):
        t = 0.0
        for i in range(n):
            if s & (1 << i):
                t += cohort.maintenance_cost_yuan[i]
        totals[s] = t
    return float(probs @ totals)


def conditional_project_prob(pi: np.ndarray, cohort, price_state: int) -> np.ndarray:
    """P(i in A | S = price_state) per project."""
    col = pi_matrix(pi)[:, price_state]
    total = float(col.sum())
    if total <= 1e-10:
        return np.full(cohort.n_projects, np.nan)
    out = np.zeros(cohort.n_projects)
    for s in range(1 << cohort.n_projects):
        if col[s] <= 0.0:
            continue
        for i in range(cohort.n_projects):
            if s & (1 << i):
                out[i] += col[s]
    return out / total


def full_metrics(
    pi: np.ndarray,
    regime,
    params: ModelParams,
    env: V313Env,
    excise_tax: float,
    c_e: float,
    nu: float,
    t_ref: float | None = None,
) -> dict:
    """All stationary outcomes from one pi, with the CORRECTED welfare account.

    Mirrors regime_metrics' accounts exactly (cross-checked in E5) and adds
    maint_resource_cost = E[sum_{i in A} F_i] as a real social resource flow.
    """
    t_ref = excise_tax if t_ref is None else t_ref
    p_c = env.crisis_probability
    pi_c = p_c / (1.0 + p_c)
    eta = env.restart_rate
    k_total = cohort.total_capacity

    crisis_capacity = conditional_signed_capacity(pi, cohort, STATE_C)
    mean_capacity = expected_signed_capacity(pi, cohort)
    q_crisis = eta * k_total + (1.0 - eta) * crisis_capacity
    q_annual = (1.0 - pi_c) * k_total + pi_c * q_crisis

    subsidy_outlay = pi_c * regime.output_subsidy_yuan_per_t * crisis_capacity
    s0_premium = 0.0
    if not regime.contract_settlement and env.crisis_premium > 0.0:
        s0_premium = env.p_net_yuan_per_t * env.crisis_premium * pi_c * q_crisis
    forgone_tax = max(t_ref - excise_tax, 0.0) * q_annual
    fiscal_outlay = (
        regime.capacity_budget_yuan + subsidy_outlay + regime.admin_cost_yuan + s0_premium
    )
    fiscal_with_tax = fiscal_outlay + forgone_tax

    substitution_value = nu * pi_c * q_crisis
    resource_cost = params.social_variable_cost_yuan_per_tonne * pi_c * q_crisis
    crisis_emissions = params.emergency_environmental_damage_yuan_per_tonne * pi_c * q_crisis
    maint_env = expected_maintaining_projects_env(pi, cohort)
    maint_resource = maint_cost_expectation(pi, cohort)
    funding_deadweight = params.fiscal_shadow_cost * fiscal_with_tax

    w_old = (
        substitution_value - resource_cost - crisis_emissions - maint_env - funding_deadweight
    )
    w_corr = w_old - maint_resource

    # Gross safety-value increment vs S0 (cost side excluded), for dual BCR.
    q_crisis_s0 = eta * k_total + (1.0 - eta) * crisis_capacity  # placeholder
    return {
        "regime": regime.regime_id,
        "mean_capacity_t_year": mean_capacity,
        "mean_capacity_share": mean_capacity / k_total,
        "crisis_capacity_t_year": crisis_capacity,
        "crisis_capacity_share": crisis_capacity / k_total,
        "q_crisis_t": q_crisis,
        "fiscal_outlay_yuan": fiscal_outlay,
        "substitution_value_yuan": substitution_value,
        "maint_resource_cost_yuan": maint_resource,
        "maint_env_yuan": maint_env,
        "funding_deadweight_yuan": funding_deadweight,
        "welfare_old_yuan": w_old,
        "welfare_corrected_yuan": w_corr,
    }


def solve_regime(regime, env, annual_matrix, beta: float, excise: float, c_e: float,
                 steps: float = 100.0) -> np.ndarray:
    return joint_stationary(cohort, regime, env, annual_matrix, beta, excise, c_e, steps)


def base_setup():
    """Baseline matrices / environments shared by the experiment blocks."""
    diesel = base.read_diesel_series(base.DIESEL_FILE)
    est = base.estimate_price_states(base.C_E_BASE, base.TAX_BASE, diesel=diesel)
    annual_matrix = est.annual_transition(P_C)
    env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=PI_L,
                  restart_rate=ETA, crisis_probability=P_C)
    return diesel, est, annual_matrix, env


# --- experiment blocks ---------------------------------------------------------

def e1_reconciliation(params, regimes, est, annual_matrix, env) -> None:
    log("E1 reconciliation: three-column decomposition, regime and project level")
    rows = []
    proj_rows = []
    k_total = cohort.total_capacity
    for rid, reg in regimes.items():
        pi = solve_regime(reg, env, annual_matrix, BETA, 1320.0, 3700.0)
        marg = state_marginal(pi)
        pi_c_num = float(marg[STATE_C])
        e_k = expected_signed_capacity(pi, cohort)
        e_k_c = conditional_signed_capacity(pi, cohort, STATE_C)
        e_k_r = (e_k - pi_c_num * e_k_c) / (1.0 - pi_c_num)
        # Referee's formula: (6/7) * sigma(-beta F_i) + 1/7 at project level.
        p_overall = project_sign_probability(pi, cohort)
        p_crisis = conditional_project_prob(pi, cohort, STATE_C)
        p_reg = (p_overall - pi_c_num * p_crisis) / (1.0 - pi_c_num)
        rows.append({
            "regime": rid,
            "pi_C_numeric": pi_c_num,
            "pi_C_analytic": PI_C_ANALYTIC,
            "pi_C_abs_error": abs(pi_c_num - PI_C_ANALYTIC),
            "E_K_t_year": e_k,
            "E_K_crisis_t_year": e_k_c,
            "E_K_regular_t_year": e_k_r,
            "share_overall": e_k / k_total,
            "share_crisis": e_k_c / k_total,
            "share_regular": e_k_r / k_total,
            "identity_check_overall_recon": (
                (1.0 - PI_C_ANALYTIC) * e_k_r + PI_C_ANALYTIC * e_k_c - e_k
            ),
        })
        for i in range(cohort.n_projects):
            sigma_unpaid = 1.0 / (1.0 + math.exp(min(700.0, BETA * cohort.maintenance_cost_yuan[i])))
            ref = (1.0 - PI_C_ANALYTIC) * sigma_unpaid + PI_C_ANALYTIC
            proj_rows.append({
                "regime": rid,
                "project": cohort.project_names[i],
                "P_overall": p_overall[i],
                "P_crisis": p_crisis[i],
                "P_regular": p_reg[i],
                "referee_formula_6_7_sigma_plus_1_7": ref,
                "gap_vs_referee_formula": p_overall[i] - ref,
                "beta_F_i": BETA * cohort.maintenance_cost_yuan[i],
            })
    pd.DataFrame(rows).to_csv(TABLES / "e1_reconciliation_regimes.csv",
                              index=False, encoding="utf-8-sig")
    pd.DataFrame(proj_rows).to_csv(TABLES / "e1_reconciliation_projects.csv",
                                   index=False, encoding="utf-8-sig")
    for r in rows:
        log(f"  {r['regime']}: piC={r['pi_C_numeric']:.6f} (analytic {PI_C_ANALYTIC:.6f}) "
            f"overall={r['share_overall']:.4f} crisis={r['share_crisis']:.4f} "
            f"regular={r['share_regular']:.4f}")


def e2_lambda(params, regimes, est, annual_matrix, env) -> pd.DataFrame:
    log("E2 lambda sensitivity (steps_per_year)")
    rows = []
    for lam in [10.0, 25.0, 50.0, 100.0, 200.0, 400.0]:
        for rid, reg in regimes.items():
            pi = solve_regime(reg, env, annual_matrix, BETA, 1320.0, 3700.0, steps=lam)
            fm = full_metrics(pi, reg, params, env, 1320.0, 3700.0, NU)
            rows.append({"lambda": lam, **fm})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="lambda", columns="regime", values="welfare_corrected_yuan")
    df["dW_S1_minus_S0_corrected"] = df.apply(
        lambda r: piv.loc[r["lambda"], "S1"] - piv.loc[r["lambda"], "S0"], axis=1)
    df["dW_S1_minus_S0_old"] = df.apply(
        lambda r: (df[(df["lambda"] == r["lambda"]) & (df["regime"] == "S1")]
                   ["welfare_old_yuan"].iloc[0])
                  - (df[(df["lambda"] == r["lambda"]) & (df["regime"] == "S0")]
                     ["welfare_old_yuan"].iloc[0]), axis=1)
    # Theoretical crisis-conditional signing probability for a saturated S0:
    # residence G ~ Geom(1/lambda) steps, P(never drawn) = E[(6/7)^G].
    def theory_s0(lam: float) -> float:
        x = 6.0 / 7.0
        p = 1.0 / lam
        exg = p * x / (1.0 - (1.0 - p) * x)
        return 1.0 - exg
    df["theory_S0_crisis_share"] = df["lambda"].map(theory_s0)
    df.to_csv(TABLES / "e2_lambda_sensitivity.csv", index=False, encoding="utf-8-sig")
    for lam in sorted(df["lambda"].unique()):
        sub = df[df["lambda"] == lam]
        s0 = sub[sub["regime"] == "S0"].iloc[0]
        s1 = sub[sub["regime"] == "S1"].iloc[0]
        dW = s1["welfare_corrected_yuan"] - s0["welfare_corrected_yuan"]
        log(f"  lambda={lam:.0f}: S0 crisis={s0['crisis_capacity_share']:.4f} "
            f"(theory {s0['theory_S0_crisis_share']:.4f}), S1 crisis={s1['crisis_capacity_share']:.4f}, "
            f"dW_corr={dW/1e8:.4f} 亿/年")
    return df


def e3_budget_grid(params, est, annual_matrix, env) -> pd.DataFrame:
    log("E3 budget-strength grid kappa * sum(F_i)")
    b_cap_full = float(cohort.maintenance_cost_yuan.sum())
    rows = []
    for kappa in [0.5, 0.75, 1.0, 1.5]:
        regs = build_v313_regimes(b_cap=kappa * b_cap_full, s_rate=300.0)
        for rid, reg in regs.items():
            pi = solve_regime(reg, env, annual_matrix, BETA, 1320.0, 3700.0)
            fm = full_metrics(pi, reg, params, env, 1320.0, 3700.0, NU)
            rows.append({"kappa": kappa, "b_cap_yuan": kappa * b_cap_full, **fm})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e3_budget_grid.csv", index=False, encoding="utf-8-sig")
    for kappa in [0.5, 0.75, 1.0, 1.5]:
        sub = df[(df["kappa"] == kappa) & (df["regime"] == "S1")].iloc[0]
        log(f"  kappa={kappa}: S1 share={sub['mean_capacity_share']:.4f}, "
            f"crisis={sub['crisis_capacity_share']:.4f}, "
            f"W_corr={sub['welfare_corrected_yuan']/1e8:.3f} 亿")
    return df


def e3b_beta_limit(regimes, est, annual_matrix, env) -> pd.DataFrame:
    log("E3b beta sweep toward the saturated limit")
    rows = []
    for b in [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 1e-4, 1e-2, 1.0]:
        for rid, reg in regimes.items():
            pi = solve_regime(reg, env, annual_matrix, b, 1320.0, 3700.0)
            k_total = cohort.total_capacity
            rows.append({
                "beta": b,
                "regime": rid,
                "share": expected_signed_capacity(pi, cohort) / k_total,
                "crisis_share": conditional_signed_capacity(pi, cohort, STATE_C) / k_total,
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e3b_beta_limit.csv", index=False, encoding="utf-8-sig")
    for b in [1e-7, 1e-6, 1e-4, 1.0]:
        sub = df[np.isclose(df["beta"], b)]
        s0 = sub[sub["regime"] == "S0"].iloc[0]["share"]
        s1 = sub[sub["regime"] == "S1"].iloc[0]["share"]
        log(f"  beta={b:g}: S0={s0:.4f}, S1={s1:.4f}")
    log(f"  theory limit: S0 -> pi_C = {PI_C_ANALYTIC:.4f}, S1 -> 1.0")
    return df


def e4_policy_boundary(params, regimes, est, diesel, env) -> pd.DataFrame:
    log("E4 policy boundary over (c_e, t_e): argmax_k welfare per cell")
    rows = []
    for c_e in [3700.0, 4200.0, 4700.0]:
        for t_e in [0.0, 500.0, 847.0, 952.0, 1320.0]:
            est_ct = base.estimate_price_states(c_e, t_e, diesel=diesel)
            m_ct = est_ct.annual_transition(P_C)
            env_ct = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=PI_L,
                             restart_rate=ETA, crisis_probability=P_C)
            cell = []
            for rid, reg in regimes.items():
                pi = solve_regime(reg, env_ct, m_ct, BETA, t_e, c_e)
                # statutory reference fixed at 1320 (run_v313 sensitivity convention)
                fm = full_metrics(pi, reg, params, env_ct, t_e, c_e, NU, t_ref=1320.0)
                cell.append(fm)
                rows.append({"c_e": c_e, "t_e": t_e, "loss_freq": est_ct.loss_state_frequency, **fm})
            best = max(cell, key=lambda r: r["welfare_corrected_yuan"])
            for r in rows:
                if r["c_e"] == c_e and r["t_e"] == t_e:
                    r["k_star"] = best["regime"]
            log(f"  c_e={c_e:.0f}, t_e={t_e:.0f}: loss_freq={est_ct.loss_state_frequency:.3f}, "
                f"k* = {best['regime']} (W={best['welfare_corrected_yuan']/1e8:.3f} 亿)")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e4_policy_boundary.csv", index=False, encoding="utf-8-sig")
    return df


def e5_corrected_main(params, regimes, est, annual_matrix, env) -> pd.DataFrame:
    log("E5 corrected-account main table + dual benefit-cost ratios")
    rows = []
    pis = {}
    for rid, reg in regimes.items():
        pi = solve_regime(reg, env, annual_matrix, BETA, 1320.0, 3700.0)
        pis[rid] = pi
        fm = full_metrics(pi, reg, params, env, 1320.0, 3700.0, NU)
        rows.append(fm)
    df = pd.DataFrame(rows)
    w = {r["regime"]: r["welfare_corrected_yuan"] for _, r in df.iterrows()}
    w_old = {r["regime"]: r["welfare_old_yuan"] for _, r in df.iterrows()}
    sub = {r["regime"]: r["substitution_value_yuan"] for _, r in df.iterrows()}
    fis = {r["regime"]: r["fiscal_outlay_yuan"] for _, r in df.iterrows()}
    df["dW_vs_S0_corrected"] = df.apply(lambda r: w[r["regime"]] - w["S0"], axis=1)
    df["dW_vs_S0_old"] = df.apply(lambda r: w_old[r["regime"]] - w_old["S0"], axis=1)
    df["ratio_net_corr_over_fiscal"] = df.apply(
        lambda r: (w[r["regime"]] - w["S0"]) / fis[r["regime"]] if fis[r["regime"]] > 0 else np.nan,
        axis=1)
    df["ratio_gross_safety_over_fiscal"] = df.apply(
        lambda r: (sub[r["regime"]] - sub["S0"]) / fis[r["regime"]] if fis[r["regime"]] > 0 else np.nan,
        axis=1)
    # Cross-check full_metrics against the module's own regime_metrics (old account).
    for rid, reg in regimes.items():
        rm = regime_metrics(cohort, params, reg, env, annual_matrix, BETA,
                            1320.0, 3700.0, NU)
        mine = df[df["regime"] == rid].iloc[0]["welfare_old_yuan"]
        gap = abs(mine - rm["net_welfare_yuan_per_year"])
        if gap > 1.0:
            log(f"  WARNING cross-check {rid}: full_metrics={mine:.2f} "
                f"vs regime_metrics={rm['net_welfare_yuan_per_year']:.2f}")
    df.to_csv(TABLES / "e5_corrected_main.csv", index=False, encoding="utf-8-sig")
    for _, r in df.iterrows():
        log(f"  {r['regime']}: W_corr={r['welfare_corrected_yuan']/1e8:.3f} 亿, "
            f"dW={r['dW_vs_S0_corrected']/1e8:.4f} 亿, "
            f"maint_res={r['maint_resource_cost_yuan']/1e4:.0f} 万")
    return df


def e6_eta_bcr(params, est, annual_matrix, env) -> pd.DataFrame:
    log("E6 welfare gap and net/fiscal ratio vs eta")
    rows = []
    for eta in [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 0.9, 1.0]:
        env_e = V313Env(p_net_yuan_per_t=env.p_net_yuan_per_t, crisis_premium=PI_L,
                        restart_rate=eta, crisis_probability=P_C)
        for rid, reg in regimes.items():
            pi = solve_regime(reg, env_e, annual_matrix, BETA, 1320.0, 3700.0)
            fm = full_metrics(pi, reg, params, env_e, 1320.0, 3700.0, NU)
            rows.append({"eta": eta, **fm})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="eta", columns="regime", values="welfare_corrected_yuan")
    df["dW_S1_minus_S0_corrected"] = df.apply(
        lambda r: piv.loc[r["eta"], "S1"] - piv.loc[r["eta"], "S0"], axis=1)
    fis_s1 = float(df[(df["regime"] == "S1") & (df["eta"] == 0.3)]["fiscal_outlay_yuan"].iloc[0])
    df["ratio_net_over_fiscal_S1"] = df["dW_S1_minus_S0_corrected"] / fis_s1
    df.to_csv(TABLES / "e6_eta_bcr.csv", index=False, encoding="utf-8-sig")
    for eta in [0.0, 0.3, 0.6, 0.8, 1.0]:
        dW = float(piv.loc[eta, "S1"] - piv.loc[eta, "S0"])
        log(f"  eta={eta:.2f}: dW_corr={dW/1e8:.4f} 亿, ratio={dW/fis_s1:.3f}")
    # eta* via linear interpolation on sign change.
    etas = np.array(sorted(piv.index))
    gaps = np.array([piv.loc[e, "S1"] - piv.loc[e, "S0"] for e in etas])
    star = None
    for i in range(len(etas) - 1):
        if gaps[i] > 0 >= gaps[i + 1] or gaps[i] < 0 <= gaps[i + 1]:
            star = etas[i] + (etas[i + 1] - etas[i]) * abs(gaps[i]) / (abs(gaps[i]) + abs(gaps[i + 1]))
            break
    log(f"  eta* (corrected account) = {star if star is not None else 'no sign change'}")
    return df


def e7_trajectories(regimes, est, env) -> None:
    log("E7 trajectory resimulation at lambda=100 (beta=1e-6, 30 paths, 60 years)")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, (rid, reg) in zip(axes, regimes.items()):
        traces = simulate_trajectories(
            cohort, reg, env, est.annual_transition(P_C), BETA,
            1320.0, 3700.0, n_paths=30, n_years=60, steps_per_year=100, seed=391709)
        xs = np.arange(traces.shape[1])
        for p in range(traces.shape[0]):
            ax.plot(xs, traces[p] / 1e4, color="grey", alpha=0.35, linewidth=0.6)
        ax.plot(xs, traces.mean(axis=0) / 1e4, color="crimson", linewidth=1.8,
                label="30路径均值")
        ax.set_title(NAMES[rid], fontsize=11)
        ax.set_xlabel("年份")
    axes[0].set_ylabel("签约产能（万吨/年）")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("四制度签约产能演化轨迹（λ=100，β=1e-6，30路径，修正口径）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGS / "fig14_5_trajectories_lambda100.png", dpi=150)
    plt.close(fig)
    log("  fig14_5 saved")


def fig14_1_lambda(df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    lams = sorted(df["lambda"].unique())
    for rid in ["S0", "S1", "S12"]:
        sub = df[df["regime"] == rid].sort_values("lambda")
        ax1.plot(sub["lambda"], sub["crisis_capacity_share"], "o-",
                 color=COLORS[rid], label=NAMES[rid])
    s0 = df[df["regime"] == "S0"].sort_values("lambda")
    ax1.plot(s0["lambda"], s0["theory_S0_crisis_share"], "--", color="black",
             linewidth=1.2, label="理论（饱和近似）")
    ax1.set_xscale("log")
    ax1.set_xlabel("年策略修订次数 λ")
    ax1.set_ylabel("危机条件签约产能份额")
    ax1.set_title("(a) 危机条件保障率对 λ 的响应", fontsize=11)
    ax1.legend(fontsize=9)
    piv = df.pivot(index="lambda", columns="regime", values="welfare_corrected_yuan")
    dW = (piv["S1"] - piv["S0"]) / 1e8
    ax2.plot(piv.index, dW, "o-", color="tab:blue")
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax2.set_xscale("log")
    ax2.set_xlabel("年策略修订次数 λ")
    ax2.set_ylabel("W(S1) − W(S0)（亿元/年，修正口径）")
    ax2.set_title("(b) 容量补偿净福利差对 λ 的响应", fontsize=11)
    fig.suptitle("策略修订频率 λ 的敏感性（修正口径）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGS / "fig14_1_lambda_sensitivity.png", dpi=150)
    plt.close(fig)


def fig14_2_boundary(df: pd.DataFrame) -> None:
    ce_vals = sorted(df["c_e"].unique())
    te_vals = sorted(df["t_e"].unique())
    rid_order = ["S0", "S1", "S2", "S12"]
    color_map = {"S0": "#bbbbbb", "S1": "#4c72b0", "S2": "#55a868", "S12": "#c44e52"}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for yi, c_e in enumerate(ce_vals):
        for xi, t_e in enumerate(te_vals):
            row = df[(df["c_e"] == c_e) & (df["t_e"] == t_e)].iloc[0]
            ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1,
                                       color=color_map[row["k_star"]], alpha=0.85))
            ax.text(xi, yi, row["k_star"], ha="center", va="center",
                    color="white", fontsize=10, fontweight="bold")
    # Substitution thresholds: S1 crisis margin zero at t* = P_net - c_e;
    # S12 zero at t* = P_net - c_e + s / (1 - eta).
    p_net = float(df["c_e"].min())  # placeholder, replaced below
    ax.set_xticks(range(len(te_vals)))
    ax.set_xticklabels([f"{t:.0f}" for t in te_vals])
    ax.set_yticks(range(len(ce_vals)))
    ax.set_yticklabels([f"{c:.0f}" for c in ce_vals])
    ax.set_xlabel("有效消费税 t_e（元/吨）")
    ax.set_ylabel("应急可变成本 c_e（元/吨）")
    ax.set_xlim(-0.5, len(te_vals) - 0.5)
    ax.set_ylim(-0.5, len(ce_vals) - 0.5)
    ax.set_title("政策边界：各 (c_e, t_e) 格点的福利最优制度 k*", fontsize=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color_map[r]) for r in rid_order]
    ax.legend(handles, [NAMES[r] for r in rid_order], loc="upper left",
              fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig14_2_policy_boundary.png", dpi=150)
    plt.close(fig)


def fig14_3_eta(df: pd.DataFrame) -> None:
    etas = sorted(df["eta"].unique())
    dW = []
    ratio = []
    piv = df.pivot(index="eta", columns="regime", values="welfare_corrected_yuan")
    fis_s1 = float(df[(df["regime"] == "S1")]["fiscal_outlay_yuan"].iloc[0])
    for e in etas:
        dW.append((piv.loc[e, "S1"] - piv.loc[e, "S0"]) / 1e8)
        ratio.append((piv.loc[e, "S1"] - piv.loc[e, "S0"]) / fis_s1)
    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.bar([str(e) for e in etas], dW, color="tab:blue", alpha=0.75, width=0.55,
            label="W(S1) − W(S0)（亿元/年）")
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_ylabel("净福利差（亿元/年，修正口径）")
    ax1.set_xlabel("未签约产能危机有效动员率 η")
    ax2 = ax1.twinx()
    ax2.plot([str(e) for e in etas], ratio, "o-", color="tab:red",
             label="净福利差 / 财政支出")
    ax2.axhline(1.0, color="tab:red", linewidth=0.8, linestyle=":")
    ax2.set_ylabel("净福利差 / 财政支出（倍）", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
    ax1.set_title("容量补偿的净福利差与单位财政支出净福利随 η 的变化（修正口径）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "fig14_3_eta_bcr.png", dpi=150)
    plt.close(fig)


def fig14_4_beta(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for rid in ["S0", "S1", "S2", "S12"]:
        sub = df[df["regime"] == rid].sort_values("beta")
        ax.plot(sub["beta"], sub["share"], "o-", color=COLORS[rid], label=NAMES[rid])
    ax.axhline(PI_C_ANALYTIC, color="grey", linestyle=":", linewidth=1.0)
    ax.annotate("π_C = 1/7", xy=(1e-7, PI_C_ANALYTIC), xytext=(1.2e-7, PI_C_ANALYTIC + 0.05),
                fontsize=9)
    ax.axhline(1.0, color="grey", linestyle=":", linewidth=1.0)
    ax.annotate("全签约", xy=(1e-7, 1.0), xytext=(1.2e-7, 0.965), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("选择强度 β（1/元）")
    ax.set_ylabel("稳态签约产能份额")
    ax.set_title("选择强度扫描与饱和极限（S0 → π_C，S1 → 饱和约90%）", fontsize=12)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig14_4_beta_convergence.png", dpi=150)
    plt.close(fig)


def main() -> None:
    global cohort, regimes
    t0 = time.time()
    params = ModelParams()
    cohort = build_operating_cohort(params)
    b_cap = float(cohort.maintenance_cost_yuan.sum())
    regimes = build_v313_regimes(b_cap=b_cap, s_rate=300.0)
    diesel, est, annual_matrix, env = base_setup()
    log(f"setup: fleet={cohort.total_capacity/1e4:.0f} 万吨, B_cap={b_cap/1e4:.0f} 万, "
        f"P_net={est.p_net_mean:.2f}, loss_freq={est.loss_state_frequency:.4f}")

    e1_reconciliation(params, regimes, est, annual_matrix, env)
    e2_lambda(params, regimes, est, annual_matrix, env)
    e3_budget_grid(params, est, annual_matrix, env)
    e3b_beta_limit(regimes, est, annual_matrix, env)
    e4_policy_boundary(params, regimes, est, diesel, env)
    e5_corrected_main(params, regimes, est, annual_matrix, env)
    e6_eta_bcr(params, est, annual_matrix, env)
    e7_trajectories(regimes, est, env)

    lam_df = pd.read_csv(TABLES / "e2_lambda_sensitivity.csv")
    bnd_df = pd.read_csv(TABLES / "e4_policy_boundary.csv")
    eta_df = pd.read_csv(TABLES / "e6_eta_bcr.csv")
    beta_df = pd.read_csv(TABLES / "e3b_beta_limit.csv")
    fig14_1_lambda(lam_df)
    fig14_2_boundary(bnd_df)
    fig14_3_eta(eta_df)
    fig14_4_beta(beta_df)
    log("figures saved (fig14_1..fig14_4)")

    log(f"ALL DONE in {time.time() - t0:.0f}s")
    save_log()


if __name__ == "__main__":
    main()
