"""V3.14 second-round review experiments (experiment-only, no commit, no push).

Six blocks answering the turn-69 referee follow-ups:

  EA  project-heterogeneous mobilisation rates eta_i (product-slip scenario)
      + a directed budget-sharing variant tau_i ∝ (1-eta_i) K_i ("pay the
      friction, not the size").  Answers: does the ranking flip, who gains,
      and does targeting raise welfare at the SAME budget?
  EB  break-even anchors nu* and p_c* under the corrected welfare account
      (welfare-zero and BCR=1 crossings), analytic-vs-numeric cross-check.
  EC  counterfactual rule comparison: current-base sharing tau_i(A) vs the
      true-entry counterfactual tau_i(A + {i}) (referee P0 item 3).
  ED  fixed component in F_i (alpha * mean + (1-alpha) * proportional):
      weak dominance breaks, project-level regime pattern, steady state.
  EE  proposition-D3 approximation error table: numeric crisis-conditional
      rate vs the geometric-residence first-order theory, per lambda.
  EF  general exact identity P_i = (1-pi_C) sigma_i + pi_C * sigma_C,i with
      the saturation bound log(1 - sigma_C) = -beta * gap_C,i (per project).

All outputs -> results/v314_review/tables2/ + extra2_log.txt.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import run_v313 as base
import run_v314_review as r14

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v314_review/tables2"
OUT.mkdir(parents=True, exist_ok=True)

from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Env, V313Regime, build_v313_regimes
from src.model.v313_price_states import N_PRICE_STATES, STATE_C
from src.model.v3131_projects import build_operating_cohort
from src.model.v39_song_payoff import logistic
from src.simulation.v313_joint_chain import joint_stationary

BETA = 1e-6
NU = 6500.0
ETA_HOMO = 0.3
P_C = 1.0 / 6.0
PI_C = P_C / (1.0 + P_C)
TAX = 1320.0
C_E = 3700.0
STEPS = 100.0

LOG: list[str] = []


def log(msg: str) -> None:
    line = f"[extra2] {msg}"
    print(line, flush=True)
    LOG.append(line)


# --- params / cohort / baseline -----------------------------------------------

params = ModelParams()
cohort = build_operating_cohort(params)
N = cohort.n_projects
K = cohort.capacity_t_year
F = cohort.maintenance_cost_yuan
ENV_M = cohort.maintenance_env_yuan
K_TOT = cohort.total_capacity
B_CAP = float(F.sum())  # 11.2 M yuan, unchanged budget anchor

diesel = base.read_diesel_series(base.DIESEL_FILE)
est = base.estimate_price_states(C_E, TAX, diesel=diesel)
P_NET = est.p_net_mean
annual_matrix = est.annual_transition(P_C)
env_base = V313Env(p_net_yuan_per_t=P_NET, crisis_premium=0.0,
                   restart_rate=ETA_HOMO, crisis_probability=P_C)
regimes = build_v313_regimes(B_CAP, 300.0)
C_SOC = params.social_variable_cost_yuan_per_tonne
E_EM = params.emergency_environmental_damage_yuan_per_tonne
LAMBDA_F = params.fiscal_shadow_cost

log(f"setup: N={N} K_tot={K_TOT/1e4:.0f}万t B_cap={B_CAP/1e4:.0f}万 P_net={P_NET:.2f} "
    f"c_soc={C_SOC} e_em={E_EM} lambda_F={LAMBDA_F}")


# --- generic gap-injected chain solver (mirrors v313_joint_chain exactly) ------

def stationary_with_gap(gap_fn, annual_matrix: np.ndarray, beta: float,
                        steps_per_year: float = STEPS) -> np.ndarray:
    """Exact stationary law with an arbitrary gap function.

    One chain step: the price state redraws with the spread-out annual matrix
    (I + (T - I)/m), then ONE uniform project revises with the Fermi
    probability conditional on the NEW state.  Identical to
    v313_joint_chain.joint_stationary when gap_fn = v313_payoff_gap.
    """
    t_step = np.eye(N_PRICE_STATES) + (annual_matrix - np.eye(N_PRICE_STATES)) / steps_per_year
    size = (1 << N) * N_PRICE_STATES
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for state_a in range(1 << N):
        for price_state in range(N_PRICE_STATES):
            row = state_a * N_PRICE_STATES + price_state
            for state_new in range(N_PRICE_STATES):
                p_state = float(t_step[price_state, state_new])
                if p_state <= 0.0:
                    continue
                stay_mass = p_state
                for i in range(N):
                    bit = 1 << i
                    gap = gap_fn(i, state_a, state_new)
                    if state_a & bit:
                        p_flip = logistic(-beta * gap) / N
                        target_a = state_a & ~bit
                    else:
                        p_flip = logistic(beta * gap) / N
                        target_a = state_a | bit
                    if p_flip > 0.0:
                        rows.append(row)
                        cols.append(target_a * N_PRICE_STATES + state_new)
                        data.append(p_flip * p_state)
                        stay_mass -= p_flip * p_state
                rows.append(row)
                cols.append(state_a * N_PRICE_STATES + state_new)
                data.append(stay_mass)
    P = sp.csr_matrix((data, (rows, cols)), shape=(size, size))
    M = (P.T - sp.identity(size, format="csr")).tocsc()
    M_last = M.tolil()
    M_last[size - 1, :] = 1.0
    b = np.zeros(size)
    b[size - 1] = 1.0
    pi = np.asarray(spla.spsolve(M_last.tocsc(), b), dtype=float)
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def signed_marginals(pi: np.ndarray):
    """P(A) marginal, per-project overall / crisis-conditional signing prob."""
    marg = pi.reshape(-1, N_PRICE_STATES)
    p_a = marg.sum(axis=1)
    col_c = marg[:, STATE_C]
    tot_c = float(col_c.sum())
    p_over = np.zeros(N)
    p_cris = np.zeros(N)
    for s in range(1 << N):
        if p_a[s] > 0.0:
            for i in range(N):
                if s & (1 << i):
                    p_over[i] += p_a[s]
        if col_c[s] > 0.0:
            for i in range(N):
                if s & (1 << i):
                    p_cris[i] += col_c[s]
    p_cris /= tot_c
    return p_a, p_over, p_cris


def maint_expectations(pi: np.ndarray):
    """E[sum_{i in A} F_i] and E[sum_{i in A} env_maint_i]."""
    p_a = pi.reshape(-1, N_PRICE_STATES).sum(axis=1)
    tot_f = np.zeros(1 << N)
    tot_e = np.zeros(1 << N)
    for s in range(1 << N):
        for i in range(N):
            if s & (1 << i):
                tot_f[s] += F[i]
                tot_e[s] += ENV_M[i]
    return float(p_a @ tot_f), float(p_a @ tot_e)


def metrics_eta_vec(pi: np.ndarray, regime: V313Regime, eta_vec: np.ndarray,
                    p_c: float, nu: float) -> dict:
    """Corrected-account metrics with project-heterogeneous mobilisation.

    Q_C(A) = sum_i [eta_i + (1 - eta_i) a_i] K_i ("the more the better").
    Signed-capacity metrics are eta-free; only the mobilised-output and
    welfare accounts use eta_vec.
    """
    pi_c = p_c / (1.0 + p_c)
    _, p_over, p_cris = signed_marginals(pi)
    e_k = float(pi.reshape(-1, N_PRICE_STATES).sum(axis=1) @ _cap_vector())
    e_k_c = float(p_cris @ K)
    q_crisis = float(np.sum(K * (eta_vec + (1.0 - eta_vec) * p_cris)))
    mean_cap = e_k
    maint_f, maint_e = maint_expectations(pi)

    subsidy = pi_c * regime.output_subsidy_yuan_per_t * e_k_c
    s0_prem = 0.0  # pi_L = 0 baseline: the S0 premium account is inert here
    fiscal = regime.capacity_budget_yuan + subsidy + regime.admin_cost_yuan + s0_prem
    substitution = nu * pi_c * q_crisis
    resource = C_SOC * pi_c * q_crisis
    emis = E_EM * pi_c * q_crisis
    deadweight = LAMBDA_F * fiscal
    w_old = substitution - resource - emis - maint_e - deadweight
    w_corr = w_old - maint_f
    return {
        "regime": regime.regime_id,
        "mean_capacity_share": mean_cap / K_TOT,
        "crisis_capacity_share": e_k_c / K_TOT,
        "mobilised_crisis_t": q_crisis,
        "mobilised_share": q_crisis / K_TOT,
        "fiscal_outlay_yuan": fiscal,
        "substitution_value_yuan": substitution,
        "resource_cost_yuan": resource,
        "crisis_emissions_yuan": emis,
        "maint_resource_yuan": maint_f,
        "maint_env_yuan": maint_e,
        "welfare_old_yuan": w_old,
        "welfare_corrected_yuan": w_corr,
    }


_CAP_VEC_CACHE: np.ndarray | None = None


def _cap_vector() -> np.ndarray:
    global _CAP_VEC_CACHE
    if _CAP_VEC_CACHE is None:
        vec = np.zeros(1 << N)
        for s in range(1 << N):
            for i in range(N):
                if s & (1 << i):
                    vec[s] += K[i]
        _CAP_VEC_CACHE = vec
    return _CAP_VEC_CACHE


def build_eta_gap(regime: V313Regime, env: V313Env, eta_vec: np.ndarray,
                  excise: float, c_e: float):
    """Gap with project-heterogeneous mobilisation (A1 / A2 share this)."""
    m_unsigned = env.crisis_market_price() - c_e - excise

    def gap(i: int, state: int, price_state: int) -> float:
        g = regime.capacity_fee(cohort, i, state) - F[i]
        if price_state == STATE_C:
            p_settle = (env.crisis_contract_price() if regime.contract_settlement
                        else env.crisis_market_price())
            m_signed = p_settle - c_e - excise + regime.output_subsidy_yuan_per_t
            g += K[i] * (m_signed - eta_vec[i] * m_unsigned)
        return g

    return gap


def build_directed_fee(w_vec: np.ndarray):
    """Directed budget sharing: tau_i = B_cap * w_i K_i / sum_{j in A} w_j K_j."""
    wk = w_vec * K

    def fee(i: int, state: int) -> float:
        denom = 0.0
        for j in range(N):
            if state & (1 << j):
                denom += wk[j]
        if denom <= 0.0:
            return B_CAP  # first signer claims the whole capped budget
        return B_CAP * wk[i] / denom

    return fee


def build_true_entry_gap(regime: V313Regime, env: V313Env, excise: float, c_e: float):
    """Rule B: the entrant's fee uses the POST-entry base K(A) + K_i."""
    m_unsigned = env.crisis_market_price() - c_e - excise

    def gap(i: int, state: int, price_state: int) -> float:
        base_k = cohort.signed_capacity(state)
        post = base_k + K[i]
        tau = B_CAP * K[i] / post if (regime.capacity_budget_yuan > 0.0) else 0.0
        g = tau - F[i]
        if price_state == STATE_C:
            p_settle = (env.crisis_contract_price() if regime.contract_settlement
                        else env.crisis_market_price())
            m_signed = p_settle - c_e - excise + regime.output_subsidy_yuan_per_t
            g += K[i] * (m_signed - env.restart_rate * m_unsigned)
        return g

    return gap


# --- experiment blocks ----------------------------------------------------------

def guard_homogeneous() -> None:
    """The gap-injected solver must reproduce v313_joint_chain bit-for-bit."""
    reg = regimes["S1"]
    pi_a = joint_stationary(cohort, reg, env_base, annual_matrix, BETA, TAX, C_E, STEPS)
    gap_a = build_eta_gap(reg, env_base, np.full(N, ETA_HOMO), TAX, C_E)
    pi_b = stationary_with_gap(gap_a, annual_matrix, BETA, STEPS)
    err = float(np.max(np.abs(pi_a - pi_b)))
    log(f"guard homogeneous-eta solver: max|pi_a - pi_b| = {err:.3e}")
    if err > 1e-10:
        raise ArithmeticError("gap-injected solver does not match v313_joint_chain")


def ea_heterogeneous_eta() -> None:
    log("EA: project-heterogeneous mobilisation rates (product-slip scenario)")
    # Product-slip scenario (scenario setting, NOT an econometric estimate):
    # diesel-share of output drives the share of unsigned capacity that can
    # be mobilised as emergency fuel without reprocessing.
    eta_names = {
        "神华宁煤煤间接液化": 0.80,
        "神华鄂尔多斯直接液化一期": 0.70,
        "兖矿煤间接液化示范": 0.60,
        "潞安油化电热一体化一期": 0.55,
        "伊泰杭锦旗120万吨": 0.15,
        "伊泰16万吨示范": 0.20,
        "延长石油榆林合成气制油": 0.45,
    }
    eta_vec = np.array([eta_names[nm] for nm in cohort.project_names])
    w_vec = 1.0 - eta_vec
    log("  eta_i = " + ", ".join(f"{cohort.project_names[i]}:{eta_vec[i]:.2f}" for i in range(N)))
    log(f"  mobilisation margin (1-eta_i)*K_i: "
        + ", ".join(f"{cohort.project_names[i]}:{w_vec[i]*K[i]/1e4:.0f}万t" for i in range(N)))

    rows = []
    proj_rows = []
    # A1 heterogeneous eta, CURRENT proportional sharing (tau ∝ K_i)
    reg_s1 = regimes["S1"]
    gap_s1 = build_eta_gap(reg_s1, env_base, eta_vec, TAX, C_E)
    pi_s1 = stationary_with_gap(gap_s1, annual_matrix, BETA, STEPS)
    reg_s0 = regimes["S0"]
    gap_s0 = build_eta_gap(reg_s0, env_base, eta_vec, TAX, C_E)
    pi_s0 = stationary_with_gap(gap_s0, annual_matrix, BETA, STEPS)
    m1 = metrics_eta_vec(pi_s1, reg_s1, eta_vec, P_C, NU)
    m0 = metrics_eta_vec(pi_s0, reg_s0, eta_vec, P_C, NU)
    dW_a1 = m1["welfare_corrected_yuan"] - m0["welfare_corrected_yuan"]
    for tag, m in (("S0", m0), ("S1", m1)):
        rows.append({"variant": "A1_proportional", "eta_scenario": "base", **m})
    log(f"  A1 (tau ∝ K_i): q_crisis S0={m0['mobilised_crisis_t']/1e4:.1f}万t "
        f"S1={m1['mobilised_crisis_t']/1e4:.1f}万t  dW_corrected={dW_a1/1e8:.4f}亿")

    # A2 heterogeneous eta, DIRECTED sharing (tau ∝ (1-eta_i) K_i), same budget
    fee_dir = build_directed_fee(w_vec)
    reg_dir = V313Regime("S1d", "容量补偿（定向分摊）", B_CAP, 0.0, True, 300_000.0)

    def gap_dir(i, state, ps):
        g = fee_dir(i, state) - F[i]
        if ps == STATE_C:
            m_unsigned = env_base.crisis_market_price() - C_E - TAX
            p_settle = env_base.crisis_contract_price()
            m_signed = p_settle - C_E - TAX
            g += K[i] * (m_signed - eta_vec[i] * m_unsigned)
        return g

    pi_dir = stationary_with_gap(gap_dir, annual_matrix, BETA, STEPS)
    m_dir = metrics_eta_vec(pi_dir, reg_dir, eta_vec, P_C, NU)
    rows.append({"variant": "A2_directed", "eta_scenario": "base", **m_dir})
    dW_a2 = m_dir["welfare_corrected_yuan"] - m0["welfare_corrected_yuan"]
    log(f"  A2 (tau ∝ (1-eta_i)K_i): q_crisis={m_dir['mobilised_crisis_t']/1e4:.1f}万t "
        f"dW_corrected={dW_a2/1e8:.4f}亿  (vs A1 {dW_a1/1e8:.4f}亿)")

    # project-level signing under A1 / A2
    _, p1, pc1 = signed_marginals(pi_s1)
    _, p2, pc2 = signed_marginals(pi_dir)
    _, p0, pc0 = signed_marginals(pi_s0)
    for i in range(N):
        proj_rows.append({
            "project": cohort.project_names[i], "K_i_万t": K[i] / 1e4,
            "eta_i": eta_vec[i], "mobilisation_margin_万t": w_vec[i] * K[i] / 1e4,
            "P_overall_S0": p0[i], "P_crisis_S0": pc0[i],
            "P_overall_A1": p1[i], "P_crisis_A1": pc1[i],
            "P_overall_A2": p2[i], "P_crisis_A2": pc2[i],
            "marginal_value_A1": w_vec[i] * K[i] * (pc1[i] - pc0[i]),
            "marginal_value_A2": w_vec[i] * K[i] * (pc2[i] - pc0[i]),
        })

    # sensitivity: shift all eta_i by delta (clipped to [0.05, 0.95])
    for delta in (-0.15, +0.15):
        eta_shift = np.clip(eta_vec + delta, 0.05, 0.95)
        g1 = build_eta_gap(reg_s1, env_base, eta_shift, TAX, C_E)
        g0 = build_eta_gap(reg_s0, env_base, eta_shift, TAX, C_E)
        pi1 = stationary_with_gap(g1, annual_matrix, BETA, STEPS)
        pi0s = stationary_with_gap(g0, annual_matrix, BETA, STEPS)
        mm1 = metrics_eta_vec(pi1, reg_s1, eta_shift, P_C, NU)
        mm0 = metrics_eta_vec(pi0s, reg_s0, eta_shift, P_C, NU)
        dW = mm1["welfare_corrected_yuan"] - mm0["welfare_corrected_yuan"]
        rows.append({"variant": "A1_proportional", "eta_scenario": f"shift{delta:+.2f}", **mm1})
        rows.append({"variant": "S0_base", "eta_scenario": f"shift{delta:+.2f}", **mm0})
        log(f"  sensitivity eta{delta:+.2f}: dW_corrected={dW/1e8:.4f}亿")

    # homogeneous-eta reference (V3.14 baseline) for the same table
    m1h = metrics_eta_vec(pi_s1, reg_s1, np.full(N, ETA_HOMO), P_C, NU)
    m0h = metrics_eta_vec(pi_s0, reg_s0, np.full(N, ETA_HOMO), P_C, NU)
    rows.append({"variant": "A1_proportional", "eta_scenario": "homogeneous0.3", **m1h})
    rows.append({"variant": "S0_base", "eta_scenario": "homogeneous0.3", **m0h})
    dW_hom = m1h["welfare_corrected_yuan"] - m0h["welfare_corrected_yuan"]
    log(f"  homogeneous eta=0.3 reference: dW_corrected={dW_hom/1e8:.4f}亿")

    pd.DataFrame(rows).to_csv(OUT / "ea_hetero_eta_regimes.csv",
                              index=False, encoding="utf-8-sig")
    pd.DataFrame(proj_rows).to_csv(OUT / "ea_hetero_eta_projects.csv",
                                   index=False, encoding="utf-8-sig")


def eb_breakeven() -> None:
    log("EB: break-even anchors nu* and p_c* (corrected account)")
    # nu scan: nu does not enter the gap -> ONE solve serves the whole line.
    reg_s1, reg_s0 = regimes["S1"], regimes["S0"]
    pi_s1 = stationary_with_gap(build_eta_gap(reg_s1, env_base, np.full(N, ETA_HOMO), TAX, C_E),
                                annual_matrix, BETA, STEPS)
    pi_s0 = stationary_with_gap(build_eta_gap(reg_s0, env_base, np.full(N, ETA_HOMO), TAX, C_E),
                                annual_matrix, BETA, STEPS)
    rows = []
    for nu in (3500.0, 4000.0, 4083.0, 4500.0, 5000.0, 5500.0, 6500.0, 8000.0):
        m1 = metrics_eta_vec(pi_s1, reg_s1, np.full(N, ETA_HOMO), P_C, nu)
        m0 = metrics_eta_vec(pi_s0, reg_s0, np.full(N, ETA_HOMO), P_C, nu)
        dW = m1["welfare_corrected_yuan"] - m0["welfare_corrected_yuan"]
        rows.append({"nu": nu, "dW_corrected_yuan": dW,
                     "dW_yi": dW / 1e8, "ratio_net_over_fiscal": dW / m1["fiscal_outlay_yuan"]})
    df_nu = pd.DataFrame(rows)
    df_nu.to_csv(OUT / "eb_nu_scan.csv", index=False, encoding="utf-8-sig")
    # analytic nu* = c_soc + e_em + [lambda_F*dPhi + (1-pi_C)(C1F + C1env)] / [pi_C*(1-eta)*dE[K|C]]
    c1f = (r14.maint_cost_expectation(pi_s1, cohort)
           - r14.maint_cost_expectation(pi_s0, cohort)) / (1.0 - PI_C)
    c1e = (r14.expected_maintaining_projects_env(pi_s1, cohort)
           - r14.expected_maintaining_projects_env(pi_s0, cohort)) / (1.0 - PI_C)
    _, p1_over, pc1 = signed_marginals(pi_s1)
    _, p0_over, pc0 = signed_marginals(pi_s0)
    d_ek_c = float(pc1 @ K) - float(pc0 @ K)  # crisis-CONDITIONAL capacity gap
    denom = PI_C * (1.0 - ETA_HOMO) * d_ek_c
    # DeltaW(nu) = pi_C*D*(nu - c_soc - e_em) - (1-pi_C)*(c1f + c1e) - lambda_F*dPhi
    nu_star = C_SOC + E_EM + (
        (1.0 - PI_C) * (c1f + c1e) + LAMBDA_F * (B_CAP + 300_000.0)
    ) / denom
    log(f"  analytic nu* = {nu_star:.1f} yuan/t (numeric line crosses near it)")

    # p_c scan: matrix depends on p_c -> re-estimate the annual matrix per cell.
    rows = []
    for p_c in (1/100, 1/60, 1/40, 1/30, 1/20, 1/12, 1/6, 1/3):
        mat = est.annual_transition(p_c)
        env_pc = V313Env(p_net_yuan_per_t=P_NET, crisis_premium=0.0,
                         restart_rate=ETA_HOMO, crisis_probability=p_c)
        pi1 = stationary_with_gap(build_eta_gap(reg_s1, env_pc, np.full(N, ETA_HOMO), TAX, C_E),
                                  mat, BETA, STEPS)
        pi0 = stationary_with_gap(build_eta_gap(reg_s0, env_pc, np.full(N, ETA_HOMO), TAX, C_E),
                                  mat, BETA, STEPS)
        m1 = metrics_eta_vec(pi1, reg_s1, np.full(N, ETA_HOMO), p_c, NU)
        m0 = metrics_eta_vec(pi0, reg_s0, np.full(N, ETA_HOMO), p_c, NU)
        dW = m1["welfare_corrected_yuan"] - m0["welfare_corrected_yuan"]
        # gross safety increment = substitution - resource - emissions (paper's
        # waterfall: 1.894 - 1.107 -> 0.787; maintenance flows excluded here)
        gross = (m1["substitution_value_yuan"] - m1["resource_cost_yuan"]) - (
            m0["substitution_value_yuan"] - m0["resource_cost_yuan"]
        )
        rows.append({"p_c": p_c, "pi_C": p_c / (1 + p_c), "dW_corrected_yi": dW / 1e8,
                     "gross_safety_increment_yi": gross / 1e8,
                     "fiscal_S1_yi": m1["fiscal_outlay_yuan"] / 1e8,
                     "bcr_net": dW / m1["fiscal_outlay_yuan"],
                     "bcr_gross": gross / m1["fiscal_outlay_yuan"]})
    df_pc = pd.DataFrame(rows)
    df_pc.to_csv(OUT / "eb_pc_scan.csv", index=False, encoding="utf-8-sig")
    # crossings by linear interpolation on the two neighbouring grid points
    for col, name in (("dW_corrected_yi", "welfare-zero p_c*"), ("bcr_net", "BCR(net)=1 p_c*"),
                      ("bcr_gross", "BCR(gross)=1 p_c*")):
        y = df_pc[col].values
        x = df_pc["p_c"].values
        sign = np.where(y >= 0, 1, -1)
        idx = np.where(np.diff(sign) != 0)[0]
        if len(idx):
            j = idx[0]
            x0, x1, y0, y1 = x[j], x[j + 1], y[j], y[j + 1]
            xc = x0 - y0 * (x1 - x0) / (y1 - y0)
            log(f"  {name}: between 1/{1/x1:.0f} and 1/{1/x0:.0f} -> p_c* = 1/{1/xc:.0f}")
        else:
            log(f"  {name}: no crossing on the grid")


def ec_counterfactual_rule() -> None:
    log("EC: counterfactual rule comparison (current-base vs true-entry)")
    rows = []
    for rid in ("S0", "S1", "S12"):
        reg = regimes[rid]
        pi_a = stationary_with_gap(build_eta_gap(reg, env_base, np.full(N, ETA_HOMO), TAX, C_E),
                                   annual_matrix, BETA, STEPS)
        pi_b = stationary_with_gap(build_true_entry_gap(reg, env_base, TAX, C_E),
                                   annual_matrix, BETA, STEPS)
        ma = metrics_eta_vec(pi_a, reg, np.full(N, ETA_HOMO), P_C, NU)
        mb = metrics_eta_vec(pi_b, reg, np.full(N, ETA_HOMO), P_C, NU)
        rows.append({"regime": rid, "rule": "A_current_base", **ma})
        rows.append({"regime": rid, "rule": "B_true_entry", **mb})
        log(f"  {rid}: share A={ma['mean_capacity_share']:.4f} B={mb['mean_capacity_share']:.4f} "
            f"| dW-basis W A={ma['welfare_corrected_yuan']/1e8:.4f} B={mb['welfare_corrected_yuan']/1e8:.4f}亿")
    # dW(S1 - S0) under both rules
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="rule", columns="regime", values="welfare_corrected_yuan")
    for rule in ("A_current_base", "B_true_entry"):
        dW = piv.loc[rule, "S1"] - piv.loc[rule, "S0"]
        log(f"  dW(S1-S0) under {rule}: {dW/1e8:.4f}亿")
        df.loc[df["rule"] == rule, "dW_S1_minus_S0"] = dW
    df.to_csv(OUT / "ec_counterfactual_rules.csv", index=False, encoding="utf-8-sig")


def ed_fixed_component() -> None:
    log("ED: fixed component in maintenance cost F_i = alpha*mean + (1-alpha)*proportional")
    alpha = 0.3
    f_mean = F.mean()
    f_new = alpha * f_mean + (1.0 - alpha) * F
    b_cap_new = float(f_new.sum())
    # baseline (proportional-F) solve BEFORE F is swapped out globally
    pi_base = stationary_with_gap(
        build_eta_gap(regimes["S1"], env_base, np.full(N, ETA_HOMO), TAX, C_E),
        annual_matrix, BETA, STEPS,
    )
    # same budget anchor: B_cap = sum F_new = sum F (alpha-weighted sum preserves total)
    reg = V313Regime("S1f", "容量补偿（固定成分成本）", b_cap_new, 0.0, True, 300_000.0)
    f_backup = F.copy()
    globals()["F"] = f_new  # metrics/maint expectations must see the new F
    try:
        m_unsigned = env_base.crisis_market_price() - C_E - TAX

        def gap(i, state, ps):
            tau = reg.capacity_fee(cohort, i, state)
            g = tau - f_new[i]
            if ps == STATE_C:
                p_settle = env_base.crisis_contract_price()
                g += K[i] * ((p_settle - C_E - TAX) - ETA_HOMO * m_unsigned)
            return g

        pi_f = stationary_with_gap(gap, annual_matrix, BETA, STEPS)
        _, p_over, p_cris = signed_marginals(pi_f)
        weak_dom = B_CAP * K / K_TOT - f_new  # all-signed gap per project
        rows = []
        for i in range(N):
            rows.append({
                "project": cohort.project_names[i], "K_i_万t": K[i] / 1e4,
                "F_base_万": F[i] / 1e4, "F_fixed_万": f_new[i] / 1e4,
                "tau_allsigned_万": B_CAP * K[i] / K_TOT / 1e4,
                "weak_dominance_gap_万": weak_dom[i] / 1e4,
                "P_overall_fixed": p_over[i], "P_overall_base": None,
            })
        mf, me = maint_expectations(pi_f)
        e_k = float(_cap_vector() @ pi_f.reshape(-1, N_PRICE_STATES).sum(axis=1))
        e_k_c = float(p_cris @ K)
        pi_c = PI_C
        q = ETA_HOMO * K_TOT + (1 - ETA_HOMO) * e_k_c
        fiscal = b_cap_new + reg.admin_cost_yuan
        w = (NU * pi_c * q - C_SOC * pi_c * q - E_EM * pi_c * q - me - LAMBDA_F * fiscal) - mf
        log(f"  S1(fixed-component): share={e_k/K_TOT:.4f} crisis={e_k_c/K_TOT:.4f} "
            f"W_corr={w/1e8:.4f}亿")
        df = pd.DataFrame(rows)
        # baseline comparison at the same budget (solved before the F swap)
        _, pb, _ = signed_marginals(pi_base)
        df["P_overall_base"] = pb
        df.to_csv(OUT / "ed_fixed_component.csv", index=False, encoding="utf-8-sig")
    finally:
        globals()["F"] = f_backup


def ee_d3_error_table() -> None:
    log("EE: proposition-D3 approximation error table (from e2 results)")
    src = ROOT / "results/v314_review/tables/e2_lambda_sensitivity.csv"
    df = pd.read_csv(src)
    s0 = df[df["regime"] == "S0"][["lambda", "crisis_capacity_share", "theory_S0_crisis_share"]]
    s0 = s0.rename(columns={"crisis_capacity_share": "numeric_S0_crisis_share"})
    s0["error_pp"] = (s0["numeric_S0_crisis_share"] - s0["theory_S0_crisis_share"]) * 100.0
    s0.to_csv(OUT / "ee_d3_error_table.csv", index=False, encoding="utf-8-sig")
    for _, r in s0.iterrows():
        log(f"  lambda={r['lambda']:.0f}: numeric={r['numeric_S0_crisis_share']*100:.2f}% "
            f"theory={r['theory_S0_crisis_share']*100:.2f}% error={r['error_pp']:+.2f}pp")


def ef_identity_general() -> None:
    log("EF: general identity P_i = (1-pi_C) sigma_i + pi_C * sigma_C,i with saturation bound")
    from src.simulation.v313_joint_chain import joint_stationary, project_sign_probability
    from run_v314_review import conditional_project_prob
    reg = regimes["S0"]
    pi = joint_stationary(cohort, reg, env_base, annual_matrix, BETA, TAX, C_E, STEPS)
    p_over = project_sign_probability(pi, cohort)
    p_cris = conditional_project_prob(pi, cohort, STATE_C)
    rows = []
    for i in range(N):
        sigma_i = logistic(-BETA * F[i])
        gap_c = -F[i] + K[i] * (1 - ETA_HOMO) * (P_NET - C_E - TAX)
        beta_gap_c = BETA * gap_c
        log_one_minus = -beta_gap_c  # 1 - sigma_C = e^{-beta*gap} in log space
        ref = (1 - PI_C) * sigma_i + PI_C * (1.0 - math.exp(-beta_gap_c))
        rows.append({
            "project": cohort.project_names[i],
            "beta_gap_C": beta_gap_c,
            "upper_bound_log(1-sigma_C)": log_one_minus,
            "P_overall": p_over[i],
            "identity_general": ref,
            "residual": p_over[i] - ref,
            "P_crisis_numeric": p_cris[i],
        })
        log(f"  {cohort.project_names[i]}: beta*gap_C={beta_gap_c:.1f} "
            f"1-sigma_C<= {math.exp(-beta_gap_c):.2e} residual={p_over[i]-ref:+.2e}")
    pd.DataFrame(rows).to_csv(OUT / "ef_identity_general.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    t0 = time.time()
    guard_homogeneous()
    ea_heterogeneous_eta()
    eb_breakeven()
    ec_counterfactual_rule()
    ed_fixed_component()
    ee_d3_error_table()
    ef_identity_general()
    log(f"all blocks done in {time.time() - t0:.1f}s")
    (OUT / "extra2_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
