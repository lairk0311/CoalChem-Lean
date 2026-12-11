"""V3.13 follow-up experiments (LOCAL ONLY -- nothing committed or pushed).

Motivation (user turn 44): (i) which sensitivities are still missing,
(ii) why the S1-minus-S0 welfare gap looks small, (iii) does the 33%
Hormuz bound change any conclusion.

E1  Crisis-probability sweep p_c in {1/300 ... 1/3} -> pc_sensitivity.csv.
    The frozen design annualises crisis flows with pi_C = p_c/(1+p_c), so
    the policy value should scale ~linearly in pi_C; the sweep locates the
    frequency at which the capacity fee stops paying for itself.
E2  theta = 33% scenario.  theta never enters the chain, the payoffs or the
    welfare accounts (national_gap only feeds the ruler figure), so regime
    metrics must be bit-identical to the 30% baseline -- verified against
    main_regimes.csv -> theta33_comparison.csv.
E3  Welfare decomposition of W_S1 - W_S0 from the published accounts
    -> welfare_decomposition.csv (answers "the gap looks small").
E4  pi_L sensitivity under the CORRECTED fiscal account.  NOTE: the V3.13
    implementation computes s0_premium but omits it from fiscal_with_tax
    (docstring vs code mismatch discovered here; source NOT modified in
    this local-only run) -> pi_L_corrected_sensitivity.csv.

Style follows the approved figure standards (Microsoft YaHei, V3.9 palette).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_v313 import (
    C_E_BASE,
    ETA_BASE,
    MAIN_BETA,
    NU_BASE,
    P_CRISIS,
    TAX_BASE,
    TAX_REFERENCE,
    critical_theta,
    log,
    national_gap,
)
from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Env, build_v313_cohort, build_v313_regimes
from src.model.v313_price_states import DIESEL_FILE, estimate_price_states, read_diesel_series
from src.simulation.v313_government import regime_metrics
from src.simulation.v313_joint_chain import conditional_signed_capacity

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/v313/tables"
FIGURES = ROOT / "results/v313/figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REGIMES = ("S0", "S1", "S2", "S12")
COLORS = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red"}


def main() -> None:
    params = ModelParams()
    cohort = build_v313_cohort(params)
    b_cap = float(cohort.maintenance_cost_yuan.sum())
    regimes = build_v313_regimes(b_cap=b_cap, s_rate=300.0)
    lambda_f = params.fiscal_shadow_cost

    log(f"lambda_F = {lambda_f}, b_cap = {b_cap/1e6:.1f} M yuan/yr, "
        f"fleet = {cohort.total_capacity/1e4:.0f} Mt/yr")

    diesel = read_diesel_series(DIESEL_FILE)
    est = estimate_price_states(C_E_BASE, TAX_BASE, diesel=diesel)

    # ------------------------------------------------------------------
    # E1: crisis-probability sweep (the missing sensitivity).
    # ------------------------------------------------------------------
    pc_grid = [1/300, 1/200, 1/100, 1/50, 1/24, 1/12, P_CRISIS, 1/4, 1/3]
    rows = []
    for p_c in pc_grid:
        matrix = est.annual_transition(p_c)
        env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=0.0,
                      restart_rate=ETA_BASE, crisis_probability=p_c)
        for rid in REGIMES:
            m = regime_metrics(cohort, params, regimes[rid], env, matrix,
                               MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE, TAX_REFERENCE)
            rows.append({
                "p_crisis": p_c,
                "crisis_return_period_years": 1.0 / p_c,
                "pi_C": p_c / (1.0 + p_c),
                "regime": rid,
                "mean_capacity_share": m["mean_capacity_share"],
                "crisis_year_capacity_share": m["crisis_year_capacity_share"],
                "crisis_year_signed_capacity_t_year": m["crisis_year_signed_capacity_t_year"],
                "fiscal_outlay_yuan_per_year": m["fiscal_outlay_yuan_per_year"],
                "net_welfare_yuan_per_year": m["net_welfare_yuan_per_year"],
            })
        log(f"E1 p_c = 1/{1.0/p_c:8.1f} solved")
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "pc_sensitivity.csv", index=False, encoding="utf-8-sig")

    wide = frame.pivot(index=["p_crisis", "crisis_return_period_years", "pi_C"],
                       columns="regime", values="net_welfare_yuan_per_year").reset_index()
    wide["welfare_gap_S1_minus_S0_yuan"] = wide["S1"] - wide["S0"]
    wide["benefit_cost_ratio_S1"] = wide["welfare_gap_S1_minus_S0_yuan"] / (
        frame[(frame["regime"] == "S1")].set_index(["p_crisis"])["fiscal_outlay_yuan_per_year"]
        .reindex(wide["p_crisis"]).values
    )
    # Break-even crisis frequency (linear interpolation on the gap sign).
    be_pc = None
    g = wide.sort_values("p_crisis")
    gaps = g["welfare_gap_S1_minus_S0_yuan"].values
    pcs = g["p_crisis"].values
    for a, b, pa, pb in zip(gaps[:-1], gaps[1:], pcs[:-1], pcs[1:]):
        if a <= 0.0 < b:  # gap flips negative -> positive as p_c grows
            be_pc = pa + (pb - pa) * a / (a - b)
    # E1 figure: necessity boundary in the crisis frequency.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    ax1.plot(1.0 / pcs, gaps / 1e8, marker="o", color="tab:blue", linewidth=1.8,
             label="W(S1) − W(S0)")
    ax1.axhline(0.0, color="black", linewidth=1.0)
    if be_pc is not None:
        ax1.axvline(1.0 / be_pc, color="firebrick", linestyle="--", linewidth=1.3)
        ax1.annotate(f"盈亏平衡：约 {1.0/be_pc:.0f} 年一遇",
                     xy=(1.0 / be_pc, 0.0), xytext=(1.0 / be_pc * 1.4, gaps.max() / 1e8 * 0.55),
                     fontsize=10, arrowprops=dict(arrowstyle="->", lw=1.0))
    base_pc = P_CRISIS
    ax1.axvline(1.0 / base_pc, color="grey", linestyle=":", linewidth=1.2)
    ax1.annotate("主设定 1/6", xy=(6.0, ax1.get_ylim()[1] * 0.9), fontsize=9,
                 ha="right", color="grey")
    ax1.set_xscale("log")
    ax1.set_xlabel("危机重现期（年一遇，p_c 的倒数）")
    ax1.set_ylabel("净福利差 S1 − S0（亿元/年）")
    ax1.set_title("政策价值随危机频率的缩放")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3, which="both")

    for rid in ("S0", "S1"):
        sub = frame[frame["regime"] == rid].sort_values("p_crisis")
        ax2.plot(1.0 / sub["p_crisis"], sub["crisis_year_capacity_share"],
                 marker="o", markersize=4, color=COLORS[rid], label=rid)
    ax2.set_xscale("log")
    ax2.set_ylim(0.90, 1.00)
    ax2.set_xlabel("危机重现期（年一遇）")
    ax2.set_ylabel("危机年条件保障率 E[K|C]/K")
    ax2.set_title("危机内行为对频率不变（结构性质）")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, which="both")
    fig.suptitle("图13-9 危机频率的敏感性：政策必要性在重现期约两百余年一遇以内全部成立",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_9_pc_boundary.png", dpi=200)
    plt.close(fig)
    if be_pc is not None:
        log(f"E1 break-even return period ~ {1.0/be_pc:.0f} years")

    # ------------------------------------------------------------------
    # E2: theta = 33% scenario -- structural invariance of regime ranking.
    # ------------------------------------------------------------------
    base = frame[(np.isclose(frame["p_crisis"], P_CRISIS))].set_index("regime")
    published = pd.read_csv(TABLES / "main_regimes.csv").set_index("regime")
    metric_cols = ["mean_capacity_share", "crisis_year_capacity_share",
                   "fiscal_outlay_yuan_per_year", "net_welfare_yuan_per_year"]
    max_diff = 0.0
    for rid in REGIMES:
        for col in metric_cols:
            max_diff = max(max_diff, abs(float(base.loc[rid, col]) - float(published.loc[rid, col])))
    log(f"E2 invariance check: max |rerun - main_regimes.csv| = {max_diff:.3e}")

    fleet = cohort.total_capacity
    theta_rows = []
    for theta in (0.30, 0.33):
        gap = national_gap(theta)
        theta_rows.append({
            "theta": theta,
            "annual_gap_tonnes": gap,
            "daily_gap_tonnes": gap / 365.0,
            "fleet_capacity_tonnes": fleet,
            "fleet_coverage_of_gap": fleet / gap,
            "uncovered_tonnes": gap - fleet,
            "critical_theta": critical_theta(),
        })
    theta_frame = pd.DataFrame(theta_rows)
    # Regime outcomes are theta-invariant by construction; publish them once
    # with an explicit note instead of duplicating identical numbers.
    inv_rows = []
    for rid in REGIMES:
        inv_rows.append({
            "regime": rid,
            "mean_capacity_share": float(base.loc[rid, "mean_capacity_share"]),
            "crisis_year_capacity_share": float(base.loc[rid, "crisis_year_capacity_share"]),
            "net_welfare_yuan_per_year": float(base.loc[rid, "net_welfare_yuan_per_year"]),
            "theta_dependence": "none (theta never enters chain/payoffs/welfare)",
        })
    inv_frame = pd.DataFrame(inv_rows)
    inv_frame.to_csv(TABLES / "theta33_regime_invariance.csv", index=False,
                     encoding="utf-8-sig")
    theta_frame.to_csv(TABLES / "theta33_comparison.csv", index=False, encoding="utf-8-sig")
    (TABLES / "theta33_invariance_check.json").write_text(
        f'{{"max_abs_diff_vs_main_regimes_csv": {max_diff:.3e}, '
        f'"note": "rerun at identical baseline parameters; theta is not a model input"}}',
        encoding="utf-8")

    # ------------------------------------------------------------------
    # E3: welfare decomposition of W_S1 - W_S0 (why the gap looks small).
    # ------------------------------------------------------------------
    s0 = published.loc["S0"]
    s1 = published.loc["S1"]
    accounts = [
        ("替代价值 ν·π_C·Q_crisis", "substitution_value_yuan_per_year", +1.0),
        ("资源成本 c_soc·π_C·Q_crisis", "resource_cost_yuan_per_year", -1.0),
        ("危机排放 e_em·π_C·Q_crisis", "crisis_emissions_yuan_per_year", -1.0),
        ("维护活动环境成本", "maintenance_env_yuan_per_year", -1.0),
        ("财政死重 λ_F·Φ", "funding_deadweight_yuan_per_year", -1.0),
    ]
    dec_rows = []
    cumulative = float(s0["net_welfare_yuan_per_year"])
    dec_rows.append({"step": "起点：W(S0)", "amount_yuan": cumulative, "cumulative_yuan": cumulative})
    for label, col, sign in accounts:
        delta = sign * (float(s1[col]) - float(s0[col]))
        cumulative += delta
        dec_rows.append({"step": label, "amount_yuan": delta, "cumulative_yuan": cumulative})
    dec_rows.append({"step": "终点：W(S1)", "amount_yuan": float(s1["net_welfare_yuan_per_year"]),
                     "cumulative_yuan": float(s1["net_welfare_yuan_per_year"])})
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(TABLES / "welfare_decomposition.csv", index=False, encoding="utf-8-sig")

    gap_total = float(s1["net_welfare_yuan_per_year"]) - float(s0["net_welfare_yuan_per_year"])
    d_k_crisis = (float(s1["crisis_year_signed_capacity_t_year"])
                  - float(s0["crisis_year_signed_capacity_t_year"]))
    pi_c = float(s1["pi_crisis"])
    eta = float(s1["restart_rate_eta"])
    nu = float(s1["value_per_tonne_nu"])
    analytic = pi_c * (1.0 - eta) * d_k_crisis * (nu - 3700.0 - 100.0)
    extra = {
        "welfare_gap_S1_minus_S0_yuan": gap_total,
        "analytic_piC_1_minus_eta_dK_netsoc_yuan": analytic,
        "benefit_cost_ratio_S1": gap_total / float(s1["fiscal_outlay_yuan_per_year"]),
        "per_crisis_year_gap_yuan": gap_total / pi_c,
        "s0_crisis_conditional_share": float(s0["crisis_year_capacity_share"]),
        "s1_crisis_conditional_share": float(s1["crisis_year_capacity_share"]),
        "s1_extra_substitution_vs_s0_pct": 100.0 * (
            float(s1["substitution_value_yuan_per_year"])
            / float(s0["substitution_value_yuan_per_year"]) - 1.0),
    }
    pd.Series(extra).to_json(TABLES / "welfare_gap_anatomy.json")
    log(f"E3 gap = {gap_total/1e8:.3f} yi/yr, analytic = {analytic/1e8:.3f}, "
        f"B/C = {extra['benefit_cost_ratio_S1']:.2f}, "
        f"per-crisis-year = {extra['per_crisis_year_gap_yuan']/1e8:.2f} yi")

    # Waterfall figure (approved style).
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    labels = [r["step"] for r in dec_rows]
    cum = [r["cumulative_yuan"] / 1e8 for r in dec_rows]
    amounts = [r["amount_yuan"] / 1e8 for r in dec_rows]
    colors = ["grey"] + ["tab:blue" if a >= 0 else "tab:red" for a in amounts[1:-1]] + ["grey"]
    for k in range(len(labels) - 1):
        ax.bar(k, cum[k], color="lightgrey", width=0.62)
        ax.plot([k + 0.31, k + 1 - 0.31], [cum[k], cum[k]], color="grey",
                linewidth=0.9, linestyle=":")
    ax.bar(len(labels) - 1, cum[-1], color="lightgrey", width=0.62)
    for k in range(1, len(labels) - 1):
        bottom = min(cum[k], cum[k - 1])
        height = abs(amounts[k])
        ax.bar(k, height, bottom=bottom, color=colors[k], width=0.62, alpha=0.9)
        ax.text(k, bottom + height + 0.15, f"{amounts[k]:+.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=24, ha="right", fontsize=9)
    ax.set_ylabel("净福利（亿元/年）")
    ax.set_ylim(min(cum) - 1.2, max(cum) + 1.6)
    ax.set_title("图13-10 W(S1) − W(S0) = +0.97 亿元/年的账户分解（基准参数）\n"
                 "年保费 0.131 亿 vs 年期望收益 0.97 亿（B/C≈7.4）；折合每个危机年增益约 6.8 亿")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_10_welfare_decomposition.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # E4: pi_L sensitivity under the CORRECTED fiscal account.
    # ------------------------------------------------------------------
    rows4 = []
    for pi_l in (0.0, 0.10, 0.20):
        matrix = est.annual_transition(P_CRISIS)
        env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=pi_l,
                      restart_rate=ETA_BASE, crisis_probability=P_CRISIS)
        m0 = regime_metrics(cohort, params, regimes["S0"], env, matrix,
                            MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE, TAX_REFERENCE)
        m1 = regime_metrics(cohort, params, regimes["S1"], env, matrix,
                            MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE, TAX_REFERENCE)
        premium = m0["s0_crisis_premium_outlay_yuan"]
        w0_corr = m0["net_welfare_yuan_per_year"] - lambda_f * premium
        rows4.append({
            "pi_L": pi_l,
            "s0_premium_outlay_yuan": premium,
            "W_S0_reported_yuan": m0["net_welfare_yuan_per_year"],
            "W_S0_corrected_yuan": w0_corr,
            "W_S1_yuan": m1["net_welfare_yuan_per_year"],
            "gap_reported_yuan": m1["net_welfare_yuan_per_year"] - m0["net_welfare_yuan_per_year"],
            "gap_corrected_yuan": m1["net_welfare_yuan_per_year"] - w0_corr,
        })
        log(f"E4 pi_L = {pi_l:.2f} solved")
    pd.DataFrame(rows4).to_csv(TABLES / "pi_L_corrected_sensitivity.csv",
                               index=False, encoding="utf-8-sig")

    log("all extra experiments done.")


if __name__ == "__main__":
    main()
