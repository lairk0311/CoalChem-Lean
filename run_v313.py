"""V3.13 driver: capacity-retention hysteresis under the Hormuz benchmark.

New in V3.13 (all design decisions frozen with the user, turns 35-41):

* Demand benchmark: all-out Hormuz closure, D(theta) = 3.78 - [5.7773(1-theta)
  + 2.16] * 0.56 (Mt/yr, 2025 base, NO buffers).  theta* = 20.5% is the
  refined-product self-sufficiency margin; theta = 30% (main) gives
  D = 30.57 Mt/yr >> the 9.59 Mt fleet -- crisis deliveries substitute
  strategic-reserve use one-for-one ("the more the better").
* Price states enter the chain: L/M/H classified by the unit operating
  margin m = P_net - c_e - t_e on monthly diesel net prices (spot / 1.13),
  transitions estimated from 2014-2026 data (MLE + Jeffreys smoothing,
  P_norm = P_m ** 12); the crisis state is an annual iid event p_c = 1/6.
* Capacity-retention hysteresis: unsigned capacity restarts in a crisis
  year at rate eta; the capacity fee is BUDGET-CAPPED and shared by signed
  capacity (tau_i = B_cap * K_i / K(A), sum = B_cap identically), which
  restores the frequency dependence the evolutionary layer rests on.
* Government: reserve-substitution welfare anchor nu, S0 crisis-market
  premium enters the fiscal account (turn-34 symmetry), forgone excise
  (t_ref - t_e) * Q_annual, welfare + security-rate dual reporting.

Baseline: B_cap = sum F_i = 12.8 M yuan/yr (full-signature fee = F_i),
s = 300 yuan/t (~57% of the contract margin), eta = 0.3, nu = 6,500,
t_e = 1,320, c_e = 3,700, beta = 1e-6.

Figure/table style follows the approved V3.9/V3.11/V3.12 standards.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.model.parameters import ModelParams
from src.model.v313_payoff import (
    V313Env,
    build_v313_cohort,
    build_v313_regimes,
    first_sign_wait_steps,
)
from src.model.v313_price_states import (
    DIESEL_FILE,
    STATE_C,
    STATE_H,
    STATE_L,
    STATE_M,
    STATE_NAMES,
    estimate_price_states,
    read_diesel_series,
    stationary_of,
)
from src.simulation.v313_government import (
    choose_regime,
    government_enumeration,
    necessity_boundary_eta,
    regime_metrics,
)
from src.simulation.v313_joint_chain import (
    conditional_signed_capacity,
    count_distribution,
    expected_signed_capacity,
    joint_stationary,
    pi_matrix,
    project_sign_probability,
    simulate_trajectories,
    state_marginal,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/v313/tables"
FIGURES = ROOT / "results/v313/figures"
EXP_DIR = ROOT / "experiments/v313"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
EXP_DIR.mkdir(parents=True, exist_ok=True)

# --- Frozen baseline ---------------------------------------------------------
MAIN_BETA = 1e-6
BETAS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
C_E_BASE = 3700.0
TAX_BASE = 1320.0
TAX_REFERENCE = 1320.0
NU_BASE = 6500.0
ETA_BASE = 0.3
PI_L_BASE = 0.0
P_CRISIS = 1.0 / 6.0
COLORS = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red"}

# --- Demand benchmark constants (user reference material, 2025 base) ---------
IMPORT_2025 = 5.7773e8   # crude imports, t/yr
DOMESTIC_2025 = 2.16e8   # domestic crude, t/yr
YIELD_RATE = 0.56        # refined-product yield (uniform assumption)
DEMAND_2025 = 3.78e8     # refined-product consumption, t/yr
HORMUZ_BAND = (0.30, 0.33)


def national_gap(theta: float) -> float:
    """Annual net refined-product gap under import share theta cut (Mt/yr)."""
    supply = (IMPORT_2025 * (1.0 - theta) + DOMESTIC_2025) * YIELD_RATE
    return max(DEMAND_2025 - supply, 0.0)


def critical_theta() -> float:
    """theta* where supply exactly meets demand."""
    return 1.0 - (DEMAND_2025 / YIELD_RATE - DOMESTIC_2025) / IMPORT_2025


def main() -> None:
    params = ModelParams()
    cohort = build_v313_cohort(params)
    regimes = build_v313_regimes(
        b_cap=float(cohort.maintenance_cost_yuan.sum()), s_rate=300.0
    )
    log("price-state estimation (real diesel data) ...")
    diesel = read_diesel_series(DIESEL_FILE)
    est = estimate_price_states(C_E_BASE, TAX_BASE, diesel=diesel)
    save_price_states(est, diesel)

    log(f"fleet {cohort.total_capacity/1e4:.0f} Mt/yr, "
        f"B_cap = {float(cohort.maintenance_cost_yuan.sum())/1e6:.1f} M yuan/yr, "
        f"P_net mean = {est.p_net_mean:.0f} yuan/t, "
        f"loss-state share = {est.loss_state_frequency:.3f}")

    annual_matrix = est.annual_transition(P_CRISIS)
    env_base = V313Env(
        p_net_yuan_per_t=est.p_net_mean,
        crisis_premium=PI_L_BASE,
        restart_rate=ETA_BASE,
        crisis_probability=P_CRISIS,
    )

    fig13_1_gap_scale(cohort)
    fig13_2_price_states(est)
    fig13_4_regime_metrics(params, cohort, regimes, env_base, annual_matrix)
    fig13_3_beta_trajectories(params, cohort, regimes, est, env_base)
    fig13_5_eta_boundary(params, cohort, regimes, env_base, annual_matrix)
    fig13_6_project_level(params, cohort, regimes, env_base, annual_matrix, est)
    fig13_7_tax_dual_channel(params, cohort, regimes, diesel, est)
    fig13_8_stationary_shapes(params, cohort, regimes, env_base, annual_matrix)
    sensitivity_matrix(params, cohort, regimes, est, env_base, annual_matrix)

    log("done.")


# ---------------------------------------------------------------------------
# Archive helpers.
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[v313] {msg}", flush=True)


def save_price_states(est, diesel) -> None:
    """Archive the estimation (monthly frame + matrices + stats)."""
    est.monthly.to_csv(EXP_DIR / "price_states_monthly.csv", index=False, encoding="utf-8-sig")
    np.savetxt(EXP_DIR / "monthly_transition_matrix.csv", est.monthly_matrix,
               delimiter=",", header="L,M,H", comments="")
    np.savetxt(EXP_DIR / "annual_regular_matrix.csv", est.annual_regular,
               delimiter=",", header="L,M,H", comments="")
    stats = {
        "diesel_window": [str(diesel.index.min().date()), str(diesel.index.max().date())],
        "n_monthly_obs": int(len(est.monthly)),
        "n_transition_pairs": est.n_transition_pairs,
        "c_e": est.c_e,
        "t_e_baseline": est.t_e,
        "vat_rate": 0.13,
        "p_net_mean_yuan_per_t": est.p_net_mean,
        "threshold_loss_yuan_per_t": est.c_e + est.t_e,
        "threshold_healthy_yuan_per_t": est.c_e + est.t_e + 300.0,
        "monthly_matrix": est.monthly_matrix.tolist(),
        "annual_regular_matrix": est.annual_regular.tolist(),
        "stationary_regular": est.stationary_regular.tolist(),
        "state_frequencies_from_data": [
            float((est.monthly["state"] == s).mean()) for s in range(3)
        ],
        "loss_state_stationary_share": est.loss_state_frequency,
        "state_names": list(STATE_NAMES[:3]),
        "crisis_probability": P_CRISIS,
        "crisis_stationary_share": P_CRISIS / (1.0 + P_CRISIS),
        "smoothing": "Jeffreys 0.5 pseudo-counts on monthly transition counts",
    }
    (EXP_DIR / "price_state_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------

def fig13_1_gap_scale(cohort) -> None:
    """Demand-benchmark ruler: theta*, Hormuz band, fleet coverage."""
    thetas = np.linspace(0.0, 0.40, 401)
    gaps = np.array([national_gap(t) for t in thetas]) / 1e4   # Mt/yr
    theta_star = critical_theta()

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ax.plot(thetas * 100, gaps, color="navy", linewidth=2.2,
            label="年度成品油净缺口 D(θ)（满打满算口径）")
    ax.fill_between(thetas * 100, 0, gaps, color="navy", alpha=0.10)
    ax.axvspan(HORMUZ_BAND[0] * 100, HORMUZ_BAND[1] * 100,
               color="crimson", alpha=0.15, label="霍尔木兹封闭带（30%–33%）")
    ax.axvline(theta_star * 100, color="darkorange", linestyle="--", linewidth=1.6,
               label=f"临界中断率 θ* = {theta_star*100:.1f}%（安全边际）")
    fleet_mt = cohort.total_capacity / 1e4
    ax.axhline(fleet_mt, color="tab:green", linestyle="-.", linewidth=1.6,
               label=f"煤制油在产产能 {fleet_mt:.0f} 百万吨/年")
    d30 = national_gap(0.30) / 1e4
    ax.annotate(f"D(30%) = {d30:.0f} 百万吨/年\n煤制油覆盖率 {fleet_mt/d30*100:.1f}%",
                xy=(30, d30), xytext=(16, d30 * 0.82), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
    gap_33 = national_gap(0.33) / 1e4
    ax.annotate(f"D(33%) = {gap_33:.0f} 百万吨/年", xy=(33, gap_33),
                xytext=(34.2, gap_33 * 0.95), fontsize=10)
    ax.set_xlabel("原油进口中断率 θ（%）")
    ax.set_ylabel("年度成品油净缺口（百万吨/年）")
    ax.set_title("图13-1 极端中断情景下的成品油缺口标尺与煤制油战略覆盖率")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_1_gap_scale.png", dpi=200)
    plt.close(fig)

    rows = []
    for theta in (0.20, theta_star, 0.25, 0.30, 0.33):
        gap = national_gap(theta)
        rows.append({
            "theta": theta,
            "annual_gap_tonnes": gap,
            "daily_gap_tonnes": gap / 365.0,
            "fleet_coverage": min(cohort.total_capacity / gap, 1.0) if gap > 0 else float("nan"),
            "uncovered_tonnes": max(gap - cohort.total_capacity, 0.0),
        })
    pd.DataFrame(rows).to_csv(TABLES / "gap_scale.csv", index=False, encoding="utf-8-sig")


def fig13_2_price_states(est) -> None:
    """Empirics: monthly net price with state shading + transition heat map."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4),
                                   gridspec_kw={"width_ratios": [1.5, 1.0]})
    frame = est.monthly
    ax1.plot(frame["month"], frame["p_net_yuan_per_t"], color="navy",
             linewidth=1.1, label="组合净价（产品谱加权/1.13，月均）")
    loss_line = est.c_e + est.t_e
    healthy_line = loss_line + 300.0
    ax1.axhline(loss_line, color="firebrick", linestyle="--", linewidth=1.2,
                label=f"亏损线 m=0（净价 {loss_line:.0f}）")
    ax1.axhline(healthy_line, color="seagreen", linestyle="--", linewidth=1.2,
                label=f"良好线 m=300（净价 {healthy_line:.0f}）")
    # Shade loss-state stretches.
    is_loss = (frame["state"] == STATE_L).values
    start = None
    for idx, flag in enumerate(is_loss):
        if flag and start is None:
            start = frame["month"].iloc[idx]
        elif not flag and start is not None:
            ax1.axvspan(start, frame["month"].iloc[idx], color="crimson", alpha=0.12)
            start = None
    if start is not None:
        ax1.axvspan(start, frame["month"].iloc[-1], color="crimson", alpha=0.12)
    freq_data = float((frame["state"] == STATE_L).mean())
    ax1.set_title("月度组合净价与三态划分（红色 = 亏损态）\n"
                  f"样本亏损态月度频率 = {freq_data:.1%}")
    ax1.set_ylabel("元/吨")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.3)

    mat = est.monthly_matrix
    im = ax2.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = ["L 亏损", "M 微利", "H 良好"]
    ax2.set_xticks(range(3), labels)
    ax2.set_yticks(range(3), labels)
    for r in range(3):
        for c in range(3):
            ax2.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center",
                     color="white" if mat[r, c] > 0.6 else "black", fontsize=10)
    stat = est.stationary_regular
    ax2.set_title("月度转移矩阵（Jeffreys 平滑 MLE）\n"
                  + "  ".join(f"π({lbl})={stat[i]:.2f}" for i, lbl in enumerate(labels)))
    fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.suptitle("图13-2 价格态过程的实证估计（2014–2026 产品组合净价）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_2_price_states.png", dpi=200)
    plt.close(fig)


def fig13_3_beta_trajectories(params, cohort, regimes, est, env_base) -> None:
    """Evolution traces: 30 grey paths + mean, one panel per regime."""
    annual_matrix = est.annual_transition(env_base.crisis_probability)
    n_years = 60
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), sharex=True, sharey=True)
    for ax, regime_id in zip(axes.ravel(), ["S0", "S1", "S2", "S12"]):
        regime = regimes[regime_id]
        traces = simulate_trajectories(
            cohort, regime, env_base, annual_matrix, MAIN_BETA,
            TAX_BASE, C_E_BASE, n_paths=30, n_years=n_years,
            steps_per_year=50, seed=391709,
        ) / 1e4
        for path in traces:
            ax.plot(path, color="grey", alpha=0.30, linewidth=0.7)
        ax.plot(traces.mean(axis=0), color=COLORS[regime_id], linewidth=2.0,
                label="30 路径均值")
        ax.axhline(cohort.total_capacity / 1e4, color="black", linestyle=":",
                  linewidth=1.0, label="全部产能")
        ax.set_title(f"{regime_id} {regime.name}")
        ax.set_ylabel("签约产能（百万吨/年）")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
    for ax in axes[1, :]:
        ax.set_xlabel("年份")
    fig.suptitle(f"图13-3 四制度下签约产能的演化轨迹（β={MAIN_BETA:g}，30 路径 × {n_years} 年）",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_3_beta_trajectories.png", dpi=200)
    plt.close(fig)


def fig13_4_regime_metrics(params, cohort, regimes, env_base, annual_matrix) -> None:
    """Regime comparison (six panels, figure-6 style)."""
    metrics = government_enumeration(
        cohort, params, regimes, env_base, annual_matrix, [MAIN_BETA],
        TAX_BASE, C_E_BASE, NU_BASE, TAX_REFERENCE,
    )
    metrics.to_csv(TABLES / "main_regimes.csv", index=False, encoding="utf-8-sig")

    order = ["S0", "S1", "S2", "S12"]
    colors = [COLORS[r] for r in order]
    fleet_mt = cohort.total_capacity / 1e4
    panels = [
        ("mean_signed_capacity_t_year", "稳态签约产能（百万吨/年）", 1e-6),
        ("mean_capacity_share", "稳态保障率（签约产能/总产能）", 1.0),
        ("crisis_year_capacity_share", "危机年条件保障率", 1.0),
        ("crisis_year_output_t", "危机年行业产出（百万吨）", 1e-6),
        ("fiscal_outlay_yuan_per_year", "财政支出（亿元/年）", 1e-8),
        ("net_welfare_yuan_per_year", "净福利 W_k（亿元/年）", 1e-8),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.0))
    for ax, (col, label, scale) in zip(axes.ravel(), panels):
        values = [float(metrics[metrics["regime"] == r].iloc[0][col]) * scale for r in order]
        ax.bar(order, values, color=colors, width=0.62)
        ax.set_title(label, fontsize=11)
        ax.grid(alpha=0.3, axis="y")
        for x, v in enumerate(values):
            ax.text(x, v, f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.suptitle(f"图13-4 四制度稳态指标对比（β={MAIN_BETA:g}，η={ETA_BASE:g}，"
                 f"ν={NU_BASE:.0f}，t_e={TAX_BASE:.0f}）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_4_regime_metrics.png", dpi=200)
    plt.close(fig)

    best = choose_regime(metrics, MAIN_BETA)
    (TABLES / "government_choice.json").write_text(json.dumps({
        "chosen": str(best["regime"]),
        "net_welfare_yuan_per_year": float(best["net_welfare_yuan_per_year"]),
        "fiscal_outlay_yuan_per_year": float(best["fiscal_outlay_yuan_per_year"]),
        "mean_capacity_share": float(best["mean_capacity_share"]),
        "annual_budget_cap_yuan": 50_000_000.0,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def fig13_5_eta_boundary(params, cohort, regimes, env_base, annual_matrix) -> None:
    """Proposition-3 visual: capacity & welfare vs the restart rate eta."""
    eta_grid = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0]
    scan = necessity_boundary_eta(
        cohort, params, regimes, env_base,
        lambda p_c: annual_matrix,  # matrix is eta-independent in the frozen design
        MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE, eta_grid,
    )
    # Full four-regime sweep for the capacity panel.
    cap_rows = []
    for eta in eta_grid:
        env = V313Env(p_net_yuan_per_t=env_base.p_net_yuan_per_t,
                      crisis_premium=env_base.crisis_premium,
                      restart_rate=eta, crisis_probability=env_base.crisis_probability)
        row = {"eta": eta}
        for rid in ("S0", "S1", "S2", "S12"):
            m = regime_metrics(cohort, params, regimes[rid], env, annual_matrix,
                               MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE)
            row[f"{rid}_capacity"] = m["mean_signed_capacity_t_year"]
            row[f"{rid}_welfare"] = m["net_welfare_yuan_per_year"]
        cap_rows.append(row)
    frame = pd.DataFrame(cap_rows)
    frame.to_csv(TABLES / "eta_boundary.csv", index=False, encoding="utf-8-sig")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    for rid in ("S0", "S1", "S2", "S12"):
        ax1.plot(frame["eta"], frame[f"{rid}_capacity"] / 1e4, marker="o",
                 markersize=4, color=COLORS[rid], label=rid)
    ax1.axhline(cohort.total_capacity / 1e4, color="black", linestyle=":",
                linewidth=1.0, label="全部产能")
    ax1.set_xlabel("复产摩擦 η（未保有权危机年复产率）")
    ax1.set_ylabel("稳态签约产能（百万吨/年）")
    ax1.set_title("可动员产能随废弛程度的变化")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    for rid in ("S1", "S2", "S12"):
        gap = (frame[f"{rid}_welfare"] - frame["S0_welfare"]) / 1e8
        ax2.plot(frame["eta"], gap, marker="o", markersize=4,
                 color=COLORS[rid], label=f"{rid} − S0")
    ax2.axhline(0.0, color="black", linewidth=1.0)
    # Mark the S1 crossing (eta*).
    gaps_s1 = (frame["S1_welfare"] - frame["S0_welfare"]).values
    eta_star = None
    for a, b, ea, eb in zip(gaps_s1[:-1], gaps_s1[1:], frame["eta"][:-1], frame["eta"][1:]):
        if a > 0 >= b:
            eta_star = ea + (eb - ea) * a / (a - b)
    if eta_star is not None:
        ax2.axvline(eta_star, color="tab:blue", linestyle="--", linewidth=1.2)
        ax2.annotate(f"η* ≈ {eta_star:.2f}", xy=(eta_star, 0.0),
                     xytext=(eta_star + 0.05, gaps_s1.max() / 1e8 * 0.6),
                     fontsize=10, arrowprops=dict(arrowstyle="->", lw=1.0))
    ax2.set_xlabel("复产摩擦 η")
    ax2.set_ylabel("净福利差（亿元/年）")
    ax2.set_title("命题3：容量补偿的政策必要性边界")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig.suptitle("图13-5 复产摩擦 η 与容量补偿有效性（必要性边界 η*）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_5_eta_boundary.png", dpi=200)
    plt.close(fig)


def fig13_6_project_level(params, cohort, regimes, env_base, annual_matrix, est) -> None:
    """Small-N identity effects: project sign probabilities + first-sign waits + counts."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    ax1, ax2, ax3 = axes
    x = np.arange(cohort.n_projects)
    width = 0.2
    short_labels = {
        "ningmei": "宁煤400",
        "yitai_hangjin": "伊泰杭锦120",
        "shenhua_erdos": "神华鄂direct108",
        "yk_future": "兖矿100",
        "luan": "潞安100",
        "yitai_yili": "伊泰伊犁100",
        "yitai_demo": "伊泰示范16",
        "yc_yulin": "延长榆林15",
        "hami": "国能哈密400",
        "yulin_direct": "国能榆林216",
        "ordos_upgrade": "鄂尔多斯升级300",
    }
    short_names = [
        short_labels.get(pid, name)
        for pid, name in zip(cohort.project_ids, cohort.project_names)
    ]
    for k, rid in enumerate(["S0", "S1", "S2", "S12"]):
        pi = joint_stationary(cohort, regimes[rid], env_base, annual_matrix,
                              MAIN_BETA, TAX_BASE, C_E_BASE)
        probs = project_sign_probability(pi, cohort)
        ax1.bar(x + (k - 1.5) * width, probs, width, color=COLORS[rid], label=rid)
    ax1.set_xticks(x, short_names, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("稳态签约概率 P(i ∈ A)")
    ax1.set_title("项目级签约概率")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3, axis="y")

    state_marg = state_marginal(
        joint_stationary(cohort, regimes["S1"], env_base, annual_matrix,
                         MAIN_BETA, TAX_BASE, C_E_BASE)
    )
    betas = np.logspace(-7, -4, 13)
    for rid in ["S0", "S1", "S2", "S12"]:
        waits = [
            first_sign_wait_steps(cohort, regimes[rid], env_base, state_marg, b, TAX_BASE, C_E_BASE)
            for b in betas
        ]
        ax2.plot(betas, waits, marker="o", markersize=3.5,
                 color=COLORS[rid], label=rid)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("选择强度 β（1/元）")
    ax2.set_ylabel("首签等待（修订步数）")
    ax2.set_title("签约启动时滞（几何精确式）")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, which="both")

    for rid in ["S0", "S1", "S2", "S12"]:
        pi = joint_stationary(cohort, regimes[rid], env_base, annual_matrix,
                              MAIN_BETA, TAX_BASE, C_E_BASE)
        dist = count_distribution(pi, cohort)
        ax3.plot(range(cohort.n_projects + 1), dist, marker="o", markersize=4,
                 color=COLORS[rid], label=rid)
    ax3.set_xlabel("签约家数")
    ax3.set_ylabel("稳态概率")
    ax3.set_title("签约家数平稳分布")
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    fig.suptitle(f"图13-6 小 N 身份效应（β={MAIN_BETA:g}）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_6_project_level.png", dpi=200)
    plt.close(fig)

    rows = []
    for rid in ["S0", "S1", "S2", "S12"]:
        pi = joint_stationary(cohort, regimes[rid], env_base, annual_matrix,
                              MAIN_BETA, TAX_BASE, C_E_BASE)
        probs = project_sign_probability(pi, cohort)
        wait = first_sign_wait_steps(cohort, regimes[rid], env_base,
                                     state_marg, MAIN_BETA, TAX_BASE, C_E_BASE)
        for i in range(cohort.n_projects):
            rows.append({
                "regime": rid,
                "project_id": cohort.project_ids[i],
                "project_name": cohort.project_names[i],
                "capacity_t_year": float(cohort.capacity_t_year[i]),
                "sign_probability": float(probs[i]),
                "first_sign_wait_steps": wait,
            })
    pd.DataFrame(rows).to_csv(TABLES / "project_signing.csv", index=False,
                              encoding="utf-8-sig")


def fig13_7_tax_dual_channel(params, cohort, regimes, diesel, est) -> None:
    """Tax lever: the frequency channel (loss-state share) + the flow channel."""
    tax_grid = [0.0, 100.0, 500.0, 952.0, 1320.0]
    freq_rows = []
    capacity_rows = []
    for t_e in tax_grid:
        est_t = estimate_price_states(C_E_BASE, t_e, diesel=diesel)
        freq_rows.append({
            "t_e": t_e,
            "loss_state_frequency_stationary": est_t.loss_state_frequency,
            "loss_state_frequency_sample": float((est_t.monthly["state"] == STATE_L).mean()),
        })
        annual_matrix = est_t.annual_transition(P_CRISIS)
        env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=PI_L_BASE,
                      restart_rate=ETA_BASE, crisis_probability=P_CRISIS)
        row = {"t_e": t_e}
        for rid in ("S0", "S1", "S2", "S12"):
            m = regime_metrics(cohort, params, regimes[rid], env, annual_matrix,
                               MAIN_BETA, t_e, C_E_BASE, NU_BASE, TAX_REFERENCE)
            row[f"{rid}_capacity_share"] = m["mean_capacity_share"]
            row[f"{rid}_welfare_yuan"] = m["net_welfare_yuan_per_year"]
        capacity_rows.append(row)
    freq_frame = pd.DataFrame(freq_rows)
    cap_frame = pd.DataFrame(capacity_rows)
    merged = freq_frame.merge(cap_frame, on="t_e")
    merged.to_csv(TABLES / "tax_dual_channel.csv", index=False, encoding="utf-8-sig")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    ax1.plot(merged["t_e"], merged["loss_state_frequency_sample"] * 100,
             marker="o", color="firebrick", label="样本月度频率")
    ax1.plot(merged["t_e"], merged["loss_state_frequency_stationary"] * 100,
             marker="s", color="darkred", linestyle="--", label="稳态频率（P_norm^12）")
    ax1.axvline(TAX_BASE, color="black", linestyle=":", linewidth=1.0)
    ax1.annotate(f"基准 t_e={TAX_BASE:.0f}", xy=(TAX_BASE, ax1.get_ylim()[1] * 0.9),
                 fontsize=9, ha="right")
    ax1.set_xlabel("消费税 t_e（元/吨）")
    ax1.set_ylabel("低油价亏损态频率（%）")
    ax1.set_title("频率通道：税率抬升亏损态的历史频率")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    for rid in ("S0", "S1", "S2", "S12"):
        ax2.plot(merged["t_e"], merged[f"{rid}_capacity_share"], marker="o",
                 markersize=4, color=COLORS[rid], label=rid)
    ax2.set_xlabel("消费税 t_e（元/吨）")
    ax2.set_ylabel("稳态签约产能份额")
    ax2.set_title("流量通道：税压低危机交付边际")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig.suptitle("图13-7 消费税杠杆的双通道（频率 + 危机边际）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_7_tax_dual_channel.png", dpi=200)
    plt.close(fig)


def fig13_8_stationary_shapes(params, cohort, regimes, env_base, annual_matrix) -> None:
    """Signed-capacity-share stationary distributions (figure-5 style)."""
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bins = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (bins[:-1] + bins[1:])
    width = 0.8 * (bins[1] - bins[0])
    for k, rid in enumerate(["S0", "S1", "S2", "S12"]):
        pi = joint_stationary(cohort, regimes[rid], env_base, annual_matrix,
                              MAIN_BETA, TAX_BASE, C_E_BASE)
        from src.simulation.v313_joint_chain import a_marginal, signed_capacity_vector
        probs = a_marginal(pi)
        shares = signed_capacity_vector(cohort) / cohort.total_capacity
        hist, _ = np.histogram(shares, bins=bins, weights=probs)
        ax.bar(centers + (k - 1.5) * width / 4, hist, width / 4,
               color=COLORS[rid], alpha=0.85, label=rid)
    ax.set_xlabel(
        f"签约产能份额 K(A)/{cohort.total_capacity / 1e4:.0f} 万吨"
    )
    ax.set_ylabel("稳态概率")
    ax.set_title(f"图13-8 签约产能份额的平稳分布（β={MAIN_BETA:g}，η={ETA_BASE:g}）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_8_stationary_shapes.png", dpi=200)
    plt.close(fig)


def sensitivity_matrix(params, cohort, regimes, est, env_base, annual_matrix) -> None:
    """nu x c_e grid at the baseline eta (c_e shifts the margin classification)."""
    diesel = read_diesel_series(DIESEL_FILE)
    rows = []
    for nu in (5000.0, 6500.0, 8000.0):
        for c_e in (3700.0, 4190.0, 4700.0):
            est_c = estimate_price_states(c_e, TAX_BASE, diesel=diesel)
            matrix = est_c.annual_transition(P_CRISIS)
            env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=PI_L_BASE,
                          restart_rate=ETA_BASE, crisis_probability=P_CRISIS)
            for rid in ("S0", "S1", "S2", "S12"):
                m = regime_metrics(cohort, params, regimes[rid], env, matrix,
                                   MAIN_BETA, TAX_BASE, c_e, nu, TAX_REFERENCE)
                rows.append({
                    "nu_yuan_per_t": nu,
                    "c_e_yuan_per_t": c_e,
                    "loss_state_frequency": est_c.loss_state_frequency,
                    "regime": rid,
                    "mean_capacity_share": m["mean_capacity_share"],
                    "crisis_year_capacity_share": m["crisis_year_capacity_share"],
                    "fiscal_outlay_yuan_per_year": m["fiscal_outlay_yuan_per_year"],
                    "net_welfare_yuan_per_year": m["net_welfare_yuan_per_year"],
                })
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "sensitivity_matrix.csv", index=False, encoding="utf-8-sig")

    beta_sweep = government_enumeration(
        cohort, params, regimes, env_base, annual_matrix, BETAS,
        TAX_BASE, C_E_BASE, NU_BASE, TAX_REFERENCE,
    )
    beta_sweep.to_csv(TABLES / "beta_sweep.csv", index=False, encoding="utf-8-sig")

    crisis_premium_rows = []
    for pi_l in (0.0, 0.10, 0.20):
        env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=pi_l,
                      restart_rate=ETA_BASE, crisis_probability=P_CRISIS)
        for rid in ("S0", "S1", "S2", "S12"):
            m = regime_metrics(cohort, params, regimes[rid], env, annual_matrix,
                               MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE)
            crisis_premium_rows.append({
                "pi_L": pi_l, "regime": rid,
                "mean_capacity_share": m["mean_capacity_share"],
                "net_welfare_yuan_per_year": m["net_welfare_yuan_per_year"],
                "s0_premium_outlay_yuan": m["s0_crisis_premium_outlay_yuan"],
            })
    pd.DataFrame(crisis_premium_rows).to_csv(
        TABLES / "crisis_premium_sensitivity.csv", index=False, encoding="utf-8-sig")

    bcap_rows = []
    for b_scale in (0.5, 1.0, 2.0):
        b_cap = float(cohort.maintenance_cost_yuan.sum()) * b_scale
        variant = build_v313_regimes(b_cap, 300.0)
        for rid in ("S1", "S12"):
            m = regime_metrics(cohort, params, variant[rid], env_base, annual_matrix,
                               MAIN_BETA, TAX_BASE, C_E_BASE, NU_BASE)
            bcap_rows.append({
                "b_cap_scale": b_scale, "b_cap_yuan": b_cap, "regime": rid,
                "mean_capacity_share": m["mean_capacity_share"],
                "net_welfare_yuan_per_year": m["net_welfare_yuan_per_year"],
            })
    pd.DataFrame(bcap_rows).to_csv(
        TABLES / "bcap_sensitivity.csv", index=False, encoding="utf-8-sig")

    summary = {
        "baseline": {
            "beta": MAIN_BETA, "t_e": TAX_BASE, "c_e": C_E_BASE, "nu": NU_BASE,
            "eta": ETA_BASE, "pi_L": PI_L_BASE, "p_crisis": P_CRISIS,
            "b_cap_yuan": float(cohort.maintenance_cost_yuan.sum()),
            "s_rate_yuan_per_t": 300.0,
            "p_net_yuan_per_t": est.p_net_mean,
            "loss_state_frequency": est.loss_state_frequency,
        },
        "grids": {
            "betas": BETAS, "t_e": [0.0, 100.0, 500.0, 952.0, 1320.0],
            "c_e": [3700.0, 4190.0, 4700.0], "nu": [5000.0, 6500.0, 8000.0],
            "eta": [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0],
            "pi_L": [0.0, 0.10, 0.20], "b_cap_scale": [0.5, 1.0, 2.0],
        },
        "notes": [
            "s = 300 yuan/t is ~57% of the contract crisis margin (526.6);",
            "the V3.11 rate 2000 yuan/t re-priced on the full-capacity basis",
            "would be ~8 yuan/t at equal budget -- re-calibrated here.",
            "B_cap = sum F_i makes the full-signature fee exactly F_i.",
        ],
    }
    (EXP_DIR / "v313_parameters.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
