"""V3.12 driver: two-state emergency shocks on the identity-composition chain.

New in V3.12 (all calibrated, not assumed):

* Product-basket price P_e measured from the Wind exports (diesel 0.68 +
  naphtha 0.23 + LPG 0.09, naphtha backcast via the stable naphtha/diesel
  ratio 1.080; full-sample mean 6,332 yuan/t, P10-P90 4,672-7,765).
* Annual shock states NONE/SMALL/LARGE with a physical demand chain
  D = Q_import * theta * 56% * W/365 * (1 - phi).  LARGE saturates the
  fleet (no crowding); SMALL keeps the V3.11 crowding ratio (D_c^small =
  0.692 x fleet capacity) for cross-version comparability.
* Frozen main model: joint chain over (A, S), 768 states, exact stationary
  law; plan A (expectation-mixed single chain) is the V3.11-degenerate
  control.  Crisis-year conditional quantities are first-class outputs.
* Government: explicit welfare accounts + FORGONE excise revenue
  (t_ref - t_e) * Q weighted by lambda_F, budget-matched S1m/S2m/S12m
  variants, crisis-year fiscal check.

Three shock environments are reported side by side:
  freq_main  : user intuition -- a call EVERY year (0.8 small / 0.2 large)
  freq_hist  : historical calibration -- 2008/2010/2021-like events
               (0.5 none / 0.33 small / 0.17 large)
  freq_v311  : V3.11 comparison point (0.88 none / 0.12 small / 0 large)

Figure/table style follows the approved V3.9/V3.11 standards.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.model.parameters import ModelParams, build_policies
from src.model.v311_payoff import build_cohort
from src.model.v312_shock import SHOCK_LARGE, ShockConfig
from src.simulation.v312_government import (
    choose_regime,
    government_enumeration_joint,
    regime_metrics_joint,
    s12_grid_policy,
    S12_GRID,
)
from src.simulation.v312_joint_chain import (
    count_distribution_joint,
    expected_delivery_joint,
    joint_stationary,
    project_sign_probability_joint,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/v312/tables"
FIGURES = ROOT / "results/v312/figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MAIN_BETA = 1e-6
BETAS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
BASE_POLICY_IDS = ["S0", "S1", "S2", "S12"]
COLORS = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red",
          "S1m": "cornflowerblue", "S2m": "mediumseagreen", "S12m": "lightcoral"}

# --- Calibrated constants (sources in theory/v312_shock_states.md) -----------
Q_IMPORT_T_PER_YEAR = 5.53e8      # customs 2024 crude imports
Y_REFINE = 0.56                   # refined-product yield
PHI_BUFFER = 0.56                 # SPR + stocks + substitution + demand compression
BASKET_STATS = json.loads(
    (ROOT / "experiments/v312/basket_price_stats.json").read_text(encoding="utf-8")
)
BASKET_MAIN = BASKET_STATS["basket_mean_full"]
TAX_BASELINE = 1320.0             # effective slate-weighted excise (naphtha-to-chem 25%)
TAX_REFERENCE = 1320.0

SHOCK_ENVS: dict[str, dict] = {
    "freq_main": {"p_none": 0.0, "p_small": 0.8, "p_large": 0.2,
                  "label": "主设定：年年调用（80%小/20%大）"},
    "freq_hist": {"p_none": 0.5, "p_small": 0.33, "p_large": 0.17,
                  "label": "历史校准：18年3次危机+局部紧张"},
    "freq_v311": {"p_none": 0.88, "p_small": 0.12, "p_large": 0.0,
                  "label": "V3.11对照：12%年调用"},
}
FLEET_CAPACITY = 57_800.0         # t/event, sum of q_e_i (V3.11 anchor)
SMALL_GAP = 0.692 * FLEET_CAPACITY


def national_gap(theta: float, window_days: float) -> float:
    """Physical demand chain D = Q * theta * y * W/365 * (1 - phi)."""
    return Q_IMPORT_T_PER_YEAR * theta * Y_REFINE * (window_days / 365.0) * (1.0 - PHI_BUFFER)


def make_cfg(env_key: str, basket: float | None = None, premium: float = 0.0) -> ShockConfig:
    env = SHOCK_ENVS[env_key]
    return ShockConfig(
        p_none=env["p_none"], p_small=env["p_small"], p_large=env["p_large"],
        small_demand_gap=SMALL_GAP, crisis_premium=premium,
        basket_price_yuan_per_t=BASKET_MAIN if basket is None else basket,
        variable_cost_yuan_per_t=3700.0,
    )


def commercial_self_sufficiency_threshold(basket: float, env_key: str) -> float:
    """Analytic tax t_e* at which the FIRST signer's S0 gap breaks even.

    The marginal entrant from the empty set faces NO crowding (the empty-set
    branch of call_quantity_shock returns the full q_e), so

        t_e* = P_basket - c_e - F_mean / (P(call) * q_e),

    the tax level above which S0 stops producing any signer at all.  At the
    calibrated basket 6,332 this yields 787 (V3.11 freq), 2,189 (historical)
    and 2,411 (main) -- straddling the statutory 1,320, exactly matching the
    simulated S0 shares across environments.
    """
    q_e = 85.0 * 85.0
    env = SHOCK_ENVS[env_key]
    call_prob = env["p_small"] + env["p_large"]
    if call_prob <= 0.0:
        return float("inf")
    return basket - 3700.0 - 1_600_000.0 / (call_prob * q_e)


def run_regime_enumeration(params: ModelParams, cohort) -> None:
    """Table 1 + Table 2 + Figure 12-3: three shock environments side by side."""
    rows = []
    for env_key in SHOCK_ENVS:
        cfg = make_cfg(env_key)
        metrics = government_enumeration_joint(
            cohort, params, cfg, betas=[MAIN_BETA], excise_tax=TAX_BASELINE,
            tax_reference=TAX_REFERENCE,
        )
        metrics.insert(0, "environment", env_key)
        rows.append(metrics)
    all_metrics = pd.concat(rows, ignore_index=True)
    all_metrics.to_csv(TABLES / "v312_regime_metrics.csv", index=False,
                       lineterminator="\n", float_format="%.8g")

    # Chosen regime per environment (fiscal budget + crisis cash check).
    budget = params.annual_fiscal_budget_yuan
    choices = []
    for env_key in SHOCK_ENVS:
        sub = all_metrics[all_metrics["environment"] == env_key]
        best = choose_regime(sub, MAIN_BETA, budget=budget)
        choices.append({
            "environment": env_key,
            "chosen_policy": best["policy"],
            "net_welfare_yuan_per_year": best["net_welfare_yuan_per_year"],
            "expected_fiscal_outlay_yuan_per_year": best["expected_fiscal_outlay_yuan_per_year"],
            "crisis_year_fiscal_outlay_yuan": best.get("crisis_year_fiscal_outlay_yuan", np.nan),
            "stationary_mean_capacity_share": best["stationary_mean_capacity_share"],
            "expected_incremental_t_per_year": best["expected_incremental_t_per_year"],
        })
    pd.DataFrame(choices).to_csv(TABLES / "v312_chosen_regimes.csv", index=False,
                                 lineterminator="\n", float_format="%.8g")

    # Figure 12-3: four base regimes x three environments, two key panels.
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    width = 0.2
    env_keys = list(SHOCK_ENVS)
    x = np.arange(len(env_keys))
    for idx, policy_id in enumerate(BASE_POLICY_IDS):
        shares, deliveries = [], []
        for env_key in env_keys:
            sub = all_metrics[(all_metrics["environment"] == env_key)
                              & (all_metrics["policy"] == policy_id)]
            shares.append(float(sub["stationary_mean_capacity_share"].iloc[0]))
            deliveries.append(float(sub["expected_incremental_t_per_year"].iloc[0]) / 1e4)
        axes[0].bar(x + (idx - 1.5) * width, shares, width,
                    color=COLORS[policy_id], label=policy_id)
        axes[1].bar(x + (idx - 1.5) * width, deliveries, width,
                    color=COLORS[policy_id], label=policy_id)
    for ax, ylab, title in (
        (axes[0], "签约产能份额", "稳态签约产能份额"),
        (axes[1], "万吨/年", "期望年交付"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(
            ["主设定\n年年调用 80%小/20%大", "历史校准\n18年3次危机+局部紧张",
             "V3.11对照\n12%年调用"],
            fontsize=9,
        )
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=9, ncol=4)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_3_regime_metrics.png", dpi=200)
    plt.close(fig)
    return all_metrics


def run_beta_sweep(params: ModelParams, cohort) -> None:
    """Table 3 + Figure 12-4: beta sweep under the main environment."""
    cfg = make_cfg("freq_main")
    rows = []
    for beta in BETAS:
        for policy in build_policies(params).values():
            rows.append(regime_metrics_joint(
                cohort, params, policy, cfg, beta,
                excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
            ))
    sweep = pd.DataFrame(rows)
    sweep.to_csv(TABLES / "v312_beta_sweep.csv", index=False,
                 lineterminator="\n", float_format="%.8g")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for policy_id in BASE_POLICY_IDS:
        sub = sweep[sweep["policy"] == policy_id]
        ax.plot(sub["beta_per_yuan"], sub["stationary_mean_capacity_share"],
                marker="o", markersize=5, linewidth=1.6,
                color=COLORS[policy_id], label=policy_id)
    ax.set_xscale("log")
    ax.set_xlabel("选择强度 β（1/元）")
    ax.set_ylabel("稳态签约产能份额")
    ax.set_title("联合链（主冲击设定）：签约产能份额随选择强度", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_4_beta_sweep.png", dpi=200)
    plt.close(fig)


def run_shock_frequency_sensitivity(params: ModelParams, cohort) -> None:
    """Table 4 + Figure 12-2: THE headline -- policy necessity vs call frequency."""
    scenarios = {
        "V3.11型": (0.88, 0.12, 0.0),
        "低频": (0.75, 0.20, 0.05),
        "历史校准": (0.5, 0.33, 0.17),
        "中频": (0.3, 0.55, 0.15),
        "高频": (0.15, 0.70, 0.15),
        "主设定": (0.0, 0.8, 0.2),
    }
    rows = []
    for label, (p0, ps, pl) in scenarios.items():
        cfg = ShockConfig(
            p_none=p0, p_small=ps, p_large=pl, small_demand_gap=SMALL_GAP,
            basket_price_yuan_per_t=BASKET_MAIN, variable_cost_yuan_per_t=3700.0,
        )
        for policy in build_policies(params).values():
            m = regime_metrics_joint(
                cohort, params, policy, cfg, MAIN_BETA,
                excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
            )
            rows.append({"scenario": label,
                         "annual_call_prob": ps + pl, **m})
    freq = pd.DataFrame(rows)
    freq.to_csv(TABLES / "v312_shock_freq_sensitivity.csv", index=False,
                lineterminator="\n", float_format="%.8g")

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for policy_id in BASE_POLICY_IDS:
        sub = freq[freq["policy"] == policy_id].sort_values("annual_call_prob")
        ax.plot(sub["annual_call_prob"], sub["stationary_mean_capacity_share"],
                marker="o", markersize=5, linewidth=1.6,
                color=COLORS[policy_id], label=policy_id)
    # analytic self-sufficiency threshold markers on the S0 curve
    thresholds = {
        label: commercial_self_sufficiency_threshold(BASKET_MAIN, key)
        for label, key in (("V3.11型", "freq_v311"), ("历史校准", "freq_hist"),
                           ("主设定", "freq_main"))
    }
    for k, (label, prob) in enumerate((("V3.11型", 0.12), ("历史校准", 0.50), ("主设定", 1.00))):
        t_star = thresholds[label]
        ax.axvline(prob, color="navy", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.annotate(f"t*_e≈{t_star:,.0f}", xy=(prob, 0.24 + 0.07 * k), fontsize=8,
                    color="navy", ha="center")
    ax.set_xlabel("年调用概率（小+大冲击年份占比）")
    ax.set_ylabel("稳态签约产能份额")
    ax.set_title("政策必要性随冲击频率衰减：S0 的签约份额逼近 1", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_2_shock_frequency.png", dpi=200)
    plt.close(fig)


def run_price_tax_sensitivities(params: ModelParams, cohort) -> None:
    """Tables 5-8 + Figure 12-5: tax / price / premium / lambda_F panels."""
    cfg = make_cfg("freq_main")
    base_policies = build_policies(params)

    # Tax lever (S0 + S2): sign share and delivery vs t_e.
    tax_grid = [0.0, 400.0, 787.0, 959.5, 1320.0, 1444.0]
    rows = []
    for t_e in tax_grid:
        for policy_id in ("S0", "S2"):
            m = regime_metrics_joint(
                cohort, params, base_policies[policy_id], cfg, MAIN_BETA,
                excise_tax=t_e, tax_reference=TAX_REFERENCE,
            )
            rows.append({"excise_tax": t_e, **m})
    tax = pd.DataFrame(rows)
    tax.to_csv(TABLES / "v312_tax_sensitivity.csv", index=False,
               lineterminator="\n", float_format="%.8g")

    # Basket price scenarios.
    price_grid = {
        "P10": BASKET_STATS["basket_p10"],
        "均值": BASKET_MAIN,
        "近3年": BASKET_STATS["basket_mean_recent3y"],
        "P90": BASKET_STATS["basket_p90"],
    }
    rows = []
    for label, price in price_grid.items():
        cfg_p = ShockConfig(
            p_none=0.0, p_small=0.8, p_large=0.2, small_demand_gap=SMALL_GAP,
            basket_price_yuan_per_t=price, variable_cost_yuan_per_t=3700.0,
        )
        for policy_id in ("S0", "S2", "S12"):
            m = regime_metrics_joint(
                cohort, params, base_policies[policy_id], cfg_p, MAIN_BETA,
                excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
            )
            rows.append({"price_scenario": label, "basket_price": price, **m})
    price = pd.DataFrame(rows)
    price.to_csv(TABLES / "v312_price_sensitivity.csv", index=False,
                 lineterminator="\n", float_format="%.8g")

    # Crisis premium (S2 only).
    rows = []
    for premium in (0.0, 0.10, 0.20):
        cfg_p = ShockConfig(
            p_none=0.0, p_small=0.8, p_large=0.2, small_demand_gap=SMALL_GAP,
            crisis_premium=premium,
            basket_price_yuan_per_t=BASKET_MAIN, variable_cost_yuan_per_t=3700.0,
        )
        m = regime_metrics_joint(
            cohort, params, base_policies["S2"], cfg_p, MAIN_BETA,
            excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
        )
        rows.append({"crisis_premium": premium, **m})
    pd.DataFrame(rows).to_csv(TABLES / "v312_premium_sensitivity.csv", index=False,
                              lineterminator="\n", float_format="%.8g")

    # Variable cost sensitivity: c_e is the least-calibrated parameter.
    # 3700 = V3.0 legacy; 4190 = V3.6 physical margin implied cost
    # (3 x coal 730 + 2000 other variable, current price anchor); 4700 = fast-response premium.
    rows = []
    for cost_label, c_e in (("V3.0遗留", 3700.0), ("V3.6物理口径", 4190.0), ("快速响应溢价", 4700.0)):
        cfg_c = ShockConfig(
            p_none=0.0, p_small=0.8, p_large=0.2, small_demand_gap=SMALL_GAP,
            basket_price_yuan_per_t=BASKET_MAIN, variable_cost_yuan_per_t=c_e,
        )
        for policy_id in ("S0", "S2"):
            m = regime_metrics_joint(
                cohort, params, base_policies[policy_id], cfg_c, MAIN_BETA,
                excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
            )
            rows.append({"cost_scenario": cost_label, "variable_cost": c_e, **m})
    pd.DataFrame(rows).to_csv(TABLES / "v312_cost_sensitivity.csv", index=False,
                              lineterminator="\n", float_format="%.8g")

    # lambda_F sensitivity over all base regimes.
    rows = []
    for lam in (0.1, 0.2, 0.3, 0.4, 0.5):
        p_lam = ModelParams(fiscal_shadow_cost=lam)
        for policy_id in BASE_POLICY_IDS:
            m = regime_metrics_joint(
                cohort, p_lam, base_policies[policy_id], cfg, MAIN_BETA,
                excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
            )
            rows.append({"lambda_F": lam, **m})
    lam_df = pd.DataFrame(rows)
    lam_df.to_csv(TABLES / "v312_lambda_sensitivity.csv", index=False,
                  lineterminator="\n", float_format="%.8g")

    # Shortage loss sensitivity.
    rows = []
    for v_s in (8000.0, 16000.0, 30000.0):
        p_v = ModelParams(shortage_loss_linear_yuan_per_tonne=v_s)
        for policy_id in BASE_POLICY_IDS:
            m = regime_metrics_joint(
                cohort, p_v, base_policies[policy_id], cfg, MAIN_BETA,
                excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
            )
            rows.append({"shortage_loss": v_s, **m})
    pd.DataFrame(rows).to_csv(TABLES / "v312_shortage_sensitivity.csv", index=False,
                              lineterminator="\n", float_format="%.8g")

    # Figure 12-5: 2x3 sensitivity panel.
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.2))
    ax = axes[0, 0]
    for policy_id, color in (("S0", "grey"), ("S2", "tab:green")):
        sub = tax[tax["policy"] == policy_id]
        ax.plot(sub["excise_tax"], sub["stationary_mean_capacity_share"],
                marker="o", markersize=5, color=color, label=policy_id)
    t_star_main = commercial_self_sufficiency_threshold(BASKET_MAIN, "freq_main")
    ax.axvline(t_star_main, color="navy", linestyle=":", linewidth=1.0)
    ax.annotate(f"S0自持门槛 t*≈{t_star_main:,.0f}", xy=(t_star_main, 0.5), fontsize=8,
                color="navy", rotation=90, va="center", xytext=(t_star_main - 60, 0.5))
    ax.set_xlabel("有效消费税 t_e（元/吨）")
    ax.set_ylabel("签约产能份额")
    ax.set_title("税杠杆（主冲击设定）", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    for policy_id in BASE_POLICY_IDS:
        sub = lam_df[lam_df["policy"] == policy_id]
        ax.plot(sub["lambda_F"], sub["net_welfare_yuan_per_year"] / 1e4,
                marker="o", markersize=4, color=COLORS[policy_id], label=policy_id)
    ax.axhline(0.0, color="grey", linestyle=":", linewidth=1.0)
    ax.set_xlabel("财政影子成本 λ_F")
    ax.set_ylabel("净福利（万元/年）")
    ax.set_title("λ_F 敏感性与盈亏平衡", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    labels = list(price_grid)
    x = np.arange(len(labels))
    width = 0.25
    for idx, policy_id in enumerate(("S0", "S2", "S12")):
        sub = price[price["policy"] == policy_id]
        ax.bar(x + (idx - 1) * width, sub["stationary_mean_capacity_share"],
               width, color=COLORS[policy_id], label=policy_id)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n{price_grid[k]:,.0f}" for k in labels], fontsize=8)
    ax.set_ylabel("签约产能份额")
    ax.set_title("组合价情景（实测 P10/均值/近3年/P90）", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    premium_rows = []
    for premium in (0.0, 0.10, 0.20):
        cfg_p = ShockConfig(
            p_none=0.0, p_small=0.8, p_large=0.2, small_demand_gap=SMALL_GAP,
            crisis_premium=premium,
            basket_price_yuan_per_t=BASKET_MAIN, variable_cost_yuan_per_t=3700.0,
        )
        m = regime_metrics_joint(
            cohort, params, base_policies["S2"], cfg_p, MAIN_BETA,
            excise_tax=TAX_BASELINE, tax_reference=TAX_REFERENCE,
        )
        premium_rows.append({"crisis_premium": premium,
                             "crisis_delivery": m["crisis_year_delivery_t"],
                             "share": m["stationary_mean_capacity_share"]})
    pr = pd.DataFrame(premium_rows)
    ax.plot(pr["crisis_premium"] * 100, pr["crisis_delivery"],
            marker="o", color="tab:green", label="危机年交付")
    ax2 = ax.twinx()
    ax2.plot(pr["crisis_premium"] * 100, pr["share"],
             marker="s", linestyle="--", color="tab:red", label="签约份额")
    ax.set_xlabel("危机溢价（%）")
    ax.set_ylabel("危机年交付（吨）")
    ax2.set_ylabel("签约产能份额")
    ax.set_title("危机溢价对 S2 的影响", fontsize=11)
    ax.grid(alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper left")

    ax = axes[1, 2]
    cost_df = pd.read_csv(TABLES / "v312_cost_sensitivity.csv")
    cost_labels = cost_df["cost_scenario"].unique().tolist()
    x = np.arange(len(cost_labels))
    width = 0.3
    for idx, policy_id in enumerate(("S0", "S2")):
        sub = cost_df[cost_df["policy"] == policy_id]
        ax.bar(x + (idx - 0.5) * width, sub["stationary_mean_capacity_share"],
               width, color=COLORS[policy_id], label=policy_id)
        for xi, v in zip(x + (idx - 0.5) * width, sub["stationary_mean_capacity_share"]):
            ax.annotate(f"{v:.2f}", xy=(xi, v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\nc_e={c:,.0f}" for k, c in
                        zip(cost_labels, cost_df["variable_cost"].unique())], fontsize=8)
    ax.set_ylabel("签约产能份额")
    ax.set_ylim(0, 1.15)
    ax.set_title("应急可变成本 c_e 敏感性（结论的开关）", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_5_sensitivity_panel.png", dpi=200)
    plt.close(fig)


def run_stationary_figures(params: ModelParams, cohort) -> None:
    """Table 9 + Figure 12-6: count distributions, main vs historical env."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    summary_rows = []
    for ax, env_key in zip(axes, ("freq_main", "freq_hist")):
        cfg = make_cfg(env_key)
        for policy_id in BASE_POLICY_IDS:
            policy = build_policies(params)[policy_id]
            pi = joint_stationary(cohort, params, policy, cfg, MAIN_BETA,
                                  excise_tax=TAX_BASELINE)
            dist = count_distribution_joint(pi)
            ax.plot(np.arange(len(dist)), dist, marker="o", markersize=4,
                    linewidth=1.4, color=COLORS[policy_id], label=policy_id)
            summary_rows.append({
                "environment": env_key, "policy": policy_id,
                **{f"count_{k}": v for k, v in enumerate(dist)},
                "delivery_t_per_year": expected_delivery_joint(pi, cohort, cfg),
            })
        ax.set_xlabel("签约项目数")
        ax.set_ylabel("平稳概率")
        ax.set_title(SHOCK_ENVS[env_key]["label"], fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_6_stationary_counts.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(summary_rows).to_csv(TABLES / "v312_joint_pi_summary.csv",
                                      index=False, lineterminator="\n",
                                      float_format="%.8g")


def run_basket_and_scale_figure() -> None:
    """Figure 12-1: measured basket price + the physical shock scale."""
    frame = pd.read_csv(ROOT / "experiments/v312/basket_price.csv",
                        parse_dates=["date"])
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    ax = axes[0]
    recon = frame[frame["naphtha_reconstructed"]]
    ax.plot(frame["date"], frame["diesel_yuan_per_t"], color="tab:blue",
            linewidth=1.0, label="柴油（全国现货基准价）")
    ax.plot(frame["date"], frame["naphtha_yuan_per_t"], color="tab:orange",
            linewidth=1.0, label="石脑油（山东市场价，重建段外推）")
    ax.plot(frame["date"], frame["basket_yuan_per_t"], color="crimson",
            linewidth=1.6, label="组合价（柴油68%+石脑油23%+LPG9%）")
    ax.axhspan(BASKET_STATS["basket_p10"], BASKET_STATS["basket_p90"],
               color="crimson", alpha=0.07)
    ax.axhline(BASKET_MAIN, color="crimson", linestyle=":", linewidth=1.0)
    ax.annotate(f"全期均值 {BASKET_MAIN:,.0f}", xy=(frame['date'].iloc[30], BASKET_MAIN + 90),
                fontsize=8, color="crimson")
    ax.set_ylabel("元/吨")
    ax.set_title("实测煤制油产品组合价（2014-2026，Wind）", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    thetas = np.linspace(0.02, 0.50, 60)
    for window, color, label in ((30, "tab:green", "小冲击窗口 30 天"),
                                 (90, "tab:red", "大冲击窗口 90 天")):
        gaps = [national_gap(t, window) / 1e4 for t in thetas]
        ax.plot(thetas * 100, gaps, color=color, linewidth=1.6, label=label)
    ax.axhline(national_gap(0.30, 90) / 1e4, color="tab:red", linestyle=":", linewidth=1.0)
    anchor = 1006.48
    ax.scatter([30], [anchor], color="navy", zorder=5, s=40)
    ax.annotate("V3.8 工程层锚点\n90天缺口 1006.5 万吨", xy=(30, anchor),
                xytext=(33, anchor - 500), fontsize=8, color="navy",
                arrowprops=dict(arrowstyle="->", color="navy"))
    fleet_line = FLEET_CAPACITY / 1e4
    ax.axhline(fleet_line, color="grey", linestyle="--", linewidth=1.0)
    ax.annotate("煤制油群体单次应急能力 5.78 万吨", xy=(2, fleet_line),
                xytext=(2, fleet_line * 2.2), fontsize=8, color="grey")
    ax.set_yscale("log")
    ax.set_xlabel("原油进口中断比例 θ（%）")
    ax.set_ylabel("全国成品油净缺口（万吨）")
    ax.set_title("冲击标尺：D = 5.53亿吨 × θ × 56% × W/365 × 44%", fontsize=11)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_1_basket_and_scale.png", dpi=200)
    plt.close(fig)


def main() -> None:
    params = ModelParams()
    cohort = build_cohort(params)

    run_basket_and_scale_figure()
    all_metrics = run_regime_enumeration(params, cohort)
    run_beta_sweep(params, cohort)
    run_shock_frequency_sensitivity(params, cohort)
    run_price_tax_sensitivities(params, cohort)
    run_stationary_figures(params, cohort)

    # Parameter archive.
    archive = {
        "basket": BASKET_STATS,
        "tax": {"baseline_effective": TAX_BASELINE, "statutory_reference": TAX_REFERENCE,
                "slate_weights": {"diesel": 0.68, "naphtha": 0.23, "lpg": 0.09},
                "statutory_slate_weighted": 1444.0,
                "naphtha_to_chem_alpha": 0.25,
                "subtax_yuan_per_t": {"diesel": 1411.0, "gasoline": 2110.0,
                                      "naphtha": 2105.0, "lpg": 0.0}},
        "shock_scale": {"q_import_t_per_year": Q_IMPORT_T_PER_YEAR,
                        "refine_yield": Y_REFINE, "phi_buffer": PHI_BUFFER,
                        "small_theta_grid": [0.05, 0.10], "large_theta": 0.30,
                        "small_window_days": 30, "large_window_days": 90,
                        "national_gap_large_90d_wan_tonnes": national_gap(0.30, 90) / 1e4,
                        "national_gap_small_30d_5pct_wan_tonnes": national_gap(0.05, 30) / 1e4,
                        "national_gap_small_30d_10pct_wan_tonnes": national_gap(0.10, 30) / 1e4,
                        "v38_anchor_90d_wan_tonnes": 1006.48},
        "shock_environments": SHOCK_ENVS,
        "small_demand_gap": SMALL_GAP,
        "main_beta": MAIN_BETA,
        "self_sufficiency_thresholds": {
            key: commercial_self_sufficiency_threshold(BASKET_MAIN, key)
            for key in SHOCK_ENVS
        },
        "notes": "small_demand_gap keeps the V3.11 crowding ratio (0.692 x fleet); "
                 "posted contract rates (tau0=15000, s0=2000) unchanged from V3.11.",
    }
    (ROOT / "experiments/v312/v312_parameters.json").write_text(
        json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("== V3.12 run complete ==")
    print(all_metrics[all_metrics["beta_per_yuan"] == MAIN_BETA][
        ["environment", "policy", "stationary_mean_capacity_share",
         "expected_incremental_t_per_year", "expected_fiscal_outlay_yuan_per_year",
         "crisis_year_delivery_t", "net_welfare_yuan_per_year"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
