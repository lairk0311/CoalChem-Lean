"""V3.11 driver: identity-composition stationary law + rational government.

Block 1 (identity chain): exact stationary distributions over the 2^N
hypercube of signed-project compositions for S0/S1/S2/S12, solved as sparse
linear systems (NO detailed-balance recursion, NO Monte Carlo -- trap 1).

Block 2 (government): the central government is a rational Stackelberg
leader on a deterministic-price baseline (trap 2).  It scores each regime
with EXPLICIT welfare accounts (avoided shortage, real resource cost,
environmental damage, funding deadweight lambda_F), enumerates the S12 rate
grid under the fiscal budget instead of hard-coding 50:50, and may rationally
choose S0.

Small-N signatures (this repo's real cohort of 8 operating projects):
project-level sign probabilities, first-signature waiting times, fixation
probabilities, and the finite-population deviation from the deterministic
replicator attractor.  Consumption tax t_e is an explicit sensitivity lever
(comment gap 3).  Figure/table style follows the approved V3.9 figs 2/3/5/6.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.model.enterprise_payoffs import payoff_difference
from src.model.parameters import ModelParams, build_policies
from src.model.v311_payoff import build_cohort, first_signer_probs
from src.simulation.v311_government import (
    choose_regime,
    government_enumeration,
    regime_metrics,
    s12_grid_policy,
    S12_GRID,
)
from src.simulation.v311_identity_chain import (
    aggregate_by_count,
    expected_signed_capacity,
    fixation_probability,
    first_arrival_steps,
    project_sign_probability,
    stationary_identity,
)
from src.simulation.v39_policy_evolution import policy_stationary_distribution

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/v311/tables"
FIGURES = ROOT / "results/v311/figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

BETAS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
MAIN_BETA = 1e-6
TAX_GRID = [0.0, 100.0, 500.0, 952.0, 1411.0]
COLORS = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red"}
BASE_POLICY_IDS = ["S0", "S1", "S2", "S12"]


def _agg_capacity_distribution(pi, cohort) -> tuple[np.ndarray, np.ndarray]:
    """Sorted signed-capacity shares and their stationary masses."""
    size = 1 << cohort.n_projects
    total = float(cohort.capacity_t_day.sum())
    shares, masses = [], []
    for state in range(size):
        shares.append(expected_signed_capacity(np.eye(size)[state], cohort) / total)
        masses.append(pi[state])
    shares = np.array(shares)
    masses = np.array(masses)
    order = np.argsort(shares)
    return shares[order], masses[order]


def run_identity_and_government(params: ModelParams, cohort) -> None:
    policies = build_policies(params)

    # ---- Table 1: full enumeration over betas (incl. the S12 rate grid).
    metrics = government_enumeration(cohort, params, BETAS)
    metrics.to_csv(TABLES / "v311_regime_metrics.csv", index=False,
                   lineterminator="\n", float_format="%.8g")

    # ---- Table 2: S12 grid detail at the main beta + chosen regime.
    grid_rows = []
    for tau_share, s_share in S12_GRID:
        grid_rows.append({
            "tau_share": tau_share, "s_share": s_share,
            **regime_metrics(cohort, params, s12_grid_policy(params, tau_share, s_share), MAIN_BETA),
        })
    grid = pd.DataFrame(grid_rows)
    budget = params.annual_fiscal_budget_yuan
    grid["within_budget"] = grid["expected_fiscal_outlay_yuan_per_year"] <= budget
    grid.to_csv(TABLES / "v311_s12_grid.csv", index=False,
                lineterminator="\n", float_format="%.8g")
    best = choose_regime(metrics, MAIN_BETA, budget=budget)

    # ---- Figure 11-1 (fig 3 style): expected signed-capacity share vs beta.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for policy_id in BASE_POLICY_IDS:
        rows = metrics[metrics["policy"] == policy_id].sort_values("beta_per_yuan")
        ax.plot(rows["beta_per_yuan"], rows["stationary_mean_capacity_share"],
                color=COLORS[policy_id], marker="o", markersize=5, linewidth=1.6,
                label=policy_id)
    # Homogeneous counterfactual (V3.9 count chain) for S2: identity effect.
    homo_rows = []
    from src.model.v311_payoff import CohortParams

    homogeneous = CohortParams(
        n_projects=8, project_ids=tuple(f"p{i}" for i in range(8)),
        project_names=tuple(f"项目{i}" for i in range(8)),
        rel_capacity=np.ones(8), capacity_t_day=np.full(8, 85.0),
        maintenance_cost_yuan=np.full(8, 1_600_000.0),
        emergency_quantity=np.full(8, 85.0 * 85.0), demand_gap=40_000.0,
    )
    for beta in BETAS:
        pi_h = stationary_identity(homogeneous, params, policies["S2"], beta)
        homo_rows.append(expected_signed_capacity(pi_h, homogeneous)
                         / float(homogeneous.capacity_t_day.sum()))
    ax.plot(BETAS, homo_rows, color="grey", linestyle="--", marker="s",
            markersize=4, linewidth=1.1, label="S2 同质退化（V3.9口径）")
    ax.axhline(1.0, color="grey", linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xticks(BETAS)
    ax.set_xticklabels([f"{b:g}" for b in BETAS])
    ax.set_xlabel("选择强度 β（每元）")
    ax.set_ylabel("期望签约应急产能份额")
    ax.set_title(f"签约产能份额随选择强度的变化（N={params.n_projects} 家异质项目，精确稳态）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_1_beta_sweep.png", dpi=180)
    plt.close(fig)

    # ---- Figure 11-2 (fig 5 style): stationary distributions, count + capacity.
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    pi_by_policy = {}
    for policy_id in BASE_POLICY_IDS:
        pi = stationary_identity(cohort, params, policies[policy_id], MAIN_BETA)
        pi_by_policy[policy_id] = pi
        axes[0].plot(np.arange(params.n_projects + 1), aggregate_by_count(pi, 8),
                     marker="o", markersize=4, color=COLORS[policy_id],
                     linewidth=1.4, label=policy_id)
        shares, masses = _agg_capacity_distribution(pi, cohort)
        axes[1].plot(shares, masses, marker="o", markersize=3,
                     color=COLORS[policy_id], linewidth=1.2, label=policy_id)
    axes[0].set_xlabel("签约项目数（家）")
    axes[0].set_ylabel("平稳概率")
    axes[0].set_title("签约家数的平稳分布")
    axes[1].set_xlabel("签约应急产能份额")
    axes[1].set_ylabel("平稳概率")
    axes[1].set_title("签约产能份额的平稳分布")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(f"四制度下身份组合链的精确平稳分布（N={params.n_projects}，β={MAIN_BETA:g} 每元）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_2_stationary.png", dpi=180)
    plt.close(fig)

    stationary_rows = []
    for policy_id, pi in pi_by_policy.items():
        for state in range(1 << params.n_projects):
            stationary_rows.append({
                "policy": policy_id, "beta_per_yuan": MAIN_BETA,
                "state_bitmask": state,
                "signed_count": bin(state).count("1"),
                "signed_capacity_t_day": expected_signed_capacity(
                    np.eye(1 << params.n_projects)[state], cohort),
                "stationary_probability": pi[state],
            })
    pd.DataFrame(stationary_rows).to_csv(TABLES / "v311_identity_stationary.csv",
                                         index=False, lineterminator="\n", float_format="%.8g")

    # ---- Figure 11-3 (fig 6 style): regime comparison, 2x2 bars.
    base = metrics[(metrics["policy"].isin(BASE_POLICY_IDS))
                   & np.isclose(metrics["beta_per_yuan"], MAIN_BETA)].set_index("policy")
    base = base.loc[BASE_POLICY_IDS]
    panels = [
        ("stationary_mean_capacity_t_day", "期望签约应急产能（吨/日）"),
        ("expected_incremental_t_per_year", "期望年度应急交付（吨/年）"),
        ("expected_fiscal_outlay_yuan_per_year", "期望年度财政支出（元/年）"),
        ("net_welfare_yuan_per_year", "净社会收益（含筹资影子成本 λ_F）（元/年）"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0))
    for ax, (column, label) in zip(axes.flat, panels):
        ax.bar(base.index, base[column].values,
               color=[COLORS[p] for p in base.index])
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
        if "fiscal" in column or "welfare" in column:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle(f"四制度诱导的稳态结果对比（身份组合精确稳态，β={MAIN_BETA:g} 每元，"
                 f"λ_F={params.fiscal_shadow_cost:g}）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_3_regime_metrics.png", dpi=180)
    plt.close(fig)

    # ---- Table 3: welfare accounts at the main beta (four base regimes).
    account_cols = [
        "policy", "avoided_shortage_value_yuan_per_year",
        "real_resource_cost_yuan_per_year", "environmental_damage_yuan_per_year",
        "funding_deadweight_yuan_per_year", "expected_fiscal_outlay_yuan_per_year",
        "net_welfare_without_funding_shadow_yuan_per_year", "net_welfare_yuan_per_year",
    ]
    base.reset_index()[account_cols].to_csv(
        TABLES / "v311_welfare_accounts.csv", index=False,
        lineterminator="\n", float_format="%.8g")

    # ---- Figure 11-4 (small-N signature): project-level sign probabilities
    #      and first-signature waiting times.
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    sign_probs = {}
    for policy_id in BASE_POLICY_IDS:
        sign_probs[policy_id] = project_sign_probability(pi_by_policy[policy_id], 8)
    order = np.argsort(-sign_probs["S12"])
    x = np.arange(8)
    for policy_id in BASE_POLICY_IDS:
        axes[0].bar(x - 0.3 + BASE_POLICY_IDS.index(policy_id) * 0.2,
                    sign_probs[policy_id][order], width=0.2,
                    color=COLORS[policy_id], label=policy_id)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([cohort.project_ids[i] for i in order],
                            rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("稳态签约概率 P(i∈A)")
    axes[0].set_title(f"项目级签约概率（按产能降序，β={MAIN_BETA:g} 每元）")
    axes[0].legend(fontsize=8)
    fa_rows = []
    for policy_id in BASE_POLICY_IDS:
        for beta in BETAS:
            fa = first_arrival_steps(cohort, params, policies[policy_id], beta)
            fa_rows.append({"policy": policy_id, "beta_per_yuan": beta,
                            "first_arrival_steps": fa})
        frame = pd.DataFrame([r for r in fa_rows if r["policy"] == policy_id])
        axes[1].plot(frame["beta_per_yuan"], frame["first_arrival_steps"],
                     color=COLORS[policy_id], marker="o", markersize=5,
                     linewidth=1.6, label=policy_id)
    pd.DataFrame(fa_rows).to_csv(TABLES / "v311_first_arrival.csv", index=False,
                                 lineterminator="\n", float_format="%.8g")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xticks(BETAS)
    axes[1].set_xticklabels([f"{b:g}" for b in BETAS])
    axes[1].set_xlabel("选择强度 β（每元）")
    axes[1].set_ylabel("首个签约的平均等待步数")
    axes[1].set_title("签约启动时滞（吸收链精确解）")
    axes[1].legend(fontsize=8)
    fig.suptitle("小种群身份级结果：谁先签约、多久启动")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_4_identity_signatures.png", dpi=180)
    plt.close(fig)

    # ---- Table 4: project-level stationary sign probabilities.
    from src.model.v311_payoff import PROJECTS

    nameplate = {pid: cap for pid, _, cap in PROJECTS}
    proj_rows = []
    for policy_id in BASE_POLICY_IDS:
        for i in range(8):
            proj_rows.append({
                "policy": policy_id, "project_id": cohort.project_ids[i],
                "project_name": cohort.project_names[i],
                "capacity_tpy": nameplate[cohort.project_ids[i]],
                "rel_capacity": cohort.rel_capacity[i],
                "sign_probability": sign_probs[policy_id][i],
            })
    pd.DataFrame(proj_rows).to_csv(TABLES / "v311_project_stationary.csv",
                                   index=False, lineterminator="\n", float_format="%.8g")

    # ---- Figure 11-5 (small-N signature): replicator attractor vs finite-N law.
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    xs = np.linspace(0.0, 1.0, 401)
    gaps = np.array([payoff_difference(x, params, policies["S2"]) for x in xs])
    axes[0].plot(xs, gaps, color="crimson", linewidth=1.8)
    axes[0].axhline(0.0, color="grey", linestyle=":", linewidth=1.0)
    sign_change = None
    for k in range(len(xs) - 1):
        if gaps[k] > 0 >= gaps[k + 1]:
            sign_change = xs[k]
            break
    if sign_change is not None:
        axes[0].axvline(sign_change, color="navy", linestyle="--", linewidth=1.0)
        axes[0].annotate(f"确定性吸引子 x*≈{sign_change:.2f}",
                         xy=(sign_change, 0), xytext=(sign_change - 0.32, gaps.max() * 0.5),
                         fontsize=9, arrowprops=dict(arrowstyle="->", color="navy"))
    axes[0].set_xlabel("签约份额 x")
    axes[0].set_ylabel("收益差 ΔŪ(x)（元/年）")
    axes[0].set_title("S2 制度下的确定性复制动态")
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for beta, style in [(1e-7, "o"), (1e-6, "s"), (1e-5, "^")]:
        pi_b = stationary_identity(cohort, params, policies["S2"], beta)
        axes[1].plot(np.arange(9), aggregate_by_count(pi_b, 8), marker=style,
                     markersize=4, linewidth=1.2, label=f"身份链 β={beta:g}")
    pi_hom = policy_stationary_distribution(params, policies["S2"], MAIN_BETA)
    axes[1].plot(np.arange(9), pi_hom, color="grey", linestyle="--", marker=".",
                 linewidth=1.1, label="同质生灭链（V3.9口径）")
    if sign_change is not None:
        axes[1].axvline(sign_change * 8, color="navy", linestyle=":", linewidth=1.0)
    axes[1].set_xlabel("签约项目数（家）")
    axes[1].set_ylabel("平稳概率")
    axes[1].set_title("有限种群精确稳态 vs 确定性吸引子（S2）")
    axes[1].legend(fontsize=8)
    fig.suptitle("为什么必须用有限种群方法：N=8 的随机稳态围绕并偏离确定性吸引子")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_5_replicator_vs_finite.png", dpi=180)
    plt.close(fig)

    # ---- Figure 11-6 (comment gap 3): excise-tax lever sensitivity.
    tax_rows = []
    for t_e in TAX_GRID:
        for policy_id in BASE_POLICY_IDS:
            row = regime_metrics(cohort, params, policies[policy_id], MAIN_BETA,
                                 excise_tax=t_e)
            tax_rows.append(row)
    tax = pd.DataFrame(tax_rows)
    tax.to_csv(TABLES / "v311_tax_sensitivity.csv", index=False,
               lineterminator="\n", float_format="%.8g")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for policy_id in BASE_POLICY_IDS:
        frame = tax[tax["policy"] == policy_id].sort_values("excise_tax_yuan_per_tonne")
        ax.plot(frame["excise_tax_yuan_per_tonne"], frame["stationary_mean_capacity_share"],
                color=COLORS[policy_id], marker="o", markersize=5, linewidth=1.6,
                label=policy_id)
    ax.set_xlabel("综合产品消费税 t_e（元/吨）")
    ax.set_ylabel("期望签约应急产能份额")
    ax.set_title(f"消费税作为政策杠杆：t_e 对稳态保有激励的压缩（β={MAIN_BETA:g} 每元）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_6_tax_lever.png", dpi=180)
    plt.close(fig)

    # ---- Table 5: fixation probabilities from each single-project seed.
    fix_rows = []
    for policy_id in ("S0", "S2", "S12"):
        for i in range(8):
            fix_rows.append({
                "policy": policy_id, "project_id": cohort.project_ids[i],
                "seed_state": 1 << i,
                "fixation_probability_to_full": fixation_probability(
                    cohort, params, policies[policy_id], MAIN_BETA, seed_state=1 << i),
            })
    pd.DataFrame(fix_rows).to_csv(TABLES / "v311_fixation.csv", index=False,
                                  lineterminator="\n", float_format="%.8g")

    print(f"[v311] chosen regime at main beta: {best['policy']}  "
          f"W={best['net_welfare_yuan_per_year']:.0f} 元/年, "
          f"fiscal={best['expected_fiscal_outlay_yuan_per_year']:.0f} 元/年")
    print("[v311] identity+government done: 6 figures, 6 tables")


def main() -> None:
    params = ModelParams()
    cohort = build_cohort(params)
    archive = {
        "n_projects": params.n_projects,
        "project_ids": list(cohort.project_ids),
        "rel_capacity": cohort.rel_capacity.tolist(),
        "capacity_t_day": cohort.capacity_t_day.tolist(),
        "maintenance_cost_yuan": cohort.maintenance_cost_yuan.tolist(),
        "emergency_quantity_per_event": cohort.emergency_quantity.tolist(),
        "demand_gap_tonnes_per_event": cohort.demand_gap,
        "betas": BETAS,
        "main_beta": MAIN_BETA,
        "tax_grid": TAX_GRID,
        "s12_grid": [list(p) for p in S12_GRID],
        "fiscal_shadow_cost": params.fiscal_shadow_cost,
        "annual_fiscal_budget_yuan": params.annual_fiscal_budget_yuan,
        "price_baseline": "deterministic (V3.9 ModelParams defaults; trap-2 freeze)",
    }
    (ROOT / "experiments/v311").mkdir(parents=True, exist_ok=True)
    (ROOT / "experiments/v311/parameters_used.json").write_text(
        json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
    run_identity_and_government(params, cohort)
    print(f"[done] results under {TABLES.parent}")


if __name__ == "__main__":
    main()
