"""V3.9 driver: restore the two-population enterprise-government game.

Block 1 reproduces Song (2025), thesis Chapter 6: finite-population
Moran-Fermi updating for the enterprise strategy and the government's
lower-frequency Fermi response.

Block 2 restores the two-population enterprise-government replicator game
from China Soft Science (2022), pp. 156-158, equations (1)-(9):
x = import-oil enterprise share; y = government support-strategy share.

Block 3 extends both populations to finite-population Moran-Fermi dynamics.
A two-state Bellman value layer converts disruption-contingent government
payoffs into continuation-value payoffs; it feeds the same evolutionary
dynamics and does not replace them.

The S0/S1/S2/S12 emergency-retention model is retained as a separate
one-population policy extension.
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
from src.model.v39_song_payoff import SongGameParams
from src.simulation.v39_moran import (
    beta_sweep,
    fixation_probability_upgrade,
    run_moran_trajectories,
    stationary_detailed_balance,
    stationary_linear_system,
)
from src.simulation.v39_policy_evolution import (
    policy_metrics,
    policy_stationary_distribution,
    run_policy_trajectories,
)
from src.model.v39_two_population_game import (
    TwoPopulationGameParams,
    TwoStateRiskConfig,
    simulate_replicator as simulate_two_population_replicator,
    solve_bellman_payoff_values,
)
from src.simulation.v39_two_population_moran import (
    TwoPopulationMoranConfig,
    run_two_population_moran_replicates,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/v39/tables"
FIGURES = ROOT / "results/v39/figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SONG_BETAS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
TRAJECTORY_BETAS = [0.5, 2.0, 5.0]
N_SIMS = 30
STEPS = 10_000
SEED = 391709


def _grey_lines(ax, frame: pd.DataFrame, value_col: str):
    for _, sim_frame in frame.groupby("sim"):
        ax.plot(sim_frame["step"], sim_frame[value_col], color="grey",
                alpha=0.18, linewidth=0.7, zorder=1)


def run_song_reproduction(params: SongGameParams) -> None:
    """Thesis chapter 6 reproduction: trajectories, stationary distributions, beta sweep."""
    gap = params.enterprise_payoff_gap(params.initial_support_prob)
    n = params.n_firms

    # ---- Figure 1: evolution trajectories for three selection intensities.
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), sharey=True)
    traj_frames = []
    for ax, beta in zip(axes, TRAJECTORY_BETAS):
        frame = run_moran_trajectories(params, beta, n_sims=N_SIMS, steps=STEPS, seed=SEED)
        traj_frames.append(frame)
        _grey_lines(ax, frame, "x")
        mean = frame.groupby("step")["x"].mean()
        ax.plot(mean.index, mean.values, color="crimson", linewidth=1.8, label="均值", zorder=3)
        ax.axhline(params.initial_upgrade_share, color="navy", linestyle="--", linewidth=0.9)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(0, STEPS)
        ax.set_title(f"β = {beta:g}")
        ax.set_xlabel("时间步数")
    axes[0].set_ylabel("提升竞争力策略企业比例")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"不同选择强度下的策略演化轨迹（宋美慧第6章方法复现：N={n}，{N_SIMS}次重复）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig01_song_trajectories.png", dpi=180)
    plt.close(fig)
    pd.concat(traj_frames).to_csv(TABLES / "song_trajectories.csv", index=False,
                                 lineterminator="\n", float_format="%.6g")

    # ---- Figure 2: stationary distributions for several betas + sweep panel.
    sweep = beta_sweep(params, SONG_BETAS, n_sims=N_SIMS, steps=STEPS, seed=SEED)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.4))
    for ax, beta in zip(axes.flat, [0.5, 1.0, 2.0, 5.0, 10.0]):
        pi = stationary_detailed_balance(n, beta, gap)
        eigen = stationary_linear_system(n, beta, gap)
        ax.plot(np.arange(n + 1), pi, color="crimson", linewidth=1.4, label="理论平稳分布（式6-19）")
        ax.plot(np.arange(n + 1), eigen, color="navy", linestyle=":", linewidth=1.2,
                label="线性方程组解（πP=π）")
        ax.set_title(f"β = {beta:g}")
        ax.set_xlabel("提升竞争力策略企业数量")
        ax.legend(fontsize=7)
    axes.flat[5].plot(sweep["beta"], sweep["stationary_mean_theory_share"],
                      color="crimson", marker="o", markersize=4, label="理论期望比例")
    axes.flat[5].plot(sweep["beta"], sweep["sim_mean_share"], color="navy",
                      linestyle="--", marker="s", markersize=4, label="仿真均值（30次）")
    axes.flat[5].set_xscale("log")
    axes.flat[5].set_xlabel("选择强度 β")
    axes.flat[5].set_ylabel("期望策略比例")
    axes.flat[5].legend(fontsize=7)
    fig.suptitle("不同选择强度下的平稳分布与期望策略比例")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig02_song_stationary.png", dpi=180)
    plt.close(fig)

    distribution_rows = []
    for beta in [0.5, 1.0, 2.0, 5.0, 10.0]:
        pi = stationary_detailed_balance(n, beta, gap)
        for count, probability in enumerate(pi):
            distribution_rows.append({"beta": beta, "upgrading_count": count,
                                      "stationary_probability": probability})
    pd.DataFrame(distribution_rows).to_csv(TABLES / "song_stationary_distributions.csv",
                                           index=False, lineterminator="\n", float_format="%.8g")

    # ---- Figure 3: expected strategy share versus beta (thesis fig. 6-4 style).
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(sweep["beta"], sweep["stationary_mean_theory_share"], color="crimson",
            marker="o", markersize=5, label="理论平稳分布期望（式6-19）")
    ax.errorbar(sweep["beta"], sweep["sim_mean_share"], yerr=sweep["sim_std_share"],
                color="navy", linestyle="--", marker="s", markersize=5, capsize=3,
                label="Monte Carlo 均值±标准差（30次）")
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xticks(SONG_BETAS)
    ax.set_xticklabels([f"{b:g}" for b in SONG_BETAS])
    ax.set_xlabel("选择强度 β")
    ax.set_ylabel("提升竞争力策略期望比例")
    ax.set_title(f"期望策略比例随选择强度的变化（ΔU={gap:.2f}，N={n}）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig03_song_beta_sweep.png", dpi=180)
    plt.close(fig)

    sweep["fixation_prob_single_firm"] = [fixation_probability_upgrade(n, b, gap) for b in SONG_BETAS]
    sweep.to_csv(TABLES / "song_beta_sweep.csv", index=False, lineterminator="\n", float_format="%.8g")
    # ---- Figure 7: paired enterprise strategy share x(t) and government support probability y(t).
    # This is the closest analogue to the requested two-series evolutionary trajectory.
    # The blue series is a single government's support probability, not a second population share.
    joint_frame = traj_frames[1]  # beta = 2.0, same 30 runs as Figure 1
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for _, sim_frame in joint_frame.groupby("sim"):
        ax.plot(sim_frame["step"], sim_frame["x"], color="crimson",
                alpha=0.12, linewidth=0.65, zorder=1)
        ax.plot(sim_frame["step"], sim_frame["support_prob"], color="navy",
                alpha=0.12, linewidth=0.65, linestyle="--", zorder=1)
    joint_mean = joint_frame.groupby("step").agg(
        enterprise=("x", "mean"), government=("support_prob", "mean")
    )
    ax.plot(joint_mean.index, joint_mean["enterprise"], color="crimson",
            linewidth=2.4, label="企业：提升竞争力策略比例 x(t)", zorder=3)
    ax.plot(joint_mean.index, joint_mean["government"], color="navy",
            linewidth=2.4, linestyle="--", label="政府：支持策略概率 y(t)", zorder=3)
    ax.set_xlabel("演化步数")
    ax.set_ylabel("策略比例 / 支持概率")
    ax.set_title(f"企业—政府策略互动的随机演化轨迹（N={n}，β=2，{N_SIMS}次重复）")
    ax.set_xlim(0, STEPS)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.24)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig07_song_enterprise_government_paths.png", dpi=200)
    fig.savefig(FIGURES / "fig07_song_enterprise_government_paths.svg", bbox_inches="tight")
    plt.close(fig)
    joint_frame.to_csv(TABLES / "song_enterprise_government_trajectories.csv",
                       index=False, lineterminator="\n", float_format="%.6g")

    print("[song] reproduction done: 4 figures, 3 tables")


def run_policy_evolution(params: ModelParams) -> None:
    """Retention-game evolution under the four regimes."""
    policies = build_policies(params)
    betas = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
    main_beta = 1e-6

    metrics_rows = []
    for beta in betas:
        for policy in policies.values():
            metrics_rows.append(policy_metrics(params, policy, beta))
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(TABLES / "policy_beta_sweep.csv", index=False, lineterminator="\n", float_format="%.8g")

    # ---- Figure 4: trajectories under the four regimes at the main beta.
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0), sharey=True)
    traj_frames = []
    for ax, (policy_id, policy) in zip(axes.flat, policies.items()):
        frame = run_policy_trajectories(params, policy, main_beta, n_sims=N_SIMS,
                                        steps=STEPS, seed=SEED)
        traj_frames.append(frame)
        _grey_lines(ax, frame, "x")
        mean = frame.groupby("step")["x"].mean()
        ax.plot(mean.index, mean.values, color="crimson", linewidth=1.8, zorder=3)
        pi = policy_stationary_distribution(params, policy, main_beta)
        stationary_mean = float(np.arange(params.n_projects + 1) @ pi) / params.n_projects
        ax.axhline(stationary_mean, color="navy", linestyle=":", linewidth=1.2,
                   label=f"理论稳态 {stationary_mean:.2f}")
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(0, STEPS)
        ax.set_title(f"{policy_id} · {policy.name}")
        ax.set_xlabel("时间步数")
        ax.legend(loc="lower right", fontsize=8)
    axes[0, 0].set_ylabel("签约保有策略企业比例")
    axes[1, 0].set_ylabel("签约保有策略企业比例")
    fig.suptitle(f"四种制度下签约策略的 Moran 演化轨迹（N={params.n_projects}，β={main_beta:g} 每元，"
                 f"{N_SIMS}次重复）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig04_policy_trajectories.png", dpi=180)
    plt.close(fig)
    pd.concat(traj_frames).to_csv(TABLES / "policy_trajectories.csv", index=False,
                                  lineterminator="\n", float_format="%.6g")

    # ---- Figure 5: stationary distributions under the four regimes.
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red"}
    stationary_rows = []
    for policy_id, policy in policies.items():
        pi = policy_stationary_distribution(params, policy, main_beta)
        ax.plot(np.arange(params.n_projects + 1), pi, marker="o", markersize=4,
                color=colors[policy_id], linewidth=1.4, label=policy_id)
        for count, probability in enumerate(pi):
            stationary_rows.append({"policy": policy_id, "beta_per_yuan": main_beta,
                                    "signed_count": count, "stationary_probability": probability})
    ax.set_xlabel("签约保有策略项目数")
    ax.set_ylabel("平稳概率")
    ax.set_title(f"四种制度下签约家数的平稳分布（β={main_beta:g} 每元）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig05_policy_stationary.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(stationary_rows).to_csv(TABLES / "policy_stationary.csv", index=False,
                                         lineterminator="\n", float_format="%.8g")

    # ---- Figure 6: regime comparison at the main beta.
    main = metrics[np.isclose(metrics["beta_per_yuan"], main_beta)]
    panels = [
        ("stationary_mean_signed", "期望签约项目数（家）"),
        ("expected_incremental_t_per_year", "期望年度政策增供（吨/年）"),
        ("expected_fiscal_outlay_yuan_per_year", "期望年度财政支出（元/年）"),
        ("net_welfare_yuan_per_year", "净社会收益（元/年）"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0))
    for ax, (column, label) in zip(axes.flat, panels):
        values = main.set_index("policy").loc[[p for p in policies], column]
        ax.bar(values.index, values.values, color=[colors[p] for p in values.index])
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
        if "fiscal" in column or "welfare" in column:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle(f"四种制度诱导的稳态结果对比（β={main_beta:g} 每元）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig06_policy_metrics.png", dpi=180)
    plt.close(fig)
    print("[policy] evolution done: 3 figures, 4 tables")



def run_bellman_moran_experiment(params: ModelParams) -> None:
    """Dynamic policy choice nested around Moran strategy evolution.

    The government chooses S0/S1/S2/S12 once per model year by finite-horizon
    Bellman recursion. Firms then make 100 Moran-Fermi revisions under that
    year's regime. The Bellman state is (signed-firm count, previous regime).
    """
    policies = build_policies(params)
    config = BellmanMoranConfig(
        horizon_years=15, moran_steps_per_year=100, discount_rate=0.06,
        beta_per_yuan=params.fermi_selection_intensity_per_yuan,
        switch_cost_yuan=250_000.0, fiscal_penalty_per_yuan=0.0,
        initial_policy="S0", replicates=N_SIMS, seed=SEED + 1,
    )
    solution = solve_bellman_moran(params, policies, config)
    trajectories = simulate_bellman_moran(params, policies, solution)
    policy_map = bellman_policy_map(solution)
    trajectories.to_csv(TABLES / "bellman_moran_trajectories.csv", index=False,
                        lineterminator="\n", float_format="%.8g")
    policy_map.to_csv(TABLES / "bellman_policy_map.csv", index=False,
                      lineterminator="\n", float_format="%.8g")

    summary = trajectories.groupby("year").agg(
        x_start_mean=("x_start", "mean"), x_end_mean=("x_end", "mean"),
        x_end_sd=("x_end", "std"),
        welfare_mean=("expected_annual_welfare_yuan", "mean"),
        spend_mean=("expected_annual_gross_spend_yuan", "mean"),
    ).reset_index()
    summary.to_csv(TABLES / "bellman_moran_summary.csv", index=False,
                   lineterminator="\n", float_format="%.8g")

    # Figure 8: the endogenous policy choice and the induced enterprise path.
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    x_se = summary["x_end_sd"].fillna(0) / np.sqrt(N_SIMS)
    axes[0].plot(summary["year"], summary["x_end_mean"], color="crimson",
                 marker="o", linewidth=2.0, label="Mean enterprise M share")
    axes[0].fill_between(summary["year"],
                         np.clip(summary["x_end_mean"] - 1.96 * x_se, 0, 1),
                         np.clip(summary["x_end_mean"] + 1.96 * x_se, 0, 1),
                         color="crimson", alpha=0.15, label="95% Monte Carlo interval")
    axes[0].set(xlabel="Model year", ylabel="Enterprise M-strategy share",
                title="Moran evolution under Bellman-selected policy", ylim=(0, 1))
    axes[0].grid(True, alpha=0.25)
    policy_share = pd.crosstab(trajectories["year"], trajectories["policy"], normalize="index")
    for action in policies:
        if action in policy_share:
            axes[1].plot(policy_share.index, policy_share[action], marker="o",
                         linewidth=1.8, label=action)
    axes[1].set(xlabel="Model year", ylabel="Share of simulations",
                title="Government's Bellman policy choice", ylim=(0, 1))
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(title="Policy regime")
    fig.suptitle("Nested dynamic game: Bellman policy choice + Moran enterprise evolution")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig08_bellman_moran_policy.png", dpi=180)
    plt.close(fig)
    print("[bellman-moran] nested dynamic policy experiment done: 1 figure, 3 tables")


def run_two_population_game_experiment() -> None:
    """Reproduce the two-population paper figure and its Moran/Bellman extension."""
    game = TwoPopulationGameParams()
    risk = TwoStateRiskConfig(
        stationary_disruption_probability=game.pi,
        recovery_probability=0.5,
        discount_rate=0.06,
    )

    # Figure 9: source-paper two-population replicator trajectory, G1(0,1).
    deterministic = simulate_two_population_replicator(
        game, x0=0.5, y0=0.5, horizon=10.0, points=1001
    )
    deterministic.to_csv(TABLES / "two_population_replicator.csv", index=False,
                         lineterminator="\\n", float_format="%.10g")
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(deterministic["time"], deterministic["x"], color="crimson",
            linewidth=2.4, label="企业：进口石油策略比例 x(t)")
    ax.plot(deterministic["time"], deterministic["y"], color="navy",
            linewidth=2.4, linestyle="--", label="政府：支持策略比例 y(t)")
    ax.set(xlabel="演化时间 t", ylabel="策略比例",
           title="企业—政府双群体复制动态（G1：生产煤制油、政府支持）",
           xlim=(0, 10), ylim=(0, 1))
    ax.grid(True, alpha=0.24)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig09_two_population_replicator.png", dpi=200)
    plt.close(fig)

    # Figure 10: phase portrait from the 9x9 initial-condition grid.
    phase_rows = []
    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    for x0 in np.arange(0.1, 1.0, 0.1):
        for y0 in np.arange(0.1, 1.0, 0.1):
            path = simulate_two_population_replicator(
                game, x0=float(x0), y0=float(y0), horizon=10.0, points=501
            )
            phase_rows.append(pd.DataFrame({
                "x0": x0, "y0": y0, "time": path["time"],
                "x": path["x"], "y": path["y"],
            }))
            ax.plot(path["x"], path["y"], color="0.35", alpha=0.32, linewidth=0.7)
    ax.scatter([0], [1], color="crimson", s=45, zorder=5, label="G1 equilibrium (0,1)")
    ax.set(xlabel="企业进口石油策略比例 x", ylabel="政府支持策略比例 y",
           title="双群体演化相轨迹（81 组初始条件）", xlim=(0, 1), ylim=(0, 1))
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig10_two_population_phase_portrait.png", dpi=200)
    plt.close(fig)
    pd.concat(phase_rows, ignore_index=True).to_csv(
        TABLES / "two_population_phase_paths.csv", index=False,
        lineterminator="\\n", float_format="%.8g"
    )

    # Figure 11: Bellman continuation-value payoffs in normal/disruption states.
    values = solve_bellman_payoff_values(game, risk)
    bellman_rows = []
    for z, risk_name in ((0, "normal"), (1, "disruption")):
        for i, enterprise_name in enumerate(("import_oil", "produce_ctl")):
            for j, government_name in enumerate(("support", "no_support")):
                bellman_rows.append({
                    "risk_state": risk_name, "enterprise_strategy": enterprise_name,
                    "government_strategy": government_name,
                    "enterprise_annualized_value": values.enterprise_annualized[z, i, j],
                    "government_annualized_value": values.government_annualized[z, i, j],
                })
    pd.DataFrame(bellman_rows).to_csv(
        TABLES / "two_population_bellman_payoffs.csv", index=False,
        lineterminator="\\n", float_format="%.10g"
    )
    bellman_paths = []
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharex=True, sharey=True)
    for z, risk_name, ax in ((0, "normal", axes[0]), (1, "disruption", axes[1])):
        path = simulate_two_population_replicator(
            game, x0=0.5, y0=0.5, horizon=10.0, points=1001,
            enterprise_matrix=values.enterprise_annualized[z],
            government_matrix=values.government_annualized[z],
        )
        path["risk_state"] = risk_name
        bellman_paths.append(path)
        ax.plot(path["time"], path["x"], color="crimson", linewidth=2.1, label="企业 x(t)")
        ax.plot(path["time"], path["y"], color="navy", linewidth=2.1,
                linestyle="--", label="政府 y(t)")
        ax.set(title=f"Bellman payoff：{risk_name}", xlabel="演化时间 t", ylim=(0, 1))
        ax.grid(True, alpha=0.22)
    axes[0].set_ylabel("策略比例")
    axes[1].legend(loc="best")
    fig.suptitle("Bellman 延续价值进入双群体策略收益")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_two_population_bellman_replicator.png", dpi=200)
    plt.close(fig)
    pd.concat(bellman_paths, ignore_index=True).to_csv(
        TABLES / "two_population_bellman_paths.csv", index=False,
        lineterminator="\\n", float_format="%.10g"
    )

    # Figure 12: finite-population Moran-Fermi paths for both populations.
    moran_config = TwoPopulationMoranConfig(
        enterprise_population=50, government_population=50, steps=10_000,
        beta_enterprise=0.5, beta_government=0.5,
        government_update_interval=5, risk_update_interval=100,
        initial_x=0.5, initial_y=0.5, record_every=20,
        use_bellman_payoffs=True, seed=SEED + 2,
    )
    stochastic = run_two_population_moran_replicates(
        game, moran_config, risk, replicates=N_SIMS
    )
    stochastic.to_csv(TABLES / "two_population_moran_trajectories.csv", index=False,
                       lineterminator="\\n", float_format="%.8g")
    mean = stochastic.groupby("step").agg(x=("x", "mean"), y=("y", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for _, sim_path in stochastic.groupby("sim"):
        ax.plot(sim_path["step"], sim_path["x"], color="crimson", alpha=0.10, linewidth=0.65)
        ax.plot(sim_path["step"], sim_path["y"], color="navy", alpha=0.10,
                linewidth=0.65, linestyle="--")
    ax.plot(mean["step"], mean["x"], color="crimson", linewidth=2.4,
            label="企业：进口石油策略比例 x(t)")
    ax.plot(mean["step"], mean["y"], color="navy", linewidth=2.4,
            linestyle="--", label="政府：支持策略比例 y(t)")
    ax.set(xlabel="Moran-Fermi 演化步数", ylabel="有限群体策略比例",
           title="双群体随机演化（N企业=50，N政府=50，30次重复）",
           xlim=(0, moran_config.steps), ylim=(0, 1))
    ax.grid(True, alpha=0.24)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_two_population_moran_paths.png", dpi=200)
    plt.close(fig)
    print("[two-pop] two-population replicator + Bellman payoffs + Moran-Fermi done: 4 figures, 5 tables")

def main() -> None:
    song_params = SongGameParams()
    (TABLES.parent / "song_parameters_used.json").write_text(
        json.dumps(song_params.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    run_song_reproduction(song_params)
    run_two_population_game_experiment()
    model_params = ModelParams()
    run_policy_evolution(model_params)
    print(f"[done] results under {TABLES.parent}")


if __name__ == "__main__":
    main()
