"""Project contributions, unexpected outages and voluntary-response delay in V3.5."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.visualization.load_style import POLICY_COLORS, save, style


POLICIES = ("S0", "S1", "S2", "S12")
PROJECTS = {
    "ningmei": "宁煤间接液化",
    "shenhua_erdos": "神华鄂尔多斯",
    "yitai_hangjin": "伊泰杭锦旗",
    "yk_future": "陕西未来能源",
    "luan": "潞安一期",
    "yitai_demo": "伊泰示范",
    "yc_yulin": "延长榆林",
}


def _project_outage(capacities, contributions, outcomes, figures_dir):
    values = contributions.set_index("project_id").policy_extra_vs_s0_t.reindex(PROJECTS).sort_values(
        ascending=False, kind="stable")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.45), gridspec_kw={"width_ratios": [1, 1.07]})
    fig.subplots_adjust(left=.153, right=.98, top=.82, bottom=.275, wspace=.33)
    fig.text(.025, .95, "30 天调用窗口 · 新增柴油缺口 2 万吨", fontsize=10)

    left.set_title("（a）S2 相对 S0 的逐厂额外交付", loc="left")
    rows = np.arange(len(values))
    left.barh(rows, values, height=.51, color=POLICY_COLORS["S2"])
    labels = [f"{PROJECTS[i]}（{capacities[i] / 1e4:g}）" for i in values.index]
    left.set_yticks(rows, labels)
    left.invert_yaxis()
    left.set_xlim(min(0., min(values) * 1.25), max(values) * 1.23)
    left.set_xlabel("额外交付（吨/次调用）")
    left.grid(axis="x", alpha=.23)
    left.set_axisbelow(True)
    for row, value in zip(rows, values):
        left.annotate(f"{value:,.0f}", (value, row), xytext=(4 if value >= 0 else -4, 0),
                      textcoords="offset points", ha="left" if value >= 0 else "right", va="center", fontsize=9)

    right.set_title("（b）同一缺口下的行业总增供", loc="left")
    states = outcomes.pivot(index="policy", columns="assumption", values="total_delivery_t").loc[list(POLICIES)]
    before = states.price_responsive.to_numpy() / 1000.
    after = states.largest_unavailable.to_numpy() / 1000.
    spread = max(np.ptp(np.r_[after, before]), .1)
    right.set_xlim(min(before.min(), after.min()) - .18 * spread,
                   max(before.max(), after.max()) + .18 * spread)
    for y, (p, normal, outage) in enumerate(zip(POLICIES, before, after)):
        color = POLICY_COLORS[p]
        right.plot([normal, outage], [y, y], color=color, lw=1.6)
        right.plot(outage, y, "o", color=color, mfc="white", mew=1.6, ms=7)
        right.plot(normal, y, "D", color=color, ms=5.4)
        ordered = sorted([normal, outage])
        for x, label_pos in zip(ordered, [-6, 6]):
            right.annotate(f"{x:.2f}", (x, y), xytext=(label_pos, 0), textcoords="offset points",
                           ha="right" if label_pos < 0 else "left", va="center", fontsize=8.4)
    right.set_yticks(range(len(POLICIES)), POLICIES)
    right.set_ylim(len(POLICIES) - .52, -.52)
    right.grid(axis="x", alpha=.23)
    right.set_xlabel("含市场自发增供的总交付（千吨/次调用）")
    handles = [Line2D([], [], ls="", marker="o", mfc="white", color="#465961", mew=1.4, label="宁煤当次不可用"),
               Line2D([], [], ls="", marker="D", ms=5.2, color="#465961", label="正常可用")]
    right.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2,
                 frameon=False, handletextpad=.35, columnspacing=1.2, fontsize=9)
    ordinary = outcomes.query("policy == 'S0'").set_index("assumption").ordinary_diesel_t
    ordinary_loss = ordinary.price_responsive - ordinary.largest_unavailable
    fig.text(.025, .095, "括号内为项目规模（万吨/年）。伊泰两项目的合格柴油系数暂取 0。", fontsize=8.5)
    fig.text(.025, .035, f"右图保持事前签约和新增缺口不变。另计宁煤停机期间常规柴油减产 {ordinary_loss / 1e4:.2f} 万吨。", fontsize=8.5)
    save(fig, figures_dir, "fig05_project_outage")


def _response_lag(data, figures_dir):
    s2 = data.query("window_days == 7 and demand_t == 3000 and policy == 'S2'").set_index(
        "market_extra_days").loc[[4., 2.]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.95), gridspec_kw={"width_ratios": [1.30, 1.]})
    fig.subplots_adjust(left=.103, right=.98, top=.805, bottom=.245, wspace=.34)
    fig.text(.025, .95, "7 天调用窗口 · 新增柴油缺口 3,000 吨 · 两种时滞沿用同一 S2 费率", fontsize=10)
    left.set_title("（a）每次调用的市场量与政策额外量", loc="left")
    x = np.arange(len(s2))
    shift = .18
    ceiling = max(s2.market_only_t.max(), s2.policy_extra_vs_s0_t.max(), 1.)
    left.set_ylim(0, ceiling * 1.37)
    for offset, values, color, label in [
        (-shift, s2.market_only_t, POLICY_COLORS["S0"], "无合同市场自发量"),
        (shift, s2.policy_extra_vs_s0_t, POLICY_COLORS["S2"], "S2 相对 S0 额外量"),
    ]:
        bars = left.bar(x + offset, values, width=2 * shift * .88, color=color, label=label)
        left.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=3, fontsize=9)
    left.legend(frameon=False, loc="upper left", ncol=1, labelspacing=.2, handlelength=1., fontsize=8)
    left.set_ylabel("增供量（吨/次调用）")
    right.set_title("（b）S2 预期年度支出", loc="left")
    spending = s2.expected_spend_yuan / 1e4
    bars = right.bar(x, spending, width=.48, color=POLICY_COLORS["S2"])
    right.set_ylim(0, spending.max() * 1.2)
    right.bar_label(bars, labels=[f"{v:,.0f}" for v in spending], padding=3, fontsize=9)
    right.set_ylabel("预期支出（万元/年）")
    for ax in (left, right):
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
        ax.set_xticks(x, ["4 天", "2 天"])
        ax.set_xlabel("自发响应额外时滞")
    fig.text(.025, .071, "时滞为自发增供比合同响应额外等待的天数。S0 包含无补贴时企业自愿保有能力产生的交付。", fontsize=8.5)
    fig.text(.025, .022, "S2 按额外交付量付费，其政策额外量按相同价格路径下 S2 与 S0 的交付差计算。", fontsize=8.5)
    save(fig, figures_dir, "figA1_response_lag")


def plot_robustness(repo_root, tables_dir, figures_dir):
    """Regenerate the V3.5 project stress and response lag figures from their CSVs."""
    style()
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    capacities = pd.read_csv(Path(repo_root) / "experiments/v34/projects.csv").set_index(
        "project_id").design_capacity_tpy
    projects = pd.read_csv(tables_dir / "project_summary.csv")
    outcomes = pd.read_csv(tables_dir / "sensitivity.csv")
    central = projects.query("window_days == 30 and demand_t == 20000 and policy == 'S2'")
    _project_outage(capacities, central, outcomes.query("window_days == 30 and demand_t == 20000"), figures_dir)
    _response_lag(pd.read_csv(tables_dir / "response_lag.csv"), figures_dir)
