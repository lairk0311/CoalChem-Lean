"""Redraw fig13_4 / fig13_5 under the CORRECTED welfare account (E5/E6 CSVs).

One-off redraw: the published V3.13.1 figures use the pre-review welfare
account (no maintenance resource cost).  The corrected figures live in
results/v314_review/figures/ with a *_corrected suffix; the published
V3.13.1 figures stay byte-identical.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
T = ROOT / "results/v314_review/tables"
F = ROOT / "results/v314_review/figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COLORS = {"S0": "grey", "S1": "tab:blue", "S2": "tab:green", "S12": "tab:red"}
ORDER = ["S0", "S1", "S2", "S12"]


def fig13_4_corrected() -> None:
    e5 = pd.read_csv(T / "e5_corrected_main.csv")
    panels = [
        ("mean_capacity_t_year", "稳态签约产能（百万吨/年）", 1e-6),
        ("mean_capacity_share", "稳态保障率（签约产能/总产能）", 1.0),
        ("crisis_capacity_share", "危机年条件保障率", 1.0),
        ("q_crisis_t", "危机年行业产出（百万吨）", 1e-6),
        ("fiscal_outlay_yuan", "财政支出（亿元/年）", 1e-8),
        ("welfare_corrected_yuan", "净福利 W_k（亿元/年，含维护资源成本）", 1e-8),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.0))
    for ax, (col, label, scale) in zip(axes.ravel(), panels):
        values = [float(e5[e5["regime"] == r].iloc[0][col]) * scale for r in ORDER]
        ax.bar(ORDER, values, color=[COLORS[r] for r in ORDER], width=0.62)
        ax.set_title(label, fontsize=11)
        ax.grid(alpha=0.3, axis="y")
        for x, v in enumerate(values):
            ax.text(x, v, f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.suptitle("四制度稳态指标对比（修正福利口径：含维护资源成本；"
                 "β=1e-6，η=0.3，ν=6500，t_e=1320）", fontsize=12)
    fig.tight_layout()
    fig.savefig(F / "fig13_4_regime_metrics_corrected.png", dpi=200)
    plt.close(fig)


def fig13_5_corrected() -> None:
    e6 = pd.read_csv(T / "e6_eta_bcr.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for rid in ORDER:
        sub = e6[e6["regime"] == rid].sort_values("eta")
        ax1.plot(sub["eta"], sub["mean_capacity_share"], "o-",
                 color=COLORS[rid], label=rid)
    ax1.set_xlabel("未签约产能危机有效动员率 η")
    ax1.set_ylabel("稳态保障率")
    ax1.set_title("(a) 各制度稳态保障率随 η 的变化", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    piv = e6.pivot(index="eta", columns="regime", values="welfare_corrected_yuan")
    dW = (piv["S1"] - piv["S0"]) / 1e8
    ax2.plot(piv.index, dW, "o-", color="tab:blue")
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    eta_star = 0.925
    ax2.annotate("η* ≈ 0.93", xy=(eta_star, 0.0), xytext=(0.68, 0.42),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=10)
    ax2.set_xlabel("未签约产能危机有效动员率 η")
    ax2.set_ylabel("W(S1) − W(S0)（亿元/年）")
    ax2.set_title("(b) 容量补偿净福利差与必要性边界（修正口径）", fontsize=11)
    ax2.grid(alpha=0.3)
    fig.suptitle("复产摩擦与政策必要性边界（修正福利口径）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(F / "fig13_5_eta_boundary_corrected.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig13_4_corrected()
    fig13_5_corrected()
    print("corrected figures saved")
