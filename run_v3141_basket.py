"""V3.14.1: plan-A basket price experiments (experiment-only, no commit/push).

Turn 76 identified the revenue/tax BASKET MISMATCH: revenue used pure diesel
net price while t_e used the slate-weighted excise. Plan A aligns both on the
CTL product slate (diesel 0.68 + naphtha 0.23 + LPG 0.09, VAT-stripped).

Price-series upgrade over V3.12 (experiments/v3141/build_basket_price_v2.py):
  * LPG    real National-Bureau-of-Statistics 10-day quotes (mean 4493,
           LPG/naphtha ratio 0.663) replace the 0.87 proxy (5844) -- this
           LOWERS the basket net price to ~5496 (legacy diesel net 5546.57);
  * naphtha unchanged (ratio backcast share still ~64% -- the Baiinfo check
           and the coal-CTL ex-factory parity validate the METHOD, not the
           coverage).

Scenarios run here:
  MAIN   basket with real LPG  -> full V3.14 battery (E1..E7) re-run
  PROXY  basket with naphtha*0.87 LPG -> compact comparison block
  LEGACY pure diesel net price -> compact comparison block

Outputs -> results/v3141_basket/ (tables, figures, run log, comparison CSV).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_v313 as base
import run_v314_review as r14
from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Env, build_v313_regimes
from src.model.v3131_projects import build_operating_cohort

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v3141_basket"
OUT.mkdir(parents=True, exist_ok=True)

# --- load the two basket series ----------------------------------------------
frame = pd.read_csv(ROOT / "experiments/v3141/basket_price_v2.csv",
                    encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
BASKET_MAIN = frame["basket_yuan_per_t"].copy()          # real LPG
BASKET_PROXY = (0.68 * frame["diesel_yuan_per_t"]
                + (0.23 + 0.09 * 0.87) * frame["naphtha_yuan_per_t"])  # 0.87 proxy

# --- patch the price loader BEFORE any estimation ----------------------------
_ORIG_READ = base.read_diesel_series
base.read_diesel_series = lambda *a, **k: BASKET_MAIN.copy()
base.DIESEL_FILE = "basket_price_v2.csv (real-LPG basket)"

# redirect r14 outputs
r14.OUT = OUT
r14.TABLES = OUT / "tables"
r14.FIGS = OUT / "figures"
r14.TABLES.mkdir(parents=True, exist_ok=True)
r14.FIGS.mkdir(parents=True, exist_ok=True)


def scenario_block(params: ModelParams, cohort, regimes) -> pd.DataFrame:
    """Compact three-scenario comparison: legacy diesel / proxy basket / main."""
    from src.model.v313_price_states import STATE_C  # noqa: F401 (chain import)

    scenarios = [
        ("LEGACY_diesel", _ORIG_READ(base.DIESEL_FILE) if False else _orig_legacy()),
        ("BASKET_proxy087", BASKET_PROXY),
        ("BASKET_mainLPG", BASKET_MAIN),
    ]
    rows: list[dict] = []
    for name, series in scenarios:
        est = base.estimate_price_states(base.C_E_BASE, base.TAX_BASE, diesel=series)
        annual = est.annual_transition(r14.P_C)
        env = V313Env(p_net_yuan_per_t=est.p_net_mean, crisis_premium=r14.PI_L,
                      restart_rate=r14.ETA, crisis_probability=r14.P_C)
        p_net = est.p_net_mean
        row = {
            "scenario": name,
            "p_net_mean": round(p_net, 2),
            "crisis_margin_me": round(p_net - base.C_E_BASE - base.TAX_BASE, 2),
            "t_star_ce4700": round(p_net - 4700.0, 2),
            "t_star_s12": round(p_net - 4700.0 + 300.0 / (1.0 - r14.ETA), 2),
            "loss_state_frequency": round(est.loss_state_frequency, 4),
        }
        # corrected-welfare main table across regimes
        for rid, regime in regimes.items():
            pi = r14.solve_regime(regime, env, annual, r14.BETA,
                                  base.TAX_BASE, base.C_E_BASE)
            m = r14.full_metrics(pi, regime, params, env,
                                 base.TAX_BASE, base.C_E_BASE, r14.NU)
            row[f"cap_share_{rid}"] = round(float(m.get("capacity_share", np.nan)), 4)
            row[f"W_corr_{rid}_yi"] = round(float(m.get("welfare_corrected_yuan", np.nan)) / 1e8, 4)
        rows.append(row)
        print(f"[v3141] scenario {name}: P_net={p_net:.2f} "
              f"loss_freq={est.loss_state_frequency:.4f}", flush=True)
    df = pd.DataFrame(rows)

    # delta-W(S1-S0) per scenario (corrected welfare), for the headline check
    dw = []
    for _, r in df.iterrows():
        dw.append({"scenario": r["scenario"],
                   "dW_S1_minus_S0_yi": round(r["W_corr_S1_yi"] - r["W_corr_S0_yi"], 4),
                   "dW_S12_minus_S0_yi": round(r["W_corr_S12_yi"] - r["W_corr_S0_yi"], 4)})
    dw_df = pd.DataFrame(dw)
    df.to_csv(OUT / "comparison_scenarios.csv", index=False, encoding="utf-8-sig")
    dw_df.to_csv(OUT / "comparison_dW.csv", index=False, encoding="utf-8-sig")
    return df


def _orig_legacy():
    """Pure-diesel legacy series (the original loader, bypassing the patch)."""
    return _ORIG_READ(r"D:\煤化工项目\Background Files\煤制油"
                      r"\二维数据_中国_市场价(现货基准价)_柴油(0%23).xlsx")


def main() -> None:
    t0 = time.time()
    print("[v3141] running full V3.14 battery on the real-LPG basket ...", flush=True)
    r14.main()

    params = ModelParams()
    cohort = build_operating_cohort(params)
    b_cap = float(cohort.maintenance_cost_yuan.sum())
    regimes = build_v313_regimes(b_cap=b_cap, s_rate=300.0)
    print("[v3141] three-scenario comparison block ...", flush=True)
    df = scenario_block(params, cohort, regimes)
    print(df.to_string(index=False), flush=True)

    summary = {
        "main_p_net": float(df.loc[df["scenario"] == "BASKET_mainLPG", "p_net_mean"].iloc[0]),
        "legacy_p_net": float(df.loc[df["scenario"] == "LEGACY_diesel", "p_net_mean"].iloc[0]),
        "proxy_p_net": float(df.loc[df["scenario"] == "BASKET_proxy087", "p_net_mean"].iloc[0]),
        "outputs": str(OUT),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v3141] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
