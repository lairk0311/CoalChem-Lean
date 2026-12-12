"""Compare one V3.16 scenario without rebuilding the full archive."""

from __future__ import annotations

import argparse
import math

from run_v316 import BASE, compare
from src.simulation.v316 import ADMIN, CEILING, ETA_BY_PROJECT, Case, fixed, matched
from src.simulation.v316_service import free_rate_limit


def parse_eta(arg):
    if arg == "project":
        return ETA_BY_PROJECT
    try:
        x = float(arg)
    except ValueError:
        raise argparse.ArgumentTypeError("请输入 0 到 1 之间的数值或 project") from None
    if not 0 <= x <= 1:
        raise argparse.ArgumentTypeError("动员率应为 0 到 1 之间的小数")
    return x


def parser():
    p = argparse.ArgumentParser(
        description="V3.16 单情景比较。金额输入用万元，价格和单位成本用元/吨，比例用小数。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--price", type=float, default=BASE.price, help="危机结算净价")
    p.add_argument("--cost", type=float, default=BASE.cost, help="企业应急成本")
    p.add_argument("--social", type=float, default=BASE.social, help="社会可变成本，独立于企业成本")
    p.add_argument("--wait-years", type=float, default=1 / BASE.p, help="常态平均等待年数，必须大于 1")
    p.add_argument("--days", type=float, default=BASE.days, help="危机平均持续天数")
    p.add_argument("--steps", type=int, default=BASE.steps, help="每年修订微步数")
    p.add_argument("--eta", type=parse_eta, default=BASE.eta, help="动员率，project 表示七项目异质情景")
    p.add_argument("--beta", type=float, default=BASE.beta, help="选择强度")
    p.add_argument("--value", type=float, default=BASE.value, help="储备替代价值")
    p.add_argument("--upkeep", type=float, default=BASE.f0 / 1e4, help="每项目平均增量维护费")
    p.add_argument("--funding", type=float, default=BASE.funding, help="财政筹资额外成本率")
    p.add_argument("--budget", type=float, default=CEILING / 1e4, help="含管理费的年度额度")
    p.add_argument(
        "--fraction", type=float, default=0.5, help="S12 净预算用于容量款的份额，介于 0 和 1 之间"
    )
    p.add_argument(
        "--rule",
        choices=("equal", "hard", "locked", "posted"),
        default="equal",
        help="依次为年均配平、全年现金约束、锁定参照费率、按给定费率叠加容量合同",
    )
    p.add_argument("--rate", type=float, help="仅用于 posted，按量补贴费率，默认 300")
    return p


def calculate(args):
    if any(isinstance(x, float) and not math.isfinite(x) for x in vars(args).values()):
        raise ValueError("参数必须为有限数")
    if args.wait_years <= 1 or args.days <= 0 or args.steps < 365 / args.days:
        raise ValueError("等待年数须大于 1，持续天数须为正，年微步数须至少为 365/持续天数")
    if args.beta <= 0 or min(args.cost, args.social, args.funding, args.upkeep) < 0:
        raise ValueError("选择强度须为正，成本须非负")
    if not 0 < args.fraction < 1 or args.budget * 1e4 <= max(ADMIN.values()):
        raise ValueError("容量份额须严格介于 0 和 1 之间，年额度须大于 45 万元")
    if args.rule != "posted" and args.rate is not None:
        raise ValueError("使用 --rate 时请选择 --rule posted")
    if args.rule == "posted" and args.fraction != 0.5:
        raise ValueError("posted 保留完整容量合同，不使用 --fraction")
    case = Case(
        price=args.price,
        cost=args.cost,
        social=args.social,
        p=1 / args.wait_years,
        days=args.days,
        steps=args.steps,
        eta=args.eta,
        beta=args.beta,
        value=args.value,
        f0=args.upkeep * 1e4,
        funding=args.funding,
    )
    money = args.budget * 1e4
    if args.rule == "posted":
        contracts = fixed(300.0 if args.rate is None else args.rate, money - ADMIN["S1"])
    else:
        pricing = BASE if args.rule == "locked" else case
        contracts = matched(pricing, money, args.fraction, hard=args.rule == "hard")
    rows = list(compare(case, contracts))
    check = "max_outlay_yuan" if args.rule == "hard" else "fiscal_yuan"
    for x in rows:
        x["eligible"] = x[check] <= money + 0.01
    return case, rows


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        case, rows = calculate(args)
    except (ValueError, ArithmeticError) as exc:
        cli.error(str(exc))
    print(f"V3.16 · {args.rule} · 年度额度 {args.budget:g} 万元")
    print(
        f"净价 {case.price:.2f}，企业成本 {case.cost:g}，社会可变成本 {case.social:g}，有效税额 {case.tax:g} 元/吨"
    )
    print(f"危机时间占比 {case.pi_c:.4%}，未补贴毛利 {case.margin:.2f} 元/吨")
    print(
        f"在当前常态选择与修订条件下，纯按量合同的危机平均有效供给占比上界约为 {free_rate_limit(case):.4%}"
    )
    print("金额单位为万元，费率为元/吨。供给占比以行业名义产能为分母。")
    print(
        "| 制度 | 容量款 | 费率 | 常态保障 | 危机保障 | 危机有效供给 | 年均支出 | 全年支出上界 | 年净福利相对 S0 | 符合额度 |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in rows:
        print(
            f"| {r['policy']} | {r['cap_yuan'] / 1e4:.2f} | {r['subsidy']:.4f} | {r['regular']:.2%} | "
            f"{r['crisis']:.2%} | {r['q_c_t'] / sum(case.caps):.2%} | {r['fiscal_yuan'] / 1e4:.2f} | "
            f"{r['max_outlay_yuan'] / 1e4:.2f} | {r['gain_yuan'] / 1e4:+.2f} | {'是' if r['eligible'] else '否'} |"
        )
    best = max((x for x in rows if x["eligible"]), key=lambda x: x["gain_yuan"])
    print(f"本次列出的合规合同中，{best['policy']} 年净福利最高。仅比较所列四份合同。")
    if args.rule != "hard":
        print("本表按年均支出判定是否符合额度。若全年不得超额，请选 --rule hard。")


if __name__ == "__main__":
    main()
