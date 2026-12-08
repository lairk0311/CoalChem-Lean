# 实验结果与复核

## V3.3　产线投产、签约和退出

| 文件 | 单位、比较方法及用途 |
|---|---|
| [五组实验设置](v33/tables/designs.csv) | 各组的价格生成方式、连续 30 年的时间窗口、96 个种子、参照年支付及企业预期更新速度。 |
| [模拟汇总](v33/tables/policy_summary.csv) | 每个情景、政策一行。期末存续与签约为条数，项目年是各年存续或签约条数的加总。每次条件供给为吨/次，累计实际供给只加总抽中调用的年份。 |
| [政策成对差异](v33/tables/paired_effects.csv) | 同一情景、种子下两种政策相减，再对整条路径的差异取均值与 95% t 区间。收录三种支持合同分别相对 S0，以及 S1 相对 S2。 |
| [按种子复核](v33/tables/paired_replications.csv) | 每个种子、情景、政策一行。保留实际累计交付、存续、合同数量与增量来源，用于重算成对均值。 |
| [逐年存量与流量](v33/tables/mean_paths.csv) | 每行是特定政策和年次在 96 次重复中的均值。非整数条数是均值。`called` 为当年有事件的重复比例。 |
| [闭式流量对照](v33/tables/flow_benchmark.csv) | 固定价格和充足订单下，比较 256 次模拟与精确保有、签约和解约期望。 |
| [HJB 特例核验](v33/tables/hjb_checks.csv) | 固定价格和竞争者，比较连续时间复核模型的数值解与闭式价值，表内给出方程残差。 |
| [历史价格回放](v33/historical_replay/policy_summary.csv) · [成对差异](v33/historical_replay/paired_effects.csv) | 大庆原油与东胜原煤 2011–2025 年完整均价，共一条已实现的联合价格路径。这里的重复仅改变行为及调用，全年均价事后代表当期决策环境。 |
| [上一年已知价格回放](v33/historical_replay/lagged_information/policy_summary.csv) · [成对差异](v33/historical_replay/lagged_information/paired_effects.csv) | 2011 年初采用油煤参照价，此后用上一完整年度均价作决策。实际收支均按当年价格结算。历史回放区间均衡量给定同一条历史价格路径的行为与调用抽样误差。 |

`active` 包括所有仍存续的 M 和 N。`normal` 是 N 的数量。`idle` 是两类存续线中当期普通生产暂停的数量。`new_contracts` 对应 N 转 M，`contract_drops` 对应 M 转 N。`new_exits` 统计所有永久退出，`contract_exits` 专指从 M 永久退出。`conditional_supply_t` 是给定本年发生事件所能交付的吨数，`realized_supply_t` 是本年模拟调用后实际交付的吨数。毛支出按年均率或按实际模拟调用发生额分别归集，`pv_emergency_welfare_yuan` 是按年末贴现的应急账，不含普通生产的社会盈余。[V3.3 数学定义](../theory/stock_flow.md)

[整理前的完整图表与代码](https://github.com/lairk0311/CoalChem-Lean/tree/3f14cbb6db81ebf1cea945ffc6f64b37cab0141e)。需要同时复现早期实验时，运行 `python run_all.py --all-versions`。
