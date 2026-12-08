# 实验结果与复核

## V3.2　两类项目与调用规则

| 表 | 行的含义 | 重点字段与单位 |
|---|---|---|
| [保有成本扫描](v32/tables/cost_dispersion.csv) | 每个成本半幅 $`h`$、每种合同一行 | `terminal_*` 为第 30 年，`long_run_*` 为解析可达极限，`shortage` 为吨/次。$`h=0.05`$ 表示两类成本各偏离均值 5%。 |
| [调用规则对照](v32/tables/dispatch_comparison.csv) | 两种规则 × 四种合同 | `discounted_welfare_yuan` 为 30 年贴现福利（元），`welfare_gain_vs_S0_yuan` 对照同规则的 S0。真实生产成本、毛支出、净融资均单列。 |
| [调用路径](v32/tables/dispatch_paths.csv) | 每种规则和合同各 121 个绘图时点 | `delivery_low/high` 为本组吨/次，`call_low/high` 为单项目吨/次，`retention_low/high` 为组内比例。福利积分使用完整求解网格。 |
| [固定保有率对照](v32/tables/dispatch_snapshot.csv) | 两组保有率均固定在 80% | 对照同一合同下改派订单对资源成本与当期福利的影响。 |
| [整数能力](v32/tables/integer_delivery.csv) | 两组参与数的 25 种组合 | 判断物理供给是否足以满足 40,000 吨需求。 |
| [整数签约激励](v32/tables/integer_incentives.csv) | 4 个实验与调用设定 × 4 种政策 × 25 种组合 | 进入和退出收益以元/项目·年计。不可行变动留空。`no_profitable_switch` 标记单边偏离不能提高收益的纯策略状态。 |
| [数值核验](v32/tables/validation.csv) | 每个政策、核验场景及指标一行 | 最大绝对误差与容差同量纲，包括保有比例、元和吨/次。 |

年度约束的 `*_on_grid` 列为求解输出时点的最大值，`*_upper_bound` 列为连续路径的保守上界。状态分为上界确认可行、采样点确认超限、两次采样之间尚不能判定。`best_among_certified` 只在同一设定、已确认可行的合同中标记贴现福利最高者。演示中 L/H 分别按低/高私人保有成本命名。公式与边界约定见[两类项目模型](../theory/heterogeneity.md)。

[整理前的完整图表与代码](https://github.com/lairk0311/CoalChem-Lean/tree/b10f134278db3a5d03e616566ac63ecf74a76ff6)。需要同时复现早期实验时，运行 `python run_all.py --all-versions`。
