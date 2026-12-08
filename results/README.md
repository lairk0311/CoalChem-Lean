# 实验结果与复核

## V3.4　项目规模、柴油交付与预算

| 文件 | 用法 |
|---|---|
| [政策总表](v34/tables/policy_summary.csv) | 每个规模/交付情景、费率规则、窗口、缺口、可用状态及政策一行。以正常设备下的年均预期支出匹配预算。可将同情景的 S0 与三种支持合同直接对照。 |
| [路径汇总](v34/tables/path_summary.csv) · [配对差异](v34/tables/paired_effects.csv) | 每个种子代表 15 年联合价格路径。每个费率下精确积分签约概率。各路径的政策指标相减后计算均值及点对点 95% t 区间。区间条件于已拟合费率。 |
| [逐厂结果](v34/tables/project_summary.csv) | 项目编号与[输入表](../experiments/v34/projects.csv)对应，可核算期内平均签约概率、核验日能力与单次交付量，并追踪原订单重新分配后的去向。 |
| [油煤价格与调用年份](v34/tables/price_paths.csv) | 校准组 24 条 15 年模拟价格路径、应急产品单位营业贡献、实际抽中的 52 个调用年份。`realized_*` 按这些调用年份结算，仍对所有签约名单取概率均值。 |
| [参数敏感性](v34/tables/sensitivity.csv) | 实验一采用 400 万元和 1,200 万元两档年预期预算。实验二在 30 天、2 万吨下另设高负荷慢响应情景，以及给两个伊泰项目分别赋予 10% 和 56.57% 柴油折算的假想资格情景。后者未计潜在改造与取得资格的额外投资。 |
| [独立样本](v34/tables/holdout.csv) | 另取 96 条、各 15 年的独立价格路径，调用共 165 个年份。各企业仍会按价格修订合同，采用在校准组估得的固定费率。报告相对目标预算的偏离。 |

`certified_tpd` 是签约时可核验的柴油增供吨/日。`conditional_delivery_t`、`conditional_shortage_t` 是发生一次事件时平均交付、平均短缺的吨数。`full_delivery_probability` 是发生事件条件下足额交付的概率。`mean_shortage_when_short_t` 只在未足额交付时统计平均短缺。`all_signed_physical_max_t` 是可交付的物理上限，允许超过需求。`contracted_nameplate_tpy` 是签约项目公称年产能之和。签约公称产能、柴油吨/日和窗口内柴油吨/次分别度量三件事。`normal_expected_spend_yuan` 是完好情况下的年预期专项支付。`expected_spend_yuan` 在故障压力测试中按当次可交付量重新计算付费。金额以人民币元计。[方法](../theory/v34_capacity_game.md)

[整理前的完整图表与代码](https://github.com/lairk0311/CoalChem-Lean/tree/ba778164862bb0fa59332bd0b53ab65a85a5b5bf)。需要同时复现早期实验时，运行 `python run_all.py --all-versions`。
