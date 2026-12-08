# V3.1 结果与复核

所有政策均从同一初值出发。主实验以参照状态下相同预期支付给机制定价，原费率对照沿用 V3.0 设定。S1 的容量费率为 $`a_{\mathrm{S1}}=15{,}000`$ 元/（吨/日）/年，S2 的增供补贴为 $`s_{\mathrm{S2}}=2{,}000`$ 元/吨，S12 全额叠加两项费率。金额列的单位为人民币元。图表和数据由 `python run_all.py` 生成。

| 文件 | 用途 |
|---|---|
| [匹配费率汇总](tables/policy_summary.csv) | 同时列示评价期终点、可达长期均衡、年度福利、毛支出、净融资、约束和 30 年贴现福利 |
| [原费率汇总](tables/policy_summary_original_rates.csv) | 用相同求解方法复核 V3.0 的四种制度 |
| [合同定价与收支平衡](tables/contract_design.csv) | 参照销售贡献、净保有成本、能力和产量两种收支平衡价格，以及不计融资效应的资源门槛 |
| [固定合同的敏感性](tables/fixed_rate_scenarios.csv) | 在同一套匹配费率下，分别将实际年度调用概率减半、将单次缺口放大 50%，各自对照本情景的 S0 |
| [均衡及稳定性](tables/equilibrium_summary.csv) | 驻点、驻点区间、单侧稳定性 |
| [长期福利分账](tables/welfare_summary.csv) | 短缺损失避免额、真实成本、环境损害、毛税收、被替代税收、财政净需求和行政成本 |
| [参数](tables/parameter_summary.csv) | 物理、合同、融资与福利估值参数及单位 |
| [容量费扫描](tables/capacity_sensitivity.csv) · [增供补贴扫描](tables/output_subsidy_sensitivity.csv) | 单独调节一种费率后的可达保有率与供给量 |

`terminal_retention_share` 为第 30 年的数值解，`long_run_retention_share` 为从给定初值可达的解析极限。`preferred_among_feasible` 在同一设计、同一情景的可行政策中比较整条路径的贴现福利。年度毛专项预算为 1 亿元，演示采用无环境损害金额上限的设定。`first_*_breach_year_on_output_grid` 是输出时间网格上首次超限的年份。

在缺口放大到 6 万吨的演示中，三种支持政策都达到全面保有，单次最大可交付 57,800 吨，仍有 2,200 吨缺口。在调用概率由 0.12 减半到 0.06 的独立情景中，三种合同沿用原定费率，默认初值下的长期保有率均趋于零。这两项计算用于检验支付方式对调用环境的依赖。

[图 1　合同阈值与轨迹](figures/contract_dynamics.svg) · [图 2　福利比较](figures/policy_welfare.svg)

[整理前的完整图表与代码](https://github.com/lairk0311/CoalChem-Lean/tree/80dafeef7b2cf39e8efbde7bed4de52edefc0420)。
