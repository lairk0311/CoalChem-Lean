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

## V3.1 结果与复核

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
