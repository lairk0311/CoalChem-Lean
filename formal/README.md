# V3.16 数学核验

本目录采用 Lean 4.24.0 与 Mathlib v4.24.0（提交 `f897ebcf72cd16f89ab4577d0c826cd14afaafc7`）。[论文](../paper/V3.16/CoalChem_V316_RKX.pdf)中的推导、[有限状态求解器](../src/simulation/v316.py)和[数值测试](../tests/test_v316.py)分别承担不同的核验任务。

## 运行

安装 elan 后，从仓库根目录执行下列命令。首次下载依赖可能耗时较长。若缓存不可用，Lake 可从源码构建。

```bash
cd formal
lake exe cache get Mathlib.Analysis.Complex.Exponential Mathlib.Data.Real.Basic Mathlib.Tactic.FieldSimp Mathlib.Tactic.Linarith Mathlib.Tactic.NormNum Mathlib.Tactic.Positivity Mathlib.Tactic.Ring
lake build
lake env lean Audit.lean
```

[审计脚本](Audit.lean)检查 47 个列名定理的传递公理依赖，包括本版新增的 16 个。允许的公理是 Lean 的命题外延、经典选择和商类型公理。其余 31 个含以往版本的定理，部分结论只在旧参数或税收实验中适用。

## 与 V3.16 初稿的对应关系

| 论文位置 | Lean 定理 | 所需条件与结论 |
| --- | --- | --- |
| 式（8）至（9） | [Budget](CoalChem/Budget.lean) 中的 `duration_mass` | 由二状态平稳流量平衡推出 $\pi_C=p_c/(p_c+\mu)$，其中 $\mu=365/D$。 |
| 附录 D2、D3 | `duration_rates`、`crisis_carryover`、`duration_constants` | 在给定条件平衡式下推导闭式解及两制度的危机保障率之差。核对参照值 $3/368$、$73/325$ 与旧传递系数 $3/53$。 |
| 式（12）至（16）、附录 D4 | `additional_tonnes`、`budget_split`、`spending_growth` | 共同动员率下的增供恒等式、按扣除管理费后的预算份额配平、正且不减的签约量带来严格递增的预期按量支出。后一个条件在正文对 S2 单独推导。 |
| 附录 D4 | `cash_ceiling`、`equal_budget_difference`、`value_break_even` | 年交付量不超过名义年产能时的现金上界。相同年均财政账户下的筹资成本抵消。增供为正时的替代价值临界条件。 |
| 附录 D3 | [Delivery](CoalChem/Delivery.lean) 中的 `reference_redraw_tail`、`delivery_redraw_bound` | 对最小 15 万吨项目的危机修订概率作指数界，再以七个项目容量加权，覆盖全部非负按量补贴。 |
| 附录 D3 | `delivery_share_bound`、`delivery_below_zero` | 基于条件平衡式，将修订概率差转化为危机保障率差。参照 S2 的年均增供净价值小于 0.0001 元，无法覆盖管理费的筹资成本。 |
| 附录 B、D2 | `delivery_service_cap` | 保持参照的项目、维护、常态选择、修订与动员参数，允许任意危机修订指数，证明纯按量合同的有效供给占比严格低于 92.085%。 |
| 附录 D3 | `carryover_value` | 当两个制度的平均危机修订概率完全相同，按比例分配的维护损害下，净福利差可写成事前保障率差的一次函数。 |

原有 [Stationary](CoalChem/Stationary.lean) 中的 `fee_budget`、`joint_transition_row_sum`、`regular_block_probability` 和 `stationary_projection` 继续用于说明预算分摊、联合转移行和与精确聚合。`conditional_flux` 应用于危机时，退出强度取 $\mu$。S1 和 S12 的修订概率依赖签约组合，不能将无容量款时的常数修订概率直接代入。

### 参照 S2 界限

`delivery_below_zero` 采用以下条件。净价至少为 5496 元/吨，企业应急成本为 3700 元/吨，有效消费税为 1320 元/吨，未签约动员率为 60%，选择强度为 $10^{-6}$，年均容量维护投入上限为 1120 万元。每年 84 个微步，危机进入强度为 $1/30$，平均持续 90 天。净替代价值为 2700 元/吨，财政筹资额外成本率为 20%，S2 年财政账户至少为管理费 20 万元。

证明以实数运算处理 Logit 的右尾。对七项目中任一个，危机修订指数至少为 28，因此即使提高补贴也只能改变小于 $10^{-12}$ 的条件选择概率。该命题对成本上升、不同选择强度或允许危机前签订交付期权的情形不作保证。

### 覆盖范围

定理证明的是列明假定下的代数关系或界限。未形式化核验原始报价、企业成本、全部矩阵的唯一性、浮点舍入、S12 费率根的唯一性、情景搜索的全局最优性或参数的现实识别。[诊断表](../results/v316/diagnostics.csv)逐项核对 24 组四价格全链与两状态投影，其他数值证据见[结果索引](../results/v316/)。

---

# V3.15.1 及更早版本的核验记录

以下保留原参数与原证明对照。这里的危机平均持续一年，主参数为 $p_c=1/6$、$\lambda=100$、$\eta=0.3$。相关常数不应代入 V3.16。

## 对照论文和代码

| 位置 | Lean 文件与定理 | 核验内容 |
| --- | --- | --- |
| 式（3）至（5） | [Policy](CoalChem/Policy.lean) 的 `regular_gap`、`signed_credit_gap`、`capacity_weak_dominance`、`fee_at_full_signature`、`crisis_gap_eq`，以及 [Stationary](CoalChem/Stationary.lean) 的 `fee_budget` | 普惠减税在常态收益差中抵消，签约定向抵减保留增量。若维护费与产能成比例、预算等于维护费总额，则 S1 常态签约弱占优。非空组合按比例分配的实际支付之和等于预算。 |
| 式（6）、（8）至（11）及附录 D1 | [Stationary](CoalChem/Stationary.lean) 的 `jeffreys_row`、`microstep_preserves`、`crisis_mass`、`regular_block_probability`、`stationary_projection` | Jeffreys 平滑后的行归一化，微步摊开保持价格平稳边际，危机占比为 $p_c/(1+p_c)$。常态内部行概率归一且企业策略转移相同时，到目标常态块的总转移概率相同。给定各目标块的这一条件，原链平稳律的投影也是聚合链的平稳律。 |
| 第 3.3 节，式（10）之后 | [Stationary](CoalChem/Stationary.lean) 的 `joint_transition_row_sum` | 在价格转移矩阵行和为 1、项目集合有限且非空时，先更新价格、再等概率抽取项目修订的联合转移矩阵行和为 1。允许修订后保持原策略。各元素非负还要求价格概率非负且修订概率在 0 与 1 之间。 |
| 附录 D2、D3 | [Stationary](CoalChem/Stationary.lean) 的 `fermi_complement`、`fermi_range`、`signing_identity`、`conditional_complement`、`saturation_error`、`conditional_flux`、`conditional_rates` | 在各项目修订概率不依赖当前组合的前提下，从一阶平衡方程推出总体签约率、条件率与饱和误差界。 |
| 附录 D4 | [Policy](CoalChem/Policy.lean) 的 `matching_cut_iff`、`nonnegative_margin_iff`、`nonnegative_gap_iff`、`displayed_thresholds` | 零溢价且 $\eta<1$ 时，普惠降额 $s/(1-\eta)$ 与按量补贴 $s$ 的危机交付激励相同。完整签约收益差的零点还含 $(\tau_i-F_i)/K_i$。示例阈值按展示价 5496.20 计算。 |
| 式（12）至（15）与附录 D 的 S0 税负比较 | [Excise](CoalChem/Excise.lean) 的 `regular_redraw_cap`、`crisis_redraw_cap`、`uniform_relief_bounds`、`baseline_saturation_error`、`positive_cut_lowers_welfare` | 对七项目闭式表达式给出实数界，覆盖连续税额区间。 |

旧版的 `Parameters`、`Payoffs`、`Replicator`、`Equilibria`、`Stability` 五个模块也已编译。其三个定理只涉及连续复制动态的边界平稳点与给定斜率表达式的符号。另有 28 个公开定理涉及有限群体模型及其扩展。其中 `signed_credit_gap` 涉及 [V3.15 的定向税收抵减实验](../results/v315/)，定稿的政策集合仅含 S0、S1、S2、S12。

## 关键结论和条件

以 $x,y$ 表示常态、危机时**抽中项目后**的签约概率，$R,C$ 表示**修订后**按价格状态划分的条件签约概率，$a=(N-1)/\lambda$。先更新价格再抽取项目，平稳的二态价格链满足反向转移与正向相同。相应的一阶平衡式为

$$
R=x+a p_c(C-R),\qquad C=y+a(R-C).
$$

由此有 $C=y-a(y-x)/[1+a(1+p_c)]$。基准下 $C=(6x+101y)/107$，总体签约概率为 $(6x+y)/7$。由于各项系数对项目相同，按产能加权后公式仍成立。该计算对应 [v315_excise.py](../src/simulation/v315_excise.py) 中的 `relief`。容量补偿制度的修订概率依赖签约组合，不能直接套用此闭式。

七家产能以万吨计为 400、120、108、100、100、16、15。设 $\beta=10^{-6}$、$F_i/K_i=1120/859$ 元/吨、$p_c=1/6$、$\lambda=100$、$\eta=0.3$、$\pi_L=0$。修正福利采用净替代价值 $6500-3700-100=2700$ 元/吨，满签维护和维护环境成本合计 1134 万元/年，财政筹资成本系数 0.2。

* **连续税额区间的上界。** 对每个项目，用指数函数在非负自变量处的四阶 Taylor 下界控制常态签约概率。按容量加权的常态修订概率小于 0.117342。即使允许任意危机收益差，只要财政账户非负，S0 在不同税额下的稳态保障率仍小于 24.344%，危机条件保障率小于 95.051%，年度净福利小于 31.958 亿元。这些数字是向外取整的严格上界。
* **基准下 S0 普惠减税的福利影响。** 当企业应急成本为 3700 元/吨且组合净价不低于 5496 元/吨时，任意正降额 $d=1320-t_e$ 对每家危机签约概率的增量至多为 $d/3000$。仅常态税基产生的筹资损失已超过潜在增益，因此 $W_{S0}(1320-d)<W_{S0}(1320)$。该结论要求普惠、全年减税且参考税额固定。高成本或仅限签约企业的优惠需另行评估。
* **饱和误差。** 在基准应急成本、税额和不低于 5496.19 元/吨的净价下，最小项目也满足 $\beta\Delta\Pi_i^C\ge49.80$，把危机修订概率替换为 1 给总体签约概率造成的绝对误差小于 $3.4\times10^{-23}$。这与实际的危机条件保障率低于 100% 相容。

## 适用范围

Lean 证明以明确列出的平稳平衡方程、制度假设和参数为前提。数据来源、论文公式到程序的逐行翻译、512 状态转移矩阵的不可约性与平稳解唯一性、浮点求解器和高成本情景的数值交点均未纳入形式化证明。Python 使用仓库数据复算 S1 比较值和税额交点。现行税法适用性和参数的经验识别也超出这些定理的范围。
