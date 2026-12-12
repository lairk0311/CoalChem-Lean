# V3.16 计算结果

[论文初稿](../../paper/V3.16/CoalChem_V316_RKX.pdf) · [运行入口](../../run_v316.py) · [单情景比较](../../compare_v316.py) · [模型](../../src/simulation/v316.py) · [检验](../../tests/test_v316.py)

## 先看哪些表

- 复核基准四制度，打开 [contracts.csv](contracts.csv)，筛选 `case=reference` 和 `design=equal`。比较共同年均投入与全年不超支时，再筛选 `design=hard`。
- 比较同年价格与成本，打开 [paired.csv](paired.csv)，筛选 `period=2024`、`mode=nearest_grid`。改变 `passthrough` 即可分辨企业成本和社会资源消耗的影响。
- 允许不花完预算时看 [budget_menu.csv](budget_menu.csv) 与 [budget_local.csv](budget_local.csv)。先定供给目标再比较成本时看 [service.csv](service.csv)。合同签订后无法随价格和企业成本调整时看 [frontier.csv](frontier.csv)。
- 解释与 V3.15.1 的差异时看 [bridge.csv](bridge.csv)。S1 与 S0 的年净福利之差由 7047.99 万元变为 98.63 万元，五项参数及分摊规则的贡献按所有 120 个顺序平均。

## 单位与定义

金额列以元计，流量以吨/年计，各类概率和份额为 0 到 1 之间的小数。文中以万元或万吨报告时除以 10000。单价、税额、企业成本、生产环境损害及储备替代价值为元/吨。年均财政账户包括管理费、预留容量款与年均签约交付补贴。有效消费税固定为 1320 元/吨。年净福利使用年度平均安全价值，扣除应急维护、环境损害与额外筹资成本。各制度共同的正常经营价值已略去。

| 字段 | 解释 |
| --- | --- |
| `pi_c` | 危机时间占比 $p_c/(p_c+365/D)$。参照值为 $3/368$。 |
| `regular`、`crisis`、`share` | 常态、危机和长期全部状态的产能加权签约率。 |
| `signed_c_t`、`q_c_t` | 危机条件下的签约产能、有效供给年化流量。后者也计入未签约产能中可以动员的部分。 |
| `expected_t`、`extra_expected_t` | 考虑危机占比后的年均危机有效供给及相对 S0 的增量。单次危机平均交付量另用 `q_c_t × days / 365`。 |
| `cap_yuan`、`capacity_yuan` | 合同容量款和财政计入的容量款。只有按实际支付核算时才扣除无人签约的概率。 |
| `subsidy`、`delivery_yuan`、`episode_subsidy_yuan` | 按量补贴费率、年均交付补贴和一次危机平均交付补贴。费率只对签约者的危机合格交付有效。 |
| `fiscal_yuan`、`max_outlay_yuan` | 年均财政支出与全年所有项目满额履约时的合同支付上界。后者假设整年满额履约，仅作压力测试。 |
| `benefit_yuan` | $\pi_C Q_C(\nu-c_{\mathrm{soc}}-e_{\mathrm{em}})$，已经扣除危机可变社会成本和生产环境损害。 |
| `maintenance_yuan`、`maint_env_yuan` | 达到应急准备标准的实际资源投入和相应的维护环境损害。 |
| `welfare_yuan`、`gain_yuan` | 年净福利与相同外生条件下相对 S0 的年净福利增量。 |

## 29 份数据文件索引

### 基准、参数与机制

| 文件 | 行数 | 内容 |
| --- | ---: | --- |
| [contracts.csv](contracts.csv) | 192 | 6 组环境、8 种合同口径、4 个制度。`old` 复刻上一稿的外生条件与进入分摊假设，`old + fixed300` 对应原合同。`same_admin` 统一为每年 30 万元管理费。`actual` 按非空组合的实际支付配平。 |
| [projects.csv](projects.csv) | 21 | 七个项目在共同动员率、相同加权均值、项目异质三种设置下的签约概率、危机增供和 5% 至 95% 的 Logit 响应宽度。 |
| [diagnostics.csv](diagnostics.csv) | 24 | 完整 512 状态链与 256 状态投影的平稳残差、概率归一、状态聚合和项目边际核对。 |
| [risk_eta.csv](risk_eta.csv) | 404 | 四档进入强度，各自对 0 至 100% 的动员率每隔 1 个百分点求解。 |
| [timing.csv](timing.csv) | 288 | 四档进入强度、四档平均持续期、六档年修订频率、三档同质动员率。 |
| [clocks.csv](clocks.csv) | 768 | 价格与策略修订时钟相互独立、危机收益按平均历时折算，以及两种调整组合。对照模型按离散微步先更新价格再修订。 |
| [thresholds.csv](thresholds.csv) | 13 | S1 对 S0 的动员、风险、价值、筹资、维护与社会成本临界值，以及合同之间的局部成本交点。`below_yuan` 和 `above_yuan` 记录交点两侧的福利差。 |
| [price_cost.csv](price_cost.csv) | 360 | 5 档企业成本与 5 档价格，另保留未取整参照价。按情景配平、事前锁定、固定 300 三种口径。 |
| [price_audit.csv](price_audit.csv) | 18 | 全样本、未重建价格段、2025 年、最近 36 个自然月、缺失值插补、液化气增值税敏感性。 |
| [paired.csv](paired.csv) | 96 | 伊泰化工披露的主营成本与销量比值、同期归档净价及相邻研究档位。社会成本为 $3700+h(c_e-3700)$，其中 `passthrough` 为 $h=0,0.5,1$。 |
| [robustness.csv](robustness.csv) | 220 | 替代价值、筹资、维护、选择强度、项目规模归一化、分摊、修订机会、停供、环境损害、异质动员、企业与社会成本联动、大项目成本偏差。 |
| [margin.csv](margin.csv) | 581 | 所有外生条件除私人交付毛利外不变，逐情景反求费率，观察等年均支出下的两处制度交点。 |
| [crisis_path.csv](crisis_path.csv) | 172 | 从常态条件分布出发，假设危机持续 0 至 42 个修订步，逐步递推。第 0 步是危机前，未对危机发生后的剩余历时加权。 |
| [composition.csv](composition.csv) | 512 | 四制度各 128 个签约组合。`r` 和 `c` 是常态与危机的联合概率质量，二者之和为 `mass`。 |
| [budgets.csv](budgets.csv) | 84 | 七档容量预算倍数，以 1120 万元为基数，加上 30 万元管理费确定共同总额度。 |
| [mix.csv](mix.csv) | 303 | 三档成本、101 个容量份额。份额为 0 和 1 时取各自的纯工具管理费，其余取 S12 管理费。 |
| [bridge.csv](bridge.csv) | 5 | 危机进入强度、动员率、频率、持续期和进入分母变动对 S1 增量的 Shapley 分解。 |
| [calendar.csv](calendar.csv) | 10 | T0 至 T4 的分段稳态。保持每个项目每年 12 次修订机会，比较容量预算按产能扩大和固定 1120 万元。`r0` 和 `r1` 在本表指跨状态保障率。 |

### 全组合与财政约束

| 文件 | 行数 | 内容 |
| --- | ---: | --- |
| [grid.csv.gz](grid.csv.gz) | 38400 | 7 个外生维度的独立组合。对各合同保存危机流量、长期签约率、财政支出等重新计价所需统计量。可用 `pandas.read_csv` 直接读取。 |
| [grid_counts.csv](grid_counts.csv) | 54 | 每种合同口径下三档替代价值和三档筹资率的制度计数。最优与次优之差在 1 元以内列为并列。 |
| [grid_feasibility.csv](grid_feasibility.csv) | 10 | 配平费率超过 300 元/吨的数量、锁定参照费率的超额情景与支出上界。此表 `p_den=0` 表示合计。 |
| [budget_menu.csv](budget_menu.csv) | 112 | 允许节余，按 5%、2%、1% 的容量份额步长与对应费率步长 10、4、2 元搜索。另含精确配平边界。`hard=True` 将可行现金费率区间等分成 100 份，`stride=0` 表示改用相对步长。 |
| [budget_local.csv](budget_local.csv) | 28 | 围绕上述年均上限下各制度的最佳候选点，以 0.05 个百分点及 0.1 元/吨补充搜索，保留原有候选。 |
| [service.csv](service.csv) | 160 | 给定危机有效供给目标 85%、90%、95%、97%，寻找低支出合同。暂不施加 1150 万元额度，容量款范围 0 至 2400 万元，费率 0 至 300 元/吨。细网格取 `cap_step=100000`，最小支出行取 `policy=best`。未找到达标合同的列留空。 |

六种全组合口径包括 `equal`（年均总额配平）、`limit300`（配平报价最高 300 元/吨）、`locked`（原样使用参照合约）和 `fixed100/200/300`（固定按量费率，S12 保留完整的 1120 万元容量款）。`locked` 和固定费率表允许实际支出超过参照额度，用于揭示合同风险。按给定预算选合同应看 `budget_menu.csv` 或 `frontier.csv`。

完整设计包含 $6\times4\times4\times5\times5\times4\times4=38400$ 个基础情景，再按 9 组福利参数评价，共 345600 组。不同政策口径重复使用同一组情景。网格计数取决于端点、档距和取值，不能作为现实概率。

### 事前合同与最大遗憾

| 文件 | 行数 | 内容 |
| --- | ---: | --- |
| [locked_menu.csv](locked_menu.csv) | 12 | 不同合同网格密度下，对 25 个价格成本组合均须满足年均上限的各制度最小最大遗憾合同。 |
| [locked_regret.csv](locked_regret.csv) | 300 | 每份入选合同在各价格成本组合下的支出、当期最优可行合同及福利损失。 |
| [margin_menu.csv](margin_menu.csv) | 12 | 固定同一组 4778 份可行合同，分别按 25 组原配对、每 5 元、每 1 元毛利网格选择合同。 |
| [margin_regret.csv](margin_regret.csv) | 2501 | 在负 1020 至 1480 元/吨的整数毛利点上复核所选合同。`best_gain_yuan` 是同一可行集中当期最高的净福利增量。 |
| [frontier.csv](frontier.csv) | 4 | 比较最大化最差增量（`maximin`）与最小化最大遗憾（`minimax_regret`）。从 4778 份可行合同扩展到 4878 份时，加入高毛利端配平、再经全区间逐点核验的 100 份边界合同。 |

这些比较均基于给定候选集。条件收入和福利随模型参数变化。逐情景知道成本再定价、事先锁定一份合同、保证任何一年不超支是三个不同的约束。程序不声称已证明所有连续费率与所有可能风险分布上的全局最优。

## 复算与来源

```bash
python run_v316.py
python run_v316.py --grid --workers 3
python run_v316.py --menu --workers 3
python run_v316.py --all --workers 3 --output work/check316
```

第一条生成 18 份常用表。`--grid` 追加三份全组合结果，`--menu` 追加八份合同和供给目标结果。完整复算较慢，推荐把 BLAS 每进程线程数设为 1。Linux 和 macOS 可在命令前加 `OPENBLAS_NUM_THREADS=1`，PowerShell 可先运行 `$env:OPENBLAS_NUM_THREADS="1"`。

- [项目清单和建设日历](../../src/model/v3131_projects.py)与[原归档价格](../../experiments/v3141/basket_price_v2.csv)保持原状。
- [伊泰 B 股临 2026-009，第 8 至 10 页](https://static.cninfo.com.cn/finalpage/2026-01-27/1224950435.PDF#page=8)给出伊泰化工的销量与主营业务成本。该口径含副产品，不能据此测得应急边际成本。
- [新华财经，2023 年 3 月 25 日](https://www.cnfin.com/dz-lb/detail/20230325/3830090_1.html)列出行业名义和有效产能利用率。这些利用率与危机未签约动员率分开处理。
- [IEA 储备义务](https://www.iea.org/about/oil-security-and-emergency-response)和[2022 年联合释放安排](https://www.iea.org/news/iea-confirms-member-country-contributions-to-second-collective-action-to-release-oil-stocks-in-response-to-russias-invasion-of-ukraine)提供规划时间尺度。本文没有用这两项资料估计中断到达率或持续期。
