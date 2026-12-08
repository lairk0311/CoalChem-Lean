# V3.6 论文图册

实验追踪 2027–2041 年。S0 为无补贴，S1 按核证容量付费，S2 按合同实际交付付费，S12 组合支付。除特别说明，统计量均取自 2,048 条独立验证路径。四种制度共用每条路径上的油煤价格、调用和策略修订抽数。每幅图以同名 SVG 和 600 dpi PNG 导出。前者适合矢量排版，后者可直接用于 Word。细线、四边刻度以及在经济边界旁标出对应决策区的做法，参考了 Gong（2023）原文图 1–8。[绘图风格参考论文](https://doi.org/10.1057/s41599-023-01622-0)

## 图 01　长期模拟面对怎样的油煤价格？

![长期模拟面对怎样的油煤价格？](v36/figures/fig01_price_paths.svg)

两幅图分别显示每个自然年的日均油价和煤价，单位为美元/桶和元/吨。实线是路径均值，色带是模拟路径第 10 至 90 百分位，虚线是事先指定的验证路径 0。所有主实验结果都在完整验证价格面板上逐路径求出。点估计源于 796 对相邻周报价；一年预测中随机游走误差更小，长期实验用平稳过程检验价格反复波动时企业能否存续。色带衡量同一价格制度下结果的离散程度。

[矢量 SVG](v36/figures/fig01_price_paths.svg) · [600 dpi PNG](v36/figures/fig01_price_paths.png) · [prices.csv](v36/tables/prices.csv) · [price_bands.csv](v36/tables/price_bands.csv)

## 图 02　进入、第一次生产与退出如何改变全行业产能？

![进入、第一次生产与退出如何改变全行业产能？](v36/figures/fig02_stock_flows.svg)

左图统计仍有经营选择权的项目公称产能，包含暂时停车的产线。四条政策路径均值几乎重合。右图将无补贴时的年度进入、候选线首次正负荷生产、在营期间经济关闭和到龄退役分开。工程竣工 → 保留经营 → 正负荷生产可以跨年；伊犁、榆林、哈密分别在 2028、2030、2031 年获得经营选择。基准样本中没有竣工即放弃经营的项目，成本压力情景见图 8。

[矢量 SVG](v36/figures/fig02_stock_flows.svg) · [600 dpi PNG](v36/figures/fig02_stock_flows.png) · [annual.csv](v36/tables/annual.csv) · [candidates.csv](v36/tables/candidates.csv)

## 图 03　同一条价格路径上，每家厂经历了哪些状态？

![同一条价格路径上，每家厂经历了哪些状态？](v36/figures/fig03_project_history.svg)

比较 S0 与 S12 的验证路径 0。横轴每格为一个完整自然年，横线以下为三条在建线。颜色区分建设中、普通经营、签约保有、普通经营下暂时停车、经济关闭和到龄退役。签约格可含零常规负荷，原表另列当年负荷。成对比较两侧同一项目年可定位签约策略的变化，市场和合同交付吨数在原表分列。单路径用来追踪转换，发生概率见逐项目表。

[矢量 SVG](v36/figures/fig03_project_history.svg) · [600 dpi PNG](v36/figures/fig03_project_history.png) · [trace.csv](v36/tables/trace.csv) · [projects.csv](v36/tables/projects.csv)

## 图 04　企业在什么经营环境下愿意留下，又何时更愿意签约？

![企业在什么经营环境下愿意留下，又何时更愿意签约？](v36/figures/fig04_decision_boundaries.svg)

以兖矿未来能源 2027 年的年度评审为截面，期初各厂普通经营，修订抽数固定为 0.5。横轴为全行业预期单位经营边际，扫描时事件日预期边际设为同一值。左图以评估网格上的保留价值减净残值绘出零等值线，停车保留费为运行固定费的一半。高成本、低经营边际一侧选择退出。四种制度的边界接近，价格箱离散化会形成折点。预期边际 −600 元/吨时，局部二分得到的年运行固定费临界区间是 S0 的 1,275.00–1,275.23、S2 的 1,280.16–1,280.39 元/单位年产能。右图固定基准运行费 120 元，在有资格的区间画出签约减普通经营的收益差。收益差为零且两种策略均达到清算价值时，选择签约的概率为一半。

[矢量 SVG](v36/figures/fig04_decision_boundaries.svg) · [600 dpi PNG](v36/figures/fig04_decision_boundaries.png) · [phase.csv](v36/tables/phase.csv) · [cost_boundaries.csv](v36/tables/cost_boundaries.csv)

## 图 05　延长经营和多交柴油能否用同一个指标衡量？

![延长经营和多交柴油能否用同一个指标衡量？](v36/figures/fig05_paired_effects.svg)

每个点是在同一路径上先减去 S0，再对整条 15 年路径取平均。左图每 1 单位相当于一条 1 万吨/年产线多存续一年；右图每 1 单位为增供柴油 1 千吨。区间为独立路径上配对均值的 95% 蒙特卡洛区间，只反映模拟抽样误差。S2 相对 S0 新增约 1.00 个（万吨/年）×年，额外存续给实际应急供油的贡献平均仅 0.76 吨，区间跨零。

[矢量 SVG](v36/figures/fig05_paired_effects.svg) · [600 dpi PNG](v36/figures/fig05_paired_effects.png) · [effects.csv](v36/tables/effects.csv) · [projects.csv](v36/tables/projects.csv)

## 图 06　年度签约怎样逐渐累积成应急供给？

![年度签约怎样逐渐累积成应急供给？](v36/figures/fig06_contract_dynamics.svg)

左图中每年各厂依据竞争对手的报价修订 M/N，并同时受到当年资格约束。数值是签约家数的跨路径均值。右图逐年累加实际调用时超过 S0 的交付量，未调用年该路径新增为零。S1 和 S12 的实物效果相近；按实际调用结算的 15 年累计配对差额，S1 比 S12 多约 115 吨（95% 蒙特卡洛区间 49 至 181 吨）。该排序条件于本版的费率、资格和价格过程。

[矢量 SVG](v36/figures/fig06_contract_dynamics.svg) · [600 dpi PNG](v36/figures/fig06_contract_dynamics.png) · [annual.csv](v36/tables/annual.csv) · [effects.csv](v36/tables/effects.csv)

## 图 07　换一组进场时间、价格持续性或工程条件，结论怎样变化？

![换一组进场时间、价格持续性或工程条件，结论怎样变化？](v36/figures/fig07_sensitivity.svg)

各行在自身情景内与 S0 按路径配对，费率固定为主情景的训练结果。压力包括全部候选延后两年、候选均无合格柴油、油煤价格回归速度减半、常规经营预期参考上一年实绩，以及宁煤在调用当天意外不可用。此故障压力保留年初核证和容量费，影响该次交付。技术寿命由 30 年改为 25 年或 35 年时，S0 全期平均经济关闭数分别为 1.14 和 0。误差线是配对均值的 95% 蒙特卡洛区间。各情景财政支出随采购数量变化，原表同时报告各制度的绝对交付量。

[矢量 SVG](v36/figures/fig07_sensitivity.svg) · [600 dpi PNG](v36/figures/fig07_sensitivity.png) · [effects.csv](v36/tables/effects.csv) · [levels.csv](v36/tables/levels.csv) · [rates.csv](v36/tables/rates.csv)

## 图 08　什么条件下会出现建成却不愿经营的项目？

![什么条件下会出现建成却不愿经营的项目？](v36/figures/fig08_entry_exit_costs.svg)

在同一批 S0 价格和调用路径上，将运行固定费按横轴档位提高，冷停保留费取运行费用的一半。标记为实际模拟值，线段连接测试点。每单位年产能的年运行费由 1,200 元增到 1,400 元，样本平均经济关闭由 3.60 增到 8.54 家，竣工放弃经营从零增到 0.28 家。运行费 1,800 元、停车费 900 元时，三条已竣工候选线平均 1.90 家选择进入、1.10 家放弃经营。较高费用档位用于压力测试。

[矢量 SVG](v36/figures/fig08_entry_exit_costs.svg) · [600 dpi PNG](v36/figures/fig08_entry_exit_costs.png) · [冻结费率复核](v36/tables/audit_locked.csv)

## 图 09　期初签约厂数会改变后续演化吗？

![三种期初签约状态的年度演化](v36/figures/fig09_initial_declarations.svg)

每个面板固定一个政府采购制度。三条曲线分别从七家存量线中 0 家、宁煤和未来能源两家、或全部五家具备潜在柴油资格的项目已作出签约声明开始。第一次年度评审重新核证交付余量与签约条件。每条曲线是先在每条模拟路径上计算签约厂数占存续厂数的比例，再对路径取均值。各初值组合共用油煤价格和修订抽数。工程投产、等待和退出按主模型继续发生。2026 是首轮评审前的期初状态，2027–2041 是实际模拟年。三条初值曲线从 2027 年第一次评审后即重合。2041 年的签约占比为 S0 约 1.00%、S1 约 16.11%、S2 约 10.96%、S12 约 13.56%。重合是这组市场路径、资格复核和年度规则的结果。

[矢量 SVG](v36/figures/fig09_initial_declarations.svg) · [600 dpi PNG](v36/figures/fig09_initial_declarations.png) · [逐年数据](v36/tables/evolution_starts.csv)

## 图 10　已有多少厂签约时会净签入或净签出？

![固定经营环境下的条件签约漂移](v36/figures/fig10_conditional_contract_drift.svg)

固定首年预期单位经营边际 −100 元/吨、政府合同和七家存量项目，枚举五家潜在合格厂的 32 种初始签约声明。横轴为期初声明签约的厂数，纵轴为评审后签约占比减期初占比的期望，以百分点计。小点为单个项目组合，竖线为同一厂数组合的最小至最大漂移，空心标记和虚线为这些组合的平均。零线以上表示在该条件下倾向净签入。期初四家声明签约时，S1 的平均漂移为 +2.45 个百分点，S2 为 −4.59，S12 为 −2.60。同样是期初两家签约，S2 下因厂身份不同，漂移最大相差约 2.34 个百分点。该图是一次年度评审的方向诊断。长期路径仍随价格、资格、进入及退出变化。

[矢量 SVG](v36/figures/fig10_conditional_contract_drift.svg) · [600 dpi PNG](v36/figures/fig10_conditional_contract_drift.png) · [初始组合与净变化](v36/tables/evolution_drift.csv) · [与宋文的横纵轴对照](../theory/v36_figure_comparison.md)

## 图 11　同一预算下，参数改变会让政策排序翻转吗？

![等预算参数复核中的政策效果](v36/figures/fig11_parameter_audit.svg)

每行分别在训练路径上校准年均预期支出 800 万元，并在独立验证路径上计算全期增供。左图以该情景的 S0 为对照，右图直接比较 S2 或 S12 相对 S1 在同一路径上的交付差额。区间为配对均值的 95% 蒙特卡洛区间。经营边际统一减少 952 元/吨时，S12 比 S1 多交约 514 吨，且两种制度留下的项目相同。952 元是以宁煤名义柴油税量级为参照的统一经营压力。

[矢量 SVG](v36/figures/fig11_parameter_audit.svg) · [600 dpi PNG](v36/figures/fig11_parameter_audit.png) · [配对结果](v36/tables/audit_matched.csv) · [参数说明](../theory/v36_parameter_review.md)

## 图 A1　年内多次亏损为何仍可能全年盈利？

![年内多次亏损为何仍可能全年盈利？](v36/figures/figA1_daily_settlement.svg)

验证路径 0、2027 年、S0、兖矿未来能源。常规负荷年初锁定为满负荷，固定费均摊到 365 天，1 月 1 日计入调负荷成本；应急收入和财政款另计。72 天的常规经营净现金为负，年内累计现金最大回撤约 9,286 万元，年终普通经营净现金约 12.71 亿元。将每天的账相加与模拟器年账核对，差额不足一分钱。这是模拟经营账。

[矢量 SVG](v36/figures/figA1_daily_settlement.svg) · [600 dpi PNG](v36/figures/figA1_daily_settlement.png) · [daily_ledger.csv](v36/tables/daily_ledger.csv) · [daily_ledger_summary.csv](v36/tables/daily_ledger_summary.csv)
