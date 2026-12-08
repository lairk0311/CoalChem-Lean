# V3.5 论文图册 · 企业自主调产与应急柴油交付

正文五幅图依次给出公开证据、常规运行机制、增供来源、两种合同的独立路径比较和项目贡献。附图检验自发响应时滞。每幅图附同名 600 dpi PNG 和嵌入字形的 SVG。图 1 使用公开记录，图 2 至附图 A1 使用模拟数据。[模型和假设](../theory/v35_load_game.md)

<a id="fig01"></a>

## 图 1　四家煤制油项目的年度产能利用率

![四个项目在2020、2021、2022年的年度产能利用率](v35/figures/fig01_observed_utilization.svg)

数据取自同一份披露。100% 虚线对应公称年产能；超出该线表示年产量高于公称年产能。潞安一期从 40% 回升到约 100%，伊泰 16 万吨示范线有年份超过 125%。年度产量包含检修、停车和超设计运行的影响，无法单独识别当次可调出多少柴油。其余三厂的运行记录另列于证据表。[矢量图](v35/figures/fig01_observed_utilization.svg) · [PNG](v35/figures/fig01_observed_utilization.png) · [证据表](../experiments/v35/load_evidence.csv) · [上交所披露，第141–142页](https://static.sse.com.cn/stock/disclosure/announcement/c/202307/001430_20230731_T498.pdf#page=141)

<a id="fig02"></a>

## 图 2　油煤价格对应的毛利与七厂正常负荷

![同一模拟路径上单位销售毛利和产能加权正常负荷，附各年四分位带](v35/figures/fig02_market_load.svg)

实线取预先排序的第一条路径，阴影分别表示 24 条模拟路径各年的第 25 至第 75 百分位。上图的销售毛利还须扣除与负荷有关的凸性运行成本及调产成本。下图按项目公称产能加权；第 12 年七家暂时停车，第 13 年恢复到约 63%。这是单条模拟路径上的调产决策，未以企业退出或项目投产解释。[矢量图](v35/figures/fig02_market_load.svg) · [PNG](v35/figures/fig02_market_load.png) · [逐厂年度数据](v35/tables/load_paths.csv)

<a id="fig03"></a>

## 图 3　同一缺口中的市场自发增供、保有与补贴贡献

![四种政策在7天和30天、3千和2万吨情景下分解应急缺口](v35/figures/fig03_diesel_accounting.svg)

各色依次为纯商业交付、S0 中零补贴保有的额外订单、本制度相对 S0 的净增量，以及最终短缺。四项之和等于该情景的新增缺口。30 天、2 万吨时，S2 的合同追加约 2,866 吨，其中约 371 吨在零补贴下也会发生；补贴净增约 2,495 吨。基准 7 天情景的自发量为零，由额外响应时滞设定产生，见附图 A1。[矢量图](v35/figures/fig03_diesel_accounting.svg) · [PNG](v35/figures/fig03_diesel_accounting.png) · [设计情景数据](v35/tables/policy_summary.csv)

<a id="fig04"></a>

## 图 4　按量支付相对按能力支付的样本外差异

![四种情景下S2减S1的核证能力差和调用时交付差，含配对区间](v35/figures/fig04_paired_contracts.svg)

正值表示 S2 较大。点为 48 条独立留出价格路径的配对均值；横线为先取每条路径 15 年的平均差、再按路径计算的 95% t 区间。区间只刻画给定模型和费率下的模拟误差。7 天、3,000 吨时按量合同多交约 83 吨；30 天、2 万吨时多交约 34 吨。当前政策的费率各自在设计样本上匹配预算，留出样本沿用原费率。核证能力是该情景商业订单出清后可追加的吨数除以窗口天数。[矢量图](v35/figures/fig04_paired_contracts.svg) · [PNG](v35/figures/fig04_paired_contracts.png) · [独立路径差异和区间](v35/tables/holdout_paired_effects.csv) · [各政策支出](v35/tables/holdout.csv)

<a id="fig05"></a>

## 图 5　谁贡献了额外的柴油，最大厂不可用会怎样？

![左图为S2相对S0的逐厂增量，右图为宁煤可用与不可用的行业交付](v35/figures/fig05_project_outage.svg)

30 天、2 万吨情景中，宁煤约占 S2 补贴净增供的一半。若宁煤当次无法生产且其他企业仍可接单，S2 全行业总增供减少约 382 吨。左图的企业贡献和右图的系统损失分别回答两个问题。故障比较固定事前签约和新增缺口，另有约 15.69 万吨常规柴油减产。两家伊泰项目的合格柴油系数暂取零，反映缺少成品柴油资格依据。[矢量图](v35/figures/fig05_project_outage.svg) · [PNG](v35/figures/fig05_project_outage.png) · [逐厂分解](v35/tables/project_summary.csv) · [停机压力测试](v35/tables/sensitivity.csv)

<a id="figA1"></a>

## 附图 A1　自发响应提速后，原合同还有多少额外作用？

![同为7天和3千吨缺口，市场响应加快对自发交付、补贴额外量和支出的影响](v35/figures/figA1_response_lag.svg)

只改变市场相对合同的额外等待时间，统一使用原 S2 费率。自发增供变多后，可付费的剩余数量随之下降。图中支出为年均预期财政支出，交付量为调用发生时的吨数。这个比较同时报告数量和支出，避免把固定费率解释成两个情景都花满预算。[矢量图](v35/figures/figA1_response_lag.svg) · [PNG](v35/figures/figA1_response_lag.png) · [四种情景的时滞对照](v35/tables/response_lag.csv)

## 其他复核表

[逐年签约、核证和收支](v35/tables/trajectories.csv) · [24 条设计路径配对差异](v35/tables/paired_effects.csv) · [固定费率下参考负荷、初始合同和停机的敏感性](v35/tables/sensitivity.csv) · [上一版的规模与工程约束实验](https://github.com/lairk0311/CoalChem-Lean/tree/v3.4/results/v34)
