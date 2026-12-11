# V3.8　成品油采购、产线存续与实际交付

七家在产项目、四个在建或已核准项目和三项储备按投产日分批进入。图 1、2 给出共同价格和装置规模，图 3–8 追踪产线经营和成品油交付，图 9–11 说明政府决策、财政支出和保供可靠性。金额均为人民币。条件交付量按封锁发生计，30 天、90 天的全国缺口分别为 335.49、1,006.48 万吨。

![十一幅论文图总览](figures/economy_preview.png)

## 图 1　价格环境

![价格环境](figures/fig01_prices.svg)

线为各年验证路径的平均年度日均价，阴影为路径分布第 10 至 90 百分位。五种制度共享价格，比较同一条路径时只更换政策。[600 dpi PNG](figures/fig01_prices.png) · [矢量 SVG](figures/fig01_prices.svg) · [数据](./prices.csv)

## 图 2　建设路线图

![建设路线图](figures/fig02_commissioning.svg)

左图按完成投产的年份统计新增规模，右图列出年末累计装置。储备日期按基准路线图兑现，7 月之后投产的项目要到下一年才参加对应的 7 月封锁。[600 dpi PNG](figures/fig02_commissioning.png) · [矢量 SVG](figures/fig02_commissioning.svg) · [数据](./annual.csv)

## 图 3　运行、待机和退出

![运行、待机和退出](figures/fig03_operations.svg)

在 90 天采购任务下比较无补贴与动态选约。每根柱子汇总验证路径中当年运行、暂时停产和累计永久退出项目的名义产能，再取路径均值。暂时停产的装置以后可以复产。[600 dpi PNG](figures/fig03_operations.png) · [矢量 SVG](figures/fig03_operations.svg) · [数据](./annual.csv)

## 图 4　哪些项目因政策多存续

![哪些项目因政策多存续](figures/fig04_kept_projects.svg)

基准验证中各政策下均未观察到永久退出，因此 14 个项目的政策保留年数全部为零。每格以同一油煤价格路径上的 S0 为对照。逐年统计该合同下项目仍在、S0 下已经退出的路径占比，再将 15 年的占比相加。数值 0.10 对应每条验证路径平均多存续 0.10 个项目年。反过来提前退出的路径在项目表的 `lost_share` 中单列。[600 dpi PNG](figures/fig04_kept_projects.png) · [矢量 SVG](figures/fig04_kept_projects.svg) · [数据](./projects.csv)

## 图 5　每次封锁的成品油总供给

![每次封锁的成品油总供给](figures/fig05_supply.svg)

从当年 7 月起分别清算 30、90 天。曲线包含日常生产、市场自发增供和合同增供，按发生一次封锁取验证路径均值。相互接近的制度在同一纵轴上可能重合，图 7 单独放大与 S0 的差额。[600 dpi PNG](figures/fig05_supply.png) · [矢量 SVG](figures/fig05_supply.svg) · [数据](./annual.csv)

## 图 6　常规经营与危机增供

![常规经营与危机增供](figures/fig06_supply_channels.svg)

灰色表示普通经营在窗口内交付的成品油，浅绿与深绿分别为市场自发增供与合同增供。条形图右端标出两类危机增供的合计万吨数。各制度的常规经营量也会受启停和存续决定影响。[600 dpi PNG](figures/fig06_supply_channels.png) · [矢量 SVG](figures/fig06_supply_channels.svg) · [数据](./summary.csv)

## 图 7　政策多买到的成品油

![政策多买到的成品油](figures/fig07_paired_gain.svg)

将同年同一价格路径的 S0 总交付从政策总交付中扣除，再按独立路径估计 15 年各窗口的平均增供。水平线为配对的 95% 蒙特卡洛区间，仅反映抽样误差。[600 dpi PNG](figures/fig07_paired_gain.png) · [矢量 SVG](figures/fig07_paired_gain.svg) · [数据](./summary.csv)

## 图 8　政策增供来自哪家厂

![政策增供来自哪家厂](figures/fig08_project_gains.svg)

每格是一个项目在某合同下相对同路径 S0 多交付的吨数，按验证路径及 15 个年度平均，以千吨／次封锁表示。按列加总可复核图 7，负值表示该项目交付减少。[600 dpi PNG](figures/fig08_project_gains.png) · [矢量 SVG](figures/fig08_project_gains.svg) · [数据](./projects.csv)

## 图 9　政府逐年选择合同

![政府逐年选择合同](figures/fig09_policy_choice.svg)

动态规则在每年年初选择合同，各色条分别表示有多少验证路径选中 S0、S1、S2 或 S12。每根柱子对应一个日历年，两个窗口分别训练和评估。[600 dpi PNG](figures/fig09_policy_choice.png) · [矢量 SVG](figures/fig09_policy_choice.svg) · [数据](./choices.csv)

## 图 10　政府预期采购支出

![政府预期采购支出](figures/fig10_spending.svg)

画出各年期望采购毛支出，含容量费和按规划调用概率加权的按量支付。灰色水平线标出年均预算 800 万元。预算按跨年期望约束，危机年的结算额可高于这个数。[600 dpi PNG](figures/fig10_spending.png) · [矢量 SVG](figures/fig10_spending.svg) · [数据](./annual.csv)

## 图 11　不利价格路径下的保供

![不利价格路径下的保供](figures/fig11_coverage.svg)

上排统计总交付能补足全国成品油缺口一半的验证路径比例，下排列出覆盖率分布的第 10 百分位。这里的半数是评估可靠性的情景门槛。[600 dpi PNG](figures/fig11_coverage.png) · [矢量 SVG](figures/fig11_coverage.svg) · [数据](./annual.csv)

