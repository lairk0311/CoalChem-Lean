# CoalChem-Lean V3.5 · 煤制油企业自行调产后，合同还能多买到多少柴油？

[五幅正文图与一幅附图（含图注、原表、Word 用图）](results/README.md) · [正常负荷的项目证据](theory/v35_load_evidence.md) · [模型与公式](theory/v35_load_game.md)

七个已投产项目的公称年产能合计 **859 万吨**。给定同一条油煤价格路径，企业每年选择正常生产、低负荷、满负荷或暂时停车。出现柴油缺口时，普通企业可以自行增产；每家接受的商业订单须覆盖当次调产与启动成本。签约企业按约定响应，再填补市场未能覆盖的部分。实验保持七个项目的身份和规模固定，暂时停车后可以复产。在建项目投产和永久退出留在 V3.3 的理论情景中。[七厂输入与产品口径](experiments/v34/projects.csv) · [V3.3 项目进出](https://github.com/lairk0311/CoalChem-Lean/tree/v3.3)

## 现实中的负荷可以调到什么程度？

宁煤负责人披露的在线平均负荷约为 **90%**，计算时剔除了停车检修。未来能源一则单日快讯报告约 **70%**；潞安的运行纪实还记录了评估产品价格、恢复生产的过程。图 1 采用同一份披露中四家项目连续三年的年度利用率。各类证据的统计期间和分母不同，测不到的最低稳定负荷、调产成本、应急响应天数按情景设置。[宁煤访谈](https://paper.people.com.cn/zgnyb/html/2019-03/18/content_1914682.htm) · [陕西未来能源快讯](https://www.mysteel.com/oilchem/a/26110212/69D80E09E7D9A831.html) · [潞安复产纪实](https://www.cnfin.com/cy-lb/detail/20241225/4163921_1.html) · [逐项证据及出处](experiments/v35/load_evidence.csv)

## 政策真正多买到了什么？

**30 天内新增缺口 2 万吨**。在 24 条校准价格路径、每条 15 年的模拟中，市场自行增供约 8,505 吨。零补贴制度 S0 下仍有企业自愿保有，合计可交约 8,876 吨。三种付费制度分别在各情景匹配年均预期支出 800 万元。下表按未取整数据计算，吨数表示发生一次调用时的期望值。[四种情景完整结果](results/v35/tables/policy_summary.csv)

| 制度 | 每次总增供（吨） | 比 S0 多交（吨） |
| --- | ---: | ---: |
| S0 无补贴 | 8,876 | 0 |
| S1 按核证能力支付 | 11,337 | 2,461 |
| S2 按合同实际追加量支付 | 11,371 | 2,495 |
| S12 组合支付 | 11,368 | 2,493 |

![市场自发增供、零补贴保有、补贴净增供和剩余缺口](results/v35/figures/fig03_diesel_accounting.svg)

**图 3**　常规生产已经计入基础供给。每根横条只分解新增缺口，每个面板的百分比对应不同的缺口吨数。详见[图 3 图注和原图](results/README.md#fig03)。

**多签能力与多交柴油是两个结果。** 在上述场景中，S1 核证能力约 1,826 吨/日，S2 约 1,029 吨/日。用冻结的费率在另 48 条价格路径上复算，S2 比 S1 每次多交约 34 吨，路径配对 95% 区间约为 21 至 47 吨。这个差距相当于 2 万吨缺口的 0.17%。样本外各制度的实际预期支出随路径变化。[独立路径配对结果](results/v35/tables/holdout_paired_effects.csv) · [独立路径支出](results/v35/tables/holdout.csv)

**短窗结果对启动速度敏感。** 在 7 天、3,000 吨情景中，把市场相对合同的额外等待由 4 天缩到 2 天，市场自发增供从 0 升至约 486 吨。沿用原费率，S2 相对 S0 的额外交付由约 650 降至 256 吨，预期年支出由 800 万元降至约 322 万元。为稀少的合格额外吨数反推等预算费率时，单位补贴可能很高。上述结果是机制比较，尚不足以估计现实合同报价或社会福利最优政策。[响应时滞检验](results/v35/tables/response_lag.csv)

## 复现和版本

使用 Python 3.11 以及支持中文的字体，例如思源黑体或 Noto Sans CJK SC。在仓库根目录执行以下命令。

```shell
python -m pip install -r requirements.txt -r requirements-history.txt
python -m pytest -q
python run_v35.py
```

`python run_all.py` 运行同一套 V3.5 实验。只从归档表重画时使用 `python run_v35.py --figures-only`。图像目录中的 SVG 已嵌入中文字形，PNG 为 600 dpi。历史版本的原图和复现入口保存在各自分支。[V3.1 合同定价](https://github.com/lairk0311/CoalChem-Lean/tree/v3.1) · [V3.2 类型与调度](https://github.com/lairk0311/CoalChem-Lean/tree/v3.2) · [V3.3 投产与退出](https://github.com/lairk0311/CoalChem-Lean/tree/v3.3) · [V3.4 规模与交付](https://github.com/lairk0311/CoalChem-Lean/tree/v3.4)
