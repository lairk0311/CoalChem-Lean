# CoalChem-Lean V3.1 · 煤制油应急保供合同

中央政府可以为持续可用的产能付费，也可以在应急油品实际交付后按吨补贴。本版本将两种机制在同一参照状态下的**每项目年度预期支付**固定为 127.50 万元，比较支付方式怎样影响企业保有、实际增供和政府福利。所有数值均为演示参数。[V3.1 参数与数学推导](theory/contract_design.md) · [V3.0 可复原快照](https://github.com/lairk0311/CoalChem-Lean/tree/f915432356593314f7f5889d3e1192b601c95d71)

## 合同怎样定价

单项目可靠日增供能力为 $`\bar K=85`$ 吨/日，参照调用量为 $`q_r=7{,}225`$ 吨/次，年度调用概率 $`p_r=0.12`$。项目每年额外承担 160 万元净保有成本，每吨应急销售贡献为 400 元。基准下市场销售预计补回 34.68 万元，企业收支平衡所需的专项支持为 **125.32 万元/年**。

```math
\begin{aligned}
\Delta\Pi_j(x) &= -F + p\,q(x)m + a_j\bar K + p\,q(x)s_j,\\[0pt]
a_j &= \frac{\omega_j I}{\bar K_r},\\[0pt]
s_j &= \frac{(1-\omega_j)I}{p_r q_r}.
\end{aligned}
```

下表费率为签约时的价格。S12 的容量与增供部分各占参照支付的一半。实际调用概率或缺口发生变化时，已签合同继续采用既定费率。

| 制度 | 年容量费（元／吨日能力） | 增供补贴（元/吨） | 长期保有率 | 30 年贴现福利（亿元） |
|---|---:|---:|---:|---:|
| S0 现行基准 | 0 | 0 | 0.00% | 0.0036 |
| S1 容量付费 | 15,000 | 0 | 73.85% | 2.8046 |
| S2 实际增供付费 | 0 | 1,470.59 | 70.15% | 2.8684 |
| S12 组合付费 | 7,500 | 735.29 | 70.77% | 2.8111 |

## 企业何时开始采取不同策略

![合同费率平衡线和四种制度下的保有率演化](results/figures/contract_dynamics.svg)

**图 1**　左图的两条线分别给出低保有率和全面保有时的收支平衡条件。右图从相同的 10% 初值出发。三种支持制度在饱和前每项目年度净收益优势均为 2.18 万元，轨迹重合。保有率超过 69.20% 后，调用订单开始分摊，三条路径才分开。默认演示中三个支持制度都填平了单次 4 万吨缺口。[复制动态与均衡](theory/replicator.md)

## 政府怎样比较福利

![原费率及匹配费率下的稳态年度福利与过渡期贴现福利](results/figures/policy_welfare.svg)

**图 2**　左图以百万元/年计量稳态年度福利，右图以百万元计量 30 年贴现福利。原费率下 S1 的稳态年度福利最高。匹配参照支付后 S2 的稳态年度福利为 1,915.32 万元，超过 S1 的 1,847.91 万元。支出预算按全路径的年度预期毛支出检验，福利按净融资的额外社会成本核算。两套设计都保留 S0 的增量税收及其过渡期福利。[福利核算](theory/welfare.md) · [结果表与字段](results/README.md)

## 复现

使用 Python 3.11，在项目根目录运行：

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python run_all.py
```

脚本重建两套费率的结果表、固定合同下的情景检验、两幅 SVG 论文图。以 `python run_all.py --diagnostics` 可另行重建五幅 PNG 诊断图。逐时轨迹与福利账写入 `experiments/S*/`。SciPy 求解连续群体模型，`src/simulation/finite_population.py` 提供有限项目数的 Fermi 模拟。可选 EGTtools 对照环境使用 `requirements-egttools.txt`。Lean 目录沿用初步形式化，完整工具链验收和 V3.1 新命题的形式化尚待完成。[Lean 说明](formal/README.md)

[整理前的完整图表与代码](https://github.com/lairk0311/CoalChem-Lean/tree/80dafeef7b2cf39e8efbde7bed4de52edefc0420)。
