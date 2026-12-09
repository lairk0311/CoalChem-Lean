# CoalChem-Lean — V3 Python Prototype

## 研究版本与论文图

本页保留 V3.0 原型。各研究分支的结果目录展示该版论文图，整理前的完整快照可从对应分支的说明页进入。

| 分支 | 研究问题 | 论文图与复现入口 |
| --- | --- | --- |
| [v3.8](https://github.com/lairk0311/CoalChem-Lean/tree/v3.8) | 按路线图投产、年末亏损与经济退出，比较五种采购制度下的成品油交付和相对 S0 的增供 | [11 张论文图与逐厂核算](https://github.com/lairk0311/CoalChem-Lean/blob/v3.8/results/v38/economy/README.md) |
| [v3.7](https://github.com/lairk0311/CoalChem-Lean/tree/v3.7) | 政府按年度选择保供合同，比较预算、企业进出和实际柴油供给 | [政府反馈实验与论文图](https://github.com/lairk0311/CoalChem-Lean/blob/v3.7/results/README.md) |
| [v3.6](https://github.com/lairk0311/CoalChem-Lean/tree/v3.6) | 在建线投产、经济退出与应急合同在随机油煤价格下的作用 | [论文图册 · 项目进出、去留临界线与政策增供](https://github.com/lairk0311/CoalChem-Lean/blob/v3.6/results/README.md) |
| [v3.5](https://github.com/lairk0311/CoalChem-Lean/tree/v3.5) | 企业自主调产后，补贴还能增加多少合格柴油 | [论文图册 · 签约相图、60 年演化与应急交付](https://github.com/lairk0311/CoalChem-Lean/blob/v3.5/results/README.md) |
| [v3.4](https://github.com/lairk0311/CoalChem-Lean/tree/v3.4) | 项目规模、产品资格和交付窗口 | [规模对照与缺口压力测试](https://github.com/lairk0311/CoalChem-Lean/blob/v3.4/results/README.md) |
| [v3.3](https://github.com/lairk0311/CoalChem-Lean/tree/v3.3) | 项目的投产、保有与退出 | [年度状态与成对政策效果](https://github.com/lairk0311/CoalChem-Lean/blob/v3.3/results/README.md) |
| [v3.2](https://github.com/lairk0311/CoalChem-Lean/tree/v3.2) | 项目成本差异和应急调用分配 | [异质成本与调度](https://github.com/lairk0311/CoalChem-Lean/blob/v3.2/results/README.md) |
| [v3.1](https://github.com/lairk0311/CoalChem-Lean/tree/v3.1) | 合同定价与应急能力保有 | [保有轨迹与福利](https://github.com/lairk0311/CoalChem-Lean/blob/v3.1/results/README.md) |

## V3.0 原型

**Version:** 3.0.0  
**Purpose:** A reproducible computational prototype for comparing four policy regimes that affect the retention of emergency coal-to-liquids (CTL) capacity.

> **Important:** The numerical values in `src/model/parameters.py` are illustrative demonstration values. They are not empirical estimates, official compensation standards, or policy recommendations. Replace them with documented project-level data before using results in a paper.

## 1. Model scope

The government is the central government and chooses one policy regime for the evaluation period:

| Regime | Capacity payment | Emergency-output subsidy |
|---|---:|---:|
| S0 | No | No |
| S1 | Yes | No |
| S2 | No | Yes |
| S12 | Yes | Yes |

The enterprise population has two strategies:

- $`\mathrm{M}`$: retain and maintain contracted emergency capacity;
- $`\mathrm{N}`$: do not undertake the additional emergency-capacity retention obligation. This does **not** mean the project exits the CTL market.

The state variable is $`x(t)`$, the share of projects choosing $`\mathrm{M}`$.

## 2. Model equations implemented

### Emergency supply

For one qualified project:

```math
q_e=K\theta\max(d-\tau,0).
```

For the project population:

```math
Q(x)=\min(D,Nxq_e).
```

The expected call volume allocated to one project that chooses $`\mathrm{M}`$ is:

```math
q(x)=
\begin{cases}
0,&D=0\text{ or }q_e=0,\\[0pt]
q_e,&x=0,\ D>0,\\[0pt]
\min\{q_e,\frac{D}{Nx}\},&x>0.
\end{cases}
```

At $`x=0`$, $`q(0)=q_e`$ is the payoff to a rare potential entrant; aggregate supply remains $`Q(0)=0`$.

### Enterprise payoffs

Let

```math
A=\pi_M^0-\pi_N^0-F_m,\qquad
m_e=P_e-c_e-t_e.
```

For policy $`j`$:

```math
\Pi_M^j(x)=\pi_M^0-F_m+a_jK\theta+
p q(x)(m_e+s_j),
```

```math
\Pi_N^j=\pi_N^0,
```

and

```math
\Delta\Pi_j(x)=A+a_jK\theta+p q(x)(m_e+s_j).
```

The policy parameters are:

| Regime | $`a_j`$ | $`s_j`$ |
|---|---:|---:|
| S0 | 0 | 0 |
| S1 | $`a`$ | 0 |
| S2 | 0 | $`s`$ |
| S12 | $`a`$ | $`s`$ |

$`a`$ is an annual payment per reliable tonne/day of contracted capacity. $`s`$ is an extra payment per tonne of verified emergency output. Product sales revenue is included in $`m_e`$ in every regime; $`s`$ is additional to sales revenue.

The model assumes at most one emergency call per year. Therefore $`p`$ is an annual call probability. If multiple calls per year are possible, reinterpret $`p`$ as expected annual call frequency and revise the stochastic interpretation.

### Replicator dynamics

```math
\dot{x}_j=\kappa x_j(1-x_j)\Delta\Pi_j(x_j).
```

### Government welfare

The code uses a **reduced-form incremental welfare account**:

```math
\begin{aligned}
w_j(x)&=B_s(Q)-C_{\mathrm{maint}}(x)-C_{\mathrm{prod}}(Q)\\[0pt]
&\quad-D_{\mathrm{env}}(x,Q)-C_{\mathrm{admin},j}
-\lambda_F G^{\mathrm{net}}_j(x).
\end{aligned}
```

It is not a full general-equilibrium social-surplus model. In particular, it treats the avoided-shortage-loss function as the social value of incremental emergency supply and treats $`\lambda_F`$ as the shadow cost of net public financing. Do not add product sales revenue again to this welfare function: the avoided-shortage-loss term is intended to represent the social value of avoiding shortage.

The net fiscal requirement is modeled as gross policy outlays less incremental excise revenue from emergency sales. This is a budget-accounting convention for the prototype and should be revisited when the product mix, taxable share, tax remittance timing, and full public-finance incidence are calibrated.

## 3. A mathematical feature to watch

The per-project call quantity is constant while aggregate emergency capacity is below demand, and falls as $`1/x`$ after demand is saturated. Consequently, the payoff difference is piecewise smooth and has a kink at:

```math
x_c=\frac{D}{Nq_e}.
```

The equilibrium solver explicitly handles:
- boundary equilibria $`x=0`$ and $`x=1`$;
- an isolated interior root in the saturated region;
- a continuum of stationary points if the payoff difference is exactly zero on the unsaturated segment;
- neutral / non-hyperbolic cases.

Do not assume that every policy produces an interior equilibrium. Under the illustrative parameter set, S0 converges to zero retention, S1 and S2 have stable interior equilibria, and S12 converges toward full retention.

## 4. Install

Recommended environment for Windows 11 / Anaconda:

```powershell
conda create -n coalchem-egt python=3.11 -y
conda activate coalchem-egt
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional EGTtools support:

```powershell
pip install -r requirements-egttools.txt
```

The core prototype does not require EGTtools. The exact state-dependent payoff function is not a fixed $`2\times 2`$ matrix game, so the main continuous-population results are computed directly with SciPy. `finite_population.py` includes a native Fermi pairwise-comparison simulator for the exact state-dependent payoffs and an optional EGTtools 0.2.1 benchmark for a conventional fixed $`2\times 2`$ matrix game. The EGTtools benchmark is deliberately not presented as an exact implementation of the nonlinear CTL payoff function.

## 5. Run

From the repository root:

```powershell
python run_all.py
```

Run tests:

```powershell
pytest -q
```

Outputs are written to:

- `results/tables/`
- `results/figures/`
- `experiments/S0/`, `experiments/S1/`, `experiments/S2/`, `experiments/S12/`

## 6. Main outputs

The pipeline creates:

1. `equilibrium_summary.csv`
2. `policy_summary.csv`
3. `welfare_summary.csv`
4. `parameter_summary.csv`
5. `capacity_sensitivity.csv`
6. `output_subsidy_sensitivity.csv`
7. policy trajectories, payoff-difference plots, phase-line plots, and policy-comparison figures.

## 7. Reproducibility and limitations

- All scenarios use the same initial retention share.
- The default parameter set is illustrative and is deliberately chosen to make the four policy regimes visibly different.
- The baseline assumes homogeneous projects and proportional allocation of emergency call volume among qualified projects.
- The model treats the verified emergency increment $`q_e`$ as exogenous; it does not model engineering conversion from nameplate capacity to emergency capability.
- `S1` capacity payments are paid for verified availability, whether or not a call occurs.
- `S2` output subsidies are paid only on verified emergency incremental output.
- `S12` combines both mechanisms. It is not assumed to be socially optimal.
- The finite-population Fermi process is a behavioral robustness extension, not a direct proof of the replicator equation.
- The Lean files are an initial formalization scaffold. They have not yet been compiled against a pinned Lean/Mathlib toolchain in this delivery.

## 8. Suggested next empirical inputs

Replace the demonstration values using documented sources for:
- project-level net emergency incremental capacity;
- normal operating profit differences under the two strategies;
- incremental annual maintenance cost attributable to emergency readiness;
- emergency sale price, variable production cost, and effective excise tax per tonne;
- annual emergency-call probability / expected call frequency;
- shortage-loss function;
- capacity-payment and emergency-output-subsidy standards;
- fiscal shadow cost and environmental damages.

Keep units consistent. In particular, convert excise tax from yuan/litre to an effective yuan/tonne using the actual product mix and density assumptions before entering `effective_excise_tax_yuan_per_tonne`.
