# 政府福利、税收与可行性

$`Q`$ 为单次调用时的净增供量。$`t_d`$ 为每增供一吨所替代产品原本会产生的消费税收入。S0、S1、S2、S12 共用同一财政公式。

```math
\begin{aligned}
G^{\mathrm{out}}_j(x)&=Nx a_j\bar K + p s_jQ(x),\\[0pt]
\Delta R^{\mathrm{tax}}(x)&=pQ(x)(t_e-t_d),\\[0pt]
G^{\mathrm{net}}_j(x)&=G^{\mathrm{out}}_j(x)-\Delta R^{\mathrm{tax}}(x).
\end{aligned}
```

默认 $`t_d=0`$，可按被替代供应的税收收入调整。税款只按差额冲减融资需求，企业的应急边际收益仍使用自身承担的税负。以演示初值 $`x=0.1`$ 检查 S0，$`Q=5{,}780`$ 吨，专项支出为零，年度增量税收为 69,360 元，福利账中融资项贡献为 +13,872 元。

```math
\begin{aligned}
L(z)&=\ell_1 z+\tfrac{1}{2}\ell_2 z^2,\\[0pt]
w_j(x)&=p[L(D)-L(D-Q(x))]-Nx(C_K^R+E_K)\\[0pt]
&\quad-pQ(x)(c_e^R+e_e)-C_{\mathrm{admin},j}-\lambda_F G^{\mathrm{net}}_j(x),\\[0pt]
W_j&=\int_0^T e^{-rt} w_j(x_j(t))\,dt .
\end{aligned}
```

$`L`$ 衡量缺供造成的损失，销售收入已用于企业账。$`C_K^R,c_e^R`$ 为实际维护及生产资源成本，$`E_K,e_e`$ 为维护及增产环境损害。默认 $`c_e^R=c_e`$，可用 `real_emergency_cost_yuan_per_tonne` 单独指定社会生产成本。$`\lambda_F`$ 代表每元净融资的额外社会成本，补贴本金作为财政支出列示。

对每个制度在 $`[0,T]`$ 上检查两个上限。

```math
G^{\mathrm{out}}_j(x_j(t))\le B,\qquad
Nx_j(t)E_K+pQ(x_j(t))e_e\le \bar E .
```

$`B`$ 为年度预期毛专项支出预算。环境上限以元/年计量，留空表示暂缺该项约束。两个上限在评价期内固定。在单状态模型中，轨迹单调，支出和环境损害对 $`x`$ 分段线性。计算路径端点和跨过的需求饱和点即可检验整个区间。首次超限时间按输出网格报告。汇总表同时给出 $`W_j-W_0`$，并标出可行制度中 $`W_j`$ 最高者（允许并列）。若全部不可行，推荐标志均为空选。
