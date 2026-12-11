# Enterprise payoff functions — V3.1

All enterprise payoffs are annual yuan per project.

Define:
- $`\pi_M^0`$: normal-market payoff under M before the incremental readiness cost;
- $`\pi_N^0`$: normal-market payoff under N;
- $`F_m`$: annualized fixed cost attributable to retaining emergency readiness;
- $`A=\pi_M^0-\pi_N^0-F_m`$;
- $`m_e=P_e-c_e-t_e`$: unit contribution margin on emergency output after effective excise tax;
- $`q(x)`$: average emergency call quantity allocated to one M-project;
- $`p`$: annual emergency-call probability.

Policy parameters:
- $`a`$: annual capacity payment per reliable tonne/day;
- $`s`$: additional subsidy per tonne of verified emergency incremental output;
<<<<<<< HEAD
- $`\bar{K}=K\theta`$: reliable daily incremental capacity.
=======
- $`\bar K=K\theta`$: reliable daily incremental capacity.
>>>>>>> v3.14.1

For policy $`j`$:

```math
<<<<<<< HEAD
\Pi_M^j(x)=\pi_M^0-F_m+a_j\bar{K}+p q(x)(m_e+s_j)
=======
\Pi_M^j(x)=\pi_M^0-F_m+a_j\bar K+p q(x)(m_e+s_j)
>>>>>>> v3.14.1
```

```math
\Pi_N^j=\pi_N^0
```

```math
<<<<<<< HEAD
\Delta\Pi_j(x)=A+a_j\bar{K}+p q(x)(m_e+s_j).
=======
\Delta\Pi_j(x)=A+a_j\bar K+p q(x)(m_e+s_j).
>>>>>>> v3.14.1
```

| Policy | $`a_j`$ | $`s_j`$ |
|---|---:|---:|
| S0 | 0 | 0 |
| S1 | $`a`$ | 0 |
| S2 | 0 | $`s`$ |
<<<<<<< HEAD
| S12 | $`a`$ | $`s`$ |
=======
| S12 | $`\omega a`$ | $`(1-\omega)s`$ |

In the matched design, $`a=I/\bar K_r`$ and $`s=I/(p_rq_r)`$. By default $`\omega=1/2`$. In the original-rate comparison S12 receives both full original rates. See [contract design](contract_design.md).
>>>>>>> v3.14.1

S1 is paid for verified availability regardless of whether a call occurs. S2 is paid only when verified emergency incremental output is delivered.

The model assumes emergency sales revenue is received under all policies. Do not count it again as an extra S1 or S2 payment.
