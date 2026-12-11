# Replicator dynamics and equilibria — V3.1

For each policy regime $`j`$:

```math
\dot x_j=\kappa x_j(1-x_j)\Delta\Pi_j(x_j),\qquad x_j\in[0,1].
```

The aggregate emergency supply is:

```math
Q(x)=\min(D,Nxq_e).
```

The per-active-project call quantity is:

```math
q(x)=\begin{cases}
q_e,&0\le x\le x_c,\\[0pt]
\frac{D}{Nx},&x>x_c,
\end{cases}
\quad x_c=\frac{D}{Nq_e},
```

for positive $`D`$ and $`q_e`$. At $`x=0`$, $`q(0)=q_e`$ is the rare-entrant payoff convention; $`Q(0)=0`$.

Write:

```math
<<<<<<< HEAD
A_j=A+a_j\bar{K},\qquad v_j=m_e+s_j.
=======
A_j=A+a_j\bar K,\qquad v_j=m_e+s_j.
>>>>>>> v3.14.1
```

Then:

```math
\Delta\Pi_j(x)=\begin{cases}
A_j+pv_jq_e,&x\le x_c,\\[0pt]
<<<<<<< HEAD
A_j+p v_j\frac{D}{Nx},&x>x_c.
=======
A_j+\frac{pv_jD}{Nx},&x>x_c.
>>>>>>> v3.14.1
\end{cases}
```

An isolated interior stationary point in the saturated region can exist at:

```math
<<<<<<< HEAD
x_j^*=-\frac{pv_jD}{NA_j},
=======
x_j^{*}=-\frac{pv_jD}{NA_j},
>>>>>>> v3.14.1
```

provided $`A_j\ne 0`$ and $`x_c\lt x_j^{*}\lt 1`$.

When the payoff difference is exactly zero on the unsaturated segment, every point in that segment is stationary. This is a continuum of equilibria, not an isolated interior root.

For an isolated interior root:
- stable if the payoff difference changes from positive to negative;
- unstable if it changes from negative to positive.

Boundary stability is determined by the one-sided vector field. The implementation uses one-sided signs, not only a derivative evaluated exactly at the boundary.

The implementation uses `kappa_per_yuan` because payoffs are expressed in yuan/project-year and time is measured in years. Its numerical value controls the adjustment time scale and must be calibrated or varied in sensitivity analysis; it is not an economic policy instrument.

## Important implication of the current call-allocation rule

<<<<<<< HEAD
When $`v_j=m_e+s_j\gt 0`$, the payoff difference is non-increasing after demand saturation. An isolated stable interior root can therefore occur only on the saturated branch ($`x^*\gt x_c`$). Consequently, the model's stable interior state implies $`Q(x^*)=D`$: the aggregate emergency gap is fully met, while the share of participating projects adjusts so that the average call volume per participating project falls to the level that makes the marginal project indifferent. This is a strong implication of the homogeneous-project / proportional-allocation assumptions, not a universal property of evolutionary games. It should be tested against alternative dispatch rules and heterogeneous project capacities before being used as a substantive empirical conclusion.
=======
When $`v_j=m_e+s_j\gt 0`$, the payoff difference is non-increasing after demand saturation. An isolated stable interior root can therefore occur only on the saturated branch ($`x^{*}\gt x_c`$). Consequently, the model's stable interior state implies $`Q(x^{*})=D`$: the aggregate emergency gap is fully met, while the share of participating projects adjusts so that the average call volume per participating project falls to the level that makes the marginal project indifferent. This is a strong implication of the homogeneous-project / proportional-allocation assumptions, not a universal property of evolutionary games. It should be tested against alternative dispatch rules and heterogeneous project capacities before being used as a substantive empirical conclusion.

## Reachable limits

The summary reports the simulated terminal share and the analytical limit from the specified initial condition separately. Starting exactly at a boundary preserves that share. Every initial point in a stationary interval stays there. An approach from outside terminates at its accessible edge. If the gap is zero over both branches, the whole unit interval is stationary.
>>>>>>> v3.14.1
