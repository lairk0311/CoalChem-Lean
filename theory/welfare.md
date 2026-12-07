# Government welfare and fiscal accounting — V3.0

Let `Q(x)=min(D,N*x*q_e)`.

Let the shortage-loss function be:

\[
L(z)=\ell_1z+\frac12\ell_2z^2,\quad z\ge0.
\]

Expected avoided shortage loss:

\[
B_s(x)=p[L(D)-L((D-Q(x))^+)].
\]

Gross support outlays:

\[
G_0=0,\quad
G_1=Nx\,aKbar,\quad
G_2=psQ(x),\quad
G_{12}=Nx\,aKbar+psQ(x).
\]

Incremental excise revenue from emergency sales is approximated by:

\[
R^{tax}(x)=p\,t_e\,Q(x).
\]

Net fiscal requirement:

\[
G_j^{net}(x)=G_j(x)-R^{tax}(x).
\]

The reduced-form annual welfare proxy is:

\[
\begin{aligned}
w_j(x)=&B_s(x)-NxC_K^R-pQ(x)c_e\\
&-NxE_K-pQ(x)e_e-C_{admin,j}\\
&-\lambda_FG_j^{net}(x).
\end{aligned}
\]

Interpretation and limitations:
1. The product sales price is not added again to welfare because `B_s` is intended to represent the social value of avoiding shortage.
2. Capacity and output payments are transfers; `lambda_F` represents the shadow cost of net public financing, not the subsidy principal as a real resource loss.
3. Tax revenue offsets the public financing requirement in this reduced-form account. A full social-surplus model should explicitly model tax distortions and distributional incidence.
4. `C_K^R`, `c_e`, `E_K`, `e_e`, and `C_admin` must be calibrated from data or defensible engineering/economic estimates.
5. The default values are illustrative only.
