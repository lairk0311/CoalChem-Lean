# Model assumptions — V3.1

## A. Decision makers and timing

1. The central government chooses one policy regime at the beginning of the evaluation period.
2. The selected regime remains fixed during the baseline policy-evaluation period.
3. The enterprise population consists of independent CTL projects / production bases.
4. Projects are homogeneous in the baseline model.
5. Enterprises are boundedly rational and adjust strategy shares according to payoff differences.

## B. Enterprise strategies

- $`M`$: undertake the additional obligation to retain verified emergency capacity.
- $`N`$: do not undertake that additional obligation; the project may continue ordinary market production.
- $`N`$ does not mean plant closure or exit from the CTL market.

## C. Emergency supply

1. $`q_e`$ is an exogenous, verified net incremental supply capability per project per emergency event.
2. The model does not estimate the engineering conversion from nameplate capacity to $`q_e`$.
3. The government allocates emergency calls proportionally across qualified projects.
4. Aggregate emergency output cannot exceed the emergency demand gap.
5. Verified M-projects are contractually obliged to deliver dispatched increments. The illustrative settlement covers variable production costs. Optional refusal or uncertain delivery would require a separate fulfillment model.
6. The baseline permits at most one emergency call per year; $`p`$ is the annual probability of a call.

## D. Policies

- S0: status quo, no new dedicated support.
- S1: annual payment for verified availability; no additional output subsidy.
- S2: no capacity payment; subsidy only on verified emergency incremental output.
- S12: both capacity payment and output subsidy.

The main comparison holds the expected annual support per enrolled project fixed at a common reference state. S12 splits this support between capacity and output. An additional run reproduces the full V3.0 rates. See [contract design](contract_design.md).

Actual product sales revenue is available in every regime when a project is called. The output subsidy is an additional payment, not ordinary sales revenue.

## E. Welfare accounting

The welfare function is a reduced-form incremental policy account. It subtracts real maintenance and production resource costs, environmental damages, administration costs, and a shadow cost of net public financing from avoided shortage losses.

It is not a full general-equilibrium welfare model. A full paper model should separately account for producer surplus, consumer surplus, tax transfers, tax distortions, and the opportunity cost of public funds.

## F. Scope exclusions

The baseline does not model:
- endogenous investment / construction of new plants;
- endogenous physical restoration of idle equipment;
- firm heterogeneity;
- asymmetric information or capacity misreporting;
- tax timing reform;
- direct tax-rate reduction;
- multiple emergency calls per year;
- endogenous policy intensity optimization.
