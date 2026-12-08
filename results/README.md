# First computational run — illustrative calibration

The default run completed with eight unit tests passing. The values below are generated from the demonstration parameter set in `src/model/parameters.py`; they are not empirical findings.

| Policy | Long-run retention share | Emergency supply (tonnes/event) | Gross support outlay (million yuan/year) | Annual welfare at long-run state (million yuan/year) |
|---|---:|---:|---:|---:|
| S0 | 0.000 | 0 | 0.000 | 0.000 |
| S1 | 0.738 | 40,000 | 7.532 | 18.479 |
| S2 | 0.900 | 40,000 | 9.600 | 16.072 |
| S12 | 1.000 | 40,000 | 19.800 | 12.486 |

## What the illustrative run demonstrates

1. S0: the baseline private payoff difference is negative, so the retention share converges to zero.
2. S1: the capacity payment shifts the payoff difference upward and produces a stable interior share of approximately 0.738.
3. S2: the output subsidy also produces a stable interior share, approximately 0.900, under the chosen call probability and margin.
4. S12: the combined support makes retention attractive across the full share interval, so the system converges toward full retention.
5. At all three supported long-run states, the aggregate emergency supply reaches the 40,000-tonne demand gap. S2 and S12 therefore create more retained capacity than is needed to meet the modeled gap; this has a maintenance and fiscal cost in the welfare account.
6. The annual welfare ranking at the long-run state is $`\mathrm{S1}\gt \mathrm{S2}\gt \mathrm{S12}\gt \mathrm{S0}`$ for this particular calibration. However, discounted welfare over the 30-year transition path is $`\mathrm{S2}\gt \mathrm{S1}\gt \mathrm{S12}\gt \mathrm{S0}`$ because S2 moves the population toward its long-run state faster under the selected adjustment parameter. Thus, transition-path welfare and steady-state welfare need not produce the same policy ranking.

## Critical model limitation

With homogeneous projects and proportional call allocation, a stable interior equilibrium under positive emergency unit margin occurs on the demand-saturated branch and therefore supplies the full modeled emergency gap. This structure may be too restrictive. The next model revision should test alternative call allocation rules, heterogeneous project capacities/costs, or a smooth dispatch-share function before drawing substantive conclusions.

## Files

- `figures/figure_01_trajectories.png`
- `figures/figure_02_payoff_differences.png`
- `figures/figure_03_phase_lines.png`
- `figures/figure_04_policy_comparison.png`
- `figures/figure_05_sensitivity.png`
- `tables/equilibrium_summary.csv`
- `tables/policy_summary.csv`
- `tables/welfare_summary.csv`
- `tables/parameter_summary.csv`
