# V3.9 results

Run `python run_v39.py` to regenerate the numerical tables and figures.

## A. Song (2025), thesis Chapter 6 reproduction

| Output | Description |
|---|---|
| `figures/fig01_song_trajectories.png` | Finite-population enterprise Moran trajectories for three selection intensities |
| `figures/fig02_song_stationary.png` | Detailed-balance stationary distributions |
| `figures/fig03_song_beta_sweep.png` | Stationary expected strategy share versus selection intensity |
| `figures/fig07_song_enterprise_government_paths.png` | Enterprise strategy share x(t) and the single government's support probability y(t) |
| `tables/song_trajectories.csv` | Individual enterprise paths for beta = 0.5, 2, 5 |
| `tables/song_enterprise_government_trajectories.csv` | Paired x(t), y(t) paths for beta = 2 |
| `tables/song_stationary_distributions.csv` | Detailed-balance stationary distributions |
| `tables/song_beta_sweep.csv` | Theory and Monte Carlo comparison across beta |

In the Song reproduction, y(t) is the support probability of a single government decision-maker. It is not a second finite government population.

## B. Primary CoalChem two-population game

| Output | Description |
|---|---|
| `figures/fig09_two_population_replicator.png` | Source-paper G1 deterministic time trajectory: enterprise x(t), government y(t) |
| `figures/fig10_two_population_phase_portrait.png` | 81 initial conditions in the x-y phase plane |
| `figures/fig11_two_population_bellman_replicator.png` | Bellman continuation-value payoffs under normal and disruption states |
| `figures/fig12_two_population_moran_paths.png` | Two finite populations evolving under Moran-Fermi updates |
| `tables/two_population_replicator.csv` | Deterministic G1 time series |
| `tables/two_population_phase_paths.csv` | Full phase paths for the 9x9 initial-condition grid |
| `tables/two_population_bellman_payoffs.csv` | Annualized Bellman values for the four strategy profiles in each risk state |
| `tables/two_population_bellman_paths.csv` | Replicator paths using Bellman continuation-value payoff matrices |
| `tables/two_population_moran_trajectories.csv` | Replicated finite-population enterprise and government trajectories |

Here x is the enterprise share choosing imported oil, while y is the government share choosing support for CTL. The finite government population and its update interval are an explicit stochastic extension of the source two-population model.

## C. Supplementary one-population emergency-retention model

| Output | Description |
|---|---|
| `figures/fig04_policy_trajectories.png` | Enterprise Moran trajectories under S0/S1/S2/S12 |
| `figures/fig05_policy_stationary.png` | Stationary distribution of signed projects under each regime |
| `figures/fig06_policy_metrics.png` | Stationary policy outcome comparison |
| `tables/policy_trajectories.csv` | Individual project-population trajectories |
| `tables/policy_stationary.csv` | Policy-induced stationary distributions |
| `tables/policy_beta_sweep.csv` | Selection-intensity sensitivity and policy metrics |

This is a separate policy-retention submodel; it is not a replacement for the two-population enterprise-government game.
