# V3.9 results

Run `python run_v39.py` to regenerate the numerical tables and figures.

## Song (2025), Chapter 6 reproduction

| Output | Description |
|---|---|
| `figures/fig01_song_trajectories.png` | Finite-population Moran trajectories for three selection intensities |
| `figures/fig02_song_stationary.png` | Detailed-balance stationary distributions and the beta sweep |
| `figures/fig03_song_beta_sweep.png` | Stationary expected strategy share versus selection intensity |
| `figures/fig07_song_enterprise_government_paths.png` | Paired enterprise strategy share x(t) and government support probability y(t), matching the requested two-series trajectory style |
| `figures/fig07_song_enterprise_government_paths.svg` | Vector export of the paired two-series trajectory |
| `tables/song_trajectories.csv` | Individual enterprise paths for beta = 0.5, 2, 5 |
| `tables/song_enterprise_government_trajectories.csv` | Paired x(t), y(t) paths for beta = 2 |
| `tables/song_stationary_distributions.csv` | Detailed-balance stationary distributions |
| `tables/song_beta_sweep.csv` | Theory and Monte Carlo comparison across beta |

## CoalChem emergency-retention evolutionary game

| Output | Description |
|---|---|
| `figures/fig04_policy_trajectories.png` | Moran trajectories under S0/S1/S2/S12 |
| `figures/fig05_policy_stationary.png` | Stationary distribution of signed projects under each regime |
| `figures/fig06_policy_metrics.png` | Stationary policy outcome comparison |
| `tables/policy_trajectories.csv` | Individual project-population trajectories |
| `tables/policy_stationary.csv` | Policy-induced stationary distributions |
| `tables/policy_beta_sweep.csv` | Selection-intensity sensitivity and policy metrics |

The paired Song figure's blue series is the single government's probability of choosing support, not a second government population. The CoalChem main model keeps government as the Stackelberg regime chooser across S0/S1/S2/S12, while the finite enterprise population evolves through Moran-Fermi strategy revision.


## Bellman–Moran nested dynamic extension

| Output | Description |
|---|---|
| `figures/fig08_bellman_moran_policy.png` | Enterprise Moran strategy share and government Bellman regime choice over the 15-year horizon |
| `tables/bellman_moran_trajectories.csv` | Replicated annual enterprise states, government actions, welfare and spending |
| `tables/bellman_policy_map.csv` | Optimal government regime by year, current M count and previous regime |
| `tables/bellman_moran_summary.csv` | Across-path annual strategy shares, welfare and spending |

The Bellman recursion chooses the government's annual policy regime. The within-year transition remains the finite-population Moran–Fermi process. The current extension uses fixed baseline payoff parameters; it does not yet incorporate stochastic oil/coal price states into the Bellman state space.
