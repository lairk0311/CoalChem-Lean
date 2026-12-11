"""Song (2025) enterprise-government competition game for the V3.9 Moran benchmark.

Reproduces the payoff structure of chapter 6 of the doctoral thesis
"Research on the competitiveness of coal-to-liquid and coal-to-gas
enterprises from the perspective of national energy security" (Song Meihui,
University of Science and Technology Beijing, 2025).

Enterprise strategies: {upgrade competitiveness (T), keep status quo (K)}.
Government strategies: {support, no support}.  Section 6.4 calibration is
used verbatim; two implementation choices not published by the thesis
(government selection intensity and revision period) are flagged below.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


def logistic(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 700.0)))
    ez = math.exp(max(z, -700.0))
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class SongGameParams:
    """Chapter 6 payoff structure with the section 6.4 calibration."""

    n_firms: int = 50                # population size N of section 6.4
    delta_R: float = 0.15            # base payoff advantage of upgrading
    alpha: float = 0.30              # policy tilt coefficient
    S1: float = 0.25                 # government support payoff
    P1: float = 0.10                 # negative impact when unsupported
    delta_C: float = 0.20            # extra cost of upgrading
    delta_V: float = 0.18            # per-firm contribution to government (V1 + D1)
    I1: float = 0.12                 # government incentive / spillover effect
    C2: float = 0.15                 # policy implementation cost
    E2: float = 0.08                 # return on redeployed fiscal savings
    L1: float = 0.20                 # energy-security loss coefficient of no support
    beta_gov: float = 5.0            # ASSUMED: government selection intensity
    gov_revision_period: int = 100   # ASSUMED: government adjusts every T steps
    initial_upgrade_share: float = 0.5
    initial_support_prob: float = 0.6

    def enterprise_payoff_T(self, y: float) -> float:
        """Thesis eq. (6-5): U1 = dR + y * dS - dC with dS = (1 - alpha) * S1."""
        return self.delta_R + y * (1.0 - self.alpha) * self.S1 - self.delta_C

    def enterprise_payoff_K(self, y: float) -> float:
        """Thesis eq. (6-6): U2 = y * (alpha * S1 + P1) - P1."""
        return y * (self.alpha * self.S1 + self.P1) - self.P1

    def enterprise_payoff_gap(self, y: float) -> float:
        """Fermi argument U_T - U_K; constant in i for this symmetric game."""
        return self.enterprise_payoff_T(y) - self.enterprise_payoff_K(y)

    def government_payoff_support(self, x: float) -> float:
        """Thesis eq. (6-7): V1 = x * dV + I1 - C2."""
        return x * self.delta_V + self.I1 - self.C2

    def government_payoff_no_support(self, x: float) -> float:
        """Thesis eq. (6-8): V2 = E2 - (1 - x) * L1."""
        return self.E2 - (1.0 - x) * self.L1

    def government_support_prob(self, x: float) -> float:
        """Thesis eq. (6-15)/(6-17): logit best response of the government."""
        diff = self.government_payoff_support(x) - self.government_payoff_no_support(x)
        return logistic(self.beta_gov * diff)

    def as_dict(self) -> dict:
        return {
            "n_firms": self.n_firms, "delta_R": self.delta_R, "alpha": self.alpha,
            "S1": self.S1, "P1": self.P1, "delta_C": self.delta_C,
            "delta_V": self.delta_V, "I1": self.I1, "C2": self.C2,
            "E2": self.E2, "L1": self.L1, "beta_gov": self.beta_gov,
            "gov_revision_period": self.gov_revision_period,
            "initial_upgrade_share": self.initial_upgrade_share,
            "initial_support_prob": self.initial_support_prob,
        }
