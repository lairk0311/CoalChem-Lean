"""Finite-project revision game for contracted incremental diesel supply.

A state is the set of contracted plants. Revisions are asynchronous; price paths
are external, and the distribution over all contract states is propagated exactly.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Dispatch:
    """Rows are contract masks (bit i = plant i), columns are projects."""

    signed: np.ndarray
    certified_daily: np.ndarray  # qualified contracted diesel headroom in t/day
    offer: np.ndarray  # physically available additional diesel t/event
    allocated: np.ndarray  # called tonnes after rationing the common gap
    demand_t: float


class CapacityGame:
    """Operating projects with common per-unit costs and project-specific headroom."""

    def __init__(self, capacities, diesel_shares, normal_loads, response_days, *,
                 operating_days=330, maintenance_cost=2.0, choice_scale=0.80,
                 call_probability=0.12):
        vectors = [np.array(x, dtype=float, copy=True) for x in
                   (capacities, diesel_shares, normal_loads, response_days)]
        capacities, shares, loads, lags = vectors
        if capacities.ndim != 1 or not 1 <= capacities.size <= 12:
            raise ValueError("Exact enumeration supports one to twelve projects.")
        if any(x.shape != capacities.shape or not np.isfinite(x).all() for x in vectors):
            raise ValueError("All project vectors need the same shape and finite entries.")
        if (np.any(capacities <= 0) or np.any(lags < 0) or
                np.any((shares < 0) | (shares > 1)) or np.any((loads < 0) | (loads > 1))):
            raise ValueError("Invalid capacity, response time, diesel yield or normal load.")
        if (not np.isfinite([operating_days, maintenance_cost, choice_scale, call_probability]).all()
                or not 0 < operating_days <= 366 or maintenance_cost < 0 or choice_scale <= 0
                or not 0 <= call_probability <= 1):
            raise ValueError("Invalid operating days, annual cost, choice scale or call probability.")
        self.capacities = capacities
        self.response_days = lags
        self.maintenance_cost = maintenance_cost  # CNY/year per t/year of nameplate
        self.choice_scale = choice_scale  # same units as maintenance_cost
        self.call_probability = call_probability
        self.daily_headroom = capacities / operating_days * (1.0 - loads) * shares

        self._projects = np.arange(capacities.size)
        bits = 1 << self._projects
        states = np.arange(1 << capacities.size)[:, None]
        self.signed = (states & bits) != 0
        self._with_project = states | bits
        self._opposite = states ^ bits

    def physical(self, window_days, demand_t, unavailable=None):
        """Allocate the event gap proportionately to nonnegative, qualified offers.

        An unexpected outage affects this event's offers and dispatch. The
        certificate and signed status were established before the event.
        """
        if not np.isfinite([window_days, demand_t]).all() or window_days <= 0 or demand_t < 0:
            raise ValueError("The event window must be positive and demand finite and nonnegative.")
        remaining_days = np.maximum(window_days - self.response_days, 0.0)
        certified = self.signed * (self.daily_headroom * (remaining_days > 0))
        offers = certified * remaining_days
        if unavailable is not None:
            if (isinstance(unavailable, bool) or not isinstance(unavailable, Integral)
                    or not 0 <= unavailable < self.capacities.size):
                raise ValueError("Unavailable must be a valid project index.")
            offers[:, unavailable] = 0.0
        totals = offers.sum(axis=1)
        proportion = np.divide(demand_t, totals, out=np.ones_like(totals), where=totals > 0)
        allocated = offers * np.minimum(proportion, 1.0)[:, None]
        return Dispatch(self.signed, certified, offers, allocated, float(demand_t))

    def simulate(self, dispatch, price_margins, capacity_rate, output_rate):
        """Return ending contract-state probabilities [price path, year, mask].

        Each year N independent opportunities pick a uniformly random project,
        with replacement. At each opportunity the plant compares N and M,
        including itself in the order book under M. Profits common to those
        choices cancel. The logit scale is per unit of annual nameplate capacity.
        """
        margins = np.asarray(price_margins, dtype=float)
        if margins.ndim != 2 or 0 in margins.shape or not np.isfinite(margins).all():
            raise ValueError("price_margins must be a finite [path, year] array.")
        if not np.isfinite([capacity_rate, output_rate]).all() or min(capacity_rate, output_rate) < 0:
            raise ValueError("Both support rates must be finite and nonnegative.")
        if dispatch.signed is not self.signed:
            raise ValueError("Use the dispatch from this game's physical configuration.")

        # Both ends of the edge (current N or current M) have the same payoff
        # from choosing M. Take project i's order in mask (state union {i}).
        certified = dispatch.certified_daily[self._with_project, self._projects]
        orders = dispatch.allocated[self._with_project, self._projects]
        margin_weight = self.call_probability * orders / self.capacities
        fixed_payoff = capacity_rate * certified / self.capacities - self.maintenance_cost
        probability = np.zeros((len(margins), len(self.signed)))
        probability[:, 0] = 1.0
        result = np.empty((*margins.shape, len(self.signed)))
        for year in range(margins.shape[1]):
            gain = fixed_payoff + margin_weight * (margins[:, year, None, None] + output_rate)
            choose_m = expit(gain / self.choice_scale) * (certified > 0)
            # Entry and renewal weigh the same target state. Add mass arriving
            # from the neighbouring mask and staying in the current mask.
            weights = np.where(self.signed, choose_m, 1.0 - choose_m) / self.capacities.size
            stay = weights.sum(axis=-1)
            for _ in self._projects:
                arriving = np.einsum("psi,psi->ps", probability[:, self._opposite], weights)
                probability = probability * stay + arriving
            result[:, year, :] = probability
        return result

