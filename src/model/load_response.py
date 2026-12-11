"""Endogenous ordinary loads and two-stage emergency diesel dispatch.

Prices and physical conditions are paired across strategies. Commercial orders
clear first; contracts cover only the residual gap with additional deliveries.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import expit

from .capacity_game import CapacityGame


@dataclass(frozen=True)
class LoadConfig:
    reference_margin: float = 400.0  # CNY per tonne of combined product
    low_factor: float = .70
    switch_cost: float = 75.0  # CNY per t/year nameplate per unit change in load
    restart_cost: float = 30.0  # CNY per t/year nameplate per ordinary restart
    diesel_premium: float = 600.0  # CNY per tonne of diesel during the event
    market_extra_days: float = 4.0
    cold_restart_days: float = 12.0
    event_switch_cost: float = 1.0
    event_restart_cost: float = 1.5
    maintenance_cost: float = 2.0
    choice_scale: float = .80
    call_probability: float = .12


@dataclass(frozen=True)
class LoadEvent:
    """All quantities are event tonnes, except daily certificates and load ratios.

    Project-level arrays are [path, year, plant]; state aggregates are
    [path, year, mask]; extra_by_plant is [path, year, mask, plant].
    """
    signed: np.ndarray
    demand_t: float
    unavailable: int | None
    normal_load: np.ndarray
    event_target_load: np.ndarray
    ordinary_diesel_t: np.ndarray
    market_offer_t: np.ndarray
    market_delivery_t: np.ndarray
    market_net_gain_yuan: np.ndarray
    certified_full_tpd: np.ndarray
    certified_tpd: np.ndarray
    full_contract_offer_t: np.ndarray
    extra_by_plant: np.ndarray
    extra_delivery_t: np.ndarray
    incremental_margin: np.ndarray
    extra_activation_cost: np.ndarray


def _allocate(offers, demand):
    totals = offers.sum(axis=-1, keepdims=True)
    share = np.divide(demand, totals, out=np.ones_like(totals), where=totals > 0)
    return offers * np.minimum(share, 1.)


class LoadResponseGame(CapacityGame):
    """Fixed project population; shutdown is a reversible operating state."""

    def __init__(self, projects, config=LoadConfig()):
        self.config = config
        self.reference_load = np.asarray(projects["normal_load"], dtype=float)
        self.operating_days = np.asarray(projects["operating_days"], dtype=float)
        self.diesel_share = np.asarray(projects["diesel_share"], dtype=float)
        if (not np.all(np.isfinite(self.operating_days))
                or np.any((self.operating_days <= 0) | (self.operating_days > 366))
                or np.any(self.reference_load <= 0)):
            raise ValueError("Reference loads and operating days must be positive.")
        if (not np.isfinite(list(vars(config).values())).all()
                or min(config.switch_cost, config.restart_cost, config.market_extra_days,
                       config.cold_restart_days, config.event_switch_cost,
                       config.event_restart_cost) < 0
                or config.reference_margin <= 0 or not 0 < config.low_factor < 1):
            raise ValueError("Invalid load-choice or event parameters.")
        super().__init__(
            projects["design_capacity_tpy"], self.diesel_share, self.reference_load,
            projects["response_days"], maintenance_cost=config.maintenance_cost,
            choice_scale=config.choice_scale, call_probability=config.call_probability,
        )
        self.curvature = config.reference_margin / self.reference_load
        self.levels = np.stack((np.zeros_like(self.reference_load),
                                config.low_factor * self.reference_load,
                                self.reference_load, np.ones_like(self.reference_load)))

    @staticmethod
    def _margins(margins):
        margins = np.asarray(margins, dtype=float)
        if margins.ndim != 2 or 0 in margins.shape or not np.isfinite(margins).all():
            raise ValueError("Expected finite margins with shape [path, year].")
        return margins

    def _surplus(self, margin, load):
        return (margin - .5 * self.curvature * load) * load

    def normal_loads(self, margins):
        """Annual myopic surplus choice with switching costs and restart hysteresis."""
        margins = self._margins(margins)
        result = np.empty((*margins.shape, self.capacities.size))
        previous = np.broadcast_to(self.reference_load, result[:, 0].shape)
        for year in range(margins.shape[1]):
            prices = margins[:, year, None, None]
            loads = np.broadcast_to(self.levels, (len(margins), *self.levels.shape))
            change = loads - previous[:, None, :]
            score = (self._surplus(prices, loads) - self.config.switch_cost * abs(change)
                     - self.config.restart_cost * ((previous[:, None, :] == 0) & (loads > 0)))
            best = np.argmax(score, axis=1)
            next_load = np.take_along_axis(loads, best[:, None, :], axis=1)[:, 0]
            stay_score = self._surplus(prices[:, 0], previous)
            previous = np.where(stay_score >= score.max(axis=1), previous, next_load)
            result[:, year] = previous
        return result

    def _commercial_orders(self, offer, gross, mobilisation, demand):
        """Maximise feasible strategic tonnes, then participation and net surplus.

        Each candidate subset shares orders in proportion to quoted volumes.
        A firm may decline if its order fails to cover indivisible mobilisation.
        Enumerating all subsets is tractable for seven plants and avoids
        discarding a viable small supplier when a large quote is rejected.
        """
        volumes = offer[:, :, None, :] * self.signed
        totals = volumes.sum(axis=-1)
        shares = np.minimum(np.divide(demand, totals, out=np.ones_like(totals),
                                      where=totals > 0), 1.)
        operating = gross[:, :, None, :] * shares[..., None]
        activated = (volumes > 0) & (shares[..., None] > 0)
        net = np.where(activated, operating - mobilisation[:, :, None, :], 0.)
        feasible = np.all(net >= 0., axis=-1)
        fill = np.where(feasible, np.minimum(totals, demand), -1.)
        fullest = fill == fill.max(axis=-1, keepdims=True)
        count = np.where(fullest, activated.sum(axis=-1), -1)
        broadest = count == count.max(axis=-1, keepdims=True)
        best = np.argmax(np.where(broadest, net.sum(axis=-1), -np.inf), axis=-1)
        chosen = best[:, :, None, None]
        delivery = np.take_along_axis(volumes * shares[..., None], chosen, axis=2)[:, :, 0]
        profit = np.take_along_axis(net, chosen, axis=2)[:, :, 0]
        unfilled = demand - np.take_along_axis(fill, best[:, :, None], axis=-1)[:, :, 0]
        return delivery, profit, unfilled

    def event(self, margins, base, window_days, demand_t, unavailable=None):
        """Price-taking market offers, followed by pro-rata additional contract orders.

        D is an incremental gap above ordinary output. An unexpected outage
        removes all event deliveries from that plant; the pre-event certificate
        and participation distribution are determined under healthy conditions.
        """
        margins = self._margins(margins)
        base = np.asarray(base, dtype=float)
        if (base.shape != (*margins.shape, self.capacities.size)
                or not np.isfinite(base).all() or np.any((base < 0) | (base > 1))):
            raise ValueError("Invalid ordinary load panel.")
        if not np.isfinite([window_days, demand_t]).all() or window_days <= 0 or demand_t < 0:
            raise ValueError("The window must be positive and the gap nonnegative.")
        if unavailable is not None and (isinstance(unavailable, bool)
                or not isinstance(unavailable, Integral) or unavailable not in self._projects):
            raise ValueError("Invalid outage project index.")
        config = self.config
        price = margins[:, :, None] + self.diesel_share * config.diesel_premium
        cold = base == 0
        lag = self.response_days + config.cold_restart_days * cold
        days_m = np.maximum(window_days - lag, 0.)
        days_n = np.maximum(window_days - lag - config.market_extra_days, 0.)
        operating_value = self._surplus(price, base)

        # Keeping the existing setting is first, so exact ties favour staying.
        choices = np.concatenate((base[:, :, None, :],
                                  np.broadcast_to(self.levels, (*margins.shape, *self.levels.shape))), axis=2)
        change = choices - base[:, :, None, :]
        alternatives = self._surplus(price[:, :, None, :], choices) - operating_value[:, :, None, :]
        gains = (alternatives * (days_n / self.operating_days)[:, :, None, :]
                 - config.event_switch_cost * change
                 - config.event_restart_cost * (cold[:, :, None, :] & (change > 0)))
        gains = np.where(change >= 0, gains, -np.inf)
        best = np.argmax(gains, axis=2)
        target = np.take_along_axis(choices, best[:, :, None, :], axis=2)[:, :, 0]
        target = np.where(self.diesel_share > 0, target, base)

        daily_diesel = self.capacities * self.diesel_share / self.operating_days
        market_offer = daily_diesel * (target - base) * days_n
        uncurtailed_extra = daily_diesel * ((1. - base) * (days_m - days_n)
                                            + (1. - target) * days_n)
        daily_product = self.capacities / self.operating_days
        gross_m = daily_product * (self._surplus(price, 1.) - operating_value) * days_m
        gross_n = daily_product * (self._surplus(price, target) - operating_value) * days_n
        activation_m = self.capacities * (config.event_switch_cost * (1. - base)
                                           + config.event_restart_cost * cold)
        activation_n = self.capacities * (config.event_switch_cost * (target - base)
                                           + config.event_restart_cost * (cold & (target > 0)))
        market, market_gain, remaining = self._commercial_orders(
            market_offer, gross_n, activation_n, demand_t)
        # Net ability after actual commercial sales, established when the
        # contract is posted. Use an exact zero when both technologies coincide.
        certificate = (uncurtailed_extra + (market_offer - market)) / window_days
        certified_tpd = np.einsum("pyi,si->pys", certificate, self.signed)
        ordinary_diesel = daily_diesel * base * window_days
        if unavailable is not None:
            ordinary_diesel[:, :, unavailable] = 0.
            market_offer[:, :, unavailable] = 0.
            uncurtailed_extra[:, :, unavailable] = 0.
            market, market_gain, remaining = self._commercial_orders(
                market_offer, gross_n, activation_n, demand_t)
        extra_offer = uncurtailed_extra + (market_offer - market)
        served_fraction = np.divide(market, market_offer, out=np.zeros_like(market),
                                    where=market_offer > 0)
        # Dollar margins include the scarcity premium and coproduct proceeds.
        difference = gross_m - served_fraction * gross_n
        unit_gain = np.divide(difference, extra_offer, out=np.zeros_like(extra_offer),
                              where=extra_offer > 0)
        activation = np.maximum(activation_m - (market > 0) * activation_n, 0.)
        # Roundoff at an exactly filled gap cannot trigger a fixed cost.
        rounding = 8 * np.finfo(float).eps * demand_t
        remaining = np.where(remaining > rounding, remaining, 0.)
        signed_extra = extra_offer[:, :, None, :] * self.signed
        orders = _allocate(signed_extra, remaining[:, :, None, None])
        return LoadEvent(self.signed, float(demand_t), unavailable, base, target,
                         ordinary_diesel, market_offer, market, market_gain,
                         certificate, certified_tpd, extra_offer,
                         orders, orders.sum(axis=-1), unit_gain, activation)

    def revision_probabilities(self, event, year, capacity_rate, output_rate):
        """Private annual gain per unit of nameplate and P(choose M | selected)."""
        cert = event.certified_full_tpd[:, year]
        # Both ends of each revision edge evaluate this plant's own order under M.
        orders = event.extra_by_plant[:, year][:, self._with_project, self._projects]
        sale_margin = event.incremental_margin[:, year, None, :] + output_rate
        activation = event.extra_activation_cost[:, year, None, :]
        event_gain = orders * sale_margin - (orders > 0) * activation
        gain = ((capacity_rate * cert[:, None, :] + self.call_probability * event_gain)
                / self.capacities - self.maintenance_cost)
        choose_m = expit(gain / self.choice_scale) * (cert > 0)[:, None, :]
        return gain, choose_m

    def recertify(self, probability, eligible):
        """Transfer each mask's mass to its annually admissible subset."""
        state = np.arange(len(self.signed))
        admissible_mask = state & (eligible @ (1 << self._projects))[:, None]
        admitted = np.zeros_like(probability)
        np.add.at(admitted, (np.arange(len(probability))[:, None], admissible_mask), probability)
        return admitted

    def revision_weights(self, choose_m):
        """For each destination mask, probability of selecting each final bit value."""
        weights = np.where(self.signed, choose_m, 1. - choose_m) / self.capacities.size
        return weights, weights.sum(axis=-1)

    def advance_revision(self, probability, weights, stay):
        """One asynchronous revision, with one uniformly chosen project."""
        arriving = np.einsum("psi,psi->ps", probability[:, self._opposite], weights)
        return probability * stay + arriving

    def simulate(self, event, capacity_rate, output_rate, initial_mask=0):
        """Exactly propagate one random revision per project on average each year."""
        if event.signed is not self.signed or event.unavailable is not None:
            raise ValueError("Participation requires this configuration's healthy event.")
        if not np.isfinite([capacity_rate, output_rate]).all() or min(capacity_rate, output_rate) < 0:
            raise ValueError("Support rates must be finite and nonnegative.")
        if (isinstance(initial_mask, bool) or not isinstance(initial_mask, Integral)
                or not 0 <= initial_mask < len(self.signed)):
            raise ValueError("Invalid initial contract mask.")
        n_paths, n_years, n_states = event.certified_tpd.shape
        probability = np.zeros((n_paths, n_states))
        probability[:, initial_mask] = 1.
        result = np.empty((n_paths, n_years, n_states))
        for year in range(n_years):
            eligible = event.certified_full_tpd[:, year] > 0
            probability = self.recertify(probability, eligible)
            _, choose_m = self.revision_probabilities(event, year, capacity_rate, output_rate)
            weights, stay = self.revision_weights(choose_m)
            for _ in self._projects:
                probability = self.advance_revision(probability, weights, stay)
            result[:, year] = probability
        return result
