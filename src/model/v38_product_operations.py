"""Annual product-fleet accounts with optional idling, restart and permanent economic exit.

All decision values are CNY per t/year of nameplate. An annual review occurs
at the previous December close, before this year's prices/call are realized.
"""
from dataclasses import dataclass
from datetime import date
import json

import numpy as np
import pandas as pd

from .industry_v36 import IndustryConfig
from src.simulation.v38_product_calendar import ROOT, CONFIG, annual_shortfall


@dataclass(frozen=True)
class ProductConfig(IndustryConfig):
    # Given product-nameplate convention. Can be reduced in a yield sensitivity.
    product_share: float = 1.


@dataclass(frozen=True)
class ProductState:
    closed: np.ndarray
    load: np.ndarray
    loss: np.ndarray


class ProductOperations:
    def __init__(self, projects, years, days, chain, config=None):
        self.projects = tuple(projects)
        self.years = tuple(map(int, years))
        self.days = int(days)
        self.cfg = config or ProductConfig()
        c = self.cfg
        if days != self.days or not 0 < days <= 184 or not 0 < c.discount < 1:
            raise ValueError("Use a positive July window within the calendar year and discount below one.")
        if not 0 < c.product_share <= 1 or not 0 <= c.call_probability <= 1:
            raise ValueError("Invalid product share or planning probability.")
        self.K = np.array([p.capacity_wan_tpy * 10_000. for p in projects])
        gap = annual_shortfall(json.loads(CONFIG.read_text(encoding="utf-8"))["national_balance_wan_tpy"])
        if np.sum(self.K) > gap * 10_000:
            raise ValueError("For this national-shortage model all feasible supply must fit the gap.")
        table = pd.read_csv(ROOT / "experiments/v34/projects.csv").set_index("project_id")
        params = table.reindex([p.project_id for p in projects])
        ref = params.normal_load.fillna(.90).to_numpy()
        self.lag = params.response_days.fillna(5.).to_numpy()
        self.level = np.array([np.zeros_like(ref), ref * c.low_factor, ref, np.ones_like(ref)])
        self.action_load = np.concatenate((self.level, self.level))
        self.action_to_load = np.tile(np.arange(len(self.level)), 2)
        self.curve = c.reference_margin / ref
        self.edges, self.centers, self.transition = map(np.asarray, chain)
        self._continuations = {}
        self.calendar = []
        for year in self.years:
            jan, july = date(year, 1, 1), date(year, 7, 1)
            length = (date(year + 1, 1, 1) - jan).days
            service = np.array([p.service_days(jan, length) for p in projects])
            event = np.array([p.service_days(july, self.days) for p in projects])
            entered = np.array([p.entry_date is not None and p.entry_date.year == year for p in projects])
            self.calendar.append((service, event, entered))

    def start(self, n_paths):
        initial = np.array([p.group == "incumbent" for p in self.projects])
        load = np.broadcast_to(initial * self.level[2], (n_paths, len(initial))).copy()
        return ProductState(np.zeros_like(load, dtype=bool), load, np.zeros_like(load, dtype=bool))

    def _event(self, margin, u, days, certificate=None):
        """Market ramps when worth activation; prepared contracts can mobilise earlier.

        Volumes are per unit of annual nameplate. The contract pays only on
        feasible headroom over voluntary dispatch, capped by the ex ante certificate.
        """
        c = self.cfg
        cold = u == 0.
        lead = self.lag + c.cold_restart_days * cold
        ready = np.maximum(0., days - lead)
        free = np.maximum(0., ready - c.market_extra_days)
        head = (1. - u) * c.product_share / 365.
        marginal = margin - .5 * self.curve * (1. + u)
        activation = c.event_switch_cost * (1. - u) + c.event_restart_cost * cold
        free_offer = head * free
        market = np.where(free_offer * marginal > activation, free_offer, 0.)
        market_profit = np.maximum(0., free_offer * marginal - activation)
        spare = np.maximum(0., head * ready - market)
        if certificate is not None:
            spare = np.minimum(spare, certificate * self.days)
        extra_cost = np.where((market == 0) & (spare > 0), activation, 0.)
        return market, market_profit, spare, spare * marginal - extra_cost

    def _options(self, forecast, event, service, window, a, s):
        """Cash before changing ordinary load for each candidate operating mode."""
        c, u = self.cfg, self.level
        annual = service / 365.
        profit = annual * (forecast * u - .5 * self.curve * u**2
                           - np.where(u > 0, c.active_fixed_cost, c.idle_fixed_cost))
        _, market_gain, extra, extra_gain = self._event(event, u, window)
        cert = extra / self.days
        fee = a * cert * annual
        keep = c.maintenance_cost * annual
        no_call_gain = fee - keep
        called_gain = no_call_gain + extra_gain + s * extra
        # N and M are separate actions even at the same operating load. The
        # year-end loss gate makes cash timing relevant to continuation value.
        allowed = (cert > 0.) & ((a > 0.) | (s > 0.))
        base = np.concatenate((profit, np.where(allowed, profit + no_call_gain, -np.inf)), axis=1)
        at_call = np.concatenate((profit + market_gain,
                                  np.where(allowed, profit + market_gain + called_gain, -np.inf)), axis=1)
        return base, at_call, np.concatenate((np.zeros_like(cert), cert), axis=1)

    def _continuation(self, a, s):
        """Stationary discounted firm values with an observed-loss exit gate.

        Future ordinary and July margins share the conditional-margin bin. Actual
        reviews use separate observable annual and event forecasts. Cash-loss
        gating in the stationary approximation is conditional on the call draw.
        """
        key = (float(a), float(s))
        if key in self._continuations:
            return self._continuations[key]
        c = self.cfg
        m = self.centers[:, None, None]
        short, called, _ = self._options(m, m, 365., self.days, a, s)
        prev, target = self.level[:, None, :], self.action_load[None, :, :]
        switch = c.switch_cost * abs(prev - target) + c.restart_cost * ((prev == 0) & (target > 0))
        no, yes = short[:, None] - switch, called[:, None] - switch
        prob = c.call_probability
        immediate = (1 - prob) * no + prob * yes if 0 < prob < 1 else (no if prob == 0 else yes)
        ev = np.zeros_like(short[:, :len(self.level)])
        loss_ev = ev.copy()
        for _ in range(2000):
            good, loss = ev[:, None, self.action_to_load], loss_ev[:, None, self.action_to_load]
            cont = ((1 - prob) * np.where(no < 0, loss, good)
                    + prob * np.where(yes < 0, loss, good))
            best = np.max(immediate + cont, axis=2)
            next_ev = c.discount * np.einsum("ij,jlp->ilp", self.transition, best)
            next_loss = c.discount * np.einsum("ij,jlp->ilp", self.transition, np.maximum(c.salvage, best))
            if np.max(abs(next_ev - ev)) < .001 and np.max(abs(next_loss - loss_ev)) < .001:
                break
            ev, loss_ev = next_ev, next_loss
        else:
            raise ArithmeticError("Firm continuation iteration failed to converge.")
        self._continuations[key] = next_ev, next_loss
        return next_ev, next_loss

    def step(self, state, t, panel, capacity_rate, delivery_rate):
        c = self.cfg
        n, j = state.load.shape
        prices = panel.prices
        def column(key):
            return np.asarray(prices[key][:, t], dtype=float)[:, None]
        a, s = (np.broadcast_to(np.asarray(v).reshape(-1, 1), (n, 1)) for v in (capacity_rate, delivery_rate))
        if np.any(a < 0) or np.any(s < 0):
            raise ValueError("Subsidy rates must be nonnegative.")
        days, window, entered = self.calendar[t]
        built = np.broadcast_to(days > 0, (n, j))
        annual_margin = np.broadcast_to(column("expected_margin"), (n, j)).copy()
        realized_margin = np.broadcast_to(column("realized_margin"), (n, j)).copy()
        for i in np.flatnonzero(entered):
            date_key = self.projects[i].entry_date.isoformat()
            try:
                forecast, realized = prices["opening_margins"][date_key]
            except KeyError as exc:
                raise ValueError(f"Include {date_key} in the price panel's opening_dates.") from exc
            annual_margin[:, i], realized_margin[:, i] = forecast, realized
        no, yes, cert = self._options(annual_margin[:, None], column("expected_event_margin")[:, None],
                                            days, window, a[:, None], s[:, None])
        # Commissioning delivers a plant configured for its reference load.
        # Departures from that load pay the ordinary adjustment cost.
        previous = np.where(entered, self.level[2], state.load)
        u = self.action_load
        switch = (c.switch_cost * abs(u - previous[:, None])
                  + c.restart_cost * ((previous[:, None] == 0) & (u > 0)))
        no = no - switch
        yes = yes - switch
        prob = c.call_probability
        objective = (1 - prob) * no + prob * yes if 0 < prob < 1 else (no if prob == 0 else yes)
        bins = np.searchsorted(self.edges[1:-1], column("expected_margin")[:, 0])
        for x, y in np.unique(np.column_stack((a, s)), axis=0):
            mask = (a[:, 0] == x) & (s[:, 0] == y)
            future, future_loss = self._continuation(x, y)
            good, loss = future[bins[mask]][:, self.action_to_load], future_loss[bins[mask]][:, self.action_to_load]
            objective[mask] += ((1 - prob) * np.where(no[mask] < 0, loss, good)
                                + prob * np.where(yes[mask] < 0, loss, good))
        best = objective.max(axis=1)
        exit_now = built & ~state.closed & ~entered & state.loss & (best < c.salvage)
        closed = state.closed | exit_now
        alive = built & ~closed
        pick = objective.argmax(axis=1)[:, None]
        def chosen(v):
            return np.take_along_axis(np.broadcast_to(v, objective.shape), pick, axis=1)[:, 0]
        load = chosen(u) * alive
        signed = (pick[:, 0] >= len(self.level)) & alive
        daily_cert = chosen(cert) * signed
        market, market_gain, extra, extra_gain = self._event(column("event_margin"), load, window, daily_cert)
        market *= alive
        extra *= signed
        regular = self.K * load * window / 365. * c.product_share
        fee = self.K * a * daily_cert * days / 365.
        bill = self.K * s * extra
        called = np.asarray(panel.called[:, t])[:, None]
        keep = self.K * c.maintenance_cost * signed * days / 365.
        ordinary = self.K * alive * (days / 365. * (realized_margin * load - .5 * self.curve * load**2
                             - np.where(load > 0, c.active_fixed_cost, c.idle_fixed_cost)) - chosen(switch))
        commercial = self.K * alive * market_gain
        fulfilled = self.K * signed * extra_gain
        cash = ordinary + fee - keep + called * (commercial + fulfilled + bill)
        state_next = ProductState(closed, load, (cash < 0) & alive)
        row = dict(built=built, alive=alive, entered=np.broadcast_to(entered,(n,j)),
                   exited=exit_now, idle=alive & (load == 0), signed=signed, load=load,
                   regular_t=regular, market_t=market * self.K, contract_t=extra * self.K,
                   total_t=regular + self.K * (market + extra), certificate_tpd=daily_cert * self.K,
                   capacity_payment_yuan=fee, delivery_payment_yuan=called * bill,
                   expected_spend_yuan=fee + prob * bill, readiness_cost_yuan=keep,
                   cash_yuan=cash, ordinary_cash_yuan=ordinary,
                   continuation_over_exit_per_tpy=np.where(alive | exit_now, best - c.salvage, np.nan),
                   prior_loss=state.loss, recovery_cash_yuan=self.K * exit_now * c.salvage)
        return state_next, row

