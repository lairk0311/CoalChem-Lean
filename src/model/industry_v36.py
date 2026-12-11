"""Annual review of a finite fleet under an observable ordinary operating baseline.

Cash and closure values in the decision kernel are CNY per t/year of nameplate.
Reported cash is yuan. No realized future price enters a decision.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .load_response import LoadConfig, _allocate


@dataclass(frozen=True)
class IndustryConfig(LoadConfig):
    active_fixed_cost: float = 120.
    idle_fixed_cost: float = 60.
    salvage: float = 20.  # net recoverable value less closure expenditure, per t/year
    discount: float = 1 / 1.06
    planning_rival_participation: float = .5
    window_days: float = 30.
    demand_t: float = 20000.
    outage_index: int | None = None


def load_projects():
    projects = pd.read_csv(Path(__file__).resolve().parents[2] / "experiments/v34/projects.csv")
    projects["commission_year"] = [2016, 2009, 2018, 2015, 2017, 2009, 2020]
    projects["pipeline"] = False
    direct = projects.loc[projects.project_id == "shenhua_erdos", "diesel_share"].item()
    indirect = projects.loc[projects.project_id == "ningmei", "diesel_share"].item()
    # First full calendar year of commercial availability, conditional on completion.
    arrivals = pd.DataFrame([
        ("yitai_yili", "伊泰伊犁100万吨煤制油", 1_000_000, 0., 2028),
        ("yulin_direct", "国能榆林新增216万吨直接液化", 2_160_000, direct, 2030),
        ("hami", "国能哈密一阶段400万吨煤制油", 4_000_000, .8 * direct + .2 * indirect, 2031),
    ], columns=["project_id", "project_name", "design_capacity_tpy", "diesel_share", "commission_year"])
    arrivals["diesel_share_basis"] = ["unverified_finished_diesel_zero_for_eligibility",
                                       "scenario_existing_direct_proxy", "scenario_direct_indirect_mix"]
    arrivals["pipeline"] = True
    arrivals["normal_load"] = .9
    arrivals["operating_days"] = 330
    arrivals["response_days"] = 5
    projects = pd.concat([projects, arrivals], ignore_index=True)
    projects["first_unavailable_year"] = projects.commission_year + 30
    return projects


def _switch(previous, target, cfg):
    return (cfg.switch_cost * abs(target - previous)
            + cfg.restart_cost * ((previous == 0.) & (target > 0.)))


def _commercial(offers, gross, activation, demand):
    """V3.5 feasible-subset rule. Enumerate only observations failing full participation."""
    sales = _allocate(offers, demand)
    fraction = np.divide(sales, offers, out=np.zeros_like(sales), where=offers > 0)
    net = np.where(sales > 0, gross * fraction - activation, 0.)
    for row in np.flatnonzero(np.any(net < -1e-8, axis=1)):
        used = np.flatnonzero(offers[row] > 0)
        masks = _subsets(len(used))
        volume = masks * offers[row, used]
        allocated = _allocate(volume, demand)
        scale = np.divide(allocated, offers[row, used])
        gain = np.where(allocated > 0., gross[row, used] * scale - activation[row, used], 0.)
        feasible = np.all(gain >= -1e-8, axis=1)
        # Rank by covered tonnes, participants, then private net surplus.
        fill = np.where(feasible, np.minimum(volume.sum(axis=1), demand), -1.)
        broadest = np.where(fill == fill.max(), (allocated > 0).sum(axis=1), -1)
        chosen = np.argmax(np.where(broadest == broadest.max(), gain.sum(axis=1), -np.inf))
        sales[row, used] = allocated[chosen]
        net[row, used] = gain[chosen]
    return sales, np.maximum(net, 0.)


@lru_cache(maxsize=16)
def _subsets(n):
    # Rows in V3.5 bit order resolve exact ties identically.
    return (np.arange(1 << n)[:, None] & (1 << np.arange(n))) != 0


class _Fleet:
    def __init__(self, projects, config):
        self.cfg = config
        cols = ["design_capacity_tpy", "diesel_share", "normal_load", "operating_days", "response_days"]
        self.K, self.diesel, self.reference, self.days, self.lag = projects[cols].to_numpy(float).T
        if (not np.isfinite(projects[cols].to_numpy(float)).all()
                or np.any(self.K <= 0) or np.any((self.diesel < 0) | (self.diesel > 1))
                or np.any((self.reference <= 0) | (self.reference > 1))
                or np.any((self.days <= 0) | (self.days > 366)) or np.any(self.lag < 0)
                or not 1 <= len(projects) <= 12):
            raise ValueError("Invalid project capacities, operating days, yields, loads or lags.")
        self.levels = np.array([self.reference * 0, self.reference * config.low_factor,
                                self.reference, np.ones_like(self.reference)])
        self.curvature = config.reference_margin / self.reference
        self.fees = np.where(self.levels > 0., config.active_fixed_cost, config.idle_fixed_cost)
        self.i = np.arange(len(projects))
        self.Kday = self.K / self.days
        self.retire_year = projects.first_unavailable_year.to_numpy(int)
        self.start_year = projects.commission_year.to_numpy(int)
        self.is_pipeline = projects.pipeline.to_numpy(bool)
        self.openings = {}
        self.calendars = {}
        self.review_slots = self.i
        self.review_period = len(self.i)
        if "target_date" in projects:
            from .projects_v37 import opening_calendar
            for i, value in enumerate(projects.target_date):
                if pd.notna(value):
                    stamp = pd.Timestamp(value)
                    if stamp.year != self.start_year[i]:
                        raise ValueError("Target date must fall in the commissioning year.")
                    if (stamp.month, stamp.day) != (1, 1):
                        self.openings.setdefault(stamp.year, []).append((i, stamp.date().isoformat()))
            self.calendars = {year: opening_calendar(projects, year) for year in set(self.start_year)}
            self.review_slots = projects.review_slot.to_numpy(int)
            self.review_period = int(projects.review_period.iloc[0])
            if (len(np.unique(self.review_slots)) != len(self.i)
                    or np.any((self.review_slots < 0) | (self.review_slots >= self.review_period))):
                raise ValueError("Use distinct positions in the common review rotation.")
        if np.any(self.retire_year <= self.start_year):
            raise ValueError("Retirement must follow commissioning.")

    def ordinary(self, margin, u):
        return margin * u - .5 * self.curvature * u**2

    def book(self, margin, base, available):
        """Commercial sales/profit, residual physical offer, unit margin and incremental mobilisation."""
        cfg = self.cfg
        alive = available & (self.diesel > 0)
        cold = base == 0.
        ready_days = np.maximum(0., cfg.window_days - self.lag - cfg.cold_restart_days * cold)
        market_days = np.maximum(0., ready_days - cfg.market_extra_days)
        price = margin[:, None] + self.diesel * cfg.diesel_premium
        baseline = self.ordinary(price, base)
        options = np.broadcast_to(self.levels, (len(base), *self.levels.shape))
        moves = options - base[:, None, :]
        increment = self.ordinary(price[:, None, :], options) - baseline[:, None, :]
        profit = (increment * (market_days / self.days)[:, None, :] - cfg.event_switch_cost * moves
                  - cfg.event_restart_cost * (cold[:, None, :] & (moves > 0)))
        profit = np.where(moves >= 0, profit, -np.inf)
        best = np.argmax(profit, axis=1)
        target = np.where((profit.max(axis=1) > 0.) & alive, self.levels[best, self.i], base)
        raise_to = target - base
        market_offer = self.Kday * self.diesel * raise_to * market_days * alive
        gross_n = self.Kday * (self.ordinary(price, target) - baseline) * market_days
        activate_n = self.K * (cfg.event_switch_cost * raise_to + cfg.event_restart_cost * (cold & (raise_to > 0)))
        market, market_gain = _commercial(market_offer, gross_n, activate_n, cfg.demand_t)
        # Algebraic decomposition avoids spurious tiny certificates at zero headroom.
        extra = (self.Kday * self.diesel * ((1 - base) * (ready_days - market_days)
                                             + (1 - target) * market_days)
                 + (market_offer - market)) * alive
        extra = np.maximum(extra, 0.)
        served = np.divide(market, market_offer, out=np.zeros_like(market), where=market_offer > 0)
        gross_m = self.Kday * (self.ordinary(price, 1.) - baseline) * ready_days
        unit = np.divide(gross_m - served * gross_n, extra, out=np.zeros_like(base), where=extra > 0)
        activate_m = self.K * (cfg.event_switch_cost * (1 - base) + cfg.event_restart_cost * cold)
        activation = np.maximum(activate_m - (market > 0) * activate_n, 0.)
        gap = np.maximum(cfg.demand_t - market.sum(axis=1), 0.)
        gap[gap < 8 * np.finfo(float).eps * cfg.demand_t] = 0.
        return market, market_gain, extra, unit, activation, gap

    def offer_values(self, book, rivals, rates, coverage=1.):
        """Each focal plant considers signing while holding rivals' declarations fixed."""
        _, _, extra, unit, activation, gap = book
        proposed = extra * rivals
        total = proposed.sum(axis=1, keepdims=True) - proposed + extra
        fraction = np.divide(gap[:, None], total, out=np.zeros_like(total), where=total > 0)
        order = extra * np.minimum(fraction, 1.)
        a, s = rates
        gain = (coverage * a * extra / self.cfg.window_days
                + self.cfg.call_probability * (order * (unit + s) - (order > 0) * activation)) / self.K
        return gain - coverage * self.cfg.maintenance_cost


def _best_load(score, previous):
    """Ties preserve the previous load, then prefer the lower ordinary load."""
    best = score.argmax(axis=-2)
    prior = np.take_along_axis(score, previous[..., None, :], axis=-2).squeeze(axis=-2)
    return np.where(prior >= score.max(axis=-2), previous, best)


def _chain_arrays(chain):
    if chain is None:
        from .v36_prices import margin_chain
        chain = margin_chain()
    edges, centers, trans = map(np.asarray, chain)
    n = len(centers)
    if (edges.shape != (n+1,) or edges[0] != -np.inf or edges[-1] != np.inf
            or np.any(np.diff(edges) <= 0) or trans.shape != (n,n) or not np.isfinite(centers).all()
            or not np.isfinite(trans).all() or np.any(trans < 0)
            or not np.allclose(trans.sum(axis=-1), 1.)):
        raise ValueError("Expected ordered price bins and row-stochastic annual transitions.")
    return edges, centers, trans


def _future_values(fleet, centers, trans, horizon, rates):
    """Finite-lived price/load Bellman, using stationary rival quotes for remote years only.

    Each future annual offer is priced against the full design roster, with
    reference-load incumbents choosing their ordinary quote and a fractional
    anticipated rival participation. Operating plans are set by the independent
    ordinary-business problem before the reserve election. At the actual
    annual review we replace reference rivalry by the surviving firms' bids.
    """
    f, cfg, l = fleet, fleet.cfg, fleet.levels
    g, n = len(centers), len(f.K)
    flow = f.ordinary(centers[:, None, None], l) - f.fees
    switch = _switch(l[:, None, :], l[None, :, :], cfg)
    normal_ref = np.argmax(flow - switch[2], axis=1)
    reference = l[normal_ref, f.i]
    forecast_m = np.zeros((g, 4, n))
    commercial = np.zeros_like(forecast_m)
    eligible = np.zeros_like(forecast_m, dtype=bool)
    live = np.ones_like(reference, dtype=bool)
    for i in np.flatnonzero(f.diesel > 0):
        for b in range(4):
            base = reference.copy()
            base[:, i] = l[b, i]
            book = f.book(centers, base, live)
            commercial[:, b, i] = cfg.call_probability * book[1][:, i] / f.K[i]
            eligible[:, b, i] = book[2][:, i] > 0
            forecast_m[:, b, i] = f.offer_values(book, cfg.planning_rival_participation, rates)[:, i]
    # next_*[r] = discounted expected continuation after using one of r remaining years.
    size = (horizon + 1, g, 4, n)
    next_ord = np.zeros(size)
    next_board = np.zeros(size)
    ordinary = np.full((g, 4, n), cfg.salvage)
    board = ordinary.copy()
    for r in range(1, horizon + 1):
        next_ord[r] = cfg.discount * np.einsum("ab,bli->ali", trans, ordinary)
        next_board[r] = cfg.discount * np.einsum("ab,bli->ali", trans, board)
        options = (flow + next_ord[r])[:, None, :, :] - switch[None, :, :, :]
        prev = np.broadcast_to(np.arange(4)[None, :, None], (g, 4, n))
        choice = _best_load(options, prev)
        ordinary = np.maximum(options.max(axis=2), cfg.salvage)
        m = np.arange(g)[:, None, None]
        pi = f.i[None, None, :]
        n_value = (flow + commercial + next_board[r])[m, choice, pi] - switch[prev, choice, pi]
        gain = forecast_m[m, choice, pi]
        qualifies = eligible[m, choice, pi]
        m_value = np.where(qualifies, n_value + gain, -np.inf)
        sign = (expit(gain / cfg.choice_scale) * qualifies
                * (m_value >= cfg.salvage))
        sign = np.where((n_value < cfg.salvage) & (m_value >= cfg.salvage), 1., sign)
        board = np.maximum(n_value + sign * gain, cfg.salvage)
    return next_ord, next_board


def _validate(config, annual, uniforms, n):
    if (not all(np.isfinite(x).all() for x in annual)
            or any(x.shape != annual[0].shape for x in annual)
            or annual[0].ndim != 2 or 0 in annual[0].shape
            or uniforms.shape != (*annual[0].shape, n)
            or not np.isfinite(uniforms).all() or np.any((uniforms < 0) | (uniforms >= 1))):
        raise ValueError("Expected matching finite [path,year] panels and [path,year,plant] uniform draws.")
    _validate_config(config, n)


def _validate_config(config, n):
    if ((config.outage_index is not None and config.outage_index not in range(n))
            or not 0 < config.discount <= 1 or config.window_days <= 0 or config.demand_t < 0
            or not 0 <= config.call_probability <= 1 or config.choice_scale <= 0
            or not 0 <= config.planning_rival_participation <= 1
            or min(config.maintenance_cost, config.active_fixed_cost, config.idle_fixed_cost,
                   config.switch_cost, config.restart_cost, config.event_switch_cost,
                   config.event_restart_cost, config.market_extra_days, config.cold_restart_days) < 0
            or not 0 < config.low_factor < 1 or config.reference_margin <= 0
            or not all(np.isfinite(v) for v in vars(config).values() if v is not None)):
        raise ValueError("Invalid review, event, or cost parameters.")


@dataclass(frozen=True)
class FleetState:
    """Beginning-of-year fleet context after the preceding annual review."""

    alive: np.ndarray
    signed: np.ndarray
    load_index: np.ndarray
    year: int

    def take(self, rows):
        """Select path rows, retaining their common review year."""
        return FleetState(self.alive[rows], self.signed[rows], self.load_index[rows], self.year)


_RESULT_FLAGS = ("alive", "signed", "commissioned", "closed", "declined_entry", "retired", "eligible")
_RESULT_FLOWS = (
    "load", "market_t", "contract_t", "potential_market_t", "potential_contract_t",
    "certificate_tpd", "ordinary_cash_yuan", "market_cash_yuan", "contract_cash_yuan",
    "capacity_payment_yuan", "delivery_payment_yuan", "readiness_cost_yuan",
    "adjustment_cost_yuan", "fixed_cost_yuan", "liquidation_cash_yuan",
    "value_over_exit", "gain_M_minus_N", "operating_fraction",
)


def _new_results(shape):
    result = {key: np.empty(shape, dtype=bool) for key in _RESULT_FLAGS}
    result.update({key: np.empty(shape) for key in _RESULT_FLOWS})
    return result


class _AnnualIndustry:
    """A fleet and tariff menu with cached continuation values for annual reviews."""

    def __init__(self, projects, first_year, rate_menu, config, margin_chain):
        self.fleet = _Fleet(projects, config)
        _validate_config(config, len(self.fleet.i))
        self.first_year = int(first_year)
        self.rates = np.asarray(rate_menu, dtype=float)
        if (self.rates.ndim != 2 or self.rates.shape[1] != 2 or not len(self.rates)
                or not np.isfinite(self.rates).all() or np.any(self.rates < 0)):
            raise ValueError("A tariff menu needs finite nonnegative (capacity, delivery) pairs.")
        self.edges, centers, transition = _chain_arrays(margin_chain)
        self.horizon = int(max(0, (self.fleet.retire_year
                                   - np.maximum(self.first_year, self.fleet.start_year)).max()))
        self.values = tuple(_future_values(self.fleet, centers, transition, self.horizon, rates)
                            for rates in self.rates)

    def initial_state(self, n_paths, initial_signed=None):
        f = self.fleet
        incumbent = (f.start_year < self.first_year) & (self.first_year < f.retire_year)
        shape = (n_paths, len(f.i))
        alive = np.broadcast_to(incumbent, shape).copy()
        signed = np.zeros(shape, dtype=bool)
        if initial_signed is not None:
            declarations = np.asarray(initial_signed)
            if declarations.shape not in ((len(f.i),), shape) or not np.isin(declarations, [0, 1]).all():
                raise ValueError("Initial signed declarations need an indicator per plant, optionally per path.")
            if np.any(declarations.astype(bool) & ~(incumbent & (f.diesel > 0))):
                raise ValueError("Only incumbent plants with a diesel share can declare initial contracts.")
            signed[:] = declarations
        # Pre-horizon assets use the reference load; entrants start cold.
        return FleetState(alive, signed, np.where(alive, 2, 0), self.first_year)

    def step(self, state, year, expected_margin, realized_margin, event_margin, called,
             uniforms, policy=0, *, expected_event_margin=None, opening_margins=None):
        """Advance a given state without mutating it.

        Prices and calls are [path], uniforms are [path,plant]. A policy index
        may be scalar or [path], letting the government choose separately on
        each path. Only forecasts and revision draws enter the firm's review.
        """
        ep = np.asarray(expected_margin, dtype=float)
        rp = np.asarray(realized_margin, dtype=float)
        ev = np.asarray(event_margin, dtype=float)
        ee = ep if expected_event_margin is None else np.asarray(expected_event_margin, dtype=float)
        raw_calls = np.asarray(called)
        if not np.isin(raw_calls, [0, 1]).all():
            raise ValueError("Call indicators must be zero or one.")
        call = raw_calls.astype(bool)
        draws = np.asarray(uniforms, dtype=float)
        n = len(self.fleet.i)
        if (year != state.year or year < self.first_year or ep.ndim != 1 or not len(ep)
                or any(a.shape != ep.shape or not np.isfinite(a).all() for a in (ep, rp, ev, ee, call))
                or draws.shape != (len(ep), n) or not np.isfinite(draws).all()
                or np.any((draws < 0) | (draws >= 1))
                or any(a.shape != draws.shape for a in (state.alive, state.signed, state.load_index))):
            raise ValueError("One annual step needs the next review year and matching finite fleet and price rows.")
        choice = np.asarray(policy)
        if (choice.shape not in ((), ep.shape) or choice.dtype.kind not in "iu"
                or np.any(choice < 0) or np.any(choice >= len(self.rates))):
            raise ValueError("Supply one valid integer menu index per path, or a scalar index.")
        op_ep, op_rp = ep[:, None], rp[:, None]
        if year in self.fleet.openings:
            op_ep = np.broadcast_to(op_ep, draws.shape).copy()
            op_rp = np.broadcast_to(op_rp, draws.shape).copy()
            for i, start in self.fleet.openings[year]:
                if opening_margins is None or start not in opening_margins:
                    raise ValueError(f"Missing post-opening price interval for {start}.")
                forecast, settled = map(np.asarray, opening_margins[start])
                if any(v.shape != ep.shape or not np.isfinite(v).all() for v in (forecast, settled)):
                    raise ValueError("Opening-period margins must match the annual price paths.")
                op_ep[:, i], op_rp[:, i] = forecast, settled
        if choice.ndim == 0:
            return self._step_one(state, year, ep, op_ep, op_rp, ev, ee, call, draws, int(choice))
        result = _new_results(draws.shape)
        load_index = np.empty_like(state.load_index)
        for index in np.unique(choice):
            rows = choice == index
            onward, settled = self._step_one(
                state.take(rows), year, ep[rows], op_ep[rows], op_rp[rows], ev[rows], ee[rows],
                call[rows], draws[rows], index
            )
            for key, outcome in settled.items():
                result[key][rows] = outcome
            load_index[rows] = onward.load_index
        return FleetState(result["alive"], result["signed"], load_index, year + 1), result

    def _step_one(self, previous, year, ep, op_ep, op_rp, ev, ee, calls, uniforms, policy):
        f = self.fleet
        cfg = f.cfg
        rates = self.rates[policy]
        capacity_rate, delivery_rate = rates
        ordinary_tail, board_tail = self.values[policy]
        alive = previous.alive.copy()
        signed = previous.signed.copy()
        prev_idx = previous.load_index
        p, n = alive.shape
        retired = alive & (year >= f.retire_year)
        alive &= ~retired
        entering = np.broadcast_to(f.start_year == year, alive.shape)
        coverage, by_call = f.calendars.get(year, (np.ones(n), np.ones(n, dtype=bool)))
        coverage = np.where(year < f.start_year, 0., coverage)
        alive |= entering
        signed &= alive
        r = np.clip(f.retire_year - year, 0, self.horizon)
        state = np.searchsorted(self.edges[1:-1], ep, side="right")[:, None, None]
        lidx = np.arange(4)[None, :, None]
        prev = f.levels[prev_idx, f.i]
        move = _switch(prev[:, None, :], f.levels, cfg)
        current = coverage * (f.ordinary(op_ep[:, None, :], f.levels) - f.fees) - move
        before = ordinary_tail[r, state, lidx, f.i]
        idx = _best_load(current + before, prev_idx)
        load = f.levels[idx, f.i]
        unit_cost = move[np.arange(p)[:, None], idx, f.i]
        continuation = board_tail[r, state[:, 0], idx, f.i]
        ordinary_value = current[np.arange(p)[:, None], idx, f.i] + continuation
        exited = np.zeros_like(alive)
        value_over_exit = np.full(alive.shape, np.nan)
        gain_M_minus_N = np.full(alive.shape, np.nan)
        book = f.book(ee, load, alive & by_call)
        signed &= book[2] > 0
        # Previous declarations stand until revised. Remove an exiting plant's
        # ordinary and reserve quotes before the next project's decision.
        order = np.argsort((f.review_slots - (int(year) - 2027)) % f.review_period)
        for i in order:
            if not alive[:, i].any():
                continue
            gain = f.offer_values(book, signed, rates, coverage)[:, i]
            eligible = book[2][:, i] > 0
            vn = ordinary_value[:, i] + cfg.call_probability * book[1][:, i] / f.K[i]
            vm = np.where(eligible, vn + gain, -np.inf)
            best = np.maximum(vn, vm)
            value_over_exit[:, i] = np.where(alive[:, i], best - cfg.salvage, np.nan)
            gain_M_minus_N[:, i] = np.where(alive[:, i] & eligible, gain, np.nan)
            closing = alive[:, i] & (best < cfg.salvage)
            exited[:, i] = closing
            alive[:, i] &= ~closing
            p_m = expit(gain / cfg.choice_scale)
            signed[:, i] = (alive[:, i] & eligible & (vm >= cfg.salvage)
                            & ((vn < cfg.salvage) | (uniforms[:, i] < p_m)))
            if closing.any():
                changed = f.book(ee[closing], load[closing], alive[closing] & by_call)
                for field, new in zip(book, changed):
                    field[closing] = new
                signed &= book[2] > 0
        certified = signed * book[2] / cfg.window_days
        actual_available = alive & by_call
        if cfg.outage_index is not None:
            actual_available[:, cfg.outage_index] = False
        realized_book = (book if cfg.outage_index is None and np.array_equal(ev, ee)
                         else f.book(ev, load, actual_available))
        market, market_gain, extra, unit, activation, gap = realized_book
        # Respect both the accredited tender and actual incremental headroom.
        firm_offer = np.minimum(extra * signed, certified * cfg.window_days)
        contract = _allocate(firm_offer, gap[:, None])
        occurred = calls[:, None]
        live_load = load * alive
        fixed = f.fees[idx, f.i] * f.K * alive * coverage
        move_cost = unit_cost * f.K * alive
        ordinary_cash = f.ordinary(op_rp, live_load) * f.K * coverage - fixed - move_cost
        result = {
            "alive": alive, "signed": signed, "closed": exited & ~entering, "commissioned": entering,
            "declined_entry": exited & entering, "retired": retired, "eligible": book[2] > 0,
            "load": live_load, "market_t": market * occurred, "contract_t": contract * occurred,
            "potential_market_t": market, "potential_contract_t": contract, "certificate_tpd": certified,
            "ordinary_cash_yuan": ordinary_cash, "market_cash_yuan": market_gain * occurred,
            "contract_cash_yuan": (contract * unit - (contract > 0) * activation) * occurred,
            "capacity_payment_yuan": capacity_rate * certified * coverage,
            "delivery_payment_yuan": delivery_rate * contract * occurred,
            "readiness_cost_yuan": cfg.maintenance_cost * f.K * signed * coverage, "adjustment_cost_yuan": move_cost,
            "fixed_cost_yuan": fixed, "liquidation_cash_yuan": cfg.salvage * f.K * (retired | exited),
            "value_over_exit": value_over_exit, "gain_M_minus_N": gain_M_minus_N,
            "operating_fraction": np.broadcast_to(coverage, alive.shape),
        }
        return FleetState(alive, signed, np.where(alive, idx, 0), year + 1), result


def prepare_industry(projects, first_year, rate_menu, config=IndustryConfig(), *, margin_chain=None):
    """Prepare the same annual production and dispatch kernel for a tariff menu."""
    return _AnnualIndustry(projects, first_year, rate_menu, config, margin_chain)


def simulate_industry(projects, years, expected_margin, realized_margin, event_margin, called,
                      uniforms, capacity_rate, delivery_rate, config=IndustryConfig(), *,
                      expected_event_margin=None, margin_chain=None, initial_signed=None, opening_margins=None):
    """Process shared annual paths, returning project-level arrays [path,year,plant].

    expected_* are beginning-of-year conditional forecasts, realized_margin is
    the calendar-day mean, event_margin is the realized event-day quotation.
    Each available project gets one sequential revision per year; the first
    reviser rotates by calendar year. The independent ordinary load is fixed
    before contract/closure review. Permanent closure yields salvage immediately.
    initial_signed optionally supplies pre-horizon declarations for incumbents
    with a diesel share. Current qualifications are recomputed before any revision.
    """
    years = np.asarray(years, dtype=int)
    ep = np.asarray(expected_margin, dtype=float)
    rp = np.asarray(realized_margin, dtype=float)
    ev = np.asarray(event_margin, dtype=float)
    ee = ep if expected_event_margin is None else np.asarray(expected_event_margin, dtype=float)
    raw_calls = np.asarray(called)
    if not np.isin(raw_calls, [0, 1]).all():
        raise ValueError("Call indicators must be zero or one.")
    calls = raw_calls.astype(bool)
    uniforms = np.asarray(uniforms, dtype=float)
    n = len(projects)
    _validate(config, [ep, rp, ev, ee, calls], uniforms, n)
    if (years.shape != (ep.shape[1],) or np.any(np.diff(years) != 1)
            or not np.isfinite([capacity_rate, delivery_rate]).all()
            or min(capacity_rate, delivery_rate) < 0):
        raise ValueError("Use consecutive calendar years and finite nonnegative support rates.")
    engine = prepare_industry(projects, years[0], [(capacity_rate, delivery_rate)],
                              config, margin_chain=margin_chain)
    state = engine.initial_state(len(ep), initial_signed)
    result = _new_results((*ep.shape, n))
    for t, year in enumerate(years):
        state, entries = engine.step(
            state, year, ep[:, t], rp[:, t], ev[:, t], calls[:, t], uniforms[:, t], 0,
            expected_event_margin=ee[:, t], opening_margins=opening_margins,
        )
        for k, v in entries.items():
            result[k][:,t] = v
    return result
