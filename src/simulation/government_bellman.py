"""Fitted annual Bellman recursion for the government's finite tariff menu.

The training bank stores four one-step counterfactuals on each common path-state.
Only the start of a year supplies a policy's observations. Future prices and moves
enter the training target and are never consulted by the forward decision rule.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.model.government_v37 import government_accounts
from src.simulation.industry_experiments import POLICIES


PRICE_FIELDS = ("expected_margin", "expected_event_margin", "oil_open", "coal_open")
MULTIPLIERS = (0., .05, .12, .25, .45, .75, 1.25)
RIDGE = .01
MONEY_SCALE = 1e6


@dataclass(frozen=True)
class YearBank:
    observations: np.ndarray
    next_observations: tuple
    expected_welfare: np.ndarray
    expected_spend: np.ndarray


@dataclass(frozen=True)
class _AnnualRule:
    means: np.ndarray
    scales: np.ndarray
    coefficient: np.ndarray

    def values(self, observations):
        normalized = (observations - self.means) / self.scales
        return self.coefficient[0] + np.clip(normalized, -6., 6.) @ self.coefficient[1:]


@dataclass(frozen=True)
class FittedPolicy:
    rules: tuple
    annual_switch_cost: float
    fixed_action: int | None = None

    def choose(self, year_index, observations, previous):
        if self.fixed_action is not None:
            return np.full(len(observations), self.fixed_action, dtype=int)
        values = self.rules[year_index].values(observations)
        return np.argmax(_net_of_switch(values, previous, self.annual_switch_cost), axis=1)


@dataclass(frozen=True)
class Selection:
    policy: FittedPolicy
    multiplier: float | None
    diagnostics: list


def _net_of_switch(values, previous, cost):
    old = np.asarray(previous).reshape(-1, 1)
    return values - cost * ((old >= 0) & (old != np.arange(values.shape[1])))


def _design(observations):
    means = observations.mean(axis=0)
    scales = np.maximum(observations.std(axis=0), .10)
    normalized = (observations - means) / scales
    X = np.column_stack((np.ones(len(observations)), np.clip(normalized, -6., 6.)))
    penalty = RIDGE * len(observations) * np.ones(X.shape[1])
    penalty[0] = 0.
    gram = X.T @ X + np.diag(penalty)
    return means, scales, X, cho_factor(gram, check_finite=False)


def _fit_bank(bank, discount, switch_cost, multipliers):
    """Backward least squares on the same bank, independently for each multiplier."""
    designs = [_design(stage.observations) for stage in bank]
    for multiplier in multipliers:
        rules = []
        continuation_rule = None
        for epoch in range(len(bank) - 1, -1, -1):
            stage = bank[epoch]
            means, scales, X, factor = designs[epoch]
            # The budget constraint is undiscounted; each period's penalty is
            # converted to that period's local value before Bellman discounting.
            target = (stage.expected_welfare - multiplier * stage.expected_spend / discount**epoch) / MONEY_SCALE
            if continuation_rule is not None:
                for action, features in enumerate(stage.next_observations):
                    Q = continuation_rule.values(features)
                    target[:, action] += discount * _net_of_switch(Q, action, switch_cost / MONEY_SCALE).max(axis=1)
            weights = cho_solve(factor, X.T @ target, check_finite=False)
            continuation_rule = _AnnualRule(means, scales, weights)
            rules.append(continuation_rule)
        yield FittedPolicy(tuple(reversed(rules)), switch_cost / MONEY_SCALE)


class GovernmentBellman:
    """Dynamic government procurement with bounded features and independent budget tuning."""

    def __init__(self, engine, rates, industry_config, welfare_config):
        self.engine = engine
        self.rates = np.asarray(rates, dtype=float)
        self.industry = industry_config
        self.welfare = welfare_config
        if self.rates.shape != (len(POLICIES), 2):
            raise ValueError("Use the ordered V3.6 tariff menu (S0, S1, S2, S12).")
        self.capacity = np.array(engine.fleet.K, dtype=float, copy=True)
        self.capacity /= self.capacity.sum()
        self.qualified_capacity = self.capacity * engine.fleet.diesel

    def _features(self, panel, year_index, state):
        expected, event, oil, coal = (panel.prices[k][:, year_index] for k in PRICE_FIELDS)
        earnings = np.clip(expected / 1800., -4., 6.)
        july = np.clip(event / 1800., -4., 6.)
        log_oil = np.clip(np.log(oil / 93.4), -3., 3.)
        log_coal = np.clip(np.log(coal / 730.), -3., 3.)
        # Put more resolution near the production and certification thresholds.
        hinges = np.clip(np.minimum(earnings, july)[:, None] -
                         np.array([-1., -.5, -.2, 0., .15, .30, .6, 1.3, 2.5]), 0., 5.)
        live_capacity = state.alive @ self.capacity
        signed_capacity = state.signed @ self.qualified_capacity
        intensity = state.load_index / 3.
        headroom = ((1. - intensity) * state.alive) @ self.qualified_capacity
        return np.column_stack((
            earnings, july, log_oil, log_coal, earnings * log_coal, log_oil * log_coal,
            hinges, live_capacity, signed_capacity, headroom, earnings * headroom,
            earnings * signed_capacity, state.alive, state.signed, intensity,
        ))

    def _step(self, panel, year_index, state, action):
        prices = panel.prices
        return self.engine.step(
            state, panel.years[year_index],
            prices["expected_margin"][:, year_index],
            prices["realized_margin"][:, year_index],
            prices["event_margin"][:, year_index],
            panel.called[:, year_index], panel.uniforms[:, year_index, :], action,
            expected_event_margin=prices["expected_event_margin"][:, year_index],
            opening_margins=prices.get("opening_margins"),
        )

    def _accounts(self, result, previous, action):
        rates = self.rates[action].T
        return government_accounts(result, previous, action, rates, self.industry.call_probability, self.welfare)

    def explore(self, panel):
        """Fit data visit fixed policies and randomized status transitions.

        The first half of paths follow one of the four fixed tariffs. The latter
        half redraw an action each year using a separate exploration stream.
        """
        n_paths, years = panel.called.shape
        rng = np.random.default_rng(370161)
        exploration = rng.integers(len(self.rates), size=(n_paths, years))
        fixed_paths = n_paths // 2
        exploration[:fixed_paths, :] = rng.permutation(np.arange(fixed_paths) % len(self.rates))[:, None]
        state = self.engine.initial_state(n_paths)
        stages = []
        for i in range(years):
            features = self._features(panel, i, state)
            next_features, rewards, spends = [], [], []
            next_alive, next_signed, next_loads = (np.empty_like(state.alive), np.empty_like(state.signed),
                                                   np.empty_like(state.load_index))
            for action in range(len(self.rates)):
                after, result = self._step(panel, i, state, action)
                chosen = exploration[:, i] == action
                next_alive[chosen] = after.alive[chosen]
                next_signed[chosen] = after.signed[chosen]
                next_loads[chosen] = after.load_index[chosen]
                if i+1 < years:
                    next_features.append(self._features(panel, i+1, after))
                # Prior regime affects only the known government switching
                # cost; subtract it exactly when comparing Q values.
                accounts = self._accounts(result, -1, action)
                rewards.append(accounts.expected_welfare)
                spends.append(accounts.expected_spend)
            stages.append(YearBank(features, tuple(next_features), np.column_stack(rewards), np.column_stack(spends)))
            state = type(state)(next_alive, next_signed, next_loads, after.year)
        return stages

    def _rollout(self, panel, policy, *, collect):
        n_paths, years = panel.called.shape
        state = self.engine.initial_state(n_paths)
        previous = np.full(n_paths, -1, dtype=int)
        if collect:
            actions = np.empty((n_paths, years), dtype=int)
            results = None
        welfare = np.zeros(n_paths)
        spends = np.zeros(n_paths)
        switches = np.zeros(n_paths)
        for i in range(years):
            observations = self._features(panel, i, state)
            action = policy.choose(i, observations, previous)
            state, result = self._step(panel, i, state, action)
            account = self._accounts(result, previous, action)
            welfare += self.welfare.discount**i * account.expected_welfare
            spends += account.expected_spend
            switches += (previous >= 0) & (previous != action)
            previous = action
            if collect:
                if results is None:
                    results = {k: np.empty((n_paths, years) + v.shape[1:], dtype=v.dtype) for k, v in result.items()}
                actions[:, i] = action
                for key, values in result.items():
                    results[key][:, i] = values
        if collect:
            return results, actions
        return welfare.mean(), spends.mean() / years, switches.mean()

    def select(self, bank, calibration_panel, *, multipliers=MULTIPLIERS):
        """Tune the constraint on a separate panel; keep S0 as a feasible fallback."""
        multipliers = tuple(multipliers)
        if not multipliers or not np.isfinite(multipliers).all() or min(multipliers) < 0:
            raise ValueError("Provide a nonempty menu of finite nonnegative budget multipliers.")
        selected = None
        diagnostics = []
        policies = _fit_bank(bank, self.welfare.discount, self.welfare.switch_cost, multipliers)
        for multiplier, candidate in zip(multipliers, policies):
            value, spend, switches = self._rollout(calibration_panel, candidate, collect=False)
            feasible = spend <= self.welfare.gross_budget_per_year
            diagnostics.append({
                "candidate": "fitted", "multiplier": multiplier, "expected_welfare_npv_yuan": value,
                "annual_expected_gross_spend_yuan": spend, "mean_switches": switches, "feasible": feasible,
            })
            if feasible and (selected is None or value > selected[0]):
                selected = (value, candidate, multiplier, len(diagnostics) - 1)
        for action, name in enumerate(POLICIES):
            candidate = FittedPolicy((), self.welfare.switch_cost / MONEY_SCALE, fixed_action=action)
            value, spend, switches = self._rollout(calibration_panel, candidate, collect=False)
            diagnostics.append({
                "candidate": name, "multiplier": None, "expected_welfare_npv_yuan": value,
                "annual_expected_gross_spend_yuan": spend, "mean_switches": switches,
                "feasible": spend <= self.welfare.gross_budget_per_year,
            })
            if action == 0 and selected is None:
                selected = (value, candidate, None, len(diagnostics) - 1)
        _, policy, multiplier, index = selected
        for i, row in enumerate(diagnostics):
            row["selected"] = i == index
        return Selection(policy, multiplier, diagnostics)

    def evaluate(self, panel, policy):
        """Follow frozen policy using only annual observations before simulated outcomes."""
        return self._rollout(panel, policy, collect=True)

    def evaluate_fixed(self, panel, action):
        return self.evaluate(panel, FittedPolicy((), self.welfare.switch_cost / MONEY_SCALE, action))

