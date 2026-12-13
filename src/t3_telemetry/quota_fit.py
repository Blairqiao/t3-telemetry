"""Non-negative quota fits with bootstrap ranges and per-model comparisons."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from math import fsum, isfinite, sqrt
from random import Random
from sqlite3 import Row
from statistics import median

from t3_telemetry.prices import KINDS, rate_for
from t3_telemetry.quota_intervals import RESET_TOLERANCE, Interval, group_readings, unique_observations


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class ModelFit:
    model: str
    per_dollar: Estimate | None
    per_mtok: dict[str, Estimate]
    per_mtok_mix: float | None
    relative: float | None
    implied_price: dict[str, float] | None
    solo_rows: int
    tokens: int
    confidence: str
    unpriced: bool = False


@dataclass(frozen=True, slots=True)
class PoolFit:
    instance_id: str
    pool: str
    win: str
    rows: int
    precise: bool
    lag_seconds: float
    leak_per_hour: Estimate
    reference_per_dollar: float | None
    proportional: bool | None
    r2: float
    models: list[ModelFit]
    cross: list[ModelFit]

    def tokens_for_quota(self, model: ModelFit, fraction: float) -> int | None:
        """Convert a quota fraction using the pool's observed token mix."""
        rate = model.per_mtok_mix
        if self.r2 <= 0 or rate is None or rate <= 0:
            return None
        if model.per_dollar is not None and model.per_dollar.low <= 0:
            return None
        tokens = fraction * 1e6 / rate
        return round(tokens) if isfinite(tokens) else None


def nnls(xtx: list[list[float]], xty: list[float], *, iters: int = 500,
         tol: float = 1e-12) -> list[float]:
    weights = [0.0] * len(xty)
    gradient = xty.copy()
    columns = [(j, matrix_row, 1 / matrix_row[j]) for j, matrix_row in enumerate(xtx)
               if matrix_row[j] > 0]
    for _ in range(iters):
        biggest = 0.0
        for j, column, inv_diagonal in columns:
            new = max(0.0, weights[j] + gradient[j] * inv_diagonal)
            change = new - weights[j]
            if change:
                weights[j] = new
                biggest = max(biggest, abs(change))
                for k, value in enumerate(column):
                    gradient[k] -= change * value
        if biggest < tol:
            break
    return weights


@dataclass(slots=True)
class FitRow:
    delta: float = 0.0
    hours: float = 0.0
    tokens: Counter[tuple[str, str]] = field(default_factory=Counter)
    cost: Counter[str] = field(default_factory=Counter)
    unpriced: set[str] = field(default_factory=set)
    end: datetime | None = None

    def add(self, interval: Interval) -> None:
        self.end = interval.end if self.end is None else max(self.end, interval.end)
        self.delta += interval.delta
        self.hours += (interval.end - interval.start).total_seconds() / 3600
        self.tokens.update(interval.tokens)
        self.cost.update(interval.cost)
        self.unpriced.update(interval.unpriced)


def rows_for_fit(intervals: list[Interval]) -> list[FitRow]:
    rows = []
    buckets = {}
    for interval in intervals:
        end = interval.end
        bucket = end.replace(minute=end.minute // 30 * 30, second=0, microsecond=0)
        if bucket not in buckets:
            buckets[bucket] = FitRow()
            rows.append(buckets[bucket])
        buckets[bucket].add(interval)
    return [row for row in rows if row.hours <= 6]


def recency_weights(rows: list[FitRow], now: datetime, half_life_days: float | None) -> list[float] | None:
    """Halve a row's weight for every ``half_life_days`` of age; None means equal weights."""
    if half_life_days is None:
        return None
    half_life = half_life_days * 86400
    return [0.5 ** (max(0.0, (now - row.end).total_seconds()) / half_life) if row.end else 1.0 for row in rows]


class _Design:
    def __init__(self, predictors: list[list[float]], target: list[float],
                 weights: list[float] | None = None) -> None:
        self.size = len(predictors[0])
        self.target = target
        self.weights = weights or [1.0] * len(target)
        self.predictors = [[(j, x) for j, x in enumerate(row) if x] for row in predictors]
        self.products = [
            [(j, k, x * z) for i, (j, x) in enumerate(row) for k, z in row[i:]]
            + [(j, self.size, x * y) for j, x in row]
            for row, y in zip(self.predictors, target)
        ]

    def solve(self, counts: Counter[int] | None = None) -> list[float]:
        normal = [[0.0] * (self.size + 1) for _ in range(self.size)]
        weights = enumerate([1] * len(self.products)) if counts is None else counts.items()
        for idx, count in weights:
            weight = count * self.weights[idx]
            for j, k, value in self.products[idx]:
                normal[j][k] += weight * value
        scales = [sqrt(row[j]) if row[j] > 0 else 1.0 for j, row in enumerate(normal)]
        xty = [row[-1] / scale for row, scale in zip(normal, scales)]
        xtx = [[0.0] * self.size for _ in scales]
        for j, a in enumerate(scales):
            for k in range(j, self.size):
                xtx[j][k] = xtx[k][j] = normal[j][k] / (a * scales[k])
        return [w / scale for w, scale in zip(nnls(xtx, xty), scales)]

    def squared_error(self, weights: list[float]) -> float:
        return fsum(w * (y - sum(weights[j] * x for j, x in row)) ** 2
                    for row, y, w in zip(self.predictors, self.target, self.weights))

    def r2(self, weights: list[float]) -> float:
        total = fsum(self.weights)
        average = fsum(w * y for w, y in zip(self.weights, self.target)) / total
        variation = fsum(w * (y - average) ** 2 for w, y in zip(self.weights, self.target))
        error = self.squared_error(weights)
        return 1 - error / variation if variation else float(error < 1e-24)

    def estimates(self, seed: int) -> list[Estimate]:
        point = self.solve()
        rng = Random(seed)
        indices = range(len(self.target))
        samples = [self.solve(Counter(rng.choices(indices, k=len(indices)))) for _ in range(40)]
        return [Estimate(value, _percentile(sample, 0.1), _percentile(sample, 0.9))
                for value, sample in zip(point, zip(*samples))]


def _percentile(values: tuple[float, ...], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    index = int(position)
    return ordered[index] + (position - index) * (ordered[index + 1] - ordered[index])


def _cost_design(rows: list[FitRow], models: list[str], weights: list[float] | None = None) -> _Design:
    return _Design([[*(row.cost[model] for model in models), row.hours] for row in rows],
                   [row.delta for row in rows], weights)


def cost_squared_error(rows: list[FitRow]) -> float:
    """Fit only the cost columns and leak for lag selection."""
    if not rows:
        return 0.0
    models = sorted({model for row in rows for model in row.cost})
    design = _cost_design(rows, models)
    return design.squared_error(design.solve())


def _solo_rows(model: str, rows: list[FitRow], *, priced: bool) -> int:
    if priced:
        exposures = ((row.cost[model], row.cost.total()) for row in rows)
    else:
        exposures = ((sum(row.tokens[model, kind] for kind in KINDS), row.tokens.total()) for row in rows)
    return sum(total > 0 and value >= 0.8 * total for value, total in exposures)


def _confidence(precise: bool, solo: int, estimate: Estimate | None, tokens: int) -> str:
    if estimate is None or estimate.value <= 0 or estimate.low <= 0 or tokens < 100_000:
        return "low"
    if precise and solo >= 10 and estimate.high - estimate.low <= 0.3 * estimate.value:
        return "high"
    return "medium" if solo >= 3 else "low"


def fit_pool(intervals: list[Interval], *, instance_id: str, pool: str, win: str,
             lag_seconds: float, extra_models: tuple[str, ...] = (), seed: int = 0,
             now: datetime | None = None, half_life_days: float | None = None) -> PoolFit | None:
    now = now or datetime.now(timezone.utc)
    rows = rows_for_fit(intervals)
    total_delta = fsum(row.delta for row in rows)
    if len(rows) < 5 or total_delta <= 0:
        return None

    # Quota from an unpriced model cannot be explained by cost or elapsed time.
    cost_rows = [row for row in rows if not row.unpriced]
    priced = {model for row in rows for model in row.cost}
    totals = Counter()
    support = Counter()
    model_support = Counter()
    for row in rows:
        totals.update(row.tokens)
        support.update(key for key, count in row.tokens.items() if count > 0)
        model_support.update({model for model, cost in row.cost.items() if cost > 0}
                             | {model for (model, _), count in row.tokens.items() if count > 0})
    model_totals = Counter()
    kind_totals = Counter()
    for (model, kind), count in totals.items():
        model_totals[model] += count
        kind_totals[kind] += count

    initial_rows = rows
    initial_cost_rows = cost_rows
    initial_priced = priced
    initial_totals = totals
    initial_support = support
    initial_model_totals = model_totals
    supported_models = {
        model for model in (model_totals.keys() | priced)
        if (model in extra_models
            or (model_support[model] >= 3
                and (model_totals[model] >= 100_000 or model not in model_totals)
                and _solo_rows(model, initial_cost_rows if model in priced else initial_rows,
                               priced=model in priced) >= 3))
    }
    filtered_rows = [
        row for row in rows
        if (set(row.cost) | {model for model, _ in row.tokens}) <= supported_models
    ]
    pruned = len(filtered_rows) >= 5 and fsum(row.delta for row in filtered_rows) > 0
    if pruned:
        rows = filtered_rows
        cost_rows = [row for row in rows if not row.unpriced]
        priced = {model for row in rows for model in row.cost}
        totals = Counter()
        support = Counter()
        for row in rows:
            totals.update(row.tokens)
            support.update(key for key, count in row.tokens.items() if count > 0)
        model_totals = Counter()
        kind_totals = Counter()
        for (model, kind), count in totals.items():
            model_totals[model] += count
            kind_totals[kind] += count

    cost_models = sorted({model for row in cost_rows for model in row.cost})
    token_keys = sorted(key for key, count in totals.items()
                        if support[key] >= 3 and count >= 0.01 * model_totals[key[0]])

    target = [row.delta for row in rows]
    cost_design = (_cost_design(cost_rows, cost_models, recency_weights(cost_rows, now, half_life_days))
                   if cost_models else None)
    token_design = _Design([[*(row.tokens[key] for key in token_keys), row.hours] for row in rows], target,
                           recency_weights(rows, now, half_life_days))
    cost_estimates = cost_design.estimates(seed) if cost_design is not None else []
    token_estimates = token_design.estimates(seed)
    primary_design = cost_design if cost_design is not None else token_design
    primary_estimates = cost_estimates or token_estimates
    r2 = primary_design.r2([e.value for e in primary_estimates])

    dollars = dict(zip(cost_models, cost_estimates))
    weights = dict(zip(token_keys, token_estimates))
    pruned_models = (initial_model_totals.keys() | initial_priced) - (model_totals.keys() | priced)
    if pruned and pruned_models:
        # Estimate low-support/new models in a secondary pass over all rows so they
        # still appear as low-confidence entries without perturbing primary fits or R².
        all_cost_models = sorted({model for row in initial_cost_rows for model in row.cost})
        if all_cost_models and any(model in initial_priced for model in pruned_models):
            full_cost_design = _cost_design(
                initial_cost_rows, all_cost_models, recency_weights(initial_cost_rows, now, half_life_days),
            )
            for model, est in zip(all_cost_models, full_cost_design.estimates(seed)):
                if model in pruned_models:
                    dollars[model] = est
        all_token_keys = sorted(
            key for key, count in initial_totals.items()
            if (initial_support[key] >= (1 if key[0] in pruned_models else 3)
                and count >= 0.01 * initial_model_totals[key[0]])
        )
        if any(key[0] in pruned_models for key in all_token_keys):
            full_token_design = _Design(
                [[*(row.tokens[key] for key in all_token_keys), row.hours] for row in initial_rows],
                [row.delta for row in initial_rows],
                recency_weights(initial_rows, now, half_life_days),
            )
            for key, est in zip(all_token_keys, full_token_design.estimates(seed)):
                if key[0] in pruned_models:
                    weights[key] = est

    total = kind_totals.total()
    mix = {kind: kind_totals[kind] / total if total else 0.0 for kind in KINDS}
    precise = all(interval.precise for interval in intervals)

    unpriced_models = {model for row in rows for model in row.unpriced}
    initial_unpriced = {model for row in initial_rows for model in row.unpriced}
    models = []
    for model in sorted(initial_model_totals.keys() | initial_priced):
        is_pruned = model in pruned_models
        is_priced = model in initial_priced
        dollar = dollars.get(model)
        per_mtok = {kind: Estimate(weight.value * 1e6, weight.low * 1e6, weight.high * 1e6)
                    for kind in KINDS if (weight := weights.get((model, kind))) is not None}
        rate = rate_for(model, now)
        mix_weight = None
        if dollar is not None and rate is not None and total:
            mix_weight = dollar.value * sum(mix[kind] * getattr(rate, kind) for kind in KINDS)
        elif per_mtok and not is_priced:
            mix_weight = sum(mix[kind] * estimate.value for kind, estimate in per_mtok.items())
        solo = _solo_rows(model, initial_cost_rows if is_priced else initial_rows, priced=is_priced)
        estimate = dollar or max(per_mtok.values(), key=lambda e: e.value, default=None)
        model_tokens = initial_model_totals[model] if is_pruned else model_totals[model]
        is_unpriced = (model in (initial_unpriced if is_pruned else unpriced_models)
                       or (dollar is None and rate is None))
        confidence = "low" if is_pruned else _confidence(precise, solo, estimate, model_tokens)
        models.append(ModelFit(model, dollar, per_mtok, mix_weight, None, None, solo,
                               model_tokens, confidence, unpriced=is_unpriced))

    comparable = [m for m in models if m.confidence != "low" and m.model not in extra_models]
    comparable_dollars = [m.per_dollar for m in comparable if m.per_dollar is not None and not m.unpriced]
    reference = median(e.value for e in comparable_dollars) if comparable_dollars else None
    proportional = None
    if len(comparable_dollars) >= 2:
        proportional = all(
            (reference > 0 and abs(e.value / reference - 1) <= 0.15) or e.low <= reference <= e.high
            for e in comparable_dollars
        )
    # Preferred baseline models for relative multiplier comparisons
    preferred = ("gemini-4-hydrogen", "sol", "opus")
    baseline_mix = None
    for pref in preferred:
        matched = [
            m.per_mtok_mix for m in comparable
            if m.per_mtok_mix is not None and (pref in m.model.lower() or m.model.lower() == pref)
        ]
        if matched:
            baseline_mix = matched[0]
            break

    if baseline_mix is None:
        baseline_mix = min((m.per_mtok_mix for m in comparable if m.per_mtok_mix is not None), default=None)

    models = [replace(
        model,
        implied_price={kind: e.value / reference for kind, e in model.per_mtok.items()}
        if model.model not in priced and reference and model.per_mtok else None,
        relative=model.per_mtok_mix / baseline_mix
        if baseline_mix and model.per_mtok_mix is not None else None,
    ) for model in models]
    models.sort(key=lambda m: (m.relative is None, m.relative, m.model))
    return PoolFit(instance_id, pool, win, len(rows), precise, lag_seconds, primary_estimates[-1],
                   reference, proportional, r2,
                   [m for m in models if m.model not in extra_models],
                   [m for m in models if m.model in extra_models])


@dataclass(frozen=True, slots=True)
class Headroom:
    instance_id: str
    pool: str
    win: str
    used: float
    resets_at: datetime
    observed_at: datetime
    burn_per_hour: float | None
    blocks_at: datetime | None
    left: dict[str, tuple[float | None, int | None]]


# How long each window runs, and how far back its burn rate looks. A weekly projection
# from one hour swings by hours between refreshes; a day covers the daily rhythm.
WINDOW_LENGTH = {"5h": timedelta(hours=5), "weekly": timedelta(days=7)}
BURN_LOOKBACK = {"5h": timedelta(hours=1), "weekly": timedelta(hours=24)}
MIN_BURN_SPAN = timedelta(minutes=10)


def _burn_per_hour(window: list, win: str, high: float, now: datetime) -> float | None:
    """Quota used per hour over the lookback, from in-window readings oldest first.

    The baseline is the highest reading at the lookback's start; a window that opened
    inside the lookback started at zero. Readings older than the lookback give no rate.
    """
    last = window[-1]
    lookback = BURN_LOOKBACK.get(win, BURN_LOOKBACK["5h"])
    cutoff = now - lookback
    if last.observed_at < cutoff:
        return None
    length = WINDOW_LENGTH.get(win)
    opened = last.resets_at - length if length is not None else None
    if opened is not None and cutoff <= opened <= window[0].observed_at:
        start, base = opened, 0.0
    else:
        before = [row.used for row in window if row.observed_at <= cutoff]
        if before:
            start, base = cutoff, max(before)
        else:
            start, base = window[0].observed_at, window[0].used
    span = last.observed_at - start
    if span < MIN_BURN_SPAN:
        return None
    return max(0.0, (high - base) / (span.total_seconds() / 3600))


def headroom(readings: list[Row], fits: list[PoolFit], intervals: list[Interval],
             now: datetime, *, groups: dict | None = None) -> list[Headroom]:
    by_pool = {(fit.instance_id, fit.pool, fit.win): fit for fit in fits}
    result = []
    for key, group in (groups if groups is not None else group_readings(readings)).items():
        observations = unique_observations(group)
        last = observations[-1]
        if last.resets_at <= now:
            continue
        window = [row for row in observations if abs(row.resets_at - last.resets_at) <= RESET_TOLERANCE]
        # Usage within one window only grows; lower readings are stale replicas or rounding.
        high = max(row.used for row in window)
        burn = _burn_per_hour(window, key[2], high, now)
        remaining = max(0.0, 1 - high)
        blocks_at = None
        if burn is not None and burn > 0:
            hours_left = remaining / burn
            if hours_left < (last.resets_at - now).total_seconds() / 3600:
                blocks_at = now + timedelta(hours=hours_left)

        left = {}
        fit = by_pool.get(key)
        for model in fit.models if fit is not None and fit.r2 > 0 else ():
            per_dollar = model.per_dollar.value if (model.per_dollar is not None and not model.unpriced) else 0
            left[model.model] = (remaining / per_dollar if per_dollar > 0 else None,
                                 fit.tokens_for_quota(model, remaining))
        result.append(Headroom(*key, high, last.resets_at, last.observed_at, burn, blocks_at, left))
    return result
