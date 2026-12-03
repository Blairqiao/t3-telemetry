"""Pure calendar-based aggregation of telemetry usage."""
import sqlite3
import threading
import time as clock_time
from pathlib import Path
from typing import Any

from .aggregator import snapshot_thread_status
from .db_t3 import T3StateSnapshot

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone

from .cache_cost import (
    COLD_EVENT_MIN_TOKENS,
    TTL_WARM_CACHE_SHARE,
    ChatCacheSnapshot,
    ProviderTTLProfile,
    TTLAccumulator,
    detect_cold_rewrite,
)
from .models import ModelStep, ThreadTelemetryNode, normalize_speed
from .prices import CostBreakdown, get_active_catalog, model_key, step_cost
from .providers import FAMILY_LABELS, family_label, provider_key
from .store import TelemetryStore, attribute_session, utc_iso

PERIODS = ("today", "week", "month", "lifetime")
ROLLING_PERIODS = ("24h", "7d", "30d", "90d")
PERIOD_LABELS = {
    "today": "Today",
    "week": "This week",
    "month": "This month",
    "lifetime": "Lifetime",
    "24h": "Last 24h",
    "7d": "Last 7d",
    "30d": "Last 30d",
    "90d": "Last 90d",
}
_ROLLING_DURATIONS: dict[str, timedelta] = {
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "90d": timedelta(days=90),
}


def period_keys(mode: str) -> tuple[str, ...]:
    """Return the four ordered period keys for ``calendar`` or ``rolling`` mode."""
    if mode == "calendar":
        return PERIODS
    if mode == "rolling":
        return ROLLING_PERIODS
    raise ValueError(f"unknown period mode: {mode}")


PROVIDER_ORDER = ("Claude", "Codex", "Antigravity", "Other")
LARGE_CONTEXT_TOKENS = 200_000
SCOPE_ORDER: tuple[str, ...] = ("Main", "Subagents")
RECENT_DAYS = 14


@dataclass(slots=True)
class TokenBreakdown:
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_creation_tokens + self.output_tokens

    def add_counts(self, input: int, cache_read: int, cache_creation: int, output: int) -> None:
        self.input_tokens += input
        self.cache_read_tokens += cache_read
        self.cache_creation_tokens += cache_creation
        self.output_tokens += output

    def add_step(self, step: ModelStep) -> None:
        for name in ("input_tokens", "cache_read_tokens", "cache_creation_tokens", "output_tokens"):
            setattr(self, name, getattr(self, name) + getattr(step, name))


@dataclass(slots=True)
class ModelUsage:
    tokens: TokenBreakdown = field(default_factory=TokenBreakdown)
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    steps: int = 0
    thinking_tokens: int = 0  # already included in tokens.output_tokens


def cache_hit_pct(tokens: TokenBreakdown) -> float | None:
    """cache_read / (input + cache_read + cache_creation) * 100; None when that prompt total is 0."""
    total = tokens.input_tokens + tokens.cache_read_tokens + tokens.cache_creation_tokens
    return tokens.cache_read_tokens / total * 100 if total else None


def _speed_key(speed: str | None) -> str:
    return normalize_speed(speed) or "standard"


def pricing_state(total_tokens: int, unpriced_tokens: int) -> str:
    """Classify cost coverage for a token total: 'all_unpriced', 'partial', or 'known'."""
    if total_tokens > 0 and unpriced_tokens == total_tokens:
        return "all_unpriced"
    if 0 < unpriced_tokens < total_tokens:
        return "partial"
    return "known"


@dataclass(frozen=True, slots=True)
class BucketValue:
    """One chart/hour bucket value paired with token and unpriced-token coverage."""

    value: float
    tokens: int = 0
    unpriced_tokens: int = 0

    @property
    def pricing_state(self) -> str:
        return pricing_state(self.tokens, self.unpriced_tokens)


@dataclass(slots=True)
class UsageStats:
    tokens: TokenBreakdown = field(default_factory=TokenBreakdown)
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    subagent_tokens: TokenBreakdown = field(default_factory=TokenBreakdown)
    subagent_cost: CostBreakdown = field(default_factory=CostBreakdown)
    provider_tokens: dict[str, TokenBreakdown] = field(default_factory=dict)
    provider_cost: dict[str, CostBreakdown] = field(default_factory=dict)
    model_tokens: dict[str, int] = field(default_factory=dict)
    model_cost: dict[str, float] = field(default_factory=dict)
    steps: int = 0
    large_context_steps: int = 0
    thinking_tokens: int = 0
    provider_thinking: dict[str, int] = field(default_factory=dict)
    # family label ("Claude", "Codex", "Antigravity", "Other") -> model name -> usage
    provider_models: dict[str, dict[str, ModelUsage]] = field(default_factory=dict)
    # speed tier ("standard", "fast", "ultrafast") -> usage
    by_speed: dict[str, ModelUsage] = field(default_factory=dict)
    # family label -> speed tier -> usage
    provider_speeds: dict[str, dict[str, ModelUsage]] = field(default_factory=dict)

    def add(self, model: str | None, when: datetime | None, input: int, cache_read: int,
            cache_write: int, output: int, subagent: bool, *, family: str = "Other", thinking: int = 0,
            cost: CostBreakdown | None = None, speed: str | None = None, cache_write_1h: int = 0) -> None:
        tier = _speed_key(speed)
        self.tokens.add_counts(input, cache_read, cache_write, output)
        c = (
            cost
            if cost is not None
            else step_cost(
                model, when, input, cache_read, cache_write, output,
                speed=tier, cache_write_1h=cache_write_1h,
            )
        )
        self.cost.add(c)
        self.provider_tokens.setdefault(family, TokenBreakdown()).add_counts(input, cache_read, cache_write, output)
        self.provider_cost.setdefault(family, CostBreakdown()).add(c)
        if subagent:
            self.subagent_tokens.add_counts(input, cache_read, cache_write, output)
            self.subagent_cost.add(c)
        name = model_key(model) or (model if model and not model.startswith("<") else "unknown")
        self.model_tokens[name] = self.model_tokens.get(name, 0) + input + cache_read + cache_write + output
        self.model_cost[name] = self.model_cost.get(name, 0.0) + c.total
        self.thinking_tokens += thinking
        self.provider_thinking[family] = self.provider_thinking.get(family, 0) + thinking
        mu = self.provider_models.setdefault(family, {}).setdefault(name, ModelUsage())
        mu.tokens.add_counts(input, cache_read, cache_write, output)
        mu.cost.add(c)
        mu.steps += 1
        mu.thinking_tokens += thinking
        for speed_map in (self.by_speed, self.provider_speeds.setdefault(family, {})):
            su = speed_map.setdefault(tier, ModelUsage())
            su.tokens.add_counts(input, cache_read, cache_write, output)
            su.cost.add(c)
            su.steps += 1
            su.thinking_tokens += thinking
        self.steps += 1
        if input + cache_read + cache_write > LARGE_CONTEXT_TOKENS:
            self.large_context_steps += 1


def filter_period_stats(stats: UsageStats, provider: str) -> UsageStats:
    """Copy the provider's available token, cost and reasoning totals."""
    from copy import deepcopy

    if provider == "all":
        return deepcopy(stats)
    family = FAMILY_LABELS.get(provider, provider.capitalize())
    models = deepcopy(stats.provider_models.get(family, {}))
    speeds = deepcopy(stats.provider_speeds.get(family, {}))
    tokens = deepcopy(stats.provider_tokens.get(family, TokenBreakdown()))
    cost = deepcopy(stats.provider_cost.get(family, CostBreakdown()))
    thinking = stats.provider_thinking.get(family, 0)
    return UsageStats(
        tokens=tokens, cost=cost, thinking_tokens=thinking,
        provider_tokens={family: deepcopy(tokens)}, provider_cost={family: deepcopy(cost)},
        provider_thinking={family: thinking}, provider_models={family: models},
        by_speed=speeds, provider_speeds={family: deepcopy(speeds)},
        model_tokens={name: row.tokens.total for name, row in models.items()},
        model_cost={name: row.cost.total for name, row in models.items()},
        steps=sum(row.steps for row in models.values()),
    )


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        return None


def _step_time(step: ModelStep) -> datetime | None:
    return _parse_iso(step.started_at)


def stats_for_node(node: ThreadTelemetryNode) -> UsageStats:
    stats = UsageStats()
    seen = set()
    stack = [node]
    while stack:
        n = stack.pop()
        stack.extend(reversed(n.subagents))
        for step in n.steps:
            identity = step.turn_key or (n.thread_id, step.source, step.provider_turn_id, step.step_index)
            if identity in seen:
                continue
            seen.add(identity)
            started_at = _step_time(step)
            family = family_label(step.provider or n.provider or provider_key(n.driver, n.provider_instance_id))
            is_subagent = n is not node
            if step.usage_parts is None:
                stats.add(
                    step.model or n.model,
                    started_at,
                    step.input_tokens,
                    step.cache_read_tokens,
                    step.cache_creation_tokens,
                    step.output_tokens,
                    subagent=is_subagent,
                    family=family,
                    thinking=step.thinking_tokens,
                )
            else:
                thinking_idx = next((i for i, p in enumerate(step.usage_parts) if p.output > 0), 0)
                for idx, part in enumerate(step.usage_parts):
                    part_model = part.model or step.model or n.model
                    part_time = _parse_iso(part.timestamp) or started_at
                    stats.add(
                        part_model,
                        part_time,
                        part.input,
                        part.cache_read,
                        part.cache_write,
                        part.output,
                        subagent=is_subagent,
                        family=family,
                        thinking=step.thinking_tokens if idx == thinking_idx else 0,
                        speed=part.speed,
                        cache_write_1h=part.cache_write_1h,
                    )
    return stats


def provider_breakdown(node: ThreadTelemetryNode) -> dict[str, dict[str, int]]:
    """Token counts for each provider across the node and its descendants."""
    result = {}
    for family, counts in stats_for_node(node).provider_tokens.items():
        if counts.total > 0:
            result[family.lower()] = {name: getattr(counts, name) for name in (
                "input_tokens", "cache_read_tokens", "cache_creation_tokens", "output_tokens"
            )} | {"total_tokens": counts.total}
    return result


def step_usd(model: str | None, step: ModelStep) -> CostBreakdown:
    """Estimated list-price cost of one recorded step."""
    started_at = _step_time(step)
    if step.usage_parts is None:
        return step_cost(
            step.model or model,
            started_at,
            step.input_tokens,
            step.cache_read_tokens,
            step.cache_creation_tokens,
            step.output_tokens,
        )
    total = CostBreakdown()
    for part in step.usage_parts:
        part_model = part.model or step.model or model
        part_time = _parse_iso(part.timestamp) or started_at
        total.add(
            step_cost(
                part_model,
                part_time,
                part.input,
                part.cache_read,
                part.cache_write,
                part.output,
                speed=_speed_key(part.speed),
                cache_write_1h=part.cache_write_1h,
            )
        )
    return total


def node_cost(node: ThreadTelemetryNode, rollup: bool = True) -> CostBreakdown:
    """Estimated cost of an agent's own steps, or of the agent and all its subagents."""
    if rollup:
        return stats_for_node(node).cost
    total = CostBreakdown()
    seen = set()
    for step in node.steps:
        identity = step.turn_key or (node.thread_id, step.source, step.provider_turn_id, step.step_index)
        if identity in seen:
            continue
        seen.add(identity)
        total.add(step_usd(node.model, step))
    return total


def turn_cost(node: ThreadTelemetryNode) -> CostBreakdown | None:
    """Cost of the steps recorded under the current/latest provider turn; None when unmatched."""
    turn = node.current_turn_metrics
    if turn is None or not turn.turn_id:
        return None
    steps = [s for s in node.steps if s.provider_turn_id == turn.turn_id]
    if not steps:
        return None
    total = CostBreakdown()
    seen = set()
    for step in steps:
        identity = step.turn_key or (node.thread_id, step.source, step.provider_turn_id, step.step_index)
        if identity in seen:
            continue
        seen.add(identity)
        total.add(step_usd(node.model, step))
    return total


@dataclass(slots=True)
class PeriodWindow:
    key: str
    label: str
    start: datetime
    end: datetime
    bucket: str
    bucket_starts: list[datetime]


@dataclass(slots=True)
class ThreadUsage:
    thread_id: str
    title: str
    status: str
    providers: list[str]
    tokens: TokenBreakdown
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    thinking_tokens: int = 0              # already included in tokens.output_tokens
    steps: int = 0
    first_ts: datetime | None = None      # UTC-aware; all_time rows only
    last_ts: datetime | None = None       # UTC-aware; all_time rows only
    recent_days: list[int] = field(default_factory=list)  # all_time rows only: RECENT_DAYS token totals, oldest first, last = today (local)

    def value(self, measure: str) -> float:
        return self.cost.total if measure == "usd" else self.tokens.total


@dataclass(slots=True)
class PeriodUsage:
    window: PeriodWindow
    total: TokenBreakdown
    by_provider: dict[str, TokenBreakdown]
    buckets: list[dict[str, int]]
    threads: list[ThreadUsage]
    stats: UsageStats = field(default_factory=UsageStats)
    scope_buckets: list[dict[str, int]] = field(default_factory=list)
    cost_by_provider: dict[str, CostBreakdown] = field(default_factory=dict)
    cost_buckets: list[dict[str, float]] = field(default_factory=list)
    scope_cost_buckets: list[dict[str, float]] = field(default_factory=list)
    unpriced_buckets: list[dict[str, int]] = field(default_factory=list)
    scope_unpriced_buckets: list[dict[str, int]] = field(default_factory=list)

    def total_value(self, measure: str) -> float:
        return self.stats.cost.total if measure == "usd" else (self.stats.tokens.total or self.total.total)

    def top(self, measure: str = "tokens", n: int = 10) -> list[ThreadUsage]:
        """Largest threads by the active measure (``threads`` stays in token order)."""
        if measure != "usd":
            return self.threads[:n]
        return sorted(self.threads, key=lambda row: (-row.cost.total, -row.tokens.total, row.title))[:n]

    def series(self, split: str, measure: str) -> list[dict[str, float]]:
        if split == "scope":
            return self.scope_cost_buckets if measure == "usd" else self.scope_buckets
        return self.cost_buckets if measure == "usd" else self.buckets

    def unpriced_series(self, split: str = "provider") -> list[dict[str, int]]:
        if split == "scope":
            return self.scope_unpriced_buckets
        return self.unpriced_buckets

    def bucket_pricing_states(self, split: str = "provider", provider: str = "all") -> list[str]:
        tok_buckets = self.scope_buckets if split == "scope" else self.buckets
        unp_buckets = self.scope_unpriced_buckets if split == "scope" else self.unpriced_buckets
        target_family = (
            FAMILY_LABELS.get(provider, provider)
            if split != "scope" and provider != "all"
            else None
        )
        states: list[str] = []
        for i in range(len(self.window.bucket_starts)):
            tb = tok_buckets[i] if i < len(tok_buckets) else {}
            ub = unp_buckets[i] if i < len(unp_buckets) else {}
            if target_family is not None:
                tok = tb.get(target_family, 0)
                unp = ub.get(target_family, 0)
            else:
                tok = sum(tb.values())
                unp = sum(ub.values())
            states.append(pricing_state(tok, unp))
        return states


def period_spark(period: PeriodUsage, measure: str, now: datetime, provider: str = "all") -> list[float | None]:
    """One value per window bucket; None for buckets starting after `now`."""
    buckets = period.cost_buckets if measure == "usd" else period.buckets
    starts = period.window.bucket_starts
    result: list[float | None] = []
    target_family = FAMILY_LABELS.get(provider, provider) if provider != "all" else None
    for i, start in enumerate(starts):
        if start.timestamp() > now.timestamp():
            result.append(None)
            continue
        if i < len(buckets):
            b = buckets[i]
            if target_family is not None:
                result.append(b.get(target_family, 0.0 if measure == "usd" else 0))
            else:
                result.append(sum(b.values()) if b else (0.0 if measure == "usd" else 0))
        else:
            result.append(0.0 if measure == "usd" else 0)
    return result


def period_spark_unpriced(period: PeriodUsage, now: datetime, provider: str = "all") -> list[int | None]:
    """Unpriced token count per window bucket; None for buckets starting after `now`."""
    buckets = period.unpriced_buckets
    starts = period.window.bucket_starts
    result: list[int | None] = []
    target_family = FAMILY_LABELS.get(provider, provider) if provider != "all" else None
    for i, start in enumerate(starts):
        if start.timestamp() > now.timestamp():
            result.append(None)
            continue
        if i < len(buckets):
            b = buckets[i]
            if target_family is not None:
                result.append(b.get(target_family, 0))
            else:
                result.append(sum(b.values()) if b else 0)
        else:
            result.append(0)
    return result


ORIGIN_LABELS = {"cli": "CLI", "sdk": "SDK"}


@dataclass(slots=True)
class ExternalChat:
    """A root native session with no T3 thread: a plain ``claude``/``codex``/``agy`` run or an SDK call."""

    thread_id: str  # "session:<root session key>", the same id the usage rows use
    title: str
    origin: str  # "CLI", "SDK" or "unknown"
    provider: str  # family label of the root session
    model: str | None
    last_active: str | None
    subagents: int = 0
    host: str | None = None


def session_title(session, prompt: str | None = None) -> str:
    """A session's title; untitled ones use their first prompt, then their folder, then their key."""
    if session.title:
        return session.title
    if prompt and prompt.split():
        text = " ".join(prompt.split())
        return text if len(text) <= 80 else text[:79] + "…"
    return f"{Path(session.cwd).name} · {session.provider}" if session.cwd else session.session_key


def external_chats(sessions: dict, bindings: dict[str, str], threads: dict,
                   prompts: dict[str, str] | None = None) -> list[ExternalChat]:
    """Root sessions that no T3 thread owns, newest first.

    Sessions T3 itself started (origin ``t3``) are left out even when unbound:
    those are T3 chats whose thread record is missing, not chats run elsewhere.
    """
    groups: dict[str, list[str]] = {}
    for key in sessions:
        row_id, _ = attribute_session(key, sessions, bindings, threads)
        if row_id.startswith("session:"):
            groups.setdefault(row_id, []).append(key)
    chats = []
    for row_id, keys in groups.items():
        root = sessions[row_id[len("session:"):]]
        if root.origin_hint == "t3":
            continue
        last = max((sessions[k].last_ts for k in keys if sessions[k].last_ts), default=None)
        chats.append(ExternalChat(row_id, session_title(root, (prompts or {}).get(root.session_key)), ORIGIN_LABELS.get(root.origin_hint, "unknown"),
                                  family_label(provider_key(root.provider)), root.model, last, len(keys) - 1, host=root.host))
    chats.sort(key=lambda c: (c.last_active or "", c.thread_id), reverse=True)
    return chats


@dataclass(slots=True)
class UsageStep:
    """One stored step, already attributed and priced. Built once per report."""

    t: datetime                         # UTC-aware
    family: str                         # "Claude" | "Codex" | "Antigravity" | "Other"
    row_id: str                         # root T3 thread id or "session:<root key>"
    title: str
    status: str
    subagent: bool
    model: str | None
    counts: tuple[int, int, int, int]   # input, cache_read, cache_creation, output
    cost: CostBreakdown
    thinking: int
    speed: str | None = None
    cache_write_1h: int = 0


@dataclass(frozen=True, slots=True)
class ChatModelHistory:
    starting_provider: str | None
    starting_model: str | None
    providers: tuple[str, ...]
    models_by_provider: dict[str, tuple[str, ...]]


MAX_CACHED_PERIODS = 12


class UsageReport:
    __slots__ = (
        "generated_at",
        "periods",
        "all_time",
        "external",
        "lifetime_stats",
        "_steps",
        "_period_cache",
        "chat_history",
        "cache_snapshots",
        "ttl_profiles",
        "_earliest_ts",
        "_period_loader",
        "_steps_loader",
    )

    def __init__(
        self,
        generated_at: datetime,
        periods: dict[str, PeriodUsage],
        all_time: dict[str, ThreadUsage] | None = None,
        external: list[ExternalChat] | None = None,
        lifetime_stats: UsageStats | None = None,
        steps: list[UsageStep] | None = None,
        chat_history: dict[str, ChatModelHistory] | None = None,
        cache_snapshots: dict[str, ChatCacheSnapshot] | None = None,
        ttl_profiles: dict[str, ProviderTTLProfile] | None = None,
        *,
        _earliest_ts: datetime | None = None,
        _period_loader: Callable[[PeriodWindow, str], PeriodUsage] | None = None,
        _steps_loader: Callable[[], list[UsageStep]] | None = None,
    ) -> None:
        self.generated_at = generated_at
        self.periods = periods
        self.all_time = all_time if all_time is not None else {}
        self.external = external if external is not None else []
        self.lifetime_stats = lifetime_stats if lifetime_stats is not None else UsageStats()
        if steps is not None:
            self._steps: list[UsageStep] | None = steps
        elif _steps_loader is not None:
            self._steps = None
        else:
            self._steps = []
        self._period_cache: OrderedDict[tuple[str, int, str], PeriodUsage] = OrderedDict()
        self.chat_history = chat_history if chat_history is not None else {}
        self.cache_snapshots = cache_snapshots if cache_snapshots is not None else {}
        self.ttl_profiles = ttl_profiles if ttl_profiles is not None else {}
        self._earliest_ts = _earliest_ts
        self._period_loader = _period_loader
        self._steps_loader = _steps_loader

    @property
    def steps(self) -> list[UsageStep]:
        if self._steps is not None:
            return self._steps
        if self._steps_loader is not None:
            return self._steps_loader()
        return []

    @steps.setter
    def steps(self, value: list[UsageStep]) -> None:
        self._steps = value

    def _earliest(self) -> datetime | None:
        if self._earliest_ts is not None:
            return self._earliest_ts
        if self._steps:
            return self._steps[0].t
        return None

    def cached_period(self, key: str, offset: int = 0, provider: str = "all") -> PeriodUsage | None:
        """Return a ready period without aggregating steps."""
        if offset == 0 and provider == "all" and key in self.periods:
            return self.periods[key]
        cache_key = (key, offset, provider)
        cached = self._period_cache.get(cache_key)
        if cached is not None:
            self._period_cache.move_to_end(cache_key)
        return cached

    def period(self, key: str, offset: int = 0, provider: str = "all") -> PeriodUsage:
        cached = self.cached_period(key, offset, provider)
        if cached is not None:
            return cached
        first_date = None
        earliest = self._earliest()
        if key == "lifetime" and earliest is not None:
            first_date = _to_local(earliest, self.generated_at.tzinfo).date()
        window = period_window(key, self.generated_at, offset, first_date=first_date)
        if self._period_loader is not None:
            built = self._period_loader(window, provider)
        else:
            built = build_period(window, self._steps or (), provider)
        cache_key = (key, offset, provider)
        self._period_cache[cache_key] = built
        self._period_cache.move_to_end(cache_key)
        while len(self._period_cache) > MAX_CACHED_PERIODS:
            self._period_cache.popitem(last=False)
        return built

    def min_offset(self, key: str) -> int:
        earliest = self._earliest()
        if earliest is None or key == "lifetime":
            return 0
        return min(0, offset_for(key, earliest, self.generated_at))

    def root_total(self, period: str, thread_id: str, measure: str = "tokens") -> float:
        return next((row.value(measure) for row in self.periods[period].threads if row.thread_id == thread_id), 0)

    def lifetime(self, thread_id: str, measure: str = "tokens") -> float | None:
        row = self.all_time.get(thread_id)
        return row.value(measure) if row is not None else None

    def hour_value(self, now: datetime, measure: str = "tokens", provider: str = "all") -> float:
        today = self.periods.get("today")
        if today is None:
            return 0.0
        if not (today.window.start <= now < today.window.end):
            return 0.0
        i = bisect_right(today.window.bucket_starts, now.timestamp(), key=datetime.timestamp) - 1
        if i < 0:
            return 0.0
        spark = period_spark(today, measure, now, provider=provider)
        if i >= len(spark):
            return 0.0
        val = spark[i]
        return float(val) if val is not None else 0.0

    def hour_summary(self, now: datetime, measure: str = "tokens", provider: str = "all") -> BucketValue:
        today = self.periods.get("today")
        if today is None or not (today.window.start <= now < today.window.end):
            return BucketValue(0.0, 0, 0)
        i = bisect_right(today.window.bucket_starts, now.timestamp(), key=datetime.timestamp) - 1
        if i < 0:
            return BucketValue(0.0, 0, 0)
        val = self.hour_value(now, measure=measure, provider=provider)
        target_family = FAMILY_LABELS.get(provider, provider) if provider != "all" else None
        tok = 0
        if i < len(today.buckets):
            b = today.buckets[i]
            tok = b.get(target_family, 0) if target_family is not None else sum(b.values())
        unp = 0
        if i < len(today.unpriced_buckets):
            ub = today.unpriced_buckets[i]
            unp = ub.get(target_family, 0) if target_family is not None else sum(ub.values())
        return BucketValue(val, tok, unp)


def _new_period(w: PeriodWindow) -> PeriodUsage:
    n = len(w.bucket_starts)
    return PeriodUsage(
        w, TokenBreakdown(), {}, [{} for _ in range(n)], [],
        scope_buckets=[{} for _ in range(n)],
        cost_buckets=[{} for _ in range(n)],
        scope_cost_buckets=[{} for _ in range(n)],
        unpriced_buckets=[{} for _ in range(n)],
        scope_unpriced_buckets=[{} for _ in range(n)],
    )


def _finish_period(usage: PeriodUsage) -> None:
    keep = [f for f in PROVIDER_ORDER if f in usage.by_provider and usage.by_provider[f].total > 0]
    usage.by_provider = {f: usage.by_provider[f] for f in keep}
    usage.cost_by_provider = {f: usage.cost_by_provider.get(f, CostBreakdown()) for f in keep}
    usage.buckets = [{f: b[f] for f in PROVIDER_ORDER if b.get(f, 0) != 0} for b in usage.buckets]
    usage.cost_buckets = [{f: b[f] for f in PROVIDER_ORDER if b.get(f, 0) != 0} for b in usage.cost_buckets]
    usage.scope_buckets = [{s: b[s] for s in SCOPE_ORDER if b.get(s, 0)} for b in usage.scope_buckets]
    usage.scope_cost_buckets = [{s: b[s] for s in SCOPE_ORDER if b.get(s, 0)} for b in usage.scope_cost_buckets]
    usage.unpriced_buckets = [{f: b[f] for f in PROVIDER_ORDER if b.get(f, 0) != 0} for b in usage.unpriced_buckets]
    usage.scope_unpriced_buckets = [{s: b[s] for s in SCOPE_ORDER if b.get(s, 0)} for b in usage.scope_unpriced_buckets]
    usage.threads.sort(key=lambda row: (-row.tokens.total, row.title))


def _add_to_period(usage: PeriodUsage, idx: int, family: str, scope: str,
                   counts: tuple[int, int, int, int], cost: CostBreakdown) -> None:
    usage.total.add_counts(*counts)
    usage.by_provider.setdefault(family, TokenBreakdown()).add_counts(*counts)
    usage.cost_by_provider.setdefault(family, CostBreakdown()).add(cost)
    tokens = sum(counts)
    bucket = usage.buckets[idx]
    bucket[family] = bucket.get(family, 0) + tokens
    cbucket = usage.cost_buckets[idx]
    cbucket[family] = cbucket.get(family, 0.0) + cost.total
    sbucket = usage.scope_buckets[idx]
    sbucket[scope] = sbucket.get(scope, 0) + tokens
    scbucket = usage.scope_cost_buckets[idx]
    scbucket[scope] = scbucket.get(scope, 0.0) + cost.total
    if cost.unpriced_tokens:
        ubucket = usage.unpriced_buckets[idx]
        ubucket[family] = ubucket.get(family, 0) + cost.unpriced_tokens
        subucket = usage.scope_unpriced_buckets[idx]
        subucket[scope] = subucket.get(scope, 0) + cost.unpriced_tokens


def provider_family(driver: str | None, provider_instance_id: str | None = None) -> str:
    return family_label(provider_key(driver, provider_instance_id))


def period_label(key: str, offset: int, first: date, now: datetime) -> str:
    now_year = (now.astimezone(now.tzinfo) if now.tzinfo is not None else now).year
    year_suffix = f" {first.year}" if first.year != now_year else ""
    if key == "today":
        if offset == 0:
            return "Today"
        if offset == -1:
            return "Yesterday"
        return f"{first:%a} {first.day} {first:%b}{year_suffix}"
    if key == "week":
        if offset == 0:
            return "This week"
        if offset == -1:
            return "Last week"
        return f"Week of {first:%a} {first.day} {first:%b}{year_suffix}"
    if key == "month":
        if offset == 0:
            return "This month"
        if offset == -1:
            return "Last month"
        return f"{first:%B %Y}"
    if key == "lifetime":
        return "Lifetime"
    if key in _ROLLING_DURATIONS:
        if offset == 0:
            return PERIOD_LABELS[key]
        return f"{key} from {first:%a} {first.day} {first:%b}{year_suffix}"
    raise ValueError(f"unknown period: {key}")


def _is_system_zone(zone) -> bool:
    """True for the fixed-offset zone `datetime.now().astimezone()` returns (named like the system's).

    That zone carries today's UTC offset only, so other dates are resolved through the
    system's local time instead, which gets their own DST offset right.
    """
    return isinstance(zone, timezone) and zone.tzname(None) in clock_time.tzname


def _to_local(moment: datetime, zone) -> datetime:
    return moment.astimezone() if _is_system_zone(zone) else moment.astimezone(zone)


def _local_midnight(d: date, zone) -> datetime:
    naive = datetime.combine(d, time.min)
    return naive.astimezone() if _is_system_zone(zone) else naive.replace(tzinfo=zone)


def period_window(key: str, now: datetime, offset: int = 0, first_date: date | None = None) -> PeriodWindow:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    zone = now.tzinfo
    if key in _ROLLING_DURATIONS:
        duration = _ROLLING_DURATIONS[key]
        now_utc = now.astimezone(timezone.utc)
        end_utc = now_utc + duration * offset
        start_utc = end_utc - duration
        step = timedelta(hours=1) if key == "24h" else timedelta(days=1)
        count = 24 if key == "24h" else duration.days
        starts = [_to_local(start_utc + step * i, zone) for i in range(count)]
        first = _to_local(start_utc, zone).date()
        return PeriodWindow(
            key,
            period_label(key, offset, first, now),
            _to_local(start_utc, zone),
            _to_local(end_utc, zone),
            "hour" if key == "24h" else "day",
            starts,
        )
    day = _to_local(now, zone).date()
    if key == "today":
        first = day + timedelta(days=offset)
        end_date = first + timedelta(days=1)
    elif key == "week":
        monday = day - timedelta(days=day.weekday())
        first = monday + timedelta(days=7 * offset)
        end_date = first + timedelta(days=7)
    elif key == "month":
        total_months = day.year * 12 + (day.month - 1) + offset
        year, month_zero = divmod(total_months, 12)
        first = date(year, month_zero + 1, 1)
        next_year, next_month_zero = divmod(total_months + 1, 12)
        end_date = date(next_year, next_month_zero + 1, 1)
    elif key == "lifetime":
        end_date = day + timedelta(days=1)
        if first_date is not None:
            first = max(date(2020, 1, 1), min(first_date, day))
        else:
            first = day - timedelta(days=29)
    else:
        raise ValueError(f"unknown period: {key}")
    midnight = lambda d: _local_midnight(d, zone)
    start, end = midnight(first), midnight(end_date)
    if key == "today":
        cursor, end_utc = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
        starts = []
        while cursor < end_utc:
            starts.append(_to_local(cursor, zone))
            cursor += timedelta(hours=1)
    else:
        starts = [midnight(first + timedelta(days=i)) for i in range(max(1, (end_date - first).days))]
    return PeriodWindow(key, period_label(key, offset, first, now), start, end,
                        "hour" if key == "today" else "day", starts)


def offset_for(key: str, moment: datetime, now: datetime) -> int:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    if key in _ROLLING_DURATIONS:
        duration = _ROLLING_DURATIONS[key]
        now_utc = now.astimezone(timezone.utc)
        moment_utc = moment.astimezone(timezone.utc)
        return ((moment_utc - now_utc) // duration) + 1
    zone = now.tzinfo
    d1 = _to_local(moment, zone).date()
    d0 = _to_local(now, zone).date()
    if key == "today":
        return (d1 - d0).days
    if key == "week":
        m1 = d1 - timedelta(days=d1.weekday())
        m0 = d0 - timedelta(days=d0.weekday())
        return (m1 - m0).days // 7
    if key == "month":
        return (d1.year * 12 + d1.month) - (d0.year * 12 + d0.month)
    if key == "lifetime":
        return 0
    raise ValueError(f"unknown period: {key}")


def build_period(window: PeriodWindow, steps: Sequence[UsageStep], provider: str = "all") -> PeriodUsage:
    usage = _new_period(window)
    start_utc = window.start.astimezone(timezone.utc)
    end_utc = window.end.astimezone(timezone.utc)
    lo = bisect_left(steps, start_utc, key=lambda s: s.t)
    hi = bisect_left(steps, end_utc, lo=lo, key=lambda s: s.t)
    target_family = None if provider == "all" else FAMILY_LABELS.get(provider, provider)
    utc_starts = [d.astimezone(timezone.utc) for d in window.bucket_starts]
    rows: dict[str, tuple[ThreadUsage, set[str]]] = {}
    for step in steps[lo:hi]:
        if target_family is not None and step.family != target_family:
            continue
        usage.stats.add(step.model, step.t, *step.counts, subagent=step.subagent,
                        family=step.family, thinking=step.thinking, cost=step.cost,
                        speed=step.speed, cache_write_1h=step.cache_write_1h)
        _add_to_period(usage, bisect_right(utc_starts, step.t) - 1, step.family,
                       "Subagents" if step.subagent else "Main", step.counts, step.cost)
        if step.row_id not in rows:
            rows[step.row_id] = (ThreadUsage(step.row_id, step.title, step.status, [], TokenBreakdown()), set())
        row, families = rows[step.row_id]
        row.tokens.add_counts(*step.counts)
        row.cost.add(step.cost)
        row.thinking_tokens += step.thinking
        row.steps += 1
        if sum(step.counts):
            families.add(step.family)
    for row, families in rows.values():
        if row.tokens.total > 0:
            row.providers = [f for f in PROVIDER_ORDER if f in families]
            usage.threads.append(row)
    _finish_period(usage)
    return usage


_TZ_PAD = timedelta(hours=14)


def _session_attribution_map(
    sessions: dict,
    bindings: dict[str, str],
    threads: dict,
    prompts: dict[str, str],
    statuses: dict[str, str],
) -> dict[str, tuple[str, bool, str, str, str | None]]:
    """Precompute ``session_key -> (row_id, is_subagent, title, status, fallback_model)``."""
    attr: dict[str, tuple[str, bool, str, str, str | None]] = {}
    row_meta: dict[str, tuple[str, str]] = {}
    for sk, session in sessions.items():
        row_id, is_subagent = attribute_session(sk, sessions, bindings, threads)
        meta = row_meta.get(row_id)
        if meta is None:
            if row_id.startswith("session:"):
                root_key = row_id[len("session:"):]
                meta = (session_title(sessions[root_key], prompts.get(root_key)), "idle")
            else:
                thread = threads.get(row_id)
                meta = ((thread["title"] if thread else None) or row_id, statuses.get(row_id, "idle"))
            row_meta[row_id] = meta
        attr[sk] = (row_id, is_subagent, meta[0], meta[1], session.model)
    return attr


def _stream_store_steps(store: Any, start_utc: str | None = None, end_utc: str | None = None):
    """Yield normalized step tuples ``(ts, provider, session_key, event_id, model, inp, cr, cw, out, thinking, speed, cw1h)``."""
    if hasattr(store, "iter_usage_steps"):
        yield from store.iter_usage_steps(start_utc, end_utc)
        return
    rows = (
        store.steps_between(start_utc, end_utc)
        if (start_utc is not None and end_utc is not None)
        else (store.all_steps() if hasattr(store, "all_steps") else ())
    )
    for step in rows:
        step_keys = step.keys()
        yield (
            step["ts"],
            step["provider"],
            step["session_key"],
            step["event_id"],
            step["model"],
            step["input_tokens"],
            step["cache_read_tokens"],
            step["cache_creation_tokens"],
            step["output_tokens"],
            step["thinking_tokens"] if "thinking_tokens" in step_keys else 0,
            step["speed"] if "speed" in step_keys else None,
            int(step["cache_write_1h"] or 0) if "cache_write_1h" in step_keys else 0,
        )


def _accumulate_period_step(
    period: PeriodUsage,
    utc_starts: list[datetime],
    rows: dict[str, tuple[ThreadUsage, set[str]]],
    t: datetime,
    family: str,
    row_id: str,
    title: str,
    status: str,
    is_subagent: bool,
    model: str | None,
    counts: tuple[int, int, int, int],
    cost: CostBreakdown,
    thinking: int,
    speed: str | None,
    cache_write_1h: int,
) -> None:
    period.stats.add(
        model, t, *counts, subagent=is_subagent,
        family=family, thinking=thinking, cost=cost,
        speed=speed, cache_write_1h=cache_write_1h,
    )
    _add_to_period(
        period, bisect_right(utc_starts, t) - 1, family,
        "Subagents" if is_subagent else "Main", counts, cost,
    )
    entry = rows.get(row_id)
    if entry is None:
        entry = (ThreadUsage(row_id, title, status, [], TokenBreakdown()), set())
        rows[row_id] = entry
    row, families = entry
    row.tokens.add_counts(*counts)
    row.cost.add(cost)
    row.thinking_tokens += thinking
    row.steps += 1
    if counts[0] + counts[1] + counts[2] + counts[3]:
        families.add(family)


def _finalize_period_rows(period: PeriodUsage, rows: dict[str, tuple[ThreadUsage, set[str]]]) -> PeriodUsage:
    for row, families in rows.values():
        if row.tokens.total > 0:
            row.providers = [f for f in PROVIDER_ORDER if f in families]
            period.threads.append(row)
    _finish_period(period)
    return period


def _build_period_from_store_path(
    store_path: Path,
    statuses: dict[str, str],
    window: PeriodWindow,
    provider: str,
    known_titles: dict[str, str] | None = None,
) -> PeriodUsage:
    period = _new_period(window)
    start_utc = window.start.astimezone(timezone.utc)
    end_utc = window.end.astimezone(timezone.utc)
    target_family = None if provider == "all" else FAMILY_LABELS.get(provider, provider)
    utc_starts = [d.astimezone(timezone.utc) for d in window.bucket_starts]
    rows: dict[str, tuple[ThreadUsage, set[str]]] = {}
    catalog = get_active_catalog()
    q_start = None if window.key == "lifetime" else utc_iso(start_utc - _TZ_PAD)
    q_end = None if window.key == "lifetime" else utc_iso(end_utc + _TZ_PAD)
    with closing(TelemetryStore(store_path, read_only=True)) as reader:
        sessions = {s.session_key: s for s in reader.sessions()}
        bindings, threads = reader.bindings(), reader.t3_threads()
        prompts = None if known_titles is not None else reader.first_prompts()
        session_attr: dict[str, tuple[str, bool, str, str, str | None]] = {}
        for sk, session in sessions.items():
            row_id, is_subagent = attribute_session(sk, sessions, bindings, threads)
            title = known_titles.get(row_id) if known_titles is not None else None
            if title is None:
                if row_id.startswith("session:"):
                    if prompts is None:
                        prompts = reader.first_prompts()
                    root_key = row_id[len("session:"):]
                    title = session_title(sessions[root_key], prompts.get(root_key))
                else:
                    thread = threads.get(row_id)
                    title = (thread["title"] if thread else None) or row_id
            status = "idle" if row_id.startswith("session:") else statuses.get(row_id, "idle")
            session_attr[sk] = (row_id, is_subagent, title, status, session.model)
        for (raw_ts, raw_provider, session_key, _eid, raw_model,
             inp, cr, cw, out, thinking, raw_speed, raw_cw1h) in reader.iter_usage_steps(q_start, q_end):
            family = provider_family(raw_provider)
            if target_family is not None and family != target_family:
                continue
            t = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone(timezone.utc)
            if t < start_utc or t >= end_utc:
                continue
            row_id, is_subagent, title, status, fallback_model = session_attr[session_key]
            model = raw_model or fallback_model
            speed = normalize_speed(raw_speed)
            cw1h = int(raw_cw1h or 0)
            counts = (inp, cr, cw, out)
            cost = catalog.step_cost(model, inp, cr, cw, out, speed=_speed_key(speed), cache_write_1h=cw1h)
            _accumulate_period_step(
                period, utc_starts, rows, t, family, row_id, title, status,
                is_subagent, model, counts, cost, thinking, speed, cw1h,
            )
    return _finalize_period_rows(period, rows)


def _load_steps_from_store_path(store_path: Path, statuses: dict[str, str]) -> list[UsageStep]:
    catalog = get_active_catalog()
    steps: list[UsageStep] = []
    with closing(TelemetryStore(store_path, read_only=True)) as reader:
        sessions = {s.session_key: s for s in reader.sessions()}
        bindings, threads = reader.bindings(), reader.t3_threads()
        prompts = reader.first_prompts()
        session_attr = _session_attribution_map(sessions, bindings, threads, prompts, statuses)
        for (raw_ts, raw_provider, session_key, _eid, raw_model,
             inp, cr, cw, out, thinking, raw_speed, raw_cw1h) in reader.iter_usage_steps():
            t = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone(timezone.utc)
            family = provider_family(raw_provider)
            row_id, is_subagent, title, status, fallback_model = session_attr[session_key]
            model = raw_model or fallback_model
            speed = normalize_speed(raw_speed)
            cw1h = int(raw_cw1h or 0)
            counts = (inp, cr, cw, out)
            cost = catalog.step_cost(model, inp, cr, cw, out, speed=_speed_key(speed), cache_write_1h=cw1h)
            steps.append(UsageStep(
                t=t, family=family, row_id=row_id, title=title, status=status,
                subagent=is_subagent, model=model, counts=counts, cost=cost, thinking=thinking,
                speed=speed, cache_write_1h=cw1h,
            ))
    steps.sort(key=lambda s: s.t)
    return steps


def _chat_model_history(
    observations: list[tuple[datetime, str, str, str, str | None, bool]],
) -> ChatModelHistory:
    starting_provider = starting_model = None
    models_by_provider: dict[str, dict[str, str]] = {}
    observations.sort(key=lambda observation: observation[:3])
    for _, _, _, provider, recorded_model, is_subagent in observations:
        models = models_by_provider.setdefault(provider, {})
        model = (recorded_model or "").strip()
        if not model or model.lower() == "unknown" or model.startswith("<"):
            model = None
        if starting_provider is None and not is_subagent:
            starting_provider, starting_model = provider, model
        if model is not None:
            models.setdefault(model_key(model) or model, model)
    return ChatModelHistory(
        starting_provider, starting_model, tuple(models_by_provider),
        {provider: tuple(models.values()) for provider, models in models_by_provider.items()},
    )


def build_store_usage_report(store: TelemetryStore, now: datetime,
                             statuses: dict[str, str] | None = None) -> UsageReport:
    windows = {key: period_window(key, now) for key in PERIODS}
    sessions = {s.session_key: s for s in store.sessions()}
    bindings, threads = store.bindings(), store.t3_threads()
    prompts = store.first_prompts() if hasattr(store, "first_prompts") else {}
    statuses = dict(statuses) if statuses else {}
    external = external_chats(sessions, bindings, threads, prompts)
    session_attr = _session_attribution_map(sessions, bindings, threads, prompts, statuses)
    catalog = get_active_catalog()

    use_lazy = isinstance(store, TelemetryStore) and store.path.is_file()
    if "lifetime" in windows and hasattr(store, "earliest_step_ts"):
        raw_earliest = store.earliest_step_ts()
        if raw_earliest:
            earliest_dt = datetime.fromisoformat(raw_earliest.replace("Z", "+00:00")).astimezone(timezone.utc)
            windows["lifetime"] = period_window("lifetime", now, first_date=_to_local(earliest_dt, now.tzinfo).date())

    period_acc: dict[str, tuple[PeriodUsage, datetime, datetime, list[datetime], dict[str, tuple[ThreadUsage, set[str]]]]] = {}
    for key, w in windows.items():
        period_acc[key] = (
            _new_period(w),
            w.start.astimezone(timezone.utc),
            w.end.astimezone(timezone.utc),
            [d.astimezone(timezone.utc) for d in w.bucket_starts],
            {},
        )
    period_acc_list = list(period_acc.values())

    all_time: dict[str, tuple[ThreadUsage, set[str]]] = {}
    # Streaming ChatModelHistory accumulators: O(unique models per chat) instead of O(all steps).
    hist_start: dict[str, tuple[datetime, str, str, str, str | None]] = {}
    hist_prov_first: dict[str, dict[str, tuple[datetime, str, str]]] = {}
    hist_model_first: dict[str, dict[str, dict[str, tuple[datetime, str, str, str]]]] = {}

    lifetime_stats = UsageStats()
    prev_by_session: dict[str, tuple[datetime, int, int]] = {}
    cold_counts: dict[str, int] = {}
    cold_penalties: dict[str, float] = {}
    latest_own: dict[str, tuple[datetime, str, str | None, int, str | None]] = {}
    ttl_acc = TTLAccumulator(now=now)
    today_local = _to_local(now, now.tzinfo).date()
    recent_cutoff_utc = _local_midnight(today_local - timedelta(days=RECENT_DAYS - 1), now.tzinfo).astimezone(timezone.utc)
    min_t_seen: datetime | None = None
    steps: list[UsageStep] | None = None if use_lazy else []

    if hasattr(store, "iter_usage_steps") or hasattr(store, "all_steps"):
        step_iter = _stream_store_steps(store)
    else:
        start = min(w.start.astimezone(timezone.utc) for w in windows.values())
        end = max(w.end.astimezone(timezone.utc) for w in windows.values())
        step_iter = _stream_store_steps(store, utc_iso(start), utc_iso(end))

    for (raw_ts, raw_provider, session_key, event_id, raw_model,
         inp, cr, cw, out, thinking, raw_speed, raw_cw1h) in step_iter:
        t = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone(timezone.utc)
        if min_t_seen is None or t < min_t_seen:
            min_t_seen = t
        family = provider_family(raw_provider)
        attr = session_attr.get(session_key)
        if attr is not None:
            row_id, is_subagent, title, status, fallback_model = attr
        else:
            row_id, is_subagent = attribute_session(session_key, sessions, bindings, threads)
            if row_id.startswith("session:"):
                root_key = row_id[len("session:"):]
                title = session_title(sessions[root_key], prompts.get(root_key))
                status = "idle"
            else:
                thread = threads.get(row_id)
                title = (thread["title"] if thread else None) or row_id
                status = statuses.get(row_id, "idle")
            fallback_model = sessions[session_key].model if session_key in sessions else None

        # Update streaming ChatModelHistory
        fam_lower = family.lower()
        clean_mod = (raw_model or "").strip()
        if not clean_mod or clean_mod.lower() == "unknown" or clean_mod.startswith("<"):
            clean_mod_opt: str | None = None
        else:
            clean_mod_opt = clean_mod
        obs_order = (t, session_key, event_id)
        provs = hist_prov_first.get(row_id)
        if provs is None:
            provs = {fam_lower: obs_order}
            hist_prov_first[row_id] = provs
        else:
            prev_ord = provs.get(fam_lower)
            if prev_ord is None or obs_order < prev_ord:
                provs[fam_lower] = obs_order
        if not is_subagent:
            cur_start = hist_start.get(row_id)
            if cur_start is None or obs_order < cur_start[:3]:
                hist_start[row_id] = (t, session_key, event_id, fam_lower, clean_mod_opt)
        if clean_mod_opt is not None:
            mkey = model_key(clean_mod_opt) or clean_mod_opt
            by_prov = hist_model_first.setdefault(row_id, {})
            by_mod = by_prov.setdefault(fam_lower, {})
            prev_mod = by_mod.get(mkey)
            if prev_mod is None or obs_order < prev_mod[:3]:
                by_mod[mkey] = (t, session_key, event_id, clean_mod_opt)

        counts = (inp, cr, cw, out)
        model = raw_model or fallback_model
        speed = normalize_speed(raw_speed)
        cache_write_1h = int(raw_cw1h or 0)
        cost = catalog.step_cost(model, inp, cr, cw, out, speed=_speed_key(speed), cache_write_1h=cache_write_1h)

        ctx = inp + cr + cw + out
        prompt = inp + cr + cw
        prev_sess = prev_by_session.get(session_key)
        if prev_sess is not None:
            prev_ts, prev_ctx, prev_prompt = prev_sess
            penalty = detect_cold_rewrite(
                prev_ts, prev_ctx, t, family, model, counts, cost,
                speed=speed, cache_write_1h=cache_write_1h,
            )
            if penalty > 0.0:
                cold_counts[row_id] = cold_counts.get(row_id, 0) + 1
                cold_penalties[row_id] = cold_penalties.get(row_id, 0.0) + penalty
            if prev_prompt >= COLD_EVENT_MIN_TOKENS and prompt >= COLD_EVENT_MIN_TOKENS:
                gap_min = (t - prev_ts).total_seconds() / 60.0
                if gap_min >= 0.0:
                    ttl_acc.add(family, gap_min, (cr / prompt) >= TTL_WARM_CACHE_SHARE, t)
        prev_by_session[session_key] = (t, ctx, prompt)
        if not is_subagent and ctx > 0:
            prev_own = latest_own.get(row_id)
            if prev_own is None or t >= prev_own[0]:
                latest_own[row_id] = (t, family, model, ctx, speed)

        life_entry = all_time.get(row_id)
        if life_entry is None:
            life_entry = (ThreadUsage(row_id, title, status, [], TokenBreakdown(), recent_days=[0] * RECENT_DAYS), set())
            all_time[row_id] = life_entry
        life, life_families = life_entry
        life.tokens.add_counts(inp, cr, cw, out)
        life.cost.add(cost)
        life.thinking_tokens += thinking
        life.steps += 1
        if life.first_ts is None or t < life.first_ts:
            life.first_ts = t
        if life.last_ts is None or t > life.last_ts:
            life.last_ts = t
        if t >= recent_cutoff_utc:
            offset = (today_local - _to_local(t, now.tzinfo).date()).days
            if 0 <= offset < RECENT_DAYS:
                life.recent_days[RECENT_DAYS - 1 - offset] += ctx
        if ctx:
            life_families.add(family)
        lifetime_stats.add(model, t, inp, cr, cw, out, subagent=is_subagent, family=family,
                           thinking=thinking, cost=cost, speed=speed, cache_write_1h=cache_write_1h)

        for p_usage, p_start, p_end, p_utc_starts, p_rows in period_acc_list:
            if p_start <= t < p_end:
                _accumulate_period_step(
                    p_usage, p_utc_starts, p_rows, t, family, row_id, title, status,
                    is_subagent, model, counts, cost, thinking, speed, cache_write_1h,
                )

        if steps is not None:
            steps.append(UsageStep(
                t=t, family=family, row_id=row_id, title=title, status=status,
                subagent=is_subagent, model=model, counts=counts, cost=cost, thinking=thinking,
                speed=speed, cache_write_1h=cache_write_1h,
            ))

    if steps is not None:
        steps.sort(key=lambda s: s.t)

    lifetime = {}
    for row_id, (row, families) in all_time.items():
        row.providers = [f for f in PROVIDER_ORDER if f in families]
        lifetime[row_id] = row

    period_loader: Callable[[PeriodWindow, str], PeriodUsage] | None = None
    steps_loader: Callable[[], list[UsageStep]] | None = None
    if use_lazy:
        store_path = store.path
        known_titles = {row_id: row.title for row_id, row in lifetime.items()}
        period_loader = lambda w, prov: _build_period_from_store_path(store_path, statuses, w, prov, known_titles)
        steps_loader = lambda: _load_steps_from_store_path(store_path, statuses)

    periods: dict[str, PeriodUsage] = {}
    for key, (p_usage, p_start, _p_end, _p_utc_starts, p_rows) in period_acc.items():
        if key == "lifetime" and min_t_seen is not None and min_t_seen < p_start:
            # Non-UTC offset timestamps can sort after earlier UTC moments in SQLite; rebuild lifetime if needed.
            w = period_window("lifetime", now, first_date=_to_local(min_t_seen, now.tzinfo).date())
            periods[key] = period_loader(w, "all") if period_loader is not None else build_period(w, steps or ())
        else:
            periods[key] = _finalize_period_rows(p_usage, p_rows)

    chat_history: dict[str, ChatModelHistory] = {}
    for row_id, provs in hist_prov_first.items():
        ordered_provs = tuple(p for p, _ in sorted(provs.items(), key=lambda kv: kv[1]))
        start_info = hist_start.get(row_id)
        by_prov = hist_model_first.get(row_id)
        models_by_prov = {
            p: tuple(v[3] for v in sorted(by_prov[p].values(), key=lambda item: item[:3]))
            if (by_prov is not None and p in by_prov) else ()
            for p in ordered_provs
        }
        chat_history[row_id] = ChatModelHistory(
            start_info[3] if start_info is not None else None,
            start_info[4] if start_info is not None else None,
            ordered_provs,
            models_by_prov,
        )

    cache_snapshots = {
        row_id: ChatCacheSnapshot(
            family=fam,
            model=mod,
            context_tokens=ctx,
            last_step_ts=ts,
            cold_events=cold_counts.get(row_id, 0),
            cold_penalty_usd=cold_penalties.get(row_id, 0.0),
            speed=spd,
        )
        for row_id, (ts, fam, mod, ctx, spd) in latest_own.items()
    }
    ttl_profiles = ttl_acc.build()
    return UsageReport(
        now.astimezone(now.tzinfo), periods, lifetime, external,
        lifetime_stats=lifetime_stats, steps=steps, chat_history=chat_history,
        cache_snapshots=cache_snapshots, ttl_profiles=ttl_profiles,
        _earliest_ts=min_t_seen, _period_loader=period_loader, _steps_loader=steps_loader,
    )


def read_store_usage_report(store: TelemetryStore, snapshot: T3StateSnapshot,
                            now: datetime | None = None) -> UsageReport:
    statuses = {t.thread_id: snapshot_thread_status(snapshot, t.thread_id)
                for t in snapshot.threads.values() if t.parent_thread_id is None and t.deleted_at is None}
    return build_store_usage_report(store, now or datetime.now().astimezone(), statuses)


def _default_usage_reader(*_args: object, **_kwargs: object) -> UsageReport:
    raise ValueError("UsageCache needs a reader")


class UsageCache:
    """Reuse reports until their version changes, or for ``max_age`` without a version.

    A failed read for the same version is retried after ``max_age``. With
    ``background=True``, refreshes run on a daemon thread and
    ``get`` returns the previous report, if any, until it finishes.
    """

    def __init__(self, max_age: float = 5.0, clock: Callable[[], float] = clock_time.monotonic,
                 reader: Callable[..., UsageReport] | None = None,
                 background: bool = False) -> None:
        self.max_age = max_age
        self.clock = clock
        self.reader = reader or _default_usage_reader
        self.background = background
        self.report: UsageReport | None = None
        self.built_at: float | None = None  # time of the last attempt, successful or not
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._last_version: Any = None
        self._last_attempted_version: Any = None

    def get(self, t3_dir: Path, snapshot: T3StateSnapshot, force: bool = False, *,
            version: Any = None) -> UsageReport | None:
        with self._lock:
            if not force:
                if version is not None and self.report is not None and self._last_version == version:
                    return self.report
                version_changed = version is not None and self._last_attempted_version != version
                if not version_changed and self.built_at is not None and self.clock() - self.built_at < self.max_age:
                    return self.report
            if self.background:
                self._start_worker(t3_dir, snapshot, version)
                return self.report
        self._refresh(t3_dir, snapshot, version)
        with self._lock:
            return self.report

    def _refresh(self, t3_dir: Path, snapshot: T3StateSnapshot, version: Any = None) -> None:
        try:
            report = self.reader(t3_dir, snapshot)
        except (sqlite3.Error, OSError):
            report = None
        with self._lock:
            self.built_at = self.clock()
            self._last_attempted_version = version
            if report is not None:
                self.report = report
                self._last_version = version

    def _start_worker(self, t3_dir: Path, snapshot: T3StateSnapshot, version: Any = None) -> None:
        if self._worker is not None and self._worker.is_alive():
            return

        def run() -> None:
            try:
                self._refresh(t3_dir, snapshot, version)
            except Exception:
                # A traceback on stderr would corrupt the live screen; keep the old report.
                with self._lock:
                    self.built_at = self.clock()
                    self._last_attempted_version = version

        self._worker = threading.Thread(target=run, name="usage-refresh", daemon=True)
        self._worker.start()
