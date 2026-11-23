"""Prompt-cache warmth, next-turn cost estimation, and cold-rewrite tracking."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from rich.console import Console
from rich.text import Text

from .models import ThreadTelemetryNode
from .prices import CostBreakdown, rate_for, step_cost
from .providers import family_label, provider_key

PROVIDER_CACHE_TTL_MINUTES: dict[str, int | None] = {
    "Claude": 60,
    "Codex": 15,
    "Antigravity": 15,
}
ALERT_MIN_COLD_USD: float = 0.25
EXPIRING_SOON_MINUTES: float = 10.0
ALERT_MAX_IDLE_HOURS: float = 24.0
COLD_EVENT_MIN_TOKENS: int = 10_000
COLD_EVENT_MIN_SHARE: float = 0.40
COLD_EVENT_MIN_GAP_MINUTES: float = 5.0

CHART_AQUA: str = "#5fd7af"
CHART_YELLOW: str = "#ffd75f"


@dataclass(frozen=True, slots=True)
class ChatCacheSnapshot:
    family: str  # "Claude" | "Codex" | "Antigravity" | "Other"
    model: str | None
    context_tokens: int  # latest own-session step total (input + cache_read + cache_creation + output)
    last_step_ts: datetime  # UTC-aware timestamp of that latest own-session step
    cold_events: int = 0
    cold_penalty_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class CacheEstimate:
    family: str
    model: str | None
    context_tokens: int
    last_step_ts: datetime
    idle_minutes: float
    ttl_minutes: int | None
    ttl_estimated: bool  # False for Claude; True for Codex, Antigravity, Other
    remaining_minutes: float | None
    status: str  # "warm" | "expiring" | "cold" | "unknown"
    warm_turn_usd: float | None
    cold_turn_usd: float | None
    cold_events: int = 0
    cold_penalty_usd: float = 0.0


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fmt_usd_compact(value: float) -> str:
    """Format small per-turn amounts cleanly."""
    if value < 0.005:
        return "$0.00"
    if value < 100.0:
        return f"${value:.2f}"
    return f"${round(value)}"


def _fmt_minutes(minutes: float) -> str:
    """Round to nearest minute (<60m), hours (<24h), or days (>=24h)."""
    if minutes < 1.0:
        return "<1m"
    if minutes < 60.0:
        m = round(minutes)
        if m < 1:
            return "<1m"
        if m >= 60:
            return "1h"
        return f"{m}m"
    if minutes < 1440.0:
        h = round(minutes / 60.0)
        if h >= 24:
            return "1d"
        return f"{h}h"
    d = round(minutes / 1440.0)
    return f"{d}d"


def detect_cold_rewrite(
    prev_ts: datetime,
    prev_ctx: int,
    ts: datetime,
    family: str,
    model: str | None,
    counts: tuple[int, int, int, int],
    cost: CostBreakdown,
) -> float:
    """Detect whether a step suffered a cold cache rewrite penalty.

    Returns the estimated penalty in USD (0.0 if not a cold rewrite).
    """
    inp, cr, cw, out = counts
    prompt = inp + cr + cw
    p_ts = _to_utc(prev_ts)
    c_ts = _to_utc(ts)
    gap_minutes = (c_ts - p_ts).total_seconds() / 60.0
    if gap_minutes < COLD_EVENT_MIN_GAP_MINUTES or prompt <= 0:
        return 0.0

    if family == "Claude":
        if cw < COLD_EVENT_MIN_TOKENS or (cw / prompt) < COLD_EVENT_MIN_SHARE:
            return 0.0
        warm_cost = step_cost(model, ts, inp, cr + cw, 0, out)
        return max(0.0, cost.total - warm_cost.total)

    if (
        prev_ctx < COLD_EVENT_MIN_TOKENS
        or inp < COLD_EVENT_MIN_TOKENS
        or (inp / prompt) < COLD_EVENT_MIN_SHARE
    ):
        return 0.0
    warm_cost = step_cost(model, ts, 0, cr + inp, cw, out)
    return max(0.0, cost.total - warm_cost.total)


def estimate_cache(
    snapshot: ChatCacheSnapshot,
    now: datetime,
    *,
    running: bool = False,
) -> CacheEstimate:
    """Evaluate cache warmth and next-turn cost for a snapshot at a given time."""
    last_utc = _to_utc(snapshot.last_step_ts)
    now_utc = _to_utc(now)
    idle_minutes = 0.0 if running else max(0.0, (now_utc - last_utc).total_seconds() / 60.0)
    ttl = PROVIDER_CACHE_TTL_MINUTES.get(snapshot.family)
    ttl_estimated = snapshot.family != "Claude"
    rate = rate_for(snapshot.model, now_utc, snapshot.context_tokens) if snapshot.context_tokens > 0 else None

    if rate is None or snapshot.context_tokens <= 0 or ttl is None:
        return CacheEstimate(
            family=snapshot.family,
            model=snapshot.model,
            context_tokens=snapshot.context_tokens,
            last_step_ts=last_utc,
            idle_minutes=idle_minutes,
            ttl_minutes=ttl,
            ttl_estimated=ttl_estimated,
            remaining_minutes=None,
            status="unknown",
            warm_turn_usd=None,
            cold_turn_usd=None,
            cold_events=snapshot.cold_events,
            cold_penalty_usd=snapshot.cold_penalty_usd,
        )

    warm_turn_usd = snapshot.context_tokens * rate.cache_read / 1_000_000
    cold_rate = rate.cache_write if snapshot.family == "Claude" else rate.input
    cold_turn_usd = snapshot.context_tokens * cold_rate / 1_000_000
    remaining_minutes = max(0.0, float(ttl) - idle_minutes)

    if running:
        status = "warm"
    elif idle_minutes >= ttl:
        status = "cold"
    elif remaining_minutes <= EXPIRING_SOON_MINUTES:
        status = "expiring"
    else:
        status = "warm"

    return CacheEstimate(
        family=snapshot.family,
        model=snapshot.model,
        context_tokens=snapshot.context_tokens,
        last_step_ts=last_utc,
        idle_minutes=idle_minutes,
        ttl_minutes=ttl,
        ttl_estimated=ttl_estimated,
        remaining_minutes=remaining_minutes,
        status=status,
        warm_turn_usd=warm_turn_usd,
        cold_turn_usd=cold_turn_usd,
        cold_events=snapshot.cold_events,
        cold_penalty_usd=snapshot.cold_penalty_usd,
    )


def node_cache_snapshot(node: ThreadTelemetryNode) -> ChatCacheSnapshot | None:
    """Build a cache snapshot from a ThreadTelemetryNode's own steps."""
    if not node.steps:
        return None

    valid_steps: list[tuple[datetime, Any]] = []
    for step in node.steps:
        raw = step.completed_at or step.started_at
        if not raw:
            continue
        try:
            ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            valid_steps.append((_to_utc(ts), step))
        except (ValueError, TypeError):
            continue

    if not valid_steps:
        return None

    cold_events = 0
    cold_penalty_usd = 0.0
    prev_ts: datetime | None = None
    prev_ctx: int = 0

    valid_steps.sort(key=lambda item: item[0])
    for ts, step in valid_steps:
        counts = (
            step.input_tokens,
            step.cache_read_tokens,
            step.cache_creation_tokens,
            step.output_tokens,
        )
        ctx = sum(counts)
        step_model = step.model or node.model
        fam_key = step.provider or node.provider or provider_key(node.driver, node.provider_instance_id)
        step_family = family_label(fam_key)
        if prev_ts is not None:
            cost = step_cost(step_model, ts, *counts)
            penalty = detect_cold_rewrite(prev_ts, prev_ctx, ts, step_family, step_model, counts, cost)
            if penalty > 0.0:
                cold_events += 1
                cold_penalty_usd += penalty
        prev_ts = ts
        prev_ctx = ctx

    last_ts, last_step = valid_steps[-1]
    context_tokens = node.context_used_tokens or (
        last_step.input_tokens
        + last_step.cache_read_tokens
        + last_step.cache_creation_tokens
        + last_step.output_tokens
    )
    if context_tokens <= 0:
        return None

    fam_key = last_step.provider or node.provider or provider_key(node.driver, node.provider_instance_id)
    family = family_label(fam_key)
    model = last_step.model or node.model

    return ChatCacheSnapshot(
        family=family,
        model=model,
        context_tokens=context_tokens,
        last_step_ts=last_ts,
        cold_events=cold_events,
        cold_penalty_usd=cold_penalty_usd,
    )


def format_cache_badge(est: CacheEstimate) -> Text:
    """Format a compact cache badge for table rows."""
    if est.status == "unknown" or est.cold_turn_usd is None or est.warm_turn_usd is None:
        return Text("")

    if est.status == "cold":
        if est.ttl_estimated:
            prefix = "~cold "
        elif est.cold_turn_usd >= ALERT_MIN_COLD_USD:
            prefix = "COLD "
        else:
            prefix = "cold "

        label = f"{prefix}{_fmt_usd_compact(est.cold_turn_usd)}"
        if not est.ttl_estimated and est.cold_turn_usd >= 0.50:
            style = "bold bright_red"
        elif est.cold_turn_usd >= ALERT_MIN_COLD_USD:
            style = f"bold {CHART_YELLOW}"
        else:
            style = "dim"
        return Text(label, style=style)

    if est.status == "expiring":
        rem = _fmt_minutes(est.remaining_minutes or 0.0)
        cost_str = _fmt_usd_compact(est.cold_turn_usd)
        label = f"~{rem}→{cost_str}" if est.ttl_estimated else f"{rem}→{cost_str}"
        style = f"bold {CHART_YELLOW}" if est.cold_turn_usd >= ALERT_MIN_COLD_USD else "dim"
        return Text(label, style=style)

    # est.status == "warm"
    cost_str = _fmt_usd_compact(est.warm_turn_usd)
    rem = _fmt_minutes(est.remaining_minutes or 0.0)
    label = f"~warm {cost_str}" if est.ttl_estimated else f"{rem} · {cost_str}"
    style = CHART_AQUA if est.context_tokens >= 50_000 else "dim"
    return Text(label, style=style)


def cache_alert_items(
    chats: Sequence[Any],
    cache_snapshots: Mapping[str, ChatCacheSnapshot],
    now: datetime,
    running_ids: set[str] | frozenset[str] = frozenset(),
) -> list[tuple[Any, CacheEstimate]]:
    """Filter and sort chats that warrant a cache expiration or cold alert."""
    results: list[tuple[Any, CacheEstimate]] = []
    for chat in chats:
        tid = getattr(chat, "thread_id", None)
        if tid is None or tid in running_ids or tid not in cache_snapshots:
            continue
        est = estimate_cache(cache_snapshots[tid], now, running=False)
        if (
            est.status in ("expiring", "cold")
            and est.idle_minutes <= ALERT_MAX_IDLE_HOURS * 60.0
            and (est.cold_turn_usd or 0.0) >= ALERT_MIN_COLD_USD
        ):
            results.append((chat, est))

    results.sort(
        key=lambda item: (
            0 if item[1].status == "expiring" else 1,
            -(item[1].cold_turn_usd or 0.0),
            getattr(item[0], "title", "") or "",
        )
    )
    return results


def format_cache_alert_line(
    alerts: Sequence[tuple[Any, CacheEstimate]],
    width: int,
) -> Text | None:
    """Format a single-line alert banner across qualifying expiring/cold chats."""
    if not alerts or width <= 0:
        return None

    top_chat, top_est = alerts[0]
    raw_title = " ".join((getattr(top_chat, "title", "") or "").split()) or "untitled"
    if len(raw_title) > 28:
        title = raw_title[:27] + "…"
    else:
        title = raw_title

    if len(alerts) == 1:
        if top_est.status == "expiring":
            rem_str = _fmt_minutes(top_est.remaining_minutes or 0.0)
            cost_str = _fmt_usd_compact(top_est.cold_turn_usd or 0.0)
            line_str = f'▲ Cache expiring in {rem_str}: "{title}" ~cold {cost_str}'
            style = f"bold {CHART_YELLOW}"
        else:
            cost_str = _fmt_usd_compact(top_est.cold_turn_usd or 0.0)
            idle_str = _fmt_minutes(top_est.idle_minutes)
            line_str = f'▲ Cache cold: "{title}" ~{cost_str} to resume (idle {idle_str})'
            style = (
                "bold bright_red"
                if (top_est.cold_turn_usd or 0.0) >= 0.50
                else f"bold {CHART_YELLOW}"
            )
    else:
        n_exp = sum(1 for _, e in alerts if e.status == "expiring")
        n_cold = sum(1 for _, e in alerts if e.status == "cold")
        if n_exp and n_cold:
            counts = f"{n_exp} expiring, {n_cold} cold"
        elif n_exp:
            counts = f"{n_exp} expiring"
        else:
            counts = f"{n_cold} cold"

        more = f"+{len(alerts) - 1} more"
        if top_est.status == "expiring":
            cost_str = _fmt_usd_compact(top_est.cold_turn_usd or 0.0)
            rem_str = _fmt_minutes(top_est.remaining_minutes or 0.0)
            line_str = f'▲ Cache alerts ({counts}): "{title}" ~cold {cost_str} in {rem_str} ({more})'
        else:
            cost_str = _fmt_usd_compact(top_est.cold_turn_usd or 0.0)
            line_str = f'▲ Cache alerts ({counts}): "{title}" ~{cost_str} to resume ({more})'

        has_high_cold = any(
            e.status == "cold" and (e.cold_turn_usd or 0.0) >= 0.50 for _, e in alerts
        )
        style = "bold bright_red" if has_high_cold else f"bold {CHART_YELLOW}"

    text = Text(line_str, style=style, no_wrap=True)
    text.truncate(width, overflow="ellipsis")
    return text


def format_session_cache_lines(est: CacheEstimate, width: int) -> list[Text]:
    """Format session cache lines wrapped to width."""
    if est.status == "unknown" or est.warm_turn_usd is None or est.cold_turn_usd is None:
        return []

    line1 = Text("Cache ")
    if est.status == "cold":
        if est.ttl_estimated:
            state_text = "~cold (est. TTL)"
            state_style = f"bold {CHART_YELLOW}" if (est.cold_turn_usd or 0.0) >= ALERT_MIN_COLD_USD else "dim"
        else:
            state_text = f"COLD (idle {_fmt_minutes(est.idle_minutes)})"
            state_style = "bold bright_red" if (est.cold_turn_usd or 0.0) >= 0.50 else f"bold {CHART_YELLOW}"
        line1.append(state_text, style=state_style)
        line1.append(f" · next ~{_fmt_usd_compact(est.cold_turn_usd)} (warm {_fmt_usd_compact(est.warm_turn_usd)})")
    elif est.status == "expiring":
        rem = _fmt_minutes(est.remaining_minutes or 0.0)
        state_text = f"~expiring {rem}" if est.ttl_estimated else f"expiring {rem}"
        state_style = f"bold {CHART_YELLOW}" if (est.cold_turn_usd or 0.0) >= ALERT_MIN_COLD_USD else "dim"
        line1.append(state_text, style=state_style)
        line1.append(f" · next {_fmt_usd_compact(est.warm_turn_usd)} (cold ~{_fmt_usd_compact(est.cold_turn_usd)})")
    else:  # warm
        if est.ttl_estimated:
            state_text = "~warm"
        else:
            state_text = f"warm {_fmt_minutes(est.remaining_minutes or 0.0)}"
        state_style = CHART_AQUA if est.context_tokens >= 50_000 else "dim"
        line1.append(state_text, style=state_style)
        line1.append(f" · next {_fmt_usd_compact(est.warm_turn_usd)} (cold ~{_fmt_usd_compact(est.cold_turn_usd)})")

    fields = [line1]
    if est.cold_events > 0:
        line2 = Text(f"Cold rewrites {est.cold_events} (−{_fmt_usd_compact(est.cold_penalty_usd)} penalty)")
        fields.append(line2)

    console = Console(width=max(1, width))
    return [line for field in fields for line in field.wrap(console, max(1, width))]
