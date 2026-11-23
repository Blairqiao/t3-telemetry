"""Prompt-cache warmth, next-turn cost estimation, empirical TTL calibration, and cold-rewrite tracking."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .models import ThreadTelemetryNode
from .prices import CostBreakdown, rate_for, step_cost
from .providers import family_label, provider_key

PROVIDER_CACHE_TTL_MINUTES: dict[str, int | None] = {
    "Claude": 60,
    "Codex": 60,
    "Antigravity": 15,
}
ALERT_MIN_COLD_USD: float = 0.25
EXPIRING_SOON_MINUTES: float = 10.0
ALERT_MAX_IDLE_HOURS: float = 24.0
EXTERNAL_ALERT_MAX_IDLE_HOURS: float = 2.0
COLD_EVENT_MIN_TOKENS: int = 10_000
COLD_EVENT_MIN_SHARE: float = 0.40
COLD_EVENT_MIN_GAP_MINUTES: float = 5.0

TTL_GAP_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 5),
    (5, 10),
    (10, 15),
    (15, 30),
    (30, 60),
    (60, 120),
    (120, 360),
    (360, 1440),
)
TTL_CALIBRATION_MIN_SAMPLES: int = 5
TTL_CALIBRATION_WINDOW_DAYS: int = 30
TTL_WARM_THRESHOLD: float = 0.75
TTL_COLD_THRESHOLD: float = 0.40
TTL_WARM_CACHE_SHARE: float = 0.50

CHART_AQUA: str = "#5fd7af"
CHART_ORANGE: str = "#ff875f"
CHART_MAGENTA: str = "#ff5faf"


@dataclass(frozen=True, slots=True)
class TTLStatBucket:
    lo_minutes: int
    hi_minutes: int
    warm_count: int
    total_count: int

    @property
    def cold_count(self) -> int:
        return max(0, self.total_count - self.warm_count)

    @property
    def warm_rate(self) -> float | None:
        if self.total_count <= 0:
            return None
        return self.warm_count / self.total_count

    @property
    def label(self) -> str:
        if self.hi_minutes < 120:
            return f"{self.lo_minutes}-{self.hi_minutes}m"
        lo_h = self.lo_minutes // 60
        hi_h = self.hi_minutes // 60
        return f"{lo_h}-{hi_h}h"


@dataclass(frozen=True, slots=True)
class ProviderTTLProfile:
    family: str
    buckets: tuple[TTLStatBucket, ...]
    observed_samples: int
    effective_ttl_minutes: int
    expiring_start_minutes: float
    calibrated: bool
    source: str  # "documented" | "empirical" | "default"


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
    ttl_estimated: bool  # False for documented TTL (Claude); True for Codex, Antigravity, Other
    remaining_minutes: float | None
    status: str  # "warm" | "expiring" | "cold" | "unknown"
    warm_turn_usd: float | None
    cold_turn_usd: float | None
    cold_events: int = 0
    cold_penalty_usd: float = 0.0
    ttl_source: str = "default"  # "documented" | "empirical" | "default"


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


def _calibrate_family_profile(
    family: str,
    counts_by_bucket: Mapping[tuple[int, int], list[int]],
) -> ProviderTTLProfile:
    buckets = tuple(
        TTLStatBucket(
            lo_minutes=lo,
            hi_minutes=hi,
            warm_count=counts_by_bucket.get((lo, hi), [0, 0])[0],
            total_count=counts_by_bucket.get((lo, hi), [0, 0])[1],
        )
        for lo, hi in TTL_GAP_BUCKETS
    )
    observed_samples = sum(b.total_count for b in buckets if b.lo_minutes >= 5)
    default_ttl = PROVIDER_CACHE_TTL_MINUTES.get(family) or 15

    if family == "Claude":
        return ProviderTTLProfile(
            family=family,
            buckets=buckets,
            observed_samples=observed_samples,
            effective_ttl_minutes=default_ttl,
            expiring_start_minutes=max(0.0, float(default_ttl) - EXPIRING_SOON_MINUTES),
            calibrated=False,
            source="documented",
        )

    qualifying = [b for b in buckets if b.lo_minutes >= 5 and b.total_count >= TTL_CALIBRATION_MIN_SAMPLES]
    if not qualifying:
        return ProviderTTLProfile(
            family=family,
            buckets=buckets,
            observed_samples=observed_samples,
            effective_ttl_minutes=default_ttl,
            expiring_start_minutes=max(0.0, float(default_ttl) - min(EXPIRING_SOON_MINUTES, default_ttl * 0.4)),
            calibrated=False,
            source="default",
        )

    expiring_start: float | None = None
    cold_start: int | None = None
    last_warm_hi: int | None = None

    for b in qualifying:
        rate = b.warm_rate if b.warm_rate is not None else 0.0
        if rate >= TTL_WARM_THRESHOLD:
            last_warm_hi = b.hi_minutes
        if expiring_start is None and rate < TTL_WARM_THRESHOLD:
            expiring_start = float(b.lo_minutes)
        if cold_start is None and rate < TTL_COLD_THRESHOLD:
            cold_start = b.lo_minutes
            break

    if cold_start is not None:
        # If there is an unobserved gap between the last clearly warm bucket and the first cold bucket,
        # anchor the effective TTL to the upper edge of the last warm bucket rather than overshooting.
        if last_warm_hi is not None and cold_start > last_warm_hi:
            effective_ttl = last_warm_hi
        else:
            effective_ttl = cold_start
    elif last_warm_hi is not None:
        effective_ttl = last_warm_hi
    else:
        effective_ttl = default_ttl

    if expiring_start is None or expiring_start >= effective_ttl:
        expiring_start = max(0.0, float(effective_ttl) - min(EXPIRING_SOON_MINUTES, effective_ttl * 0.25))

    return ProviderTTLProfile(
        family=family,
        buckets=buckets,
        observed_samples=observed_samples,
        effective_ttl_minutes=int(effective_ttl),
        expiring_start_minutes=float(expiring_start),
        calibrated=True,
        source="empirical",
    )


def build_ttl_profiles(
    observations: Sequence[tuple[str, float, bool, datetime]],
    *,
    now: datetime | None = None,
    window_days: int | None = TTL_CALIBRATION_WINDOW_DAYS,
) -> dict[str, ProviderTTLProfile]:
    """Build per-provider empirical TTL profiles from ``(family, gap_minutes, warm, ts)`` observations.

    Uses observations within ``window_days`` of ``now`` when a provider has enough recent
    samples (``gap >= 5m``); otherwise falls back to all provided observations for that provider.
    """
    cutoff = (_to_utc(now) - timedelta(days=window_days)) if (now is not None and window_days is not None) else None

    all_counts: dict[str, dict[tuple[int, int], list[int]]] = {}
    recent_counts: dict[str, dict[tuple[int, int], list[int]]] = {}
    families: set[str] = set()

    for family, gap_minutes, warm, ts in observations:
        if gap_minutes < 0:
            continue
        bucket_key = None
        for lo, hi in TTL_GAP_BUCKETS:
            if lo <= gap_minutes < hi:
                bucket_key = (lo, hi)
                break
        if bucket_key is None:
            continue
        families.add(family)
        fam_all = all_counts.setdefault(family, {})
        pair = fam_all.setdefault(bucket_key, [0, 0])
        pair[0] += 1 if warm else 0
        pair[1] += 1

        if cutoff is None or _to_utc(ts) >= cutoff:
            fam_rec = recent_counts.setdefault(family, {})
            rpair = fam_rec.setdefault(bucket_key, [0, 0])
            rpair[0] += 1 if warm else 0
            rpair[1] += 1

    profiles: dict[str, ProviderTTLProfile] = {}
    for family in sorted(families):
        rec = recent_counts.get(family, {})
        rec_qual = sum(v[1] for (lo, _), v in rec.items() if lo >= 5)
        chosen = rec if (cutoff is None or rec_qual >= TTL_CALIBRATION_MIN_SAMPLES) else all_counts.get(family, {})
        profiles[family] = _calibrate_family_profile(family, chosen)
    return profiles


def collect_ttl_profiles_from_store(
    store: Any,
    *,
    now: datetime | None = None,
    days: int | None = None,
) -> tuple[dict[str, ProviderTTLProfile], dict[tuple[str, str], ProviderTTLProfile]]:
    """Compute provider-level and (provider, model)-level empirical TTL profiles from a TelemetryStore."""
    steps = store.all_steps()
    cutoff = (_to_utc(now) - timedelta(days=days)) if (now is not None and days is not None) else None
    prev_by_session: dict[str, tuple[datetime, int]] = {}
    family_obs: list[tuple[str, float, bool, datetime]] = []
    model_obs: dict[tuple[str, str], list[tuple[str, float, bool, datetime]]] = {}

    for step in steps:
        raw_ts = step["ts"]
        try:
            ts = _to_utc(datetime.fromisoformat(raw_ts.replace("Z", "+00:00")))
        except (ValueError, TypeError, AttributeError):
            continue
        sk = step["session_key"]
        inp = int(step["input_tokens"] or 0)
        cr = int(step["cache_read_tokens"] or 0)
        cw = int(step["cache_creation_tokens"] or 0)
        prompt = inp + cr + cw
        family = family_label(step["provider"])
        model = step["model"] or "unknown"

        if sk in prev_by_session and prompt >= COLD_EVENT_MIN_TOKENS:
            prev_ts, prev_prompt = prev_by_session[sk]
            if prev_prompt >= COLD_EVENT_MIN_TOKENS:
                gap = (ts - prev_ts).total_seconds() / 60.0
                if gap >= 0.0 and (cutoff is None or ts >= cutoff):
                    warm = (cr / prompt) >= TTL_WARM_CACHE_SHARE
                    family_obs.append((family, gap, warm, ts))
                    model_obs.setdefault((family, model), []).append((family, gap, warm, ts))
        prev_by_session[sk] = (ts, prompt)

    window = None if days is not None else TTL_CALIBRATION_WINDOW_DAYS
    profiles = build_ttl_profiles(family_obs, now=now, window_days=window)
    by_model: dict[tuple[str, str], ProviderTTLProfile] = {}
    for (family, model), obs in sorted(model_obs.items()):
        built = build_ttl_profiles(obs, now=now, window_days=window)
        if family in built and built[family].observed_samples > 0:
            by_model[(family, model)] = built[family]
    return profiles, by_model


def ttl_profiles_to_dict(
    profiles: Mapping[str, ProviderTTLProfile],
    by_model: Mapping[tuple[str, str], ProviderTTLProfile] | None = None,
) -> dict[str, Any]:
    """Serialize TTL profiles to JSON-safe dicts."""
    def _ser(p: ProviderTTLProfile) -> dict[str, Any]:
        return {
            "family": p.family,
            "source": p.source,
            "calibrated": p.calibrated,
            "effective_ttl_minutes": p.effective_ttl_minutes,
            "expiring_start_minutes": p.expiring_start_minutes,
            "observed_samples_ge_5m": p.observed_samples,
            "buckets": [
                {
                    "label": b.label,
                    "lo_minutes": b.lo_minutes,
                    "hi_minutes": b.hi_minutes,
                    "warm": b.warm_count,
                    "total": b.total_count,
                    "warm_rate": round(b.warm_rate, 4) if b.warm_rate is not None else None,
                }
                for b in p.buckets
                if b.total_count > 0
            ],
        }

    out: dict[str, Any] = {"providers": {k: _ser(v) for k, v in profiles.items()}}
    if by_model:
        out["models"] = [
            {"family": fam, "model": mod, **_ser(prof)}
            for (fam, mod), prof in by_model.items()
        ]
    return out


def _fmt_ttl_window(minutes: float) -> str:
    """Format a TTL threshold cleanly for calibration tables (e.g. 15m, 1h50m, 2h)."""
    m = round(minutes)
    if m < 60:
        return f"{m}m"
    h, rem = divmod(m, 60)
    return f"{h}h" if rem == 0 else f"{h}h{rem}m"


def render_ttl_report(
    profiles: Mapping[str, ProviderTTLProfile],
    width: int = 100,
    by_model: Mapping[tuple[str, str], ProviderTTLProfile] | None = None,
) -> list[Any]:
    """Render empirical cache TTL calibration tables for CLI output."""
    if not profiles:
        return [Text("No cache TTL observations recorded yet.", style="dim italic")]

    summary = Table(
        title="Cache TTL Calibration (prompt ≥ 10k, warm := cache_read/prompt ≥ 50%)",
        box=box.SIMPLE_HEAVY,
        expand=False,
    )
    summary.add_column("Provider", style="bold")
    summary.add_column("Source")
    summary.add_column("Expiring", justify="right")
    summary.add_column("Cold TTL", justify="right")
    summary.add_column("Samples ≥5m", justify="right")
    for lo, hi in TTL_GAP_BUCKETS:
        if lo < 5:
            continue
        lbl = f"{lo}-{hi}m" if hi < 120 else f"{lo // 60}-{hi // 60}h"
        summary.add_column(lbl, justify="right")

    order = ("Claude", "Codex", "Antigravity")
    ordered_fams = [f for f in order if f in profiles] + [f for f in sorted(profiles) if f not in order]
    for fam in ordered_fams:
        prof = profiles[fam]
        src_style = CHART_AQUA if prof.source == "empirical" else ("cyan" if prof.source == "documented" else "dim")
        row = [
            fam,
            Text(prof.source, style=src_style),
            _fmt_ttl_window(prof.expiring_start_minutes),
            _fmt_ttl_window(float(prof.effective_ttl_minutes)),
            str(prof.observed_samples),
        ]
        by_b = {(b.lo_minutes, b.hi_minutes): b for b in prof.buckets}
        for lo, hi in TTL_GAP_BUCKETS:
            if lo < 5:
                continue
            b = by_b.get((lo, hi))
            if b is None or b.total_count == 0:
                row.append(Text("—", style="dim"))
            else:
                pct = round(100.0 * (b.warm_rate or 0.0))
                style = (
                    CHART_AQUA if (b.warm_rate or 0.0) >= TTL_WARM_THRESHOLD
                    else (CHART_ORANGE if (b.warm_rate or 0.0) >= TTL_COLD_THRESHOLD else "bold bright_red")
                )
                row.append(Text(f"{pct}% ({b.total_count})", style=style))
        summary.add_row(*row)

    renderables: list[Any] = [summary]
    if by_model:
        mtab = Table(title="Per-Model Breakdown (≥5m samples)", box=box.SIMPLE, expand=False)
        mtab.add_column("Provider")
        mtab.add_column("Model", style="bold")
        mtab.add_column("Cold TTL", justify="right")
        mtab.add_column("Samples", justify="right")
        for lo, hi in ((5, 10), (10, 15), (15, 30), (30, 60), (60, 120)):
            mtab.add_column(f"{lo}-{hi}m", justify="right")
        for (fam, mod), prof in sorted(by_model.items(), key=lambda item: (item[0][0], -item[1].observed_samples, item[0][1])):
            if prof.observed_samples < 3:
                continue
            by_b = {(b.lo_minutes, b.hi_minutes): b for b in prof.buckets}
            mrow: list[Any] = [fam, mod, _fmt_minutes(float(prof.effective_ttl_minutes)), str(prof.observed_samples)]
            for lo, hi in ((5, 10), (10, 15), (15, 30), (30, 60), (60, 120)):
                b = by_b.get((lo, hi))
                if b is None or b.total_count == 0:
                    mrow.append(Text("—", style="dim"))
                else:
                    pct = round(100.0 * (b.warm_rate or 0.0))
                    mrow.append(f"{pct}% ({b.total_count})")
            mtab.add_row(*mrow)
        if mtab.row_count > 0:
            renderables.append(mtab)
    return renderables


def estimate_cache(
    snapshot: ChatCacheSnapshot,
    now: datetime,
    *,
    running: bool = False,
    ttl_profiles: Mapping[str, ProviderTTLProfile] | None = None,
) -> CacheEstimate:
    """Evaluate cache warmth and next-turn cost for a snapshot at a given time."""
    last_utc = _to_utc(snapshot.last_step_ts)
    now_utc = _to_utc(now)
    idle_minutes = 0.0 if running else max(0.0, (now_utc - last_utc).total_seconds() / 60.0)

    profile = ttl_profiles.get(snapshot.family) if ttl_profiles else None
    if profile is not None:
        ttl: int | None = profile.effective_ttl_minutes
        expiring_start: float | None = profile.expiring_start_minutes
        ttl_source = profile.source
        ttl_estimated = profile.source != "documented"
    else:
        ttl = PROVIDER_CACHE_TTL_MINUTES.get(snapshot.family)
        expiring_start = max(0.0, float(ttl) - EXPIRING_SOON_MINUTES) if ttl is not None else None
        ttl_source = "documented" if snapshot.family == "Claude" else "default"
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
            ttl_source=ttl_source,
        )

    warm_turn_usd = snapshot.context_tokens * rate.cache_read / 1_000_000
    cold_rate = rate.cache_write if snapshot.family == "Claude" else rate.input
    cold_turn_usd = snapshot.context_tokens * cold_rate / 1_000_000
    remaining_minutes = max(0.0, float(ttl) - idle_minutes)

    if running:
        status = "warm"
    elif idle_minutes >= ttl:
        status = "cold"
    elif expiring_start is not None and idle_minutes >= expiring_start:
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
        ttl_source=ttl_source,
    )


def node_cache_snapshot(
    node: ThreadTelemetryNode,
    history: ChatCacheSnapshot | None = None,
) -> ChatCacheSnapshot | None:
    """Build a cache snapshot from a ThreadTelemetryNode's own steps.

    Warmth fields (family, model, context, last timestamp) come from the node's
    latest own step. Cold-rewrite history comes only from ``history``, normally
    ``UsageReport.cache_snapshots[node.thread_id]``: node steps are whole turns
    summed across every API call and merged across the thread's sessions, so
    the per-call heuristic in ``detect_cold_rewrite`` cannot run on them.
    """
    if not node.steps:
        return None

    latest: tuple[datetime, Any] | None = None
    for step in node.steps:
        raw = step.completed_at or step.started_at
        if not raw:
            continue
        try:
            ts = _to_utc(datetime.fromisoformat(raw.replace("Z", "+00:00")))
        except (ValueError, TypeError):
            continue
        if latest is None or ts >= latest[0]:
            latest = (ts, step)

    if latest is None:
        return None

    last_ts, last_step = latest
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
        cold_events=history.cold_events if history is not None else 0,
        cold_penalty_usd=history.cold_penalty_usd if history is not None else 0.0,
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
            style = f"bold {CHART_MAGENTA}"
        else:
            style = "dim"
        return Text(label, style=style)

    if est.status == "expiring":
        rem = _fmt_minutes(est.remaining_minutes or 0.0)
        cost_str = _fmt_usd_compact(est.cold_turn_usd)
        label = f"~{rem}→{cost_str}" if est.ttl_estimated else f"{rem}→{cost_str}"
        style = f"bold {CHART_ORANGE}" if est.cold_turn_usd >= ALERT_MIN_COLD_USD else "dim"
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
    *,
    ttl_profiles: Mapping[str, ProviderTTLProfile] | None = None,
) -> list[tuple[Any, CacheEstimate]]:
    """Filter and sort active (unsettled) chats that warrant a cache expiration or cold alert."""
    results: list[tuple[Any, CacheEstimate]] = []
    for chat in chats:
        tid = getattr(chat, "thread_id", None)
        if tid is None or tid in running_ids or tid not in cache_snapshots:
            continue
        if getattr(chat, "settled", False):
            continue
        est = estimate_cache(cache_snapshots[tid], now, running=False, ttl_profiles=ttl_profiles)
        origin = getattr(chat, "origin", "T3")
        max_idle_hours = ALERT_MAX_IDLE_HOURS if origin == "T3" else EXTERNAL_ALERT_MAX_IDLE_HOURS
        if (
            est.status in ("expiring", "cold")
            and est.idle_minutes <= max_idle_hours * 60.0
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
            style = f"bold {CHART_ORANGE}"
        else:
            cost_str = _fmt_usd_compact(top_est.cold_turn_usd or 0.0)
            idle_str = _fmt_minutes(top_est.idle_minutes)
            line_str = f'▲ Cache cold: "{title}" ~{cost_str} to resume (idle {idle_str})'
            style = (
                "bold bright_red"
                if (top_est.cold_turn_usd or 0.0) >= 0.50
                else f"bold {CHART_MAGENTA}"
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
        style = "bold bright_red" if has_high_cold else f"bold {CHART_ORANGE}"

    text = Text(line_str, style=style, no_wrap=True)
    text.truncate(width, overflow="ellipsis")
    return text


def format_session_cache_lines(est: CacheEstimate, width: int) -> list[Text]:
    """Format session cache lines wrapped to width."""
    if est.status == "unknown" or est.warm_turn_usd is None or est.cold_turn_usd is None:
        return []

    ttl_note = "empirical TTL" if est.ttl_source == "empirical" else "est. TTL"
    line1 = Text("Cache ")
    if est.status == "cold":
        if est.ttl_estimated:
            state_text = f"~cold ({ttl_note})"
            state_style = f"bold {CHART_MAGENTA}" if (est.cold_turn_usd or 0.0) >= ALERT_MIN_COLD_USD else "dim"
        else:
            state_text = f"COLD (idle {_fmt_minutes(est.idle_minutes)})"
            state_style = "bold bright_red" if (est.cold_turn_usd or 0.0) >= 0.50 else f"bold {CHART_MAGENTA}"
        line1.append(state_text, style=state_style)
        line1.append(f" · next ~{_fmt_usd_compact(est.cold_turn_usd)} (warm {_fmt_usd_compact(est.warm_turn_usd)})")
    elif est.status == "expiring":
        rem = _fmt_minutes(est.remaining_minutes or 0.0)
        state_text = f"~expiring {rem}" if est.ttl_estimated else f"expiring {rem}"
        state_style = f"bold {CHART_ORANGE}" if (est.cold_turn_usd or 0.0) >= ALERT_MIN_COLD_USD else "dim"
        line1.append(state_text, style=state_style)
        line1.append(f" · next {_fmt_usd_compact(est.warm_turn_usd)} (cold ~{_fmt_usd_compact(est.cold_turn_usd)})")
    else:  # warm
        if est.ttl_estimated:
            state_text = f"~warm {_fmt_minutes(est.remaining_minutes or 0.0)}" if est.ttl_source == "empirical" else "~warm"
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
