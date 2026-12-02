from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from rich.text import Text

from t3_telemetry.cache_cost import (
    ALERT_MAX_IDLE_HOURS,
    ALERT_MIN_COLD_USD,
    COLD_EVENT_MIN_GAP_MINUTES,
    COLD_EVENT_MIN_SHARE,
    COLD_EVENT_MIN_TOKENS,
    EXPIRING_SOON_MINUTES,
    PROVIDER_CACHE_TTL_MINUTES,
    CacheEstimate,
    ChatCacheSnapshot,
    _fmt_minutes,
    _fmt_usd_compact,
    cache_alert_items,
    detect_cold_rewrite,
    estimate_cache,
    format_cache_alert_line,
    format_cache_badge,
    format_session_cache_lines,
    node_cache_snapshot,
)
from t3_telemetry.models import ModelStep, ThreadTelemetryNode
from t3_telemetry.prices import CostBreakdown, rate_for, step_cost


def test_fmt_helpers():
    assert _fmt_usd_compact(0.0) == "$0.00"
    assert _fmt_usd_compact(0.004) == "$0.00"
    assert _fmt_usd_compact(0.03) == "$0.03"
    assert _fmt_usd_compact(1.4) == "$1.40"
    assert _fmt_usd_compact(12.4) == "$12.40"
    assert _fmt_usd_compact(99.99) == "$99.99"
    assert _fmt_usd_compact(100.0) == "$100"
    assert _fmt_usd_compact(120.4) == "$120"

    assert _fmt_minutes(0.5) == "<1m"
    assert _fmt_minutes(0.0) == "<1m"
    assert _fmt_minutes(1.0) == "1m"
    assert _fmt_minutes(42.0) == "42m"
    assert _fmt_minutes(59.4) == "59m"
    assert _fmt_minutes(60.0) == "1h"
    assert _fmt_minutes(119.0) == "2h"
    assert _fmt_minutes(120.0) == "2h"
    assert _fmt_minutes(1439.0) == "1d"
    assert _fmt_minutes(1440.0) == "1d"
    assert _fmt_minutes(2880.0) == "2d"
    assert _fmt_minutes(4320.0) == "3d"


def test_claude_warmth_transitions():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    snap = ChatCacheSnapshot(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=100_000,
        last_step_ts=t0,
    )

    # 0m: warm
    est_0 = estimate_cache(snap, t0)
    assert est_0.status == "warm"
    assert est_0.idle_minutes == 0.0
    assert est_0.remaining_minutes == 60.0
    assert not est_0.ttl_estimated
    assert est_0.warm_turn_usd == pytest.approx(100_000 * 0.1 / 1_000_000)
    assert est_0.cold_turn_usd == pytest.approx(100_000 * 2.5 / 1_000_000)

    # 50m: expiring (remaining 10m <= EXPIRING_SOON_MINUTES)
    t_50 = t0 + timedelta(minutes=50)
    est_50 = estimate_cache(snap, t_50)
    assert est_50.status == "expiring"
    assert est_50.idle_minutes == 50.0
    assert est_50.remaining_minutes == pytest.approx(10.0)

    # 55m: expiring (remaining 5m <= EXPIRING_SOON_MINUTES)
    t_55 = t0 + timedelta(minutes=55)
    est_55 = estimate_cache(snap, t_55)
    assert est_55.status == "expiring"
    assert est_55.idle_minutes == 55.0
    assert est_55.remaining_minutes == pytest.approx(5.0)

    # 60m: cold (idle 60m >= ttl 60m)
    t_60 = t0 + timedelta(minutes=60)
    est_60 = estimate_cache(snap, t_60)
    assert est_60.status == "cold"
    assert est_60.idle_minutes == 60.0
    assert est_60.remaining_minutes == 0.0


def test_running_forces_warm():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    snap = ChatCacheSnapshot(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=100_000,
        last_step_ts=t0,
    )
    t_idle = t0 + timedelta(hours=5)
    est = estimate_cache(snap, t_idle, running=True)
    assert est.status == "warm"
    assert est.idle_minutes == 0.0
    assert est.remaining_minutes == 60.0


def test_codex_and_antigravity_pricing_and_estimated():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    # Codex (e.g. gpt-6.1-sol: input=2, cache_read=0.1, cache_write=2.5)
    # Cold turn must use rate.input ($2), not rate.cache_write ($2.5)
    codex_snap = ChatCacheSnapshot(
        family="Codex",
        model="gpt-6.1-sol",
        context_tokens=50_000,
        last_step_ts=t0,
    )
    est_codex = estimate_cache(codex_snap, t0)
    assert est_codex.ttl_estimated is True
    assert est_codex.ttl_minutes == 60
    assert est_codex.warm_turn_usd == pytest.approx(50_000 * 0.1 / 1_000_000)
    assert est_codex.cold_turn_usd == pytest.approx(50_000 * 2.0 / 1_000_000)

    # Antigravity (e.g. gemini-3.8-flash: input=0.75, cache_read=0.075, cache_write=0.9375)
    # Cold turn must use rate.input ($0.75), not rate.cache_write ($0.9375)
    ag_snap = ChatCacheSnapshot(
        family="Antigravity",
        model="gemini-3.8-flash",
        context_tokens=80_000,
        last_step_ts=t0,
    )
    est_ag = estimate_cache(ag_snap, t0)
    assert est_ag.ttl_estimated is True
    assert est_ag.ttl_minutes == 15
    assert est_ag.warm_turn_usd == pytest.approx(80_000 * 0.075 / 1_000_000)
    assert est_ag.cold_turn_usd == pytest.approx(80_000 * 0.75 / 1_000_000)


def test_long_context_tier_pricing():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    # claude-haiku-5-5: > 100k uses Rate(0.5, 2.5, 0.05, 0.625)
    snap = ChatCacheSnapshot(
        family="Claude",
        model="claude-haiku-5-5",
        context_tokens=120_000,
        last_step_ts=t0,
    )
    est = estimate_cache(snap, t0)
    assert est.warm_turn_usd == pytest.approx(120_000 * 0.05 / 1_000_000)
    assert est.cold_turn_usd == pytest.approx(120_000 * 0.625 / 1_000_000)


def test_unknown_status_conditions():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

    # Unpriced model
    snap_unpriced = ChatCacheSnapshot(
        family="Claude",
        model="unpriced-model-xyz",
        context_tokens=50_000,
        last_step_ts=t0,
    )
    est_unpriced = estimate_cache(snap_unpriced, t0)
    assert est_unpriced.status == "unknown"
    assert est_unpriced.remaining_minutes is None
    assert est_unpriced.warm_turn_usd is None
    assert est_unpriced.cold_turn_usd is None

    # Zero context
    snap_zero = ChatCacheSnapshot(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=0,
        last_step_ts=t0,
    )
    est_zero = estimate_cache(snap_zero, t0)
    assert est_zero.status == "unknown"

    # Unknown family (ttl is None)
    snap_other = ChatCacheSnapshot(
        family="Other",
        model="claude-sonnet-5-5",
        context_tokens=50_000,
        last_step_ts=t0,
    )
    est_other = estimate_cache(snap_other, t0)
    assert est_other.status == "unknown"
    assert est_other.ttl_minutes is None


def test_detect_cold_rewrite_claude():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=65)  # gap > 5m

    # Claude cold rewrite: cw >= 10k and cw/prompt >= 40%
    counts = (0, 0, 100_000, 1_000)
    cost = step_cost("claude-sonnet-5-5", t1, *counts)
    penalty = detect_cold_rewrite(
        prev_ts=t0,
        prev_ctx=100_000,
        ts=t1,
        family="Claude",
        model="claude-sonnet-5-5",
        counts=counts,
        cost=cost,
    )
    # Warm cost would be 100k cache_read instead of cache_write:
    # cw rate: 2.5, cr rate: 0.1 -> delta: 100k * 2.4 / 1M = $0.24
    assert penalty == pytest.approx(0.24)

    # Reject short gap (< 5m)
    t_short = t0 + timedelta(minutes=4)
    short_penalty = detect_cold_rewrite(
        prev_ts=t0,
        prev_ctx=100_000,
        ts=t_short,
        family="Claude",
        model="claude-sonnet-5-5",
        counts=counts,
        cost=cost,
    )
    assert short_penalty == 0.0

    # Reject low-share spike (cw < 40% of prompt)
    counts_low_share = (0, 80_000, 20_000, 1_000)  # prompt=100k, cw=20k (20%)
    cost_low = step_cost("claude-sonnet-5-5", t1, *counts_low_share)
    penalty_low_share = detect_cold_rewrite(
        prev_ts=t0,
        prev_ctx=100_000,
        ts=t1,
        family="Claude",
        model="claude-sonnet-5-5",
        counts=counts_low_share,
        cost=cost_low,
    )
    assert penalty_low_share == 0.0

    # Reject small tokens (cw < 10k)
    counts_small = (0, 0, 5_000, 1_000)
    cost_small = step_cost("claude-sonnet-5-5", t1, *counts_small)
    penalty_small = detect_cold_rewrite(
        prev_ts=t0,
        prev_ctx=100_000,
        ts=t1,
        family="Claude",
        model="claude-sonnet-5-5",
        counts=counts_small,
        cost=cost_small,
    )
    assert penalty_small == 0.0


def test_cold_rewrite_counts_only_the_previous_context():
    """New content written after a gap costs the same warm or cold; only the old prefix is penalty."""
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=65)
    counts = (0, 0, 100_000, 1_000)  # 20k old context rewritten plus 80k new
    cost = step_cost("claude-sonnet-5-5", t1, *counts)
    penalty = detect_cold_rewrite(t0, 20_000, t1, "Claude", "claude-sonnet-5-5", counts, cost)
    assert penalty == pytest.approx(20_000 * 2.4 / 1_000_000)
    # A previous context too small to matter, or one already read from cache, is no cold rewrite.
    assert detect_cold_rewrite(t0, 5_000, t1, "Claude", "claude-sonnet-5-5", counts, cost) == 0.0
    read = (0, 30_000, 70_000, 1_000)
    assert detect_cold_rewrite(t0, 35_000, t1, "Claude", "claude-sonnet-5-5", read,
                               step_cost("claude-sonnet-5-5", t1, *read)) == 0.0

    codex = (60_000, 0, 0, 1_000)
    codex_cost = step_cost("gpt-6.1-sol", t1, *codex)
    assert detect_cold_rewrite(t0, 20_000, t1, "Codex", "gpt-6.1-sol", codex, codex_cost) == pytest.approx(
        20_000 * 1.9 / 1_000_000)


def test_detect_cold_rewrite_non_claude():
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=20)  # gap > 5m

    # Codex cold rewrite: prev_ctx >= 10k, inp >= 10k, inp/prompt >= 40%
    counts = (50_000, 0, 0, 1_000)  # input spike
    cost = step_cost("gpt-6.1-sol", t1, *counts)
    penalty = detect_cold_rewrite(
        prev_ts=t0,
        prev_ctx=50_000,
        ts=t1,
        family="Codex",
        model="gpt-6.1-sol",
        counts=counts,
        cost=cost,
    )
    # Warm cost would turn inp into cr:
    # input rate: 2.0, cache_read: 0.1 -> delta: 50k * 1.9 / 1M = $0.095
    assert penalty == pytest.approx(0.095)

    # Reject if prev_ctx < 10k
    penalty_no_prev = detect_cold_rewrite(
        prev_ts=t0,
        prev_ctx=5_000,
        ts=t1,
        family="Codex",
        model="gpt-6.1-sol",
        counts=counts,
        cost=cost,
    )
    assert penalty_no_prev == 0.0


def test_node_cache_snapshot_ignores_subagents():
    t0 = "2026-11-20T12:00:00Z"
    t1 = "2026-11-20T13:10:00Z"

    # Node has steps for own thread, and combined_steps includes subagent steps
    step1 = ModelStep(
        step_index=1,
        completed_at=t0,
        input_tokens=10_000,
        cache_creation_tokens=100_000,
        output_tokens=1_000,
    )
    step2 = ModelStep(
        step_index=2,
        completed_at=t1,
        input_tokens=10_000,
        cache_creation_tokens=100_000,
        output_tokens=1_000,
    )
    subagent_step = ModelStep(
        step_index=99,
        completed_at="2026-11-20T15:00:00Z",
        input_tokens=500_000,
        output_tokens=50_000,
    )

    node = ThreadTelemetryNode(
        thread_id="root-chat",
        title="Root Thread",
        driver="claudeAgent",
        provider_instance_id="claude-1",
        model="claude-sonnet-5-5",
        steps=[step1, step2],
        combined_steps=[step1, step2, subagent_step],
        subagents=[
            ThreadTelemetryNode(
                thread_id="sub-1",
                title="Subagent",
                driver="claudeAgent",
                provider_instance_id="claude-1",
                model="claude-sonnet-5-5",
                steps=[subagent_step],
            )
        ],
    )

    snap = node_cache_snapshot(node)
    assert snap is not None
    assert snap.family == "Claude"
    assert snap.model == "claude-sonnet-5-5"
    assert snap.last_step_ts == datetime(2026, 11, 20, 13, 10, tzinfo=timezone.utc)
    # Own step2 total tokens: 10k + 100k + 1k = 111_000 (not 550k from subagent)
    assert snap.context_tokens == 111_000
    # Node steps are whole turns, so cold history comes only from the report snapshot.
    assert snap.cold_events == 0
    assert snap.cold_penalty_usd == 0.0

    history = ChatCacheSnapshot(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=1,
        last_step_ts=datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc),
        cold_events=3,
        cold_penalty_usd=1.25,
    )
    with_history = node_cache_snapshot(node, history)
    assert with_history is not None
    assert (with_history.cold_events, with_history.cold_penalty_usd) == (3, 1.25)
    # Warmth fields still come from the node, not the history snapshot.
    assert with_history.context_tokens == 111_000
    assert with_history.last_step_ts == datetime(2026, 11, 20, 13, 10, tzinfo=timezone.utc)

    # Empty node.steps yields None
    empty_node = ThreadTelemetryNode(
        thread_id="empty-chat",
        title="Empty",
        driver="claudeAgent",
        provider_instance_id="claude-1",
        model="claude-sonnet-5-5",
        steps=[],
    )
    assert node_cache_snapshot(empty_node) is None


def test_cache_alert_items():
    now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

    # 1. Expiring chat (idle 55m -> remaining 5m, Claude Sonnet 100k -> cold ~$0.25)
    t_exp = now - timedelta(minutes=55)
    snap_exp = ChatCacheSnapshot("Claude", "claude-sonnet-5-5", 100_000, t_exp)

    # 2. High-cost cold chat (idle 2h -> cold, Claude Opus 100k -> cold 100k * 5.0 / 1M = $0.50)
    t_cold = now - timedelta(hours=2)
    snap_cold = ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, t_cold)

    # 3. Running chat (would be cold, but thread_id is in running_ids)
    snap_run = ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, t_cold)

    # 4. Old chat (> 24h idle)
    t_old = now - timedelta(hours=25)
    snap_old = ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, t_old)

    # 5. Cheap cold chat (< $0.25 cold cost)
    snap_cheap = ChatCacheSnapshot("Claude", "claude-haiku-5-5", 10_000, t_cold)

    chats = [
        SimpleNamespace(thread_id="c_cold", title="Cold Task"),
        SimpleNamespace(thread_id="c_exp", title="Expiring Task"),
        SimpleNamespace(thread_id="c_run", title="Running Task"),
        SimpleNamespace(thread_id="c_old", title="Old Task"),
        SimpleNamespace(thread_id="c_cheap", title="Cheap Task"),
    ]
    snapshots = {
        "c_cold": snap_cold,
        "c_exp": snap_exp,
        "c_run": snap_run,
        "c_old": snap_old,
        "c_cheap": snap_cheap,
    }

    alerts = cache_alert_items(chats, snapshots, now, running_ids=frozenset({"c_run"}))

    # Should only contain expiring and cold (excluding running, old, cheap)
    alert_ids = [c.thread_id for c, _ in alerts]
    assert alert_ids == ["c_exp", "c_cold"]
    # Expiring ordered before cold
    assert alerts[0][1].status == "expiring"
    assert alerts[1][1].status == "cold"


def test_format_cache_badge():
    now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

    # Unknown
    unk = CacheEstimate(
        family="Other",
        model=None,
        context_tokens=0,
        last_step_ts=now,
        idle_minutes=0.0,
        ttl_minutes=None,
        ttl_estimated=True,
        remaining_minutes=None,
        status="unknown",
        warm_turn_usd=None,
        cold_turn_usd=None,
    )
    assert format_cache_badge(unk).plain == ""

    # Cold estimated (Codex/Antigravity) -> same "COLD $X.XX" label, yellow color
    cold_est = CacheEstimate(
        family="Codex",
        model="gpt-6.1-sol",
        context_tokens=100_000,
        last_step_ts=now - timedelta(minutes=30),
        idle_minutes=30.0,
        ttl_minutes=15,
        ttl_estimated=True,
        remaining_minutes=0.0,
        status="cold",
        warm_turn_usd=0.01,
        cold_turn_usd=0.30,
    )
    b_cold_est = format_cache_badge(cold_est)
    assert b_cold_est.plain == "COLD $0.30"
    assert b_cold_est.style == "bold #ffd75f"

    # Cheap cold (< $0.25) -> blank
    cold_cheap = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=10_000,
        last_step_ts=now - timedelta(hours=2),
        idle_minutes=120.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=0.0,
        status="cold",
        warm_turn_usd=0.003,
        cold_turn_usd=0.10,
    )
    assert format_cache_badge(cold_cheap).plain == ""

    # Cold Claude >= $0.50 -> bold bright_red
    cold_red = CacheEstimate(
        family="Claude",
        model="claude-opus-5-5",
        context_tokens=100_000,
        last_step_ts=now - timedelta(hours=2),
        idle_minutes=120.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=0.0,
        status="cold",
        warm_turn_usd=0.02,
        cold_turn_usd=0.60,
    )
    b_cold_red = format_cache_badge(cold_red)
    assert b_cold_red.plain == "COLD $0.60"
    assert b_cold_red.style == "bold bright_red"

    # Expiring Claude >= $0.25 -> yellow
    exp_claude = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=100_000,
        last_step_ts=now - timedelta(minutes=54),
        idle_minutes=54.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=6.0,
        status="expiring",
        warm_turn_usd=0.01,
        cold_turn_usd=0.25,
    )
    b_exp = format_cache_badge(exp_claude)
    assert b_exp.plain == "6m → $0.25"
    assert b_exp.style == "bold #ffd75f"

    # Warm Claude -> blank
    warm_claude = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=60_000,
        last_step_ts=now - timedelta(minutes=18),
        idle_minutes=18.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=42.0,
        status="warm",
        warm_turn_usd=0.03,
        cold_turn_usd=0.75,
    )
    assert format_cache_badge(warm_claude).plain == ""


def test_format_cache_alert_line():
    now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

    # Empty alerts
    assert format_cache_alert_line([], 80) is None
    assert format_cache_alert_line([], 0) is None

    # Expiring-only alerts do not show a cold-cache bar
    est_exp = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=100_000,
        last_step_ts=now - timedelta(minutes=54),
        idle_minutes=54.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=6.0,
        status="expiring",
        warm_turn_usd=0.01,
        cold_turn_usd=1.40,
    )
    chat1 = SimpleNamespace(title="Feature Build")
    assert format_cache_alert_line([(chat1, est_exp)], 100) is None

    # Single semi-cold alert ($0.25-$0.49) -> yellow
    est_semi = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=60_000,
        last_step_ts=now - timedelta(hours=2),
        idle_minutes=120.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=0.0,
        status="cold",
        warm_turn_usd=0.01,
        cold_turn_usd=0.35,
    )
    line_semi = format_cache_alert_line([(chat1, est_semi)], 100)
    assert line_semi is not None
    assert line_semi.plain == "▲ 1 cold cache"
    assert line_semi.style == "bold #ffd75f"

    # Single cold alert >= $0.50 -> red
    est_cold = CacheEstimate(
        family="Claude",
        model="claude-opus-5-5",
        context_tokens=100_000,
        last_step_ts=now - timedelta(hours=4),
        idle_minutes=240.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=0.0,
        status="cold",
        warm_turn_usd=0.02,
        cold_turn_usd=0.97,
    )
    chat2 = SimpleNamespace(title="Bug Fix")
    line2 = format_cache_alert_line([(chat2, est_cold)], 100)
    assert line2 is not None
    assert line2.plain == "▲ 1 cold cache"
    assert line2.style == "bold bright_red"

    # Multiple cold alerts (expiring ones ignored in count)
    many_alerts = [(chat1, est_exp), (chat1, est_semi), (chat2, est_cold)]
    line_many = format_cache_alert_line(many_alerts, 120)
    assert line_many is not None
    assert line_many.plain == "▲ 2 cold caches"
    assert line_many.style == "bold bright_red"  # contains cold >= 0.50

    # Truncation to narrow width
    narrow = format_cache_alert_line([(chat2, est_cold)], 10)
    assert narrow is not None
    assert len(narrow.plain) <= 10
    assert narrow.plain.endswith("…")


def test_format_session_cache_lines():
    now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

    # Warm session with cold rewrites
    warm_est = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=60_000,
        last_step_ts=now - timedelta(minutes=18),
        idle_minutes=18.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=42.0,
        status="warm",
        warm_turn_usd=0.03,
        cold_turn_usd=0.75,
        cold_events=2,
        cold_penalty_usd=0.48,
    )
    lines = format_session_cache_lines(warm_est, 80)
    assert len(lines) == 2
    assert "Cache warm 42m · next $0.03 (cold ~$0.75)" in lines[0].plain
    assert "Cold rewrites 2 (−$0.48 penalty)" in lines[1].plain

    # Cold session without cold rewrites
    cold_est = CacheEstimate(
        family="Claude",
        model="claude-sonnet-5-5",
        context_tokens=60_000,
        last_step_ts=now - timedelta(hours=2),
        idle_minutes=120.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=0.0,
        status="cold",
        warm_turn_usd=0.03,
        cold_turn_usd=0.75,
        cold_events=0,
        cold_penalty_usd=0.0,
    )
    lines_cold = format_session_cache_lines(cold_est, 80)
    assert len(lines_cold) == 1
    assert "Cache COLD (idle 2h) · next ~$0.75 (warm $0.03)" in lines_cold[0].plain

    # Unknown status returns []
    unk_est = CacheEstimate(
        family="Other",
        model=None,
        context_tokens=0,
        last_step_ts=now,
        idle_minutes=0.0,
        ttl_minutes=None,
        ttl_estimated=True,
        remaining_minutes=None,
        status="unknown",
        warm_turn_usd=None,
        cold_turn_usd=None,
    )
    assert format_session_cache_lines(unk_est, 80) == []


def test_settled_and_external_chats_filtered_from_alerts():
    from t3_telemetry.models import AppThreadRecord
    from t3_telemetry.tui import home_chats

    now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    settled_app = AppThreadRecord(
        thread_id="t_settled",
        project_id="p1",
        title="Done Thread",
        default_provider="claude",
        provider_instance_id=None,
        model="claude-opus-5-5",
        thinking_level=None,
        active_provider_thread_id=None,
        parent_thread_id=None,
        root_thread_id=None,
        relationship_to_parent=None,
        created_at="2026-11-20T08:00:00Z",
        updated_at="2026-11-20T09:00:00Z",
        settled_at="2026-11-20T09:05:00Z",
        settled_override="settled",
    )
    active_app = AppThreadRecord(
        thread_id="t_active",
        project_id="p1",
        title="Active Thread",
        default_provider="claude",
        provider_instance_id=None,
        model="claude-opus-5-5",
        thinking_level=None,
        active_provider_thread_id=None,
        parent_thread_id=None,
        root_thread_id=None,
        relationship_to_parent=None,
        created_at="2026-11-20T08:00:00Z",
        updated_at="2026-11-20T09:00:00Z",
    )
    snoozed_app = AppThreadRecord(
        thread_id="t_snoozed",
        project_id="p1",
        title="Snoozed Thread",
        default_provider="claude",
        provider_instance_id=None,
        model="claude-opus-5-5",
        thinking_level=None,
        active_provider_thread_id=None,
        parent_thread_id=None,
        root_thread_id=None,
        relationship_to_parent=None,
        created_at="2026-11-20T08:00:00Z",
        updated_at="2026-11-20T09:00:00Z",
        snoozed_until="2099-01-01T00:00:00Z",
    )
    assert settled_app.is_inactive(now) is True
    assert active_app.is_inactive(now) is False
    assert snoozed_app.is_inactive(now) is True

    chats = home_chats([settled_app, active_app, snoozed_app])
    stale_cli = SimpleNamespace(thread_id="session:cli:1", title="Old CLI", origin="CLI", settled=False)
    chats_all = [*chats, stale_cli]

    snapshots = {
        "t_settled": ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, now - timedelta(hours=3)),
        "t_active": ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, now - timedelta(hours=3)),
        "t_snoozed": ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, now - timedelta(hours=3)),
        "session:cli:1": ChatCacheSnapshot("Claude", "claude-opus-5-5", 100_000, now - timedelta(hours=3)),
    }
    alerts = cache_alert_items(chats_all, snapshots, now)
    assert [c.thread_id for c, _ in alerts] == ["t_active"]


def test_empirical_ttl_calibration_and_estimate_cache():
    from t3_telemetry.cache_cost import build_ttl_profiles

    now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    obs = []
    # Antigravity: 5-10m is 60% warm (expiring), 10-15m is 20% warm (cold)
    for i in range(5):
        obs.append(("Antigravity", 7.0, i < 3, now - timedelta(hours=1)))
        obs.append(("Antigravity", 12.0, i < 1, now - timedelta(hours=1)))
    # Codex: stays 100% warm through 30-60m, 83% in 60-120m, 20% in 360-1440m
    for i in range(6):
        obs.append(("Codex", 20.0, True, now - timedelta(hours=1)))
        obs.append(("Codex", 45.0, True, now - timedelta(hours=1)))
        obs.append(("Codex", 90.0, i < 5, now - timedelta(hours=1)))
        obs.append(("Codex", 500.0, i < 1, now - timedelta(hours=1)))
    # Claude: always stays documented 60m
    for i in range(6):
        obs.append(("Claude", 45.0, True, now - timedelta(hours=1)))
        obs.append(("Claude", 90.0, False, now - timedelta(hours=1)))

    profiles = build_ttl_profiles(obs, now=now)
    assert profiles["Claude"].source == "documented"
    assert profiles["Claude"].effective_ttl_minutes == 60

    assert profiles["Antigravity"].source == "empirical"
    assert profiles["Antigravity"].expiring_start_minutes == 5.0
    assert profiles["Antigravity"].effective_ttl_minutes == 10

    assert profiles["Codex"].source == "empirical"
    assert profiles["Codex"].effective_ttl_minutes == 120

    # Verify estimate_cache respects calibrated profiles
    ag_snap = ChatCacheSnapshot("Antigravity", "gemini-3.8-flash", 80_000, now - timedelta(minutes=7))
    est_ag = estimate_cache(ag_snap, now, ttl_profiles=profiles)
    assert est_ag.status == "expiring"
    assert est_ag.ttl_minutes == 10
    assert est_ag.ttl_source == "empirical"

    codex_snap = ChatCacheSnapshot("Codex", "gpt-6.1-sol", 80_000, now - timedelta(minutes=45))
    est_codex = estimate_cache(codex_snap, now, ttl_profiles=profiles)
    assert est_codex.status == "warm"
    assert est_codex.ttl_minutes == 120
    assert est_codex.ttl_source == "empirical"


def test_detect_cold_rewrite_and_estimate_cache_respect_speed_and_1h_writes(rate_catalog_writer):
    from t3_telemetry.models import RequestUsage

    rate_catalog_writer({
        # Flat cache/input pricing with 2x fast multiplier: a speed premium alone
        # must NEVER manufacture a cold-rewrite penalty.
        "flat-fast-model": {
            "input_cost_per_token": 2.0 / 1_000_000,
            "output_cost_per_token": 8.0 / 1_000_000,
            "cache_read_input_token_cost": 2.0 / 1_000_000,
            "cache_creation_input_token_cost": 2.0 / 1_000_000,
            "provider_specific_entry": {"fast": 2.0},
        },
        # Claude-like model with fast 2x multiplier and 1h cache write pricing.
        "claude-speed-model": {
            "input_cost_per_token": 2.0 / 1_000_000,
            "output_cost_per_token": 10.0 / 1_000_000,
            "cache_read_input_token_cost": 0.2 / 1_000_000,
            "cache_creation_input_token_cost": 2.5 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr": 4.0 / 1_000_000,
            "provider_specific_entry": {"fast": 2.0},
        },
        # Codex-like model with ultrafast rates and 1h cache write pricing.
        "codex-ultra-model": {
            "input_cost_per_token": 2.0 / 1_000_000,
            "output_cost_per_token": 10.0 / 1_000_000,
            "cache_read_input_token_cost": 0.2 / 1_000_000,
            "cache_creation_input_token_cost": 2.5 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr": 4.0 / 1_000_000,
            "input_cost_per_token_ultrafast": 6.0 / 1_000_000,
            "output_cost_per_token_ultrafast": 30.0 / 1_000_000,
            "cache_read_input_token_cost_ultrafast": 0.6 / 1_000_000,
            "cache_creation_input_token_cost_ultrafast": 7.5 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr_ultrafast": 12.0 / 1_000_000,
        },
    })

    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=65)

    # 1. Speed premium alone cannot manufacture a cold-rewrite alert on Claude or Codex.
    claude_counts = (0, 0, 100_000, 1_000)
    flat_claude_cost = step_cost("flat-fast-model", t1, *claude_counts, speed="fast")
    assert detect_cold_rewrite(
        t0, 100_000, t1, "Claude", "flat-fast-model", claude_counts, flat_claude_cost, speed="fast"
    ) == 0.0

    codex_counts = (100_000, 0, 0, 1_000)
    flat_codex_cost = step_cost("flat-fast-model", t1, *codex_counts, speed="fast")
    assert detect_cold_rewrite(
        t0, 100_000, t1, "Codex", "flat-fast-model", codex_counts, flat_codex_cost, speed="fast"
    ) == 0.0

    # 2. Claude fast + 1h cache write penalty compares fast actual against fast warm.
    fast_1h_cost = step_cost(
        "claude-speed-model", t1, 0, 0, 100_000, 1_000, speed="fast", cache_write_1h=40_000
    )
    penalty_claude = detect_cold_rewrite(
        t0, 100_000, t1, "Claude", "claude-speed-model", (0, 0, 100_000, 1_000),
        fast_1h_cost, speed="fast", cache_write_1h=40_000,
    )
    # Fast rates: cw5m=5.0, cw1h=8.0, cr=0.4 -> penalty = (60k*(5.0-0.4) + 40k*(8.0-0.4)) / 1e6
    expected_claude = (60_000 * (5.0 - 0.4) + 40_000 * (8.0 - 0.4)) / 1_000_000
    assert penalty_claude == pytest.approx(expected_claude)

    # 3. Non-Claude ultrafast with 1h cache writes passes both speed and cache_write_1h to warm_cost.
    ultra_counts = (60_000, 0, 20_000, 1_000)
    ultra_cost = step_cost(
        "codex-ultra-model", t1, *ultra_counts, speed="ultrafast", cache_write_1h=20_000
    )
    penalty_codex = detect_cold_rewrite(
        t0, 60_000, t1, "Codex", "codex-ultra-model", ultra_counts,
        ultra_cost, speed="ultrafast", cache_write_1h=20_000,
    )
    # Ultrafast rates: inp=6.0, cr=0.6 -> only the 60k input->cr difference counts
    expected_codex = 60_000 * (6.0 - 0.6) / 1_000_000
    assert penalty_codex == pytest.approx(expected_codex)

    # 4. estimate_cache and node_cache_snapshot honor speed tier.
    node = ThreadTelemetryNode(
        thread_id="fast-chat",
        title="Fast Chat",
        driver="claudeAgent",
        provider_instance_id="claude-1",
        model="claude-speed-model",
        steps=[
            ModelStep(
                step_index=1,
                completed_at=t0.isoformat().replace("+00:00", "Z"),
                input_tokens=10_000,
                cache_creation_tokens=90_000,
                output_tokens=0,
                usage_parts=(
                    RequestUsage(
                        model="claude-speed-model",
                        input=10_000,
                        cache_write=90_000,
                        speed="fast",
                    ),
                ),
            )
        ],
    )
    snap = node_cache_snapshot(node)
    assert snap is not None
    assert snap.speed == "fast"
    est = estimate_cache(snap, t0)
    assert est.warm_turn_usd == pytest.approx(100_000 * 0.4 / 1_000_000)
    assert est.cold_turn_usd == pytest.approx(100_000 * 5.0 / 1_000_000)
