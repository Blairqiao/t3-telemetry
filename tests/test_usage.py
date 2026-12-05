from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from t3_telemetry.models import ModelStep, ThreadTelemetryNode
from t3_telemetry.usage import UsageCache, period_window, provider_family, stats_for_node

ZONE = ZoneInfo("America/Los_Angeles")
NOW = datetime(2026, 11, 4, 20, tzinfo=ZONE)


def node(id, title, driver, steps=(), children=()):
    return ThreadTelemetryNode(thread_id=id, title=title, driver=driver, provider_instance_id=None,
                               model="m", steps=list(steps), subagents=list(children))


def step(index, date, tokens=10):
    return ModelStep(step_index=index, started_at=date, input_tokens=tokens)


def test_windows():
    week = period_window("week", NOW)
    assert week.start == datetime(2026, 11, 2, tzinfo=ZONE)
    assert len(week.bucket_starts) == 7
    dec = period_window("month", datetime(2026, 12, 15, tzinfo=ZONE))
    assert dec.end == datetime(2027, 1, 1, tzinfo=ZONE)
    assert len(period_window("month", datetime(2027, 2, 1, tzinfo=ZONE)).bucket_starts) == 28
    assert len(period_window("today", datetime(2026, 11, 1, 12, tzinfo=ZONE)).bucket_starts) == 25
    with pytest.raises(ValueError):
        period_window("today", datetime(2026, 1, 1))


def test_families():
    assert [provider_family(x) for x in ("claudeAgent", "codex_uuid", "antigravity_gemini_secondary", "")] == ["Claude", "Codex", "Antigravity", "Other"]
    assert provider_family(None, "codex_x") == "Codex"


def test_usage_cache_needs_reader(tmp_path):
    cache = UsageCache()
    with pytest.raises(ValueError, match="UsageCache needs a reader"):
        cache.get(tmp_path, None)


def test_usage_cache_ttl_force_and_failure(tmp_path):
    import sqlite3
    from t3_telemetry.usage import UsageCache

    now = [0.0]
    calls = []
    report = object()

    def reader(path, snapshot):
        calls.append((path, snapshot))
        if len(calls) == 4:
            raise sqlite3.OperationalError("unavailable")
        return report

    cache = UsageCache(max_age=5, clock=lambda: now[0], reader=reader)
    assert cache.get(tmp_path, None) is report
    assert cache.get(tmp_path, None) is report
    assert len(calls) == 1
    now[0] = 5
    assert cache.get(tmp_path, None) is report
    assert cache.get(tmp_path, None, force=True) is report
    assert cache.get(tmp_path, None, force=True) is report
    assert len(calls) == 4
    empty = UsageCache(reader=lambda *_: (_ for _ in ()).throw(OSError()))
    assert empty.get(tmp_path, None) is None


def test_usage_cache_backs_off_after_failure(tmp_path):
    from t3_telemetry.usage import UsageCache

    now = [0.0]
    calls = []

    def reader(*_):
        calls.append(now[0])
        raise OSError("locked")

    cache = UsageCache(max_age=5, clock=lambda: now[0], reader=reader)
    assert cache.get(tmp_path, None) is None
    now[0] = 1
    assert cache.get(tmp_path, None) is None
    assert calls == [0.0]
    now[0] = 5
    cache.get(tmp_path, None)
    assert calls == [0.0, 5]


def test_usage_cache_background_refresh_keeps_old_report(tmp_path):
    import threading
    from t3_telemetry.usage import UsageCache

    now = [0.0]
    release_first = threading.Event()
    release_second = threading.Event()
    reports = iter([("first", release_first), ("second", release_second)])

    def reader(*_):
        report, ready = next(reports)
        ready.wait(5)
        return report

    cache = UsageCache(max_age=5, clock=lambda: now[0], reader=reader, background=True)
    assert cache.get(tmp_path, None) is None
    assert cache.get(tmp_path, None) is None  # only one initial worker
    release_first.set()
    cache._worker.join(5)
    assert cache.get(tmp_path, None) == "first"
    now[0] = 6
    assert cache.get(tmp_path, None) == "first"  # refresh runs in the background
    assert cache.get(tmp_path, None) == "first"  # one worker at a time
    release_second.set()
    cache._worker.join(5)
    assert cache.get(tmp_path, None) == "second"


def test_usage_cache_background_worker_swallows_unexpected_errors(tmp_path):
    from t3_telemetry.usage import UsageCache

    now = [0.0]
    calls = []

    def reader(*_):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("bad row")
        return "first"

    cache = UsageCache(max_age=5, clock=lambda: now[0], reader=reader, background=True)
    cache.get(tmp_path, None)
    cache._worker.join(5)
    now[0] = 6
    cache.get(tmp_path, None)
    cache._worker.join(5)
    assert cache.get(tmp_path, None) == "first"
    assert len(calls) == 2  # the failure also waits max_age before retrying


def test_store_report_attribution_and_boundaries(tmp_path):
    from t3_telemetry.db_t3 import T3StateSnapshot
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report, read_store_usage_report

    store = TelemetryStore(tmp_path / 'usage.sqlite')
    store.upsert_sessions([
        SessionRecord('claude:main', 'claude', 'main'),
        SessionRecord('claude:child', 'claude', 'child', parent_session_key='claude:main'),
        SessionRecord('codex:bound', 'codex', 'bound'),
        SessionRecord('codex:free', 'codex', 'free', cwd='/work/project'),
    ])
    store.replace_t3_graph([
        {'thread_id': 'root', 'title': 'Root'},
        {'thread_id': 'child', 'title': 'Child', 'parent_thread_id': 'root'},
    ], [
        {'session_key': 'claude:main', 'thread_id': 'root'},
        {'session_key': 'codex:bound', 'thread_id': 'child'},
    ])
    store.upsert_steps([
        StepRecord('claude:main', 'a', utc_iso('2026-11-04T08:00:00Z'), input_tokens=1, cache_read_tokens=2),
        StepRecord('claude:child', 'b', utc_iso('2026-11-05T02:00:00Z'), cache_creation_tokens=3),
        StepRecord('codex:bound', 'c', utc_iso('2026-11-05T02:00:00Z'), output_tokens=4),
        StepRecord('codex:free', 'd', utc_iso('2026-11-05T02:00:00Z'), input_tokens=5),
        StepRecord('codex:free', 'end', utc_iso('2026-11-05T08:00:00Z'), input_tokens=6),
    ])
    report = build_store_usage_report(store, NOW, {'root': 'running'})
    today = report.periods['today']
    assert today.total.total == 15
    assert [(r.thread_id, r.title, r.status, r.tokens.total, r.providers) for r in today.threads] == [
        ('root', 'Root', 'running', 10, ['Claude', 'Codex']),
        ('session:codex:free', 'project · codex', 'idle', 5, ['Codex']),
    ]
    assert today.buckets[0] == {'Claude': 3}
    assert today.buckets[18] == {'Claude': 3, 'Codex': 9}
    assert report.periods['week'].total.total == report.periods['month'].total.total == 21
    assert read_store_usage_report(store, T3StateSnapshot(), NOW).root_total('today', 'root') == 10
    store.close()


def test_chat_history_orders_observations_and_keeps_first_root_model(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore
    from t3_telemetry.usage import ChatModelHistory, build_store_usage_report

    store = TelemetryStore(tmp_path / "chat-history.sqlite")
    store.upsert_sessions([
        SessionRecord("agy:root", "antigravity_main", "a"),
        SessionRecord("agy:later", "antigravity_secondary", "b"),
        SessionRecord("codex:early", "codex", "c"),
        SessionRecord("claude:root", "claude", "d"),
        SessionRecord("codex:child-only", "codex", "e"),
    ])
    store.replace_t3_graph([
        {"thread_id": "root"},
        {"thread_id": "early-child", "parent_thread_id": "root"},
        {"thread_id": "child-only-root"},
        {"thread_id": "only-child", "parent_thread_id": "child-only-root"},
    ], [
        {"session_key": "agy:root", "thread_id": "root"},
        {"session_key": "agy:later", "thread_id": "root"},
        {"session_key": "codex:early", "thread_id": "early-child"},
        {"session_key": "claude:root", "thread_id": "root"},
        {"session_key": "codex:child-only", "thread_id": "only-child"},
    ])
    tied_ts = "2026-11-04T12:00:00Z"
    store.upsert_steps([
        StepRecord("agy:root", "a", tied_ts, "Flash", input_tokens=3),
        StepRecord("agy:later", "z", tied_ts, "Neon", input_tokens=5),
        StepRecord("agy:later", "a", "2026-11-04T13:00:00+01:00", " Argon ", input_tokens=7),
        StepRecord("agy:root", "later", "2026-11-04T13:00:00Z", "gemini-4-argon", input_tokens=11),
        StepRecord("codex:early", "child", "2026-11-04T11:00:00Z", "gpt-6.2-sol", input_tokens=13),
        StepRecord("claude:root", "zero", "2026-11-04T14:00:00Z", "Opus"),
        StepRecord("codex:child-only", "child", tied_ts, "gpt-6.2-sol", input_tokens=17),
    ])
    store.upsert_sessions([SessionRecord("agy:later", "antigravity_secondary", "b", model="Neon")])

    report = build_store_usage_report(store, NOW)
    assert report.chat_history["root"] == ChatModelHistory(
        "antigravity", "Argon", ("codex", "antigravity", "claude"),
        {"codex": ("gpt-6.2-sol",), "antigravity": ("Argon", "Neon", "Flash"), "claude": ("Opus",)},
    )
    assert report.chat_history["child-only-root"] == ChatModelHistory(
        None, None, ("codex",), {"codex": ("gpt-6.2-sol",)},
    )
    assert report.lifetime("root") == 39
    assert report.all_time["root"].providers == ["Codex", "Antigravity"]
    assert report.periods["today"].threads[0].providers == ["Codex", "Antigravity"]
    store.close()


@pytest.mark.parametrize("missing_model", [None, "  ", " Unknown ", "<synthetic>"])
def test_external_chat_history_keeps_provider_with_missing_starter_model(tmp_path, missing_model):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore
    from t3_telemetry.usage import ChatModelHistory, build_store_usage_report

    store = TelemetryStore(tmp_path / "external-history.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:cli", "claude", "root", model="Opus", origin_hint="cli"),
        SessionRecord("native:child", "native", "child", parent_session_key="claude:cli"),
    ])
    store.upsert_steps([
        StepRecord("native:child", "a", "2026-11-04T11:00:00Z", "  custom-model  ", input_tokens=2),
        StepRecord("native:child", "b", "2026-11-04T11:30:00Z", "custom-model"),
        StepRecord("claude:cli", "a", "2026-11-04T12:00:00Z", missing_model, input_tokens=3),
        StepRecord("claude:cli", "b", "2026-11-04T13:00:00Z", "Opus", input_tokens=5),
    ])

    report = build_store_usage_report(store, NOW)
    row_id = report.external[0].thread_id
    assert row_id == "session:claude:cli"
    assert report.chat_history[row_id] == ChatModelHistory(
        "claude", None, ("other", "claude"), {"other": ("custom-model",), "claude": ("Opus",)},
    )
    assert report.lifetime(row_id) == 10
    store.close()


def test_store_week_spans_month_and_cycles(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / 'usage.sqlite')
    store.upsert_sessions([
        SessionRecord('codex:a', 'codex', 'a', parent_session_key='codex:b'),
        SessionRecord('codex:b', 'codex', 'b', parent_session_key='codex:a'),
        SessionRecord('claude:c', 'claude', 'c'),
    ])
    store.replace_t3_graph([
        {'thread_id': 'x', 'parent_thread_id': 'y'},
        {'thread_id': 'y', 'parent_thread_id': 'x'},
    ], [{'session_key': 'claude:c', 'thread_id': 'x'}])
    store.upsert_steps([
        StepRecord('codex:a', 'a', utc_iso('2026-10-30T12:00:00Z'), input_tokens=2),
        StepRecord('codex:b', 'b', utc_iso('2026-11-01T12:00:00Z'), input_tokens=3),
        StepRecord('claude:c', 'c', utc_iso('2026-11-01T12:00:00Z'), input_tokens=4),
    ])
    report = build_store_usage_report(store, datetime(2026, 11, 1, 12, tzinfo=ZONE))
    assert report.periods['week'].total.total == 9
    assert report.periods['month'].total.total == 7
    assert report.root_total('week', 'session:codex:a') == 5
    assert report.root_total('week', 'x') == 4
    store.close()


def test_store_report_scope_and_session_model(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / 'usage.sqlite')
    store.upsert_sessions([
        SessionRecord('main', 'codex', 'main'),
        SessionRecord('child', 'codex', 'child', model='gpt-6.1-sol', parent_session_key='main'),
        SessionRecord('bound', 'codex', 'bound'),
    ])
    store.replace_t3_graph([
        {'thread_id': 'root'},
        {'thread_id': 'child-thread', 'parent_thread_id': 'root'},
    ], [{'session_key': 'bound', 'thread_id': 'child-thread'}])
    store.upsert_steps([
        StepRecord('main', 'a', utc_iso('2026-11-05T02:00:00Z'), input_tokens=10),
        StepRecord('child', 'b', utc_iso('2026-11-05T02:00:00Z'), model=None, input_tokens=1_000_000),
        StepRecord('bound', 'c', utc_iso('2026-11-05T02:00:00Z'), output_tokens=20),
    ])
    report = build_store_usage_report(store, NOW)
    today = report.periods['today']
    assert today.scope_buckets[18] == {'Main': 10, 'Subagents': 1_000_020}
    assert today.stats.subagent_tokens.total == 1_000_020
    assert today.stats.model_cost['gpt-6.1-sol'] == pytest.approx(4.0)
    for usage in report.periods.values():
        assert sum(sum(b.values()) for b in usage.scope_buckets) == sum(sum(b.values()) for b in usage.buckets)
        assert usage.stats.tokens.total == usage.total.total
    store.close()


def priced(index, date, model_tokens=1_000_000):
    return ModelStep(step_index=index, started_at=date, input_tokens=model_tokens)





def test_node_and_turn_cost():
    from t3_telemetry.models import TurnMetrics
    from t3_telemetry.usage import node_cost, turn_cost

    child = ThreadTelemetryNode(thread_id="kid", title="Kid", driver="claude", provider_instance_id=None,
                                model="claude-opus-5-5", steps=[priced(1, "2026-11-05T02:00:00Z")])
    s1 = priced(1, "2026-11-05T02:00:00Z")
    s1.provider_turn_id = "t1"
    s2 = priced(2, "2026-11-05T03:00:00Z", 500_000)
    s2.provider_turn_id = "t2"
    root = ThreadTelemetryNode(thread_id="root", title="Root", driver="claude", provider_instance_id=None,
                               model="claude-opus-5-5", steps=[s1, s2], subagents=[child])
    assert node_cost(root, rollup=False).total == pytest.approx(6.0)
    assert node_cost(root).total == pytest.approx(10.0)
    assert turn_cost(root) is None
    root.current_turn_metrics = TurnMetrics(turn_id="t2")
    assert turn_cost(root).total == pytest.approx(2.0)
    root.current_turn_metrics = TurnMetrics(turn_id="other")
    assert turn_cost(root) is None


def test_store_report_costs_and_lifetime(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / 'usage.sqlite')
    store.upsert_sessions([SessionRecord('claude:main', 'claude', 'main', model='claude-opus-5-5'),
                           SessionRecord('codex:free', 'codex', 'free', model='mystery-model')])
    store.replace_t3_graph([{'thread_id': 'root', 'title': 'Root'}], [{'session_key': 'claude:main', 'thread_id': 'root'}])
    store.upsert_steps([
        StepRecord('claude:main', 'a', utc_iso('2026-11-05T02:00:00Z'), input_tokens=1_000_000, thinking_tokens=42),
        StepRecord('claude:main', 'old', utc_iso('2025-01-05T02:00:00Z'), input_tokens=1_000_000),
        StepRecord('codex:free', 'u', utc_iso('2026-11-05T02:00:00Z'), input_tokens=7),
    ])
    report = build_store_usage_report(store, NOW)
    today = report.periods['today']
    assert today.stats.thinking_tokens == 42
    assert today.stats.provider_models['Claude']['claude-opus-5-5'].thinking_tokens == 42
    assert today.cost_buckets[18] == {'Claude': pytest.approx(4.0)}
    assert [(t.thread_id, round(t.cost.total, 2)) for t in today.top('usd')] == [('root', 4.0), ('session:codex:free', 0.0)]
    assert report.lifetime('root') == 2_000_000
    assert report.lifetime('root', 'usd') == pytest.approx(8.0)
    assert report.all_time['session:codex:free'].cost.unpriced_tokens == 7
    store.close()


def test_provider_split_and_serialization():
    from t3_telemetry.models import TurnMetrics
    from t3_telemetry.usage import provider_breakdown

    root_step = ModelStep(step_index=1, started_at=None, input_tokens=10, cache_read_tokens=2,
                          provider="claude", turn_key="session|turn", model="gpt-6.1-sol")
    child_step = ModelStep(step_index=1, started_at=None, cache_creation_tokens=3, output_tokens=4,
                           provider="codex", turn_key="child|turn")
    child = node("child", "Child", "codex", [child_step, child_step])
    root = node("root", "Root", "claude", [root_step], [child])
    root.rollup_metrics.input_tokens = 10
    root.rollup_metrics.cache_read_tokens = 2
    root.rollup_metrics.cache_creation_tokens = 3
    root.rollup_metrics.output_tokens = 4
    root.current_turn_metrics = TurnMetrics(turn_id="turn")
    stats = stats_for_node(root)
    assert {k: v.total for k, v in stats.provider_tokens.items()} == {"Claude": 12, "Codex": 7}
    assert stats.model_tokens["gpt-6.1-sol"] == 12
    split = provider_breakdown(root)
    assert split["claude"] == {"input_tokens": 10, "cache_read_tokens": 2,
                                "cache_creation_tokens": 0, "output_tokens": 0, "total_tokens": 12}
    assert split["codex"]["total_tokens"] == 7
    data = root.to_dict()
    assert data["by_provider"] == split
    assert sum(v["total_tokens"] for v in split.values()) == data["rollup_metrics"]["total_tokens"]
    assert data["current_turn_metrics"]["turn_id"] == "turn"


def test_stats_for_node():
    child = node("child", "Child", "codex", [ModelStep(step_index=1, started_at=None, input_tokens=1_000_000)])
    child.model = "gpt-6.1-sol"
    root = node("root", "Root", "claude", [ModelStep(step_index=1, started_at="bad", output_tokens=1_000_000)], [child, child])
    root.model = "claude-opus-5-5"
    stats = stats_for_node(root)
    assert stats.tokens.total == 2_000_000
    assert stats.subagent_tokens.total == 1_000_000
    assert stats.steps == 2
    assert stats.model_tokens == {"claude-opus-5-5": 1_000_000, "gpt-6.1-sol": 1_000_000}
    assert stats.cost.total == pytest.approx(24.0)
    assert stats.subagent_cost.total == pytest.approx(4.0)


def test_stats_large_context_and_unpriced():
    root = node("root", "Root", "claude", [ModelStep(step_index=1, started_at=None, input_tokens=60_000, cache_read_tokens=150_000)])
    stats = stats_for_node(root)
    assert stats.large_context_steps == 1
    assert stats.cost.unpriced_tokens == 210_000


def test_thread_to_dict_emits_estimated_cost_usd():
    child = node("child", "Child", "codex", [ModelStep(step_index=1, started_at=None, input_tokens=1_000_000)])
    child.model = "gpt-6.1-sol"
    child.self_metrics.input_tokens = 1_000_000
    child.rollup_metrics.input_tokens = 1_000_000

    root = node("root", "Root", "claude", [ModelStep(step_index=1, started_at=None, output_tokens=1_000_000)], [child])
    root.model = "claude-opus-5-5"
    root.self_metrics.output_tokens = 1_000_000
    root.rollup_metrics.input_tokens = 1_000_000
    root.rollup_metrics.output_tokens = 1_000_000

    data = root.to_dict()
    assert data["self_metrics"]["estimated_cost_usd"] == pytest.approx(20.0)
    assert data["rollup_metrics"]["estimated_cost_usd"] == pytest.approx(24.0)

    unpriced = node("u", "Unpriced", "claude", [ModelStep(step_index=1, started_at=None, input_tokens=1000)])
    unpriced.self_metrics.input_tokens = 1000
    unpriced.rollup_metrics.input_tokens = 1000
    u_data = unpriced.to_dict()
    assert u_data["self_metrics"]["estimated_cost_usd"] is None
    assert u_data["rollup_metrics"]["estimated_cost_usd"] is None


def test_provider_models_and_cache_hit_percentage():
    from t3_telemetry.prices import step_cost
    from t3_telemetry.usage import TokenBreakdown, cache_hit_pct

    steps = [
        ModelStep(step_index=1, started_at=None, model='claude-opus-5-5', input_tokens=10,
                  cache_read_tokens=20, cache_creation_tokens=5, output_tokens=8, thinking_tokens=3),
        ModelStep(step_index=2, started_at=None, model='claude-opus-5-5', input_tokens=2,
                  output_tokens=4, thinking_tokens=1),
        ModelStep(step_index=3, started_at=None, model='mystery', input_tokens=7),
    ]
    child = node('child', 'Child', 'codex', [ModelStep(step_index=1, started_at=None,
                 model='gpt-6.1-sol', output_tokens=9, thinking_tokens=2)])
    stats = stats_for_node(node('root', 'Root', 'claude', steps, [child]))
    opus = stats.provider_models['Claude']['claude-opus-5-5']
    assert opus.tokens == TokenBreakdown(12, 20, 5, 12)
    assert (opus.steps, opus.thinking_tokens) == (2, 4)
    assert opus.cost.total == pytest.approx(step_cost('claude-opus-5-5', None, 10, 20, 5, 8).total +
                                            step_cost('claude-opus-5-5', None, 2, 0, 0, 4).total)
    assert stats.provider_models['Claude']['mystery'].tokens == TokenBreakdown(7, 0, 0, 0)
    codex = stats.provider_models['Codex']['gpt-6.1-sol']
    assert (codex.tokens, codex.steps, codex.thinking_tokens) == (TokenBreakdown(0, 0, 0, 9), 1, 2)
    assert codex.cost.total == pytest.approx(step_cost('gpt-6.1-sol', None, 0, 0, 0, 9).total)
    assert stats.thinking_tokens == 6
    assert stats.provider_thinking == {'Claude': 4, 'Codex': 2}
    assert cache_hit_pct(TokenBreakdown(output_tokens=5)) is None
    assert cache_hit_pct(TokenBreakdown(10, 20, 10, 99)) == 50.0


def _external_store(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, TurnRecord, utc_iso

    store = TelemetryStore(tmp_path / 'external.sqlite')
    store.upsert_sessions([
        SessionRecord('claude:t3', 'claude', 't3', origin_hint='t3', last_ts=utc_iso('2026-11-04T10:00:00Z')),
        SessionRecord('claude:cli', 'claude', 'cli-1', title='Fix the parser', origin_hint='cli',
                      model='claude-sonnet-4-5', first_ts=utc_iso('2026-11-04T08:00:00Z'), last_ts=utc_iso('2026-11-04T09:00:00Z')),
        SessionRecord('claude:cli-sub', 'claude', 'sub-1', parent_session_key='claude:cli', title='Explore',
                      first_ts=utc_iso('2026-11-04T08:30:00Z'), last_ts=utc_iso('2026-11-04T11:00:00Z')),
        SessionRecord('codex:sdk', 'codex', 'sdk-1', cwd='/work/tool', origin_hint='sdk', last_ts=utc_iso('2026-11-03T09:00:00Z')),
        SessionRecord('claude:orphan', 'claude', 'orphan', origin_hint='t3'),
    ])
    store.replace_t3_graph([{'thread_id': 'root', 'title': 'Root'}], [{'session_key': 'claude:t3', 'thread_id': 'root'}])
    store.upsert_steps([
        StepRecord('claude:t3', 'a', utc_iso('2026-11-04T10:00:00Z'), input_tokens=1),
        StepRecord('claude:cli', 'b', utc_iso('2026-11-04T08:10:00Z'), model='claude-sonnet-4-5', input_tokens=10, turn_id='t1'),
        StepRecord('claude:cli-sub', 'c', utc_iso('2026-11-04T08:40:00Z'), output_tokens=5),
        StepRecord('codex:sdk', 'd', utc_iso('2026-11-03T09:00:00Z'), input_tokens=7),
    ])
    store.upsert_turns([TurnRecord('claude:cli', 't1', started_at=utc_iso('2026-11-04T08:10:00Z'), prompt='fix it')])
    return store


def test_report_lists_chats_run_outside_t3(tmp_path):
    from t3_telemetry.usage import build_store_usage_report

    store = _external_store(tmp_path)
    report = build_store_usage_report(store, NOW)
    # Newest activity first (the subagent's last write counts for its root); T3-started sessions are left out.
    assert [(c.thread_id, c.title, c.origin, c.provider, c.subagents) for c in report.external] == [
        ('session:claude:cli', 'Fix the parser', 'CLI', 'Claude', 1),
        ('session:codex:sdk', 'tool · codex', 'SDK', 'Codex', 0),
    ]
    assert report.external[0].model == 'claude-sonnet-4-5'
    assert report.all_time['session:claude:cli'].tokens.total == 15
    store.close()


def test_session_node_tree_for_a_chat_outside_t3(tmp_path):
    from datetime import timezone
    from t3_telemetry.thread_view import build_session_node

    store = _external_store(tmp_path)
    later = datetime(2026, 11, 5, tzinfo=timezone.utc)
    node = build_session_node('session:claude:cli', store, now=later)
    assert node.title == 'Fix the parser' and node.native_id == 'cli-1' and node.status == 'idle'
    assert node.model == 'claude-sonnet-4-5'
    assert [c.thread_id for c in node.subagents] == ['session:claude:cli-sub']
    assert node.subagents[0].status == 'completed'
    assert node.self_metrics.total_tokens == 10
    assert node.rollup_metrics.total_tokens == 15
    assert node.rollup_metrics.total_subagents == 1
    assert [launch.child_thread_id for launch in node.launches] == ['session:claude:cli-sub']
    assert node.steps[0].context_texts[0].text == 'fix it'
    # A session written to in the last two minutes reads as running.
    recent = datetime(2026, 11, 4, 9, 1, tzinfo=timezone.utc)
    assert build_session_node('session:claude:cli', store, now=recent).status == 'running'
    assert build_session_node('session:claude:missing', store) is None
    assert build_session_node('root', store) is None
    store.close()


def test_filter_period_stats():
    from t3_telemetry.usage import UsageStats, filter_period_stats
    stats = UsageStats()
    stats.add("claude-sonnet-4", NOW, 100, 20, 5, 40, False, family="Claude", thinking=15)
    stats.add("gpt-5", NOW, 300, 0, 0, 60, False, family="Codex", thinking=30)
    filtered = filter_period_stats(stats, "claude")
    assert filtered.tokens.total == 165
    assert filtered.cost.total == stats.provider_cost["Claude"].total
    assert filtered.thinking_tokens == 15
    assert filtered.steps == 1
    assert filter_period_stats(stats, "antigravity").tokens.total == 0
    assert filter_period_stats(stats, "all").tokens.total == stats.tokens.total
    filtered.tokens.input_tokens = 0
    assert stats.provider_tokens["Claude"].input_tokens == 100


def test_lifetime_detail_period_spark_and_hour_value(tmp_path):
    from datetime import timedelta, timezone
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import (
        PeriodUsage,
        ThreadUsage,
        TokenBreakdown,
        UsageReport,
        build_store_usage_report,
        period_spark,
    )

    tu = ThreadUsage("t1", "Title", "running", [], TokenBreakdown())
    assert tu.thinking_tokens == 0
    assert tu.steps == 0
    assert tu.first_ts is None
    assert tu.last_ts is None
    assert tu.recent_days == []

    store = TelemetryStore(tmp_path / "usage.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "main"),
        SessionRecord("codex:main", "codex", "main"),
    ])
    store.replace_t3_graph([
        {"thread_id": "root", "title": "Root"},
    ], [
        {"session_key": "claude:main", "thread_id": "root"},
        {"session_key": "codex:main", "thread_id": "root"},
    ])

    t1 = datetime(2026, 11, 4, 19, 0, tzinfo=ZONE)
    t2 = datetime(2026, 11, 4, 20, 0, tzinfo=ZONE)
    t3 = datetime(2026, 11, 1, 12, 0, tzinfo=ZONE)

    store.upsert_steps([
        StepRecord("claude:main", "s1", utc_iso(t1), input_tokens=100, output_tokens=50, thinking_tokens=20),
        StepRecord("codex:main", "s2", utc_iso(t2), input_tokens=200, output_tokens=100, thinking_tokens=30),
        StepRecord("claude:main", "s3", utc_iso(t3), input_tokens=80, output_tokens=20, thinking_tokens=5),
    ])

    report = build_store_usage_report(store, NOW)
    life = report.all_time["root"]
    assert life.steps == 3
    assert life.thinking_tokens == 55
    assert life.first_ts == t3.astimezone(timezone.utc)
    assert life.last_ts == t2.astimezone(timezone.utc)
    assert len(life.recent_days) == 14
    assert life.recent_days[-1] == 450
    assert life.recent_days[-4] == 100
    assert sum(life.recent_days) == 550

    t4 = datetime(2026, 10, 15, 12, 0, tzinfo=ZONE)
    store.upsert_steps([
        StepRecord("claude:main", "s4", utc_iso(t4), input_tokens=1000),
    ])
    report = build_store_usage_report(store, NOW)
    life = report.all_time["root"]
    assert life.steps == 4
    assert life.tokens.total == 1550
    assert len(life.recent_days) == 14
    assert life.recent_days[-1] == 450
    assert life.recent_days[-4] == 100
    assert sum(life.recent_days) == 550
    assert life.first_ts == t4.astimezone(timezone.utc)

    today = report.periods["today"]
    assert today.threads[0].steps == 2
    assert today.threads[0].thinking_tokens == 50
    assert today.threads[0].first_ts is None
    assert today.threads[0].last_ts is None
    assert today.threads[0].recent_days == []

    spark = period_spark(today, "tokens", NOW)
    assert spark[19] == 150
    assert spark[20] == 300
    assert spark[21] is None
    assert spark[22] is None
    assert spark[23] is None

    spark_claude = period_spark(today, "tokens", NOW, provider="claude")
    assert spark_claude[19] == 150
    assert spark_claude[20] == 0
    assert spark_claude[21] is None

    spark_codex = period_spark(today, "tokens", NOW, provider="codex")
    assert spark_codex[19] == 0
    assert spark_codex[20] == 300
    assert spark_codex[21] is None

    empty_period = PeriodUsage(today.window, TokenBreakdown(), {}, [], [])
    empty_spark = period_spark(empty_period, "tokens", NOW)
    assert empty_spark[20] == 0
    assert empty_spark[21] is None

    assert report.hour_value(NOW, measure="tokens", provider="all") == 300.0
    assert report.hour_value(NOW, provider="claude") == 0.0
    assert report.hour_value(NOW, provider="codex") == 300.0
    assert report.hour_value(datetime(2026, 11, 4, 19, 30, tzinfo=ZONE)) == 150.0

    empty_report = UsageReport(NOW, {})
    assert empty_report.hour_value(NOW) == 0.0

    assert report.hour_value(NOW + timedelta(days=1)) == 0.0
    assert report.hour_value(NOW - timedelta(days=1)) == 0.0

    store.close()


def test_lifetime_stats_cover_all_steps_per_provider(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report, filter_period_stats

    store = TelemetryStore(tmp_path / "lifetime.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:t3", "claude", "t3-1", origin_hint="t3", last_ts=utc_iso("2026-11-04T10:00:00Z")),
        SessionRecord("claude:cli", "claude", "cli-1", origin_hint="cli", last_ts=utc_iso("2026-08-04T10:00:00Z")),
        SessionRecord("codex:cli", "codex", "cli-2", origin_hint="cli", last_ts=utc_iso("2026-11-04T12:00:00Z")),
    ])
    store.replace_t3_graph([{"thread_id": "root-1", "title": "Root 1"}], [{"session_key": "claude:t3", "thread_id": "root-1"}])
    store.upsert_steps([
        StepRecord("claude:t3", "s1", utc_iso("2026-11-04T10:00:00Z"), input_tokens=100, output_tokens=20),
        StepRecord("claude:cli", "s2", utc_iso("2026-08-04T10:00:00Z"), input_tokens=200, output_tokens=30),
        StepRecord("codex:cli", "s3", utc_iso("2026-11-04T12:00:00Z"), input_tokens=300, output_tokens=40),
    ])

    report = build_store_usage_report(store, NOW)

    assert report.lifetime_stats.tokens.total == 690
    claude_lifetime = filter_period_stats(report.lifetime_stats, "claude")
    assert claude_lifetime.tokens.total == 350
    codex_lifetime = filter_period_stats(report.lifetime_stats, "codex")
    assert codex_lifetime.tokens.total == 340
    assert report.periods["month"].stats.tokens.total == 460
    assert report.lifetime("root-1") == 120
    assert report.lifetime("session:claude:cli") == 230

    store.close()


def test_period_window_offsets():
    ny = ZoneInfo("America/New_York")
    dst_now = datetime(2026, 11, 2, 12, tzinfo=ny)
    yesterday = period_window("today", dst_now, -1)
    assert yesterday.start == datetime(2026, 11, 1, tzinfo=ny)
    assert yesterday.end == datetime(2026, 11, 2, tzinfo=ny)
    assert yesterday.label == "Yesterday"
    assert len(yesterday.bucket_starts) == 25

    last_week = period_window("week", NOW, -1)
    assert last_week.start == datetime(2026, 10, 26, tzinfo=ZONE)
    assert last_week.end == datetime(2026, 11, 2, tzinfo=ZONE)
    assert last_week.label == "Last week"
    assert len(last_week.bucket_starts) == 7

    jan = datetime(2027, 1, 15, tzinfo=ZONE)
    prev_month = period_window("month", jan, -1)
    assert prev_month.start == datetime(2026, 12, 1, tzinfo=ZONE)
    assert prev_month.end == datetime(2027, 1, 1, tzinfo=ZONE)
    assert prev_month.label == "Last month"
    assert len(prev_month.bucket_starts) == 31

    feb_2026 = period_window("month", jan, -11)
    assert feb_2026.start == datetime(2026, 2, 1, tzinfo=ZONE)
    assert feb_2026.end == datetime(2026, 3, 1, tzinfo=ZONE)
    assert feb_2026.label == "February 2026"
    assert len(feb_2026.bucket_starts) == 28


def test_period_label():
    from datetime import date
    from t3_telemetry.usage import period_label

    ref = datetime(2026, 11, 14, 12, tzinfo=ZONE)
    assert period_label("today", 0, date(2026, 11, 14), ref) == "Today"
    assert period_label("today", -1, date(2026, 11, 13), ref) == "Yesterday"
    assert period_label("today", -3, date(2026, 11, 11), ref) == "Wed 11 Nov"
    assert period_label("today", -3, date(2025, 11, 11), ref) == "Tue 11 Nov 2025"

    assert period_label("week", 0, date(2026, 11, 9), ref) == "This week"
    assert period_label("week", -1, date(2026, 11, 2), ref) == "Last week"
    assert period_label("week", -3, date(2026, 10, 19), ref) == "Week of Mon 19 Oct"
    assert period_label("week", -3, date(2025, 11, 2), ref) == "Week of Sun 2 Nov 2025"

    assert period_label("month", 0, date(2026, 11, 1), ref) == "This month"
    assert period_label("month", -1, date(2026, 10, 1), ref) == "Last month"
    assert period_label("month", -3, date(2026, 8, 1), ref) == "August 2026"
    assert period_label("month", -13, date(2025, 10, 1), ref) == "October 2025"


def test_offset_for_round_trips():
    from t3_telemetry.usage import PERIODS, offset_for

    for ref in (NOW, datetime(2027, 1, 15, 12, tzinfo=ZONE)):
        for key in (p for p in PERIODS if p != "lifetime"):
            for offset in range(0, -6, -1):
                win = period_window(key, ref, offset)
                assert offset_for(key, win.start, ref) == offset
        assert offset_for("lifetime", ref, ref) == 0


def test_report_period_provider_history_and_cache(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import PERIODS, build_store_usage_report

    store = TelemetryStore(tmp_path / "history.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "c-main", model="claude-opus-5-5"),
        SessionRecord("claude:sub", "claude", "c-sub", parent_session_key="claude:main", model="claude-opus-5-5"),
        SessionRecord("codex:main", "codex", "x-main", model="gpt-6.1-sol"),
        SessionRecord("codex:other", "codex", "x-other", model="gpt-6.1-sol"),
    ])
    store.replace_t3_graph([
        {"thread_id": "t-both", "title": "Both"},
        {"thread_id": "t-codex", "title": "Codex Only"},
    ], [
        {"session_key": "claude:main", "thread_id": "t-both"},
        {"session_key": "codex:main", "thread_id": "t-both"},
        {"session_key": "codex:other", "thread_id": "t-codex"},
    ])

    last_week_mon = datetime(2026, 10, 26, 12, 0, tzinfo=ZONE)
    last_week_wed = datetime(2026, 10, 28, 15, 0, tzinfo=ZONE)
    this_week_tue = datetime(2026, 11, 3, 10, 0, tzinfo=ZONE)

    store.upsert_steps([
        StepRecord("claude:main", "lw-c1", utc_iso(last_week_mon), input_tokens=100, output_tokens=20),
        StepRecord("claude:sub", "lw-c2", utc_iso(last_week_wed), input_tokens=40, output_tokens=10),
        StepRecord("codex:main", "lw-x1", utc_iso(last_week_mon), input_tokens=200, output_tokens=50),
        StepRecord("codex:other", "lw-x2", utc_iso(last_week_wed), input_tokens=300, output_tokens=60),
        StepRecord("claude:main", "tw-c1", utc_iso(this_week_tue), input_tokens=500),
        StepRecord("codex:other", "tw-x1", utc_iso(this_week_tue), input_tokens=600),
    ])

    report = build_store_usage_report(store, NOW)
    assert report.period("week", 0, "all") is report.periods["week"]

    last_claude = report.period("week", -1, "claude")
    assert last_claude.total.total == 170
    assert last_claude.stats.tokens.total == 170
    assert list(last_claude.by_provider.keys()) == ["Claude"]
    assert last_claude.by_provider["Claude"].total == 170
    assert sum(sum(b.values()) for b in last_claude.buckets) == 170
    assert last_claude.buckets[0] == {"Claude": 120}
    assert last_claude.buckets[2] == {"Claude": 50}
    assert last_claude.scope_buckets[0] == {"Main": 120}
    assert last_claude.scope_buckets[2] == {"Subagents": 50}
    assert [(t.thread_id, t.tokens.total, t.providers) for t in last_claude.threads] == [
        ("t-both", 170, ["Claude"]),
    ]

    assert report.period("week", -1, "claude") is last_claude
    assert report.min_offset("week") == -1
    store.close()

    empty_store = TelemetryStore(":memory:")
    empty_report = build_store_usage_report(empty_store, NOW)
    for key in PERIODS:
        assert empty_report.min_offset(key) == 0
    empty_store.close()



def test_period_window_resolves_dst_for_system_fixed_offset_zone(monkeypatch):
    """The app passes datetime.now().astimezone(), a fixed offset; past days still get their own DST offset."""
    import time as time_module
    from datetime import timezone

    monkeypatch.setenv("TZ", "America/New_York")
    time_module.tzset()
    try:
        now = datetime(2026, 11, 2, 12, tzinfo=ZoneInfo("America/New_York")).astimezone()
        assert now.utcoffset().total_seconds() == -5 * 3600
        yesterday = period_window("today", now, -1)
        assert yesterday.start.astimezone(timezone.utc) == datetime(2026, 11, 1, 4, tzinfo=timezone.utc)
        assert yesterday.end.astimezone(timezone.utc) == datetime(2026, 11, 2, 5, tzinfo=timezone.utc)
        assert len(yesterday.bucket_starts) == 25
        october = period_window("month", now, -1)
        assert october.start.astimezone(timezone.utc) == datetime(2026, 10, 1, 4, tzinfo=timezone.utc)
    finally:
        monkeypatch.undo()
        time_module.tzset()


def test_recent_days_use_each_days_own_dst_offset(monkeypatch, tmp_path):
    """00:30 EDT on Nov 1 is 23:30 Oct 31 at November's fixed -05:00; it belongs to Nov 1."""
    import time as time_module
    from datetime import timezone

    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    monkeypatch.setenv("TZ", "America/New_York")
    time_module.tzset()
    try:
        store = TelemetryStore(tmp_path / "dst.sqlite")
        store.upsert_sessions([SessionRecord("claude:a", "claude", "a")])
        step = datetime(2026, 11, 1, 0, 30, tzinfo=ZoneInfo("America/New_York"))
        store.upsert_steps([StepRecord("claude:a", "s1", utc_iso(step), input_tokens=10)])
        now = datetime(2026, 11, 2, 12, tzinfo=ZoneInfo("America/New_York")).astimezone()
        life = build_store_usage_report(store, now).all_time["session:claude:a"]
        assert life.recent_days[-2] == 10
        store.close()
    finally:
        monkeypatch.undo()
        time_module.tzset()


def test_usage_report_cache_snapshots(tmp_path):
    from t3_telemetry.prices import step_cost
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import UsageReport, build_store_usage_report

    # (3) existing UsageReport(...) construction without cache_snapshots defaults to {}
    empty_report = UsageReport(NOW, {})
    assert empty_report.cache_snapshots == {}

    store = TelemetryStore(tmp_path / "cache_usage.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:root", "claude", "root-1", model="claude-sonnet-4-5"),
        SessionRecord("claude:sub", "claude", "sub-1", parent_session_key="claude:root", model="claude-sonnet-4-5"),
    ])
    store.replace_t3_graph([
        {"thread_id": "root-thread", "title": "Root Thread"},
    ], [
        {"session_key": "claude:root", "thread_id": "root-thread"},
    ])

    t1 = datetime(2026, 11, 4, 10, 0, tzinfo=ZoneInfo("UTC"))
    t2 = datetime(2026, 11, 4, 11, 10, tzinfo=ZoneInfo("UTC"))  # 70 minutes apart
    t3 = datetime(2026, 11, 4, 11, 30, tzinfo=ZoneInfo("UTC"))  # newer subagent step

    step1_counts = (1_000, 0, 100_000, 200)
    step2_counts = (1_000, 0, 100_000, 200)
    store.upsert_steps([
        StepRecord("claude:root", "s1", utc_iso(t1), input_tokens=step1_counts[0],
                   cache_read_tokens=step1_counts[1], cache_creation_tokens=step1_counts[2],
                   output_tokens=step1_counts[3]),
        StepRecord("claude:root", "s2", utc_iso(t2), input_tokens=step2_counts[0],
                   cache_read_tokens=step2_counts[1], cache_creation_tokens=step2_counts[2],
                   output_tokens=step2_counts[3]),
    ])

    # (1) a root thread with two Claude steps 70 minutes apart where step 2 rewrites 100k cache_creation_tokens
    # populates report.cache_snapshots[tid] with cold_events == 1, expected cold_penalty_usd,
    # context_tokens == sum(step2_counts), and last_step_ts == step2_ts
    report = build_store_usage_report(store, NOW)
    assert "root-thread" in report.cache_snapshots
    snapshot = report.cache_snapshots["root-thread"]
    assert snapshot.cold_events == 1

    step2_cost = step_cost("claude-sonnet-4-5", t2, *step2_counts)
    warm_cost = step_cost("claude-sonnet-4-5", t2, step2_counts[0], step2_counts[1] + step2_counts[2], 0, step2_counts[3])
    expected_penalty = step2_cost.total - warm_cost.total
    assert snapshot.cold_penalty_usd == pytest.approx(expected_penalty)
    assert snapshot.context_tokens == sum(step2_counts)
    assert snapshot.last_step_ts == t2

    # (2) a newer subagent step on the same thread does NOT overwrite the root chat's last_step_ts or context_tokens
    # A write spike on the first subagent step must not match the root timeline.
    sub_counts = (2_000, 0, 50_000, 300)
    store.upsert_steps([
        StepRecord("claude:sub", "s3", utc_iso(t3), input_tokens=sub_counts[0],
                   cache_read_tokens=sub_counts[1], cache_creation_tokens=sub_counts[2],
                   output_tokens=sub_counts[3]),
    ])

    report2 = build_store_usage_report(store, NOW)
    snapshot2 = report2.cache_snapshots["root-thread"]
    assert snapshot2.last_step_ts == t2
    assert snapshot2.context_tokens == sum(step2_counts)
    assert snapshot2.cold_events == 1
    assert snapshot2.cold_penalty_usd == pytest.approx(expected_penalty)

    store.close()


def test_rolling_periods_constants_and_keys():
    from t3_telemetry.usage import PERIODS, PERIOD_LABELS, ROLLING_PERIODS, period_keys

    assert PERIODS == ("today", "week", "month", "lifetime")
    assert ROLLING_PERIODS == ("24h", "7d", "30d", "90d")
    assert period_keys("calendar") == PERIODS
    assert period_keys("rolling") == ROLLING_PERIODS
    for key in (*PERIODS, *ROLLING_PERIODS):
        assert key in PERIOD_LABELS
    with pytest.raises(ValueError, match="unknown period mode"):
        period_keys("weekly")


def test_rolling_windows_dst_exact_elapsed_time(monkeypatch):
    import time as time_module
    from datetime import timedelta, timezone
    from t3_telemetry.usage import ROLLING_PERIODS

    ny = ZoneInfo("America/New_York")
    spring_now = datetime(2026, 3, 8, 12, 0, tzinfo=ny)   # spring-forward day (23h local day)
    fall_now = datetime(2026, 11, 1, 12, 0, tzinfo=ny)    # fall-back day (25h local day)

    expected = {
        "24h": (24, timedelta(hours=1), timedelta(hours=24), "hour"),
        "7d": (7, timedelta(days=1), timedelta(days=7), "day"),
        "30d": (30, timedelta(days=1), timedelta(days=30), "day"),
        "90d": (90, timedelta(days=1), timedelta(days=90), "day"),
    }

    for now in (spring_now, fall_now):
        for key in ROLLING_PERIODS:
            count, step, duration, bucket_kind = expected[key]
            for offset in (0, -1, -2):
                win = period_window(key, now, offset)
                assert win.bucket == bucket_kind
                assert len(win.bucket_starts) == count
                start_utc = win.start.astimezone(timezone.utc)
                end_utc = win.end.astimezone(timezone.utc)
                assert end_utc - start_utc == duration
                assert end_utc == now.astimezone(timezone.utc) + duration * offset
                utc_starts = [b.astimezone(timezone.utc) for b in win.bucket_starts]
                assert utc_starts[0] == start_utc
                for i in range(count - 1):
                    assert utc_starts[i + 1] - utc_starts[i] == step
                assert end_utc - utc_starts[-1] == step

    # Also verify system fixed-offset zone across DST boundary
    monkeypatch.setenv("TZ", "America/New_York")
    time_module.tzset()
    try:
        fixed_now = datetime(2026, 11, 2, 12, 0, tzinfo=ny).astimezone()
        w24 = period_window("24h", fixed_now, -1)
        assert w24.end.astimezone(timezone.utc) - w24.start.astimezone(timezone.utc) == timedelta(hours=24)
        assert len(w24.bucket_starts) == 24
        w7 = period_window("7d", fixed_now, 0)
        assert w7.end.astimezone(timezone.utc) - w7.start.astimezone(timezone.utc) == timedelta(days=7)
        assert len(w7.bucket_starts) == 7
    finally:
        monkeypatch.undo()
        time_module.tzset()


def test_rolling_offset_for_boundaries():
    from datetime import timedelta, timezone
    from t3_telemetry.usage import ROLLING_PERIODS, offset_for

    ny = ZoneInfo("America/New_York")
    refs = (
        datetime(2026, 3, 8, 12, 0, tzinfo=ny),
        datetime(2026, 11, 1, 12, 0, tzinfo=ny),
        datetime(2027, 1, 1, 0, 15, tzinfo=ZONE),
    )
    for ref in refs:
        for key in ROLLING_PERIODS:
            for offset in range(0, -6, -1):
                win = period_window(key, ref, offset)
                assert offset_for(key, win.start, ref) == offset
                assert offset_for(key, win.end - timedelta(microseconds=1), ref) == offset
                assert offset_for(key, win.end, ref) == offset + 1


def test_rolling_report_boundaries_providers_cache_and_controls(tmp_path):
    from datetime import timedelta, timezone
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import PERIODS, ROLLING_PERIODS, build_store_usage_report, period_spark

    store = TelemetryStore(tmp_path / "rolling.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "c-main", model="claude-opus-5-5"),
        SessionRecord("codex:main", "codex", "x-main", model="gpt-6.1-sol"),
    ])
    store.replace_t3_graph(
        [{"thread_id": "t1", "title": "T1"}, {"thread_id": "t2", "title": "T2"}],
        [
            {"session_key": "claude:main", "thread_id": "t1"},
            {"session_key": "codex:main", "thread_id": "t2"},
        ],
    )

    # Anchor: 2026-11-01T17:00:00Z (2026-11-01 12:00 EST, fall-back DST day in NY, straddling month end)
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2026, 11, 1, 12, 0, tzinfo=ny)
    anchor_utc = anchor.astimezone(timezone.utc)

    # Exact shared boundaries and straddling midnight / month end / DST fold
    fixtures = [
        # Exactly at anchor (excluded from offset 0 since [start, end) is half-open)
        ("claude:main", "at-end", anchor_utc, 999),
        # 1 microsecond before anchor -> offset 0 of 24h (bucket 23)
        ("claude:main", "in-24h-0", anchor_utc - timedelta(microseconds=1), 100),
        # Exact lower boundary of 24h offset 0 -> belongs to offset 0, NOT offset -1
        ("codex:main", "bound-24h-0", anchor_utc - timedelta(hours=24), 200),
        # 1 microsecond before 24h offset 0 -> belongs to 24h offset -1 (and 7d offset 0)
        ("claude:main", "in-24h-neg1", anchor_utc - timedelta(hours=24, microseconds=1), 300),
        # Across Oct/Nov midnight UTC (2026-10-31T23:59:59Z) -> 24h offset 0
        ("codex:main", "oct-utc", datetime(2026, 10, 31, 23, 59, 59, tzinfo=timezone.utc), 50),
        # Exact lower boundary of 7d offset -1 (14 days before anchor)
        ("claude:main", "bound-7d-neg1", anchor_utc - timedelta(days=14), 400),
    ]
    store.upsert_steps([
        StepRecord(sess, eid, utc_iso(ts), input_tokens=tok)
        for sess, eid, ts, tok in fixtures
    ])

    report = build_store_usage_report(store, anchor)

    # 24h offset 0: in-24h-0 (100) + bound-24h-0 (200) + oct-utc (50) = 350
    p24_0 = report.period("24h", 0, "all")
    assert p24_0.total.total == 350
    assert p24_0.stats.tokens.total == 350
    assert len(p24_0.buckets) == 24
    assert sum(sum(b.values()) for b in p24_0.buckets) == 350
    spark_24 = period_spark(p24_0, "tokens", anchor, "all")
    assert len(spark_24) == 24
    assert sum(v for v in spark_24 if v is not None) == 350
    assert sum(sum(b.values()) for b in p24_0.cost_buckets) == pytest.approx(p24_0.stats.cost.total)

    # 24h offset -1: only in-24h-neg1 (300); bound-24h-0 must NOT appear here
    p24_neg1 = report.period("24h", -1, "all")
    assert p24_neg1.total.total == 300
    assert sum(sum(b.values()) for b in p24_neg1.buckets) == 300

    # Provider scopes
    p24_0_claude = report.period("24h", 0, "claude")
    assert p24_0_claude.total.total == 100
    assert sum(sum(b.values()) for b in p24_0_claude.buckets) == 100
    p24_0_codex = report.period("24h", 0, "codex")
    assert p24_0_codex.total.total == 250
    assert sum(sum(b.values()) for b in p24_0_codex.buckets) == 250

    # 7d offset 0: 100 + 200 + 300 + 50 = 650 (bound-7d-neg1 is at -14d, so in 7d offset -1)
    p7_0 = report.period("7d", 0, "all")
    assert p7_0.total.total == 650
    assert len(p7_0.buckets) == 7
    assert sum(sum(b.values()) for b in p7_0.buckets) == 650

    p7_neg1 = report.period("7d", -1, "all")
    assert p7_neg1.total.total == 400
    assert len(p7_neg1.buckets) == 7
    assert sum(sum(b.values()) for b in p7_neg1.buckets) == 400

    # Oldest offset
    assert report.min_offset("24h") == -13
    assert report.min_offset("7d") == -1
    assert report.min_offset("30d") == 0
    assert report.min_offset("90d") == 0
    assert report.min_offset("lifetime") == 0

    # Period cache identity
    assert report.period("24h", 0, "all") is p24_0
    assert report.period("24h", 0, "claude") is p24_0_claude
    assert report.period("24h", -1, "all") is p24_neg1
    assert report.period("today", 0, "all") is report.periods["today"]

    # Day / week / lifetime controls remain intact
    # today = [2026-11-01T04:00:00Z, 2026-11-02T05:00:00Z) -> at-end (999) + in-24h-0 (100) = 1099
    assert report.periods["today"].total.total == 1099
    # week = [2026-10-26T04:00:00Z, 2026-11-02T05:00:00Z) -> 999 + 100 + 200 + 300 + 50 = 1649
    assert report.periods["week"].total.total == 1649
    assert report.lifetime("t1") + report.lifetime("t2") == 2049

    # Empty windows have correctly sized zero buckets
    empty_store = TelemetryStore(":memory:")
    empty_report = build_store_usage_report(empty_store, anchor)
    expected_lens = {"24h": 24, "7d": 7, "30d": 30, "90d": 90}
    for key in ROLLING_PERIODS:
        ep = empty_report.period(key, 0, "all")
        assert ep.total.total == 0
        assert len(ep.buckets) == expected_lens[key]
        assert all(b == {} for b in ep.buckets)
        sp = period_spark(ep, "tokens", anchor, "all")
        assert sp == [0] * expected_lens[key]
        assert empty_report.min_offset(key) == 0
    for key in PERIODS:
        assert empty_report.min_offset(key) == 0

    store.close()
    empty_store.close()


def _tiered_speed_catalog():
    return {
        "model-a": {
            "input_cost_per_token": 2.0 / 1_000_000,
            "output_cost_per_token": 10.0 / 1_000_000,
            "cache_read_input_token_cost": 0.2 / 1_000_000,
            "cache_creation_input_token_cost": 2.5 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr": 4.0 / 1_000_000,
            "input_cost_per_token_priority": 4.0 / 1_000_000,
            "output_cost_per_token_priority": 20.0 / 1_000_000,
            "cache_read_input_token_cost_priority": 0.4 / 1_000_000,
            "cache_creation_input_token_cost_priority": 5.0 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr_priority": 8.0 / 1_000_000,
            "input_cost_per_token_above_100k_tokens": 5.0 / 1_000_000,
            "output_cost_per_token_above_100k_tokens": 25.0 / 1_000_000,
            "cache_read_input_token_cost_above_100k_tokens": 0.5 / 1_000_000,
            "cache_creation_input_token_cost_above_100k_tokens": 6.25 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr_above_100k_tokens": 10.0 / 1_000_000,
            "input_cost_per_token_above_100k_tokens_priority": 10.0 / 1_000_000,
            "output_cost_per_token_above_100k_tokens_priority": 50.0 / 1_000_000,
            "cache_read_input_token_cost_above_100k_tokens_priority": 1.0 / 1_000_000,
            "cache_creation_input_token_cost_above_100k_tokens_priority": 12.5 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr_above_100k_tokens_priority": 20.0 / 1_000_000,
        },
        "model-b": {
            "input_cost_per_token": 1.0 / 1_000_000,
            "output_cost_per_token": 4.0 / 1_000_000,
            "cache_read_input_token_cost": 0.1 / 1_000_000,
            "cache_creation_input_token_cost": 1.25 / 1_000_000,
            "input_cost_per_token_ultrafast": 6.0 / 1_000_000,
            "output_cost_per_token_ultrafast": 24.0 / 1_000_000,
            "cache_read_input_token_cost_ultrafast": 0.6 / 1_000_000,
            "cache_creation_input_token_cost_ultrafast": 7.5 / 1_000_000,
            "input_cost_per_token_above_200k_tokens": 3.0 / 1_000_000,
            "output_cost_per_token_above_200k_tokens": 12.0 / 1_000_000,
            "cache_read_input_token_cost_above_200k_tokens": 0.3 / 1_000_000,
            "cache_creation_input_token_cost_above_200k_tokens": 3.75 / 1_000_000,
            "input_cost_per_token_above_200k_tokens_ultrafast": 18.0 / 1_000_000,
            "output_cost_per_token_above_200k_tokens_ultrafast": 72.0 / 1_000_000,
            "cache_read_input_token_cost_above_200k_tokens_ultrafast": 1.8 / 1_000_000,
            "cache_creation_input_token_cost_above_200k_tokens_ultrafast": 22.5 / 1_000_000,
        },
        "model-free": {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        },
    }


def test_request_accurate_node_turn_and_stats_folding(rate_catalog_writer):
    from t3_telemetry.models import RequestUsage, TurnMetrics
    from t3_telemetry.usage import (
        filter_period_stats,
        node_cost,
        pricing_state,
        step_usd,
        turn_cost,
    )

    rate_catalog_writer(_tiered_speed_catalog())

    # Turn 1: two requests in one combined turn (80k + 80k = 160k > 100k threshold),
    # neither request alone exceeds 100k; also switches model mid-turn (model-a -> model-b).
    p1 = RequestUsage(
        model="model-a",
        timestamp="2026-11-04T19:00:00Z",
        input=50_000,
        cache_read=20_000,
        cache_write=10_000,
        output=5_000,
        speed="standard",
        cache_write_1h=4_000,
    )
    p2 = RequestUsage(
        model="model-b",
        timestamp="2026-11-04T19:01:00Z",
        input=40_000,
        cache_read=30_000,
        cache_write=10_000,
        output=2_000,
        speed="ultrafast",
    )
    turn1 = ModelStep(
        step_index=1,
        provider_turn_id="t1",
        turn_key="s|t1",
        started_at="2026-11-04T19:00:00Z",
        model="model-a",
        input_tokens=90_000,
        cache_read_tokens=50_000,
        cache_creation_tokens=20_000,
        output_tokens=7_000,
        thinking_tokens=300,
        usage_parts=(p1, p2),
    )

    # Turn 2: >100k fast request + $0 free zero-input/zero-output request + unknown model request.
    p3 = RequestUsage(
        model="model-a",
        timestamp="2026-11-04T19:10:00Z",
        input=60_000,
        cache_read=50_000,
        cache_write=10_000,
        output=1_000,
        speed="fast",
        cache_write_1h=2_000,
    )
    p4 = RequestUsage(
        model="model-free",
        timestamp="2026-11-04T19:11:00Z",
        input=0,
        cache_read=15_000,
        cache_write=0,
        output=0,
        speed=None,
    )
    p5 = RequestUsage(
        model="model-unknown",
        timestamp="2026-11-04T19:12:00Z",
        input=5_000,
        cache_read=0,
        cache_write=3_000,
        output=2_000,
        speed="fast",
    )
    turn2 = ModelStep(
        step_index=2,
        provider_turn_id="t2",
        turn_key="s|t2",
        started_at="2026-11-04T19:10:00Z",
        model="model-a",
        input_tokens=65_000,
        cache_read_tokens=65_000,
        cache_creation_tokens=13_000,
        output_tokens=3_000,
        usage_parts=(p3, p4, p5),
    )

    # Turn 3: empty usage_parts denotes missing observations (0 cost, 0 unpriced).
    turn3 = ModelStep(
        step_index=3,
        provider_turn_id="t3",
        turn_key="s|t3",
        started_at="2026-11-04T19:20:00Z",
        model="model-a",
        usage_parts=(),
    )

    # Turn 4: legacy aggregate (usage_parts=None) with its own step.model != root.model.
    turn4 = ModelStep(
        step_index=4,
        provider_turn_id="t4",
        turn_key="s|t4",
        started_at="2026-11-04T19:30:00Z",
        model="model-b",
        input_tokens=100_000,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        output_tokens=10_000,
        usage_parts=None,
    )

    # Child subagent with >200k ultrafast request + unknown standard request.
    c1 = RequestUsage(
        model="model-b",
        timestamp="2026-11-04T19:15:00Z",
        input=210_000,
        cache_read=0,
        cache_write=0,
        output=1_000,
        speed="ultrafast",
    )
    c2 = RequestUsage(
        model="model-unknown",
        timestamp="2026-11-04T19:16:00Z",
        input=4_000,
        cache_read=1_000,
        cache_write=0,
        output=500,
        speed="standard",
    )
    child = ThreadTelemetryNode(
        thread_id="kid",
        title="Kid",
        driver="codex",
        provider_instance_id=None,
        model="model-b",
        steps=[
            ModelStep(
                step_index=1,
                provider_turn_id="ct1",
                turn_key="child|ct1",
                started_at="2026-11-04T19:15:00Z",
                model="model-b",
                input_tokens=214_000,
                cache_read_tokens=1_000,
                output_tokens=1_500,
                usage_parts=(c1, c2),
            )
        ],
    )
    root = ThreadTelemetryNode(
        thread_id="root",
        title="Root",
        driver="claude",
        provider_instance_id=None,
        model="model-a",
        steps=[turn1, turn2, turn3, turn4],
        subagents=[child],
    )

    # Independent per-request arithmetic:
    # p1: model-a standard (<=100k): in=2, cr=0.2, cw5m=2.5, cw1h=4.0, out=10
    p1_in = 50_000 * 2.0 / 1e6
    p1_cr = 20_000 * 0.2 / 1e6
    p1_cw = (6_000 * 2.5 + 4_000 * 4.0) / 1e6
    p1_out = 5_000 * 10.0 / 1e6
    p1_usd = p1_in + p1_cr + p1_cw + p1_out

    # p2: model-b ultrafast (<=200k): in=6, cr=0.6, cw=7.5, out=24
    p2_usd = (40_000 * 6.0 + 30_000 * 0.6 + 10_000 * 7.5 + 2_000 * 24.0) / 1e6

    # p3: model-a fast (>100k): in=10, cr=1.0, cw5m=12.5, cw1h=20.0, out=50
    p3_usd = (60_000 * 10.0 + 50_000 * 1.0 + 8_000 * 12.5 + 2_000 * 20.0 + 1_000 * 50.0) / 1e6

    # p4: model-free ($0 rate), p5: unpriced (10k tokens)
    # turn4: legacy aggregate on model-b standard (<=200k): in=1, out=4
    t4_usd = (100_000 * 1.0 + 10_000 * 4.0) / 1e6

    # c1: model-b ultrafast (>200k): in=18, out=72; c2: unpriced (5_500 tokens)
    c1_usd = (210_000 * 18.0 + 1_000 * 72.0) / 1e6

    # Verify step_usd, turn_cost, node_cost (self and rollup), and stats_for_node all agree
    assert step_usd(root.model, turn1).total == pytest.approx(p1_usd + p2_usd)
    assert step_usd(root.model, turn2).total == pytest.approx(p3_usd)
    assert step_usd(root.model, turn2).unpriced_tokens == 10_000
    assert step_usd(root.model, turn2).unpriced_input == 5_000
    assert step_usd(root.model, turn2).unpriced_cache_write == 3_000
    assert step_usd(root.model, turn2).unpriced_output == 2_000
    assert step_usd(root.model, turn3).total == 0.0
    assert step_usd(root.model, turn3).unpriced_tokens == 0
    assert step_usd(root.model, turn4).total == pytest.approx(t4_usd)

    root.current_turn_metrics = TurnMetrics(turn_id="t1")
    assert turn_cost(root).total == pytest.approx(p1_usd + p2_usd)
    root.current_turn_metrics = TurnMetrics(turn_id="t2")
    t2_cost = turn_cost(root)
    assert t2_cost.total == pytest.approx(p3_usd)
    assert t2_cost.unpriced_tokens == 10_000

    self_cost = node_cost(root, rollup=False)
    assert self_cost.total == pytest.approx(p1_usd + p2_usd + p3_usd + t4_usd)
    assert self_cost.unpriced_tokens == 10_000

    rollup = node_cost(root, rollup=True)
    stats = stats_for_node(root)
    assert rollup.total == pytest.approx(self_cost.total + c1_usd)
    assert stats.cost.total == pytest.approx(rollup.total)
    assert stats.cost.unpriced_tokens == 15_500
    assert stats.cost.unpriced_input == 9_000
    assert stats.cost.unpriced_cache_read == 1_000
    assert stats.cost.unpriced_cache_write == 3_000
    assert stats.cost.unpriced_output == 2_500

    # Mid-turn model switch allocated each part's 4 token counts and dollars to its own model row.
    claude_a = stats.provider_models["Claude"]["model-a"]
    claude_b = stats.provider_models["Claude"]["model-b"]
    claude_free = stats.provider_models["Claude"]["model-free"]
    assert claude_a.tokens.total == 85_000 + 121_000
    assert claude_a.cost.total == pytest.approx(p1_usd + p3_usd)
    assert claude_b.tokens.total == 82_000 + 110_000
    assert claude_b.cost.total == pytest.approx(p2_usd + t4_usd)
    assert claude_free.tokens.total == 15_000
    assert claude_free.cost.total == 0.0
    assert claude_free.cost.unpriced_tokens == 0
    assert pricing_state(claude_free.tokens.total, claude_free.cost.unpriced_tokens) == "known"

    # Large-context steps counted per request (only c1 has >200k prompt tokens).
    assert stats.large_context_steps == 1
    assert stats.thinking_tokens == 300

    # Exact reconciliation across speed rows and model rows before rounding.
    assert set(stats.by_speed) == {"standard", "fast", "ultrafast"}
    assert sum(u.cost.total for u in stats.by_speed.values()) == pytest.approx(stats.cost.total)
    assert sum(u.cost.input for u in stats.by_speed.values()) == pytest.approx(stats.cost.input)
    assert sum(u.cost.cache_read for u in stats.by_speed.values()) == pytest.approx(stats.cost.cache_read)
    assert sum(u.cost.cache_write for u in stats.by_speed.values()) == pytest.approx(stats.cost.cache_write)
    assert sum(u.cost.output for u in stats.by_speed.values()) == pytest.approx(stats.cost.output)
    assert sum(u.cost.unpriced_tokens for u in stats.by_speed.values()) == stats.cost.unpriced_tokens
    assert sum(u.tokens.total for u in stats.by_speed.values()) == stats.tokens.total
    assert stats.by_speed["standard"].cost.total == pytest.approx(p1_usd + t4_usd)
    assert stats.by_speed["fast"].cost.total == pytest.approx(p3_usd)
    assert stats.by_speed["ultrafast"].cost.total == pytest.approx(p2_usd + c1_usd)

    # Provider filtering agrees with provider-specific speed cells.
    claude_only = filter_period_stats(stats, "claude")
    codex_only = filter_period_stats(stats, "codex")
    assert set(claude_only.by_speed) == {"standard", "fast", "ultrafast"}
    assert set(codex_only.by_speed) == {"standard", "ultrafast"}
    assert claude_only.by_speed["ultrafast"].cost.total == pytest.approx(p2_usd)
    assert codex_only.by_speed["ultrafast"].cost.total == pytest.approx(c1_usd)
    assert codex_only.by_speed["standard"].cost.unpriced_tokens == 5_500


def test_store_usage_report_speed_reconciliation_and_hour_pricing_states(tmp_path, rate_catalog_writer):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import (
        build_store_usage_report,
        filter_period_stats,
        period_spark_unpriced,
        pricing_state,
    )

    rate_catalog_writer(_tiered_speed_catalog())

    store = TelemetryStore(tmp_path / "speed-reconcile.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "c-main", model="model-a"),
        SessionRecord("codex:child", "codex", "x-child", model="model-b"),
        SessionRecord("codex:free", "codex", "x-free", model="model-free"),
    ])
    store.replace_t3_graph(
        [
            {"thread_id": "root", "title": "Root"},
            {"thread_id": "child", "title": "Child", "parent_thread_id": "root"},
        ],
        [
            {"session_key": "claude:main", "thread_id": "root"},
            {"session_key": "codex:child", "thread_id": "child"},
        ],
    )

    # NOW is 2026-11-04 20:00 America/Los_Angeles
    h18 = datetime(2026, 11, 4, 18, 15, tzinfo=ZONE)
    h19 = datetime(2026, 11, 4, 19, 15, tzinfo=ZONE)
    h20 = datetime(2026, 11, 4, 20, 0, tzinfo=ZONE)
    yest = datetime(2026, 11, 3, 15, 0, tzinfo=ZONE)

    store.upsert_steps([
        # Hour 18: unpriced-only bucket (Claude unknown model)
        StepRecord("claude:main", "e18", utc_iso(h18), model="mystery-x", input_tokens=1_000, output_tokens=500, speed="fast"),
        # Hour 19: two priced requests with different speeds and 1h cache writes
        StepRecord(
            "claude:main", "e19a", utc_iso(h19), model="model-a",
            input_tokens=50_000, cache_read_tokens=10_000, cache_creation_tokens=10_000, output_tokens=2_000,
            speed=None, cache_write_1h=4_000,
        ),
        StepRecord(
            "codex:child", "e19b", utc_iso(h19), model="model-b",
            input_tokens=20_000, cache_read_tokens=5_000, cache_creation_tokens=0, output_tokens=1_000,
            speed="ultrafast",
        ),
        # Hour 20 (latest hour): mix of $0 free (Codex) and unpriced (Claude) -> partial overall, known Codex, all_unpriced Claude
        StepRecord("codex:free", "e20a", utc_iso(h20), model="model-free", input_tokens=0, cache_read_tokens=3_000, output_tokens=0, speed="standard"),
        StepRecord("claude:main", "e20b", utc_iso(h20), model="mystery-y", input_tokens=2_000, output_tokens=1_000, speed="fast"),
        # Yesterday (offset -1): fast Claude request
        StepRecord("claude:main", "eyest", utc_iso(yest), model="model-a", input_tokens=10_000, output_tokens=1_000, speed="fast"),
    ])

    report = build_store_usage_report(store, NOW)

    # UsageStep preserves source speed (None vs recorded) and cache_write_1h.
    by_counts = {s.counts: s for s in report.steps}
    step_19a = by_counts[(50_000, 10_000, 10_000, 2_000)]
    assert step_19a.speed is None
    assert step_19a.cache_write_1h == 4_000
    step_19b = by_counts[(20_000, 5_000, 0, 1_000)]
    assert step_19b.speed == "ultrafast"

    # Independent arithmetic for priced steps
    e19a_usd = (50_000 * 2.0 + 10_000 * 0.2 + 6_000 * 2.5 + 4_000 * 4.0 + 2_000 * 10.0) / 1e6
    e19b_usd = (20_000 * 6.0 + 5_000 * 0.6 + 1_000 * 24.0) / 1e6
    eyest_usd = (10_000 * 4.0 + 1_000 * 20.0) / 1e6

    # Reconcile across periods, offsets, and provider filters before rounding.
    for key, offset in (("today", 0), ("today", -1), ("week", 0), ("24h", 0), ("lifetime", 0)):
        p = report.period(key, offset, "all")
        assert sum(u.cost.total for u in p.stats.by_speed.values()) == pytest.approx(p.stats.cost.total)
        assert (
            p.stats.cost.input + p.stats.cost.cache_read + p.stats.cost.cache_write + p.stats.cost.output
        ) == pytest.approx(p.stats.cost.total)
        assert sum(t.cost.total for t in p.threads) == pytest.approx(p.stats.cost.total)
        assert sum(t.cost.unpriced_tokens for t in p.threads) == p.stats.cost.unpriced_tokens
        assert sum(sum(b.values()) for b in p.unpriced_buckets) == p.stats.cost.unpriced_tokens
        assert sum(sum(b.values()) for b in p.scope_unpriced_buckets) == p.stats.cost.unpriced_tokens

        for prov in ("claude", "codex"):
            filtered = filter_period_stats(p.stats, prov)
            direct = report.period(key, offset, prov).stats
            assert set(filtered.by_speed) == set(direct.by_speed)
            for tier in filtered.by_speed:
                assert filtered.by_speed[tier].tokens == direct.by_speed[tier].tokens
                assert filtered.by_speed[tier].cost.total == pytest.approx(direct.by_speed[tier].cost.total)
                assert filtered.by_speed[tier].cost.unpriced_tokens == direct.by_speed[tier].cost.unpriced_tokens

    # Lifetime stats agree with lifetime period across providers
    for prov in ("all", "claude", "codex"):
        fl = filter_period_stats(report.lifetime_stats, prov)
        pl = report.period("lifetime", 0, prov).stats
        assert set(fl.by_speed) == set(pl.by_speed)
        for tier in fl.by_speed:
            assert fl.by_speed[tier].cost.total == pytest.approx(pl.by_speed[tier].cost.total)
            assert fl.by_speed[tier].tokens == pl.by_speed[tier].tokens

    today = report.periods["today"]
    assert today.stats.cost.total == pytest.approx(e19a_usd + e19b_usd)
    assert report.period("today", -1).stats.cost.total == pytest.approx(eyest_usd)

    # Chart bucket pricing states distinguish all-unpriced, partial, and known zero.
    states_all = today.bucket_pricing_states("provider", "all")
    assert states_all[17] == "known"          # empty bucket -> known zero
    assert states_all[18] == "all_unpriced"   # unpriced-only bucket
    assert states_all[19] == "known"          # fully priced bucket
    assert states_all[20] == "partial"        # $0 free + unpriced mix -> partial!

    states_claude = today.bucket_pricing_states("provider", "claude")
    assert states_claude[18] == "all_unpriced"
    assert states_claude[20] == "all_unpriced"

    states_codex = today.bucket_pricing_states("provider", "codex")
    assert states_codex[20] == "known"        # $0 free model is known $0, not unpriced!

    spark_unp = period_spark_unpriced(today, NOW, "all")
    assert spark_unp[18] == 1_500
    assert spark_unp[19] == 0
    assert spark_unp[20] == 3_000
    assert spark_unp[21] is None

    # Latest hour summary distinguishes all-unpriced, partial, and known $0.
    hr_all = report.hour_summary(NOW, measure="usd", provider="all")
    assert hr_all.value == 0.0
    assert (hr_all.tokens, hr_all.unpriced_tokens) == (6_000, 3_000)
    assert hr_all.pricing_state == "partial"

    hr_claude = report.hour_summary(NOW, measure="usd", provider="claude")
    assert hr_claude.value == 0.0
    assert (hr_claude.tokens, hr_claude.unpriced_tokens) == (3_000, 3_000)
    assert hr_claude.pricing_state == "all_unpriced"

    hr_codex = report.hour_summary(NOW, measure="usd", provider="codex")
    assert hr_codex.value == 0.0
    assert (hr_codex.tokens, hr_codex.unpriced_tokens) == (3_000, 0)
    assert hr_codex.pricing_state == "known"

    # Total pricing_state edge cases
    assert pricing_state(0, 0) == "known"
    assert pricing_state(100, 0) == "known"
    assert pricing_state(100, 100) == "all_unpriced"
    assert pricing_state(100, 40) == "partial"

    store.close()


def test_usage_cache_version_and_legacy_expiry(tmp_path):
    now = [0.0]
    calls = []
    def reader(*args):
        calls.append(args)
        return object()
    cache = UsageCache(max_age=5, clock=lambda: now[0], reader=reader)
    first = cache.get(tmp_path, None, version=1)
    now[0] = 10
    assert cache.get(tmp_path, None, version=1) is first
    assert len(calls) == 1
    cache.get(tmp_path, None, version=2)
    cache.get(tmp_path, None, force=True, version=2)
    assert len(calls) == 3
    now[0] = 20
    cache.get(tmp_path, None)
    assert len(calls) == 4


def test_usage_cache_backs_off_per_failed_version(tmp_path):
    now = [0.0]
    results = iter(["old", OSError("locked"), OSError("locked"), "new"])
    attempts = []

    def reader(*_):
        attempts.append(now[0])
        result = next(results)
        if isinstance(result, OSError):
            raise result
        return result

    cache = UsageCache(max_age=5, clock=lambda: now[0], reader=reader)
    assert cache.get(tmp_path, None, version=1) == "old"
    assert cache.get(tmp_path, None, version=2) == "old"
    now[0] = 1
    assert cache.get(tmp_path, None, version=2) == "old"
    assert attempts == [0.0, 0.0]
    assert cache.get(tmp_path, None, version=3) == "old"
    now[0] = 6
    assert cache.get(tmp_path, None, version=3) == "new"
    assert attempts == [0.0, 0.0, 1, 6]


def test_store_usage_report_streams_without_retaining_steps_and_bounds_period_cache(tmp_path):
    from datetime import timedelta
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import MAX_CACHED_PERIODS, build_store_usage_report

    store = TelemetryStore(tmp_path / "lazy.sqlite")
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1", model="claude-sonnet-5-5")])
    steps = [
        StepRecord("claude:s1", f"e{day}", utc_iso(NOW - timedelta(days=day)), input_tokens=100 + day)
        for day in range(MAX_CACHED_PERIODS + 4)
    ]
    store.upsert_steps(steps)

    report = build_store_usage_report(store, NOW)
    # File-backed reports do not eagerly materialize UsageStep lists in RAM.
    assert report._steps is None
    assert report.min_offset("today") == -(MAX_CACHED_PERIODS + 3)

    # On-demand historical periods stream from SQLite and respect the LRU bound.
    for offset in range(-1, -(MAX_CACHED_PERIODS + 4), -1):
        period = report.period("today", offset)
        assert period.total.input_tokens == 100 - offset
    assert len(report._period_cache) == MAX_CACHED_PERIODS

    # Accessing .steps lazily loads all steps without breaking callers.
    assert len(report.steps) == MAX_CACHED_PERIODS + 4
    store.close()


def test_dashboard_empty_store():
    from t3_telemetry.store import TelemetryStore
    from t3_telemetry.usage import HEATMAP_DAYS, build_store_usage_report

    store = TelemetryStore(":memory:")
    report = build_store_usage_report(store, NOW)
    dash = report.dashboard(days=14, provider="all")
    assert dash.days == 14
    assert dash.provider == "all"
    assert dash.has_any_usage is False
    assert dash.today.total_tokens == 0
    assert dash.today.cache_hit_pct is None
    assert dash.today.pricing_state == "known"
    assert dash.last_7d.total_tokens == 0
    assert dash.last_30d.total_tokens == 0
    assert dash.models == ()
    assert len(dash.spans) == 7
    assert all(s.total_tokens == 0 for s in dash.spans)
    assert dash.heatmap.days == HEATMAP_DAYS
    assert len(dash.heatmap.daily_totals) == HEATMAP_DAYS
    assert dash.heatmap.thresholds == ()
    assert dash.heatmap.current_streak == 0
    assert dash.heatmap.longest_streak == 0
    assert dash.heatmap.busiest_weekday is None
    assert dash.pace.active_days == 0
    assert dash.pace.daily_avg_tokens == 0
    assert dash.pace.daily_avg_usd == 0.0
    assert dash.pace.busiest_date is None
    assert dash.pace.cache_hit_pct is None
    assert dash.pace.subagent_share_pct is None
    # Invalid days clamps to 14; memoization returns same object.
    assert report.dashboard(days=999, provider="all") is dash
    store.close()


def test_dashboard_local_dates_kpis_spans_and_memoization(tmp_path):
    from datetime import date, timedelta
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import USAGE_WINDOWS, build_store_usage_report

    store = TelemetryStore(tmp_path / "dash.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "m1", model="claude-opus-5-5"),
        SessionRecord("claude:sub", "claude", "s1", parent_session_key="claude:main", model="claude-opus-5-5"),
        SessionRecord("codex:main", "codex", "c1", model="gpt-6.1-sol"),
    ])
    # NOW is 2026-11-04 20:00 America/Los_Angeles (UTC-8 -> 2026-11-05 04:00Z).
    # Put one step at 2026-11-04 23:30 local (= 2026-11-05 07:30Z), still local Nov 4!
    today_late = datetime(2026, 11, 4, 23, 30, tzinfo=ZONE)
    d3_ago = datetime(2026, 11, 1, 12, 0, tzinfo=ZONE)
    d10_ago = datetime(2026, 10, 25, 12, 0, tzinfo=ZONE)
    d25_ago = datetime(2026, 10, 10, 12, 0, tzinfo=ZONE)
    store.upsert_steps([
        StepRecord("claude:main", "e1", utc_iso(today_late), input_tokens=1000, cache_read_tokens=3000,
                   cache_creation_tokens=1000, output_tokens=500),
        StepRecord("claude:sub", "e2", utc_iso(d3_ago), input_tokens=2000, output_tokens=500),
        StepRecord("codex:main", "e3", utc_iso(d10_ago), input_tokens=4000, output_tokens=1000),
        StepRecord("codex:main", "e4", utc_iso(d25_ago), input_tokens=8000, output_tokens=2000),
    ])
    report = build_store_usage_report(store, NOW)
    dash = report.dashboard(days=14, provider="all")
    assert report.dashboard(days=14, provider="all") is dash
    assert dash.has_any_usage is True

    # Today includes today_late (local Nov 4): prompt=5000, out=500, total=5500, cache_hit=3000/5000=60%
    assert dash.today.prompt_tokens == 5000
    assert dash.today.output_tokens == 500
    assert dash.today.total_tokens == 5500
    assert dash.today.prompt_tokens + dash.today.output_tokens == dash.today.total_tokens
    assert dash.today.cache_hit_pct == pytest.approx(60.0)

    # 7d includes Nov 4 (5500) + Nov 1 (2500) = 8000
    assert dash.last_7d.total_tokens == 8000
    assert dash.last_7d.prompt_tokens + dash.last_7d.output_tokens == 8000

    # 30d includes all 4 steps: 5500 + 2500 + 5000 + 10000 = 23000
    assert dash.last_30d.total_tokens == 23000
    assert dash.last_30d.prompt_tokens + dash.last_30d.output_tokens == 23000

    # Pace over 14d: active_days=3 (Nov 4, Nov 1, Oct 25), total=13000, subagent=2500
    assert dash.pace.active_days == 3
    assert dash.pace.daily_avg_tokens == round(13000 / 3)
    assert dash.pace.busiest_date == date(2026, 11, 4)
    assert dash.pace.busiest_tokens == 5500
    assert dash.pace.subagent_share_pct == pytest.approx(2500 / 13000 * 100.0)

    # Span counts and coverage for all USAGE_WINDOWS
    expected_span_counts = {7: 7, 14: 7, 30: 8, 90: 8}
    for w in USAGE_WINDOWS:
        d_w = report.dashboard(days=w, provider="all")
        assert len(d_w.spans) == expected_span_counts[w]
        assert d_w.spans[0].start_date == date(2026, 11, 4) - timedelta(days=w - 1)
        assert d_w.spans[-1].end_date == date(2026, 11, 4)
        # Spans are contiguous and oldest-first
        for prev, nxt in zip(d_w.spans, d_w.spans[1:]):
            assert prev.end_date + timedelta(days=1) == nxt.start_date
        if w == 14:
            assert sum(s.total_tokens for s in d_w.spans) == 13000
            assert any(s.total_tokens == 0 for s in d_w.spans)
    store.close()


def test_dashboard_heatmap_quartiles_streaks_and_provider_filter(tmp_path):
    from datetime import date, timedelta
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / "hm.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:m", "claude", "m", model="claude-opus-5-5"),
        SessionRecord("claude:old", "claude", "old", model="claude-sonnet-5-5"),
        SessionRecord("codex:m", "codex", "x", model="gpt-6.1-sol"),
    ])
    # Activity on days ago: 1, 2, 3 (streak of 3 ending yesterday, today is 0 for Claude),
    # plus a longer streak of 4 days at 20..23 days ago, plus an old sonnet step 100d ago.
    steps = []
    for i, (days_ago, toks) in enumerate([(1, 100), (2, 200), (3, 300), (20, 400), (21, 500), (22, 600), (23, 700)]):
        ts = datetime(2026, 11, 4, 12, 0, tzinfo=ZONE) - timedelta(days=days_ago)
        steps.append(StepRecord("claude:m", f"c{i}", utc_iso(ts), input_tokens=toks))
    old_ts = datetime(2026, 11, 4, 12, 0, tzinfo=ZONE) - timedelta(days=100)
    steps.append(StepRecord("claude:old", "old1", utc_iso(old_ts), input_tokens=50))
    # Codex active today (so "all" ends streak today of 4, while "claude" ends yesterday of 3).
    steps.append(StepRecord("codex:m", "x0", utc_iso(datetime(2026, 11, 4, 12, 0, tzinfo=ZONE)), input_tokens=900))
    store.upsert_steps(steps)

    report = build_store_usage_report(store, NOW)

    # All providers: today active -> current streak = 4 (today + 3 prior days), longest = 4
    dash_all = report.dashboard(days=14, provider="all")
    assert dash_all.heatmap.current_streak == 4
    assert dash_all.heatmap.longest_streak == 4
    assert len(dash_all.heatmap.thresholds) == 3
    assert dash_all.heatmap.busiest_weekday is not None

    # Claude only: today is 0, yesterday..3d ago active -> current streak = 3, longest = 4
    dash_claude = report.dashboard(days=14, provider="claude")
    assert dash_claude.provider == "claude"
    assert dash_claude.today.total_tokens == 0
    assert dash_claude.heatmap.current_streak == 3
    assert dash_claude.heatmap.longest_streak == 4
    # Claude models in 14d: claude-opus-5-5 active, claude-sonnet-5-5 inactive lifetime model, no codex model
    assert [(m.family, m.model, m.active) for m in dash_claude.models] == [
        ("Claude", "claude-opus-5-5", True),
        ("Claude", "claude-sonnet-5-5", False),
    ]
    assert dash_claude.models[0].share_pct == pytest.approx(100.0)
    assert dash_claude.models[1].total_tokens == 0
    store.close()


def test_dashboard_unpriced_and_partial_pricing_states(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / "pricing.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:p", "claude", "p", model="claude-opus-5-5"),
        SessionRecord("codex:u", "codex", "u", model="totally-unknown-model-xyz"),
    ])
    ts = utc_iso(datetime(2026, 11, 4, 12, 0, tzinfo=ZONE))
    store.upsert_steps([
        StepRecord("claude:p", "s1", ts, input_tokens=1_000_000),
        StepRecord("codex:u", "s2", ts, input_tokens=500_000),
    ])
    report = build_store_usage_report(store, NOW)

    dash_codex = report.dashboard(days=7, provider="codex")
    assert dash_codex.today.pricing_state == "all_unpriced"
    assert dash_codex.today.cost_usd == 0.0
    assert dash_codex.models[0].pricing_state == "all_unpriced"

    dash_all = report.dashboard(days=7, provider="all")
    assert dash_all.today.pricing_state == "partial"
    assert dash_all.today.cost_usd > 0.0
    store.close()


def test_activity_heatmap_memoized_and_filtered(tmp_path):
    from datetime import date, timedelta
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import HEATMAP_DAYS, build_store_usage_report

    store = TelemetryStore(tmp_path / "act_hm.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:m", "claude", "m", model="claude-opus-5-5"),
        SessionRecord("codex:m", "codex", "x", model="gpt-6.1-sol"),
    ])
    store.upsert_steps([
        StepRecord("claude:m", "c1", utc_iso(datetime(2026, 11, 3, 12, 0, tzinfo=ZONE)), input_tokens=400),
        StepRecord("claude:m", "c2", utc_iso(datetime(2026, 11, 2, 12, 0, tzinfo=ZONE)), input_tokens=200),
        StepRecord("codex:m", "x1", utc_iso(datetime(2026, 11, 4, 12, 0, tzinfo=ZONE)), input_tokens=900),
    ])
    report = build_store_usage_report(store, NOW)

    hm_all = report.activity_heatmap("all", NOW)
    assert report.activity_heatmap("all", NOW) is hm_all
    assert hm_all.days == HEATMAP_DAYS
    assert hm_all.end_date == date(2026, 11, 4)
    assert len(hm_all.daily_totals) == HEATMAP_DAYS
    assert hm_all.current_streak == 3
    assert hm_all.longest_streak == 3
    assert len(hm_all.thresholds) == 3

    hm_claude = report.activity_heatmap("claude", NOW, days=14)
    assert hm_claude.days == 14
    assert len(hm_claude.daily_totals) == 14
    assert hm_claude.current_streak == 2  # Nov 3 + Nov 2 (today is 0)
    assert hm_claude.longest_streak == 2
    assert hm_claude.daily_totals[-1] == (date(2026, 11, 4), 0)

    hm_agy = report.activity_heatmap("antigravity", NOW)
    assert hm_agy.current_streak == 0
    assert hm_agy.longest_streak == 0
    assert hm_agy.thresholds == ()
    assert hm_agy.busiest_weekday is None
    store.close()


def test_pace_highlights_for_calendar_rolling_empty_and_unpriced(tmp_path):
    from datetime import date, timedelta
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / "pace.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "m1", model="claude-opus-5-5"),
        SessionRecord("claude:sub", "claude", "s1", parent_session_key="claude:main", model="claude-opus-5-5"),
        SessionRecord("codex:unp", "codex", "u1", model="totally-unknown-model-xyz"),
    ])
    # NOW is Wed 2026-11-04 20:00 America/Los_Angeles.
    # Add two hours today (10:00 and 18:00), plus Mon Nov 2, plus a future bucket today at 22:00.
    store.upsert_steps([
        StepRecord("claude:main", "t1", utc_iso(datetime(2026, 11, 4, 10, 0, tzinfo=ZONE)),
                   input_tokens=1000, cache_read_tokens=3000, output_tokens=500),
        StepRecord("claude:sub", "t2", utc_iso(datetime(2026, 11, 4, 18, 0, tzinfo=ZONE)),
                   input_tokens=500, output_tokens=500),
        StepRecord("claude:main", "t_future", utc_iso(datetime(2026, 11, 4, 22, 0, tzinfo=ZONE)),
                   input_tokens=99_000),
        StepRecord("claude:main", "w1", utc_iso(datetime(2026, 11, 2, 12, 0, tzinfo=ZONE)),
                   input_tokens=10_000, cache_read_tokens=10_000, output_tokens=1_000),
        StepRecord("codex:unp", "u1", utc_iso(datetime(2026, 10, 20, 12, 0, tzinfo=ZONE)),
                   input_tokens=5_000),
    ])
    report = build_store_usage_report(store, NOW)

    # Today (hourly buckets grouped by local date, future 22:00 capped at NOW 20:00)
    today_p = report.period("today", 0, "claude")
    pace_today = report.pace_highlights(today_p, NOW)
    assert pace_today.window_label == "Today"
    assert pace_today.window_days == 1
    assert pace_today.active_days == 1
    assert pace_today.daily_avg_tokens == 5500  # 4500 + 1000, excludes 99_000 future hour
    assert pace_today.busiest_date == date(2026, 11, 4)
    assert pace_today.busiest_tokens == 5500
    assert pace_today.subagent_share_pct == pytest.approx(1000 / 5500 * 100.0)

    # This week (Mon..Wed elapsed = 3 days; Mon 21_000 + Wed 5500 + 99_000 because Wed midnight <= NOW)
    week_p = report.period("week", 0, "claude")
    pace_week = report.pace_highlights(week_p, NOW)
    assert pace_week.window_label == "This week"
    assert pace_week.window_days == 3  # Mon, Tue, Wed (Thu..Sun are future)
    assert pace_week.active_days == 2  # Mon and Wed

    # Rolling 30d for unpriced codex model
    rolling_codex = report.period("30d", 0, "codex")
    pace_codex = report.pace_highlights(rolling_codex, NOW)
    assert pace_codex.window_label == "Last 30d"
    assert pace_codex.active_days == 1
    assert pace_codex.daily_avg_tokens == 5000
    assert pace_codex.daily_avg_usd == 0.0
    assert pace_codex.busiest_date == date(2026, 10, 20)

    # Empty provider period
    empty_p = report.period("week", 0, "antigravity")
    pace_empty = report.pace_highlights(empty_p, NOW)
    assert pace_empty.active_days == 0
    assert pace_empty.daily_avg_tokens == 0
    assert pace_empty.daily_avg_usd == 0.0
    assert pace_empty.busiest_date is None
    assert pace_empty.cache_hit_pct is None
    assert pace_empty.subagent_share_pct is None
    store.close()
