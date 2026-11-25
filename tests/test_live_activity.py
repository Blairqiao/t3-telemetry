from datetime import datetime, timedelta, timezone
import pytest

from t3_telemetry.db_t3 import T3StateSnapshot
from t3_telemetry.live_activity import LiveActivity, build_live_index
from t3_telemetry.models import AppThreadRecord, ProviderThreadRecord, ProviderTurnRecord, SubagentLinkRecord
from t3_telemetry.store import ItemRecord, SessionRecord, StepRecord, TelemetryStore, TurnRecord, utc_iso
from t3_telemetry.thread_view import build_session_node, build_thread_node


NOW = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)


def _ts(offset_seconds: float) -> str:
    return utc_iso(NOW + timedelta(seconds=offset_seconds))


def _make_thread(
    snapshot: T3StateSnapshot,
    thread_id: str,
    provider: str = "claude",
    *,
    native_id: str | None = None,
    status: str = "idle",
    parent_thread_id: str | None = None,
    root_thread_id: str | None = None,
    settled_at: str | None = None,
) -> str:
    pt_id = f"pt-{thread_id}"
    nid = native_id or f"nat-{thread_id}"
    snapshot.threads[thread_id] = AppThreadRecord(
        thread_id=thread_id,
        project_id=None,
        title=f"Thread {thread_id}",
        default_provider=provider,
        provider_instance_id=None,
        model="claude-opus-4-6" if provider == "claude" else "gpt-5.4",
        thinking_level=None,
        active_provider_thread_id=pt_id,
        parent_thread_id=parent_thread_id,
        root_thread_id=root_thread_id,
        relationship_to_parent=None,
        created_at=_ts(-100),
        updated_at=_ts(-5),
        settled_at=settled_at,
    )
    pt = ProviderThreadRecord(pt_id, thread_id, provider, "", nid, status)
    snapshot.provider_threads[pt_id] = pt
    snapshot.provider_threads_by_thread.setdefault(thread_id, []).append(pt)
    return f"{provider}:{nid}"


def test_quiet_running_parent_with_two_running_nested_and_one_completed_matches_tree(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()

    parent_key = _make_thread(snapshot, "parent", "antigravity", status="running")
    child_t3_key = _make_thread(
        snapshot, "child-run", "antigravity", status="running",
        parent_thread_id="parent", root_thread_id="parent",
    )
    child_done_key = _make_thread(
        snapshot, "child-done", "antigravity", status="completed",
        parent_thread_id="parent", root_thread_id="parent",
    )
    grand_native_key = "antigravity:grand-native"

    store.upsert_sessions([
        SessionRecord(parent_key, "antigravity", "nat-parent", model="gemini-4-neon", last_ts=_ts(-60)),
        SessionRecord(child_t3_key, "antigravity", "nat-child-run", model="gemini-4-neon", last_ts=_ts(-5)),
        SessionRecord(child_done_key, "antigravity", "nat-child-done", model="gemini-4-neon", last_ts=_ts(-30)),
        SessionRecord(
            grand_native_key, "antigravity", "grand-native",
            parent_session_key=child_t3_key, model="gemini-4-neon", last_ts=_ts(-2),
        ),
    ])
    store.replace_t3_graph([], [
        {"session_key": parent_key, "thread_id": "parent", "provider_thread_id": "pt-parent"},
        {"session_key": child_t3_key, "thread_id": "child-run", "provider_thread_id": "pt-child-run"},
        {"session_key": child_done_key, "thread_id": "child-done", "provider_thread_id": "pt-child-done"},
    ])
    # Grandchild is an unbound native agent with an explicitly running model step.
    store.upsert_turns([
        TurnRecord(grand_native_key, "step:1", kind="model_step", started_at=_ts(-4), status="running"),
    ])
    store.upsert_steps([
        StepRecord(parent_key, "step:1", _ts(-60), model="gemini-4-neon", output_tokens=50, turn_id="step:1"),
    ])

    live = build_live_index(store, snapshot, NOW)
    tree = build_thread_node("parent", snapshot, store, now=NOW)

    parent_live = live["parent"]
    assert isinstance(parent_live, LiveActivity)
    assert parent_live.status == "running"
    assert parent_live.current_tool is None
    assert parent_live.last_step_at == NOW - timedelta(seconds=60)
    assert parent_live.running_descendants == tree.rollup_metrics.active_subagents == 2
    assert parent_live.total_descendants == tree.rollup_metrics.total_subagents == 3

    assert live["child-run"].status == "running"
    assert live["child-run"].running_descendants == 1
    assert live["child-run"].total_descendants == 1

    assert live["child-done"].status == "completed"
    assert live["child-done"].running_descendants == 0
    assert live["child-done"].total_descendants == 0

    assert live[f"session:{grand_native_key}"].status == "running"
    assert live[f"session:{grand_native_key}"].running_descendants == 0
    store.close()


def test_completed_running_transition_tool_disappears_and_new_turn_does_not_inherit_rate(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()
    key = _make_thread(snapshot, "t1", "claude", status="running")

    store.upsert_sessions([SessionRecord(key, "claude", "nat-t1", model="claude-opus-4-6", last_ts=_ts(-2))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "t1", "provider_thread_id": "pt-t1"}])
    store.upsert_turns([TurnRecord(key, "turn-1", started_at=_ts(-10), completed_at=_ts(-2))])
    store.upsert_steps([
        StepRecord(key, "req-1", _ts(-4), model="claude-opus-4-6", output_tokens=40, turn_id="turn-1"),
        StepRecord(key, "req-2", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="turn-1"),
    ])
    store.upsert_items([
        ItemRecord(key, "call-1", "turn-1", 1, "run", text="pytest -q", status="running",
                   started_at=_ts(-2), tool_name="Bash"),
    ])

    live1 = build_live_index(store, snapshot, NOW)["t1"]
    assert live1.status == "running"
    assert live1.current_tool == "Bash"
    assert live1.output_tps == pytest.approx(60.0)
    assert live1.rate_basis == "interval"

    # T3 can confirm a turn is terminal before native observations catch up.
    snapshot.provider_turns_by_thread["t1"] = [
        ProviderTurnRecord("pturn-1", "t1", "pt-t1", "claude", "turn-1", 1,
                           "completed", _ts(-10), _ts(-1)),
    ]
    terminal = build_live_index(store, snapshot, NOW)["t1"]
    assert terminal.current_tool is None
    assert terminal.output_tps is None
    snapshot.provider_turns_by_thread["t1"].clear()

    # Completing the tool makes it disappear immediately even when no new usage arrives.
    store.upsert_items([
        ItemRecord(key, "call-1", "turn-1", 1, "tool", status="completed", completed_at=_ts(-1)),
    ])
    live2 = build_live_index(store, snapshot, NOW)["t1"]
    assert live2.status == "running"
    assert live2.current_tool is None

    # Transition to completed suppresses rate and any prior-run tool.
    store.upsert_items([
        ItemRecord(key, "call-stale", "turn-1", 2, "run", text="leftover", status="running",
                   started_at=_ts(-1), tool_name="Read"),
    ])
    snapshot.provider_threads["pt-t1"].status = "completed"
    live3 = build_live_index(store, snapshot, NOW)["t1"]
    assert live3.status == "completed"
    assert live3.current_tool is None
    assert live3.output_tps is None
    assert live3.rate_basis is None

    # Transition back to running on a new turn does not inherit turn-1's tool or rate.
    snapshot.provider_threads["pt-t1"].status = "running"
    store.upsert_turns([TurnRecord(key, "turn-2", started_at=_ts(0))])
    live4 = build_live_index(store, snapshot, NOW)["t1"]
    assert live4.status == "running"
    assert live4.current_tool is None
    assert live4.output_tps is None
    assert live4.rate_basis is None
    store.close()


def test_two_competing_pending_tool_calls_pick_newest_start_then_stable_id(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()
    key = _make_thread(snapshot, "t1", "claude", status="running")

    store.upsert_sessions([SessionRecord(key, "claude", "nat-t1", last_ts=_ts(-1))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "t1", "provider_thread_id": "pt-t1"}])
    store.upsert_turns([TurnRecord(key, "turn-1", started_at=_ts(-10))])
    store.upsert_items([
        ItemRecord(key, "id-z", "turn-1", 1, "tool", text="secret-path-1", status="running",
                   started_at=_ts(-5), tool_name="Read"),
        ItemRecord(key, "id-a", "turn-1", 2, "run", text="secret-cmd-2", status="running",
                   started_at=_ts(-2), tool_name="Bash"),
    ])
    assert build_live_index(store, snapshot, NOW)["t1"].current_tool == "Bash"

    # Equal start times break ties deterministically by stable item_id.
    store.upsert_items([
        ItemRecord(key, "id-m", "turn-1", 3, "search", text="secret-pattern", status="running",
                   started_at=_ts(-2), tool_name="Grep"),
    ])
    assert build_live_index(store, snapshot, NOW)["t1"].current_tool == "Grep"
    store.close()


def test_external_sessions_recent_vs_confirmed_and_synthetic_completed_at(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()

    # External parent with two external children:
    # 1) recency-only Claude child (synthetic completed_at, status=None) -> "recent", excluded from running_descendants
    # 2) explicit Codex child (task_started -> status="running") -> "running", included in running_descendants
    # 3) explicit completed Codex child (task_complete -> status="completed") -> "completed" even though recent
    store.upsert_sessions([
        SessionRecord("claude:ext-root", "claude", "ext-root", origin_hint="cli", last_ts=_ts(-10)),
        SessionRecord("claude:ext-recent", "claude", "ext-recent", parent_session_key="claude:ext-root",
                      origin_hint="cli", last_ts=_ts(-5)),
        SessionRecord("codex:ext-running", "codex", "ext-running", parent_session_key="claude:ext-root",
                      origin_hint="cli", last_ts=_ts(-8)),
        SessionRecord("codex:ext-done", "codex", "ext-done", parent_session_key="claude:ext-root",
                      origin_hint="cli", last_ts=_ts(-3)),
    ])
    store.upsert_turns([
        TurnRecord("claude:ext-root", "t1", started_at=_ts(-20), completed_at=_ts(-10), status=None),
        TurnRecord("claude:ext-recent", "t1", started_at=_ts(-10), completed_at=_ts(-5), status=None),
        TurnRecord("codex:ext-running", "t1", started_at=_ts(-15), completed_at=_ts(-8), status="running"),
        TurnRecord("codex:ext-done", "t1", started_at=_ts(-12), completed_at=_ts(-3), status="completed"),
    ])

    live = build_live_index(store, snapshot, NOW)
    root = live["session:claude:ext-root"]
    assert root.status == "recent"
    assert root.total_descendants == 3
    assert root.running_descendants == 1  # only codex:ext-running is confirmed running

    assert live["session:claude:ext-recent"].status == "recent"
    assert live["session:codex:ext-running"].status == "running"
    assert live["session:codex:ext-done"].status == "completed"

    # Tree traversal finds the same distinct descendant count.
    tree = build_session_node("session:claude:ext-root", store, now=NOW, snapshot=snapshot)
    assert tree is not None
    assert root.total_descendants == tree.rollup_metrics.total_subagents == 3
    store.close()


def test_absent_timestamps_and_settled_thread(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()

    # External session with no timestamps at all -> unknown.
    store.upsert_sessions([SessionRecord("claude:empty", "claude", "empty")])

    # Settled T3 thread honors settled state even if provider_thread/native turn still say running.
    settled_key = _make_thread(snapshot, "settled", "codex", status="running", settled_at=_ts(-60))
    store.upsert_sessions([SessionRecord(settled_key, "codex", "nat-settled", last_ts=_ts(-5))])
    store.replace_t3_graph([], [{"session_key": settled_key, "thread_id": "settled", "provider_thread_id": "pt-settled"}])
    store.upsert_turns([TurnRecord(settled_key, "t1", started_at=_ts(-20), status="running")])
    store.upsert_items([ItemRecord(settled_key, "c1", "t1", 1, "run", status="running", started_at=_ts(-10), tool_name="Bash")])

    live = build_live_index(store, snapshot, NOW)
    assert live["session:claude:empty"] == LiveActivity(status="unknown")
    assert live["settled"].status != "running"
    assert live["settled"].current_tool is None
    assert live["settled"].output_tps is None
    assert live["settled"].rate_basis is None
    store.close()


def test_synthetic_120_output_2_second_sample_antigravity_and_interval(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()

    agy_key = _make_thread(snapshot, "agy", "antigravity", status="running")
    codex_key = _make_thread(snapshot, "cdx", "codex", status="running")
    store.upsert_sessions([
        SessionRecord(agy_key, "antigravity", "nat-agy", model="gemini-4-neon", last_ts=_ts(-2)),
        SessionRecord(codex_key, "codex", "nat-cdx", model="gpt-5.4", last_ts=_ts(-2)),
    ])
    store.replace_t3_graph([], [
        {"session_key": agy_key, "thread_id": "agy", "provider_thread_id": "pt-agy"},
        {"session_key": codex_key, "thread_id": "cdx", "provider_thread_id": "pt-cdx"},
    ])
    store.upsert_turns([
        TurnRecord(agy_key, "step:1", kind="model_step", started_at=_ts(-4), completed_at=_ts(-2), status="completed"),
        TurnRecord(codex_key, "t1", started_at=_ts(-10), status="running"),
    ])
    store.upsert_steps([
        StepRecord(agy_key, "step:1", _ts(-4), model="gemini-4-neon", output_tokens=120, turn_id="step:1", user_turn_id="turn:1"),
        StepRecord(codex_key, "resp-1", _ts(-4), model="gpt-5.4", output_tokens=30, turn_id="t1"),
        StepRecord(codex_key, "resp-2", _ts(-2), model="gpt-5.4", output_tokens=120, turn_id="t1"),
    ])

    live = build_live_index(store, snapshot, NOW)
    assert live["agy"].output_tps == pytest.approx(60.0)
    assert live["agy"].rate_basis == "step"
    assert live["agy"].last_step_at == NOW - timedelta(seconds=2)

    assert live["cdx"].output_tps == pytest.approx(60.0)
    assert live["cdx"].rate_basis == "interval"
    assert live["cdx"].last_step_at == NOW - timedelta(seconds=2)
    store.close()


def test_interval_estimate_suppression_cases(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()

    cases = ["missing-first", "repeated-id", "clock-skew", "model-change", "tool-wait", "zero-output"]
    keys = {name: _make_thread(snapshot, name, "claude", status="running") for name in cases}
    store.upsert_sessions([
        SessionRecord(key, "claude", f"nat-{name}", model="claude-opus-4-6", last_ts=_ts(-2))
        for name, key in keys.items()
    ])
    store.replace_t3_graph([], [
        {"session_key": key, "thread_id": name, "provider_thread_id": f"pt-{name}"}
        for name, key in keys.items()
    ])
    store.upsert_turns([TurnRecord(key, "t1", started_at=_ts(-20)) for key in keys.values()])

    # 1. Missing first sample (only 1 step).
    store.upsert_steps([StepRecord(keys["missing-first"], "r1", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="t1")])

    # 2. Repeated request ID (same event_id upserted twice).
    store.upsert_steps([StepRecord(keys["repeated-id"], "same", _ts(-4), model="claude-opus-4-6", output_tokens=60, turn_id="t1")])
    store.upsert_steps([StepRecord(keys["repeated-id"], "same", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="t1")])

    # 3. Clock skew (second observation has earlier timestamp than first).
    store.upsert_steps([
        StepRecord(keys["clock-skew"], "r1", _ts(-2), model="claude-opus-4-6", output_tokens=60, turn_id="t1"),
        StepRecord(keys["clock-skew"], "r2", _ts(-5), model="claude-opus-4-6", output_tokens=120, turn_id="t1"),
    ])

    # 4. Model change between successive observations.
    store.upsert_steps([
        StepRecord(keys["model-change"], "r1", _ts(-4), model="claude-sonnet-4-5", output_tokens=60, turn_id="t1"),
        StepRecord(keys["model-change"], "r2", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="t1"),
    ])

    # 5. Tool still running across the latest step, so its generation start is unknown.
    store.upsert_steps([
        StepRecord(keys["tool-wait"], "r1", _ts(-10), model="claude-opus-4-6", output_tokens=60, turn_id="t1"),
        StepRecord(keys["tool-wait"], "r2", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="t1"),
    ])
    store.upsert_items([
        ItemRecord(keys["tool-wait"], "call-1", "t1", 1, "run", status="running",
                   started_at=_ts(-9), tool_name="Bash"),
    ])

    # 6. Zero/missing output count on latest step.
    store.upsert_steps([
        StepRecord(keys["zero-output"], "r1", _ts(-4), model="claude-opus-4-6", output_tokens=60, turn_id="t1"),
        StepRecord(keys["zero-output"], "r2", _ts(-2), model="claude-opus-4-6", output_tokens=0, turn_id="t1"),
    ])

    live = build_live_index(store, snapshot, NOW)
    for name in cases:
        assert live[name].output_tps is None, f"{name} should suppress output_tps"
        assert live[name].rate_basis is None, f"{name} should suppress rate_basis"
    store.close()


def test_interval_rate_excludes_completed_tool_wait(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()
    key = _make_thread(snapshot, "tool-done", "claude", status="running")
    store.upsert_sessions([SessionRecord(key, "claude", "nat-tool-done", model="claude-opus-4-6", last_ts=_ts(-2))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "tool-done", "provider_thread_id": "pt-tool-done"}])
    store.upsert_turns([TurnRecord(key, "t1", started_at=_ts(-20))])
    store.upsert_steps([
        StepRecord(key, "r1", _ts(-10), model="claude-opus-4-6", output_tokens=60, turn_id="t1"),
        StepRecord(key, "r2", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="t1"),
    ])
    store.upsert_items([
        ItemRecord(key, "call-1", "t1", 1, "run", status="completed",
                   started_at=_ts(-9), completed_at=_ts(-4), tool_name="Bash"),
    ])

    live = build_live_index(store, snapshot, NOW)["tool-done"]
    # 120 output tokens over the 2s between the tool finishing and the step landing.
    assert live.output_tps == pytest.approx(60.0)
    assert live.rate_basis == "interval"
    store.close()


def test_t3_run_attempt_turn_id_falls_back_to_latest_native_turn(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()
    key = _make_thread(snapshot, "t3-claude", "claude", status="running")
    snapshot.provider_turns_by_thread["t3-claude"] = [
        ProviderTurnRecord("pturn-1", "t3-claude", "pt-t3-claude", "claude",
                           "turn:run-attempt:run:abc:attempt:1", 1, "running", _ts(-20), None),
    ]
    store.upsert_sessions([SessionRecord(key, "claude", "nat-t3-claude", model="claude-opus-4-6", last_ts=_ts(-2))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "t3-claude", "provider_thread_id": "pt-t3-claude"}])
    store.upsert_turns([TurnRecord(key, "native-uuid", started_at=_ts(-20))])
    store.upsert_steps([
        StepRecord(key, "r1", _ts(-4), model="claude-opus-4-6", output_tokens=60, turn_id="native-uuid"),
        StepRecord(key, "r2", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="native-uuid"),
    ])
    store.upsert_items([
        ItemRecord(key, "call-1", "native-uuid", 1, "run", status="running",
                   started_at=_ts(-1), tool_name="Bash"),
    ])

    live = build_live_index(store, snapshot, NOW)["t3-claude"]
    assert live.status == "running"
    assert live.current_tool == "Bash"
    assert live.output_tps == pytest.approx(60.0)
    store.close()


def test_stale_disconnected_history_suppressed_to_unknown(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()

    stale_ts = utc_iso(NOW - timedelta(hours=3))
    store.upsert_sessions([
        SessionRecord("codex:stale", "codex", "stale", origin_hint="cli", model="gpt-5.4", last_ts=stale_ts),
    ])
    store.upsert_turns([TurnRecord("codex:stale", "t1", started_at=stale_ts, status="running")])
    store.upsert_items([
        ItemRecord("codex:stale", "c1", "t1", 1, "run", status="running", started_at=stale_ts, tool_name="Bash"),
    ])
    store.upsert_steps([
        StepRecord("codex:stale", "r1", utc_iso(NOW - timedelta(hours=3, seconds=4)), model="gpt-5.4", output_tokens=40, turn_id="t1"),
        StepRecord("codex:stale", "r2", stale_ts, model="gpt-5.4", output_tokens=120, turn_id="t1"),
    ])

    live = build_live_index(store, snapshot, NOW)["session:codex:stale"]
    assert live.status == "unknown"
    assert live.current_tool is None
    assert live.output_tps is None
    assert live.rate_basis is None
    store.close()


def test_stale_unfinished_turn_is_not_running_in_detail_tree(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    stale_ts = utc_iso(NOW - timedelta(hours=3))
    store.upsert_sessions([
        SessionRecord("codex:root", "codex", "root", origin_hint="cli", model="gpt-5.4", last_ts=stale_ts),
        SessionRecord("codex:kid", "codex", "kid", origin_hint="cli", model="gpt-5.4", last_ts=stale_ts,
                      parent_session_key="codex:root"),
    ])
    for key in ("codex:root", "codex:kid"):
        store.upsert_turns([TurnRecord(key, "t1", started_at=stale_ts, status="running")])
        store.upsert_steps([StepRecord(key, "r1", stale_ts, model="gpt-5.4", output_tokens=40, turn_id="t1")])

    live = build_live_index(store, T3StateSnapshot(), NOW)["session:codex:root"]
    node = build_session_node("session:codex:root", store, NOW)

    assert live.running_descendants == 0
    assert node.status == "idle"
    assert node.subagents[0].status == "completed"
    assert node.rollup_metrics.active_subagents == live.running_descendants
    store.close()


def test_query_counts_remain_bounded_and_no_payload_columns_read(tmp_path):
    store = TelemetryStore(tmp_path / "bounded.db")
    snapshot = T3StateSnapshot()

    def add_root(idx: int) -> None:
        tid = f"root-{idx}"
        key = _make_thread(snapshot, tid, "claude", status="running")
        store.upsert_sessions([SessionRecord(key, "claude", f"nat-{tid}", model="claude-opus-4-6", last_ts=_ts(-2))])
        store.replace_t3_graph([], [{"session_key": key, "thread_id": tid, "provider_thread_id": f"pt-{tid}"}])
        store.upsert_turns([TurnRecord(key, "t1", started_at=_ts(-10), prompt="long prompt", reply="long reply")])
        store.upsert_steps([
            StepRecord(key, "r1", _ts(-4), model="claude-opus-4-6", output_tokens=40, turn_id="t1"),
            StepRecord(key, "r2", _ts(-2), model="claude-opus-4-6", output_tokens=120, turn_id="t1"),
        ])
        store.upsert_items([
            ItemRecord(key, "c1", "t1", 1, "run", text="payload command", status="running",
                       started_at=_ts(-2), tool_name="Bash", fields={"command": "payload command"}),
        ])

    add_root(0)
    queries_one: list[str] = []
    store.conn.set_trace_callback(queries_one.append)
    live_one = build_live_index(store, snapshot, NOW)
    store.conn.set_trace_callback(None)

    for i in range(1, 25):
        add_root(i)

    queries_many: list[str] = []
    store.conn.set_trace_callback(queries_many.append)
    live_many = build_live_index(store, snapshot, NOW)
    store.conn.set_trace_callback(None)

    assert len(live_one) == 1
    assert len(live_many) == 25
    assert len(queries_one) == len(queries_many) <= 5

    # Verify live summary SQL never reads prompt/reply/tool payload columns.
    for sql in queries_many:
        lower = sql.lower()
        assert "prompt" not in lower
        assert "reply" not in lower
        assert "fields_json" not in lower
        assert "truncated_fields_json" not in lower
        if "from turn_items" in lower:
            assert ", text," not in lower
    store.close()


def test_switch_to_pending_or_unseen_native_id_does_not_fallback_to_old_session(tmp_path):
    store = TelemetryStore(tmp_path / "switch.db")
    snapshot = T3StateSnapshot()

    for tid, new_native_id in (("t-pending", "pending:new-1"), ("t-unseen", "unseen-nat-2")):
        old_key = _make_thread(snapshot, tid, "claude", native_id=f"old-{tid}", status="completed")
        store.upsert_sessions([
            SessionRecord(old_key, "claude", f"old-{tid}", model="claude-opus-4-6", last_ts=_ts(-5)),
        ])
        store.replace_t3_graph([], [{"session_key": old_key, "thread_id": tid, "provider_thread_id": f"pt-{tid}"}])
        store.upsert_turns([TurnRecord(old_key, "old-turn", started_at=_ts(-20))])
        store.upsert_steps([
            StepRecord(old_key, "r1", _ts(-6), model="claude-opus-4-6", output_tokens=40, turn_id="old-turn"),
            StepRecord(old_key, "r2", _ts(-4), model="claude-opus-4-6", output_tokens=120, turn_id="old-turn"),
        ])
        store.upsert_items([
            ItemRecord(old_key, "c1", "old-turn", 1, "run", status="running", started_at=_ts(-3), tool_name="Bash"),
        ])

        # Switch active provider thread to a new pending or unseen native session.
        new_pt_id = f"pt-new-{tid}"
        new_pt = ProviderThreadRecord(new_pt_id, tid, "codex", "", new_native_id, "running")
        snapshot.provider_threads[new_pt_id] = new_pt
        snapshot.provider_threads_by_thread[tid].append(new_pt)
        snapshot.threads[tid].active_provider_thread_id = new_pt_id

    live = build_live_index(store, snapshot, NOW)
    for tid in ("t-pending", "t-unseen"):
        row = live[tid]
        assert row.status == "running"
        assert row.current_tool is None
        assert row.last_step_at is None
        assert row.output_tps is None
        assert row.rate_basis is None
    store.close()


def test_blank_turn_id_pending_tool_and_mismatched_preferred_turn_do_not_leak(tmp_path):
    store = TelemetryStore(tmp_path / "blank_turn.db")
    snapshot = T3StateSnapshot()

    # 1. Running thread with a prior-run pending tool that has blank turn_id="".
    key = _make_thread(snapshot, "t-blank", "claude", status="running")
    store.upsert_sessions([SessionRecord(key, "claude", "nat-t-blank", model="claude-opus-4-6", last_ts=_ts(-2))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "t-blank", "provider_thread_id": "pt-t-blank"}])
    store.upsert_turns([TurnRecord(key, "turn-2", started_at=_ts(-5))])
    store.upsert_items([
        ItemRecord(key, "orphan-call", "", 1, "run", status="running", started_at=_ts(-3), tool_name="Bash"),
    ])

    # 2. Running thread whose snapshot names active native turn "turn-2" not yet in native store.
    key2 = _make_thread(snapshot, "t-strict", "claude", status="running")
    snapshot.provider_turns_by_thread["t-strict"] = [
        ProviderTurnRecord("pturn-1", "t-strict", "pt-t-strict", "claude", "turn-1", 1, "completed", _ts(-30), _ts(-10)),
        ProviderTurnRecord("pturn-2", "t-strict", "pt-t-strict", "claude", "turn-2", 2, "running", _ts(-4), None),
    ]
    store.upsert_sessions([SessionRecord(key2, "claude", "nat-t-strict", model="claude-opus-4-6", last_ts=_ts(-2))])
    store.replace_t3_graph([], [{"session_key": key2, "thread_id": "t-strict", "provider_thread_id": "pt-t-strict"}])
    store.upsert_turns([TurnRecord(key2, "turn-1", started_at=_ts(-30))])
    store.upsert_steps([
        StepRecord(key2, "r1", _ts(-12), model="claude-opus-4-6", output_tokens=40, turn_id="turn-1"),
        StepRecord(key2, "r2", _ts(-10), model="claude-opus-4-6", output_tokens=120, turn_id="turn-1"),
    ])
    store.upsert_items([
        ItemRecord(key2, "c-old", "turn-1", 1, "run", status="running", started_at=_ts(-11), tool_name="Read"),
    ])

    # 3. External session with only a blank-turn_id running item must not become confirmed running.
    store.upsert_sessions([SessionRecord("claude:ext-blank", "claude", "ext-blank", origin_hint="cli", last_ts=_ts(-5))])
    store.upsert_turns([TurnRecord("claude:ext-blank", "turn-1", started_at=_ts(-10), status=None)])
    store.upsert_items([
        ItemRecord("claude:ext-blank", "orphan-ext", "", 1, "run", status="running", started_at=_ts(-5), tool_name="Bash"),
    ])

    live = build_live_index(store, snapshot, NOW)
    assert live["t-blank"].status == "running"
    assert live["t-blank"].current_tool is None

    assert live["t-strict"].status == "running"
    assert live["t-strict"].current_tool is None
    assert live["t-strict"].output_tps is None
    assert live["t-strict"].rate_basis is None

    assert live["session:claude:ext-blank"].status == "recent"
    assert live["session:claude:ext-blank"].current_tool is None
    store.close()


def test_old_running_provider_turn_does_not_override_settled_or_switched_active_thread(tmp_path):
    store = TelemetryStore(tmp_path / "old_turn.db")
    snapshot = T3StateSnapshot()

    # Case 1: Active provider thread is idle; turn 1 was left stuck running, turn 2 completed.
    key1 = _make_thread(snapshot, "t-settled-turn", "codex", status="idle")
    snapshot.provider_turns_by_thread["t-settled-turn"] = [
        ProviderTurnRecord("pturn-1", "t-settled-turn", "pt-t-settled-turn", "codex", "nt-1", 1, "running", _ts(-60), None),
        ProviderTurnRecord("pturn-2", "t-settled-turn", "pt-t-settled-turn", "codex", "nt-2", 2, "completed", _ts(-20), _ts(-5)),
    ]
    store.upsert_sessions([SessionRecord(key1, "codex", "nat-t-settled-turn", last_ts=_ts(-5))])
    store.replace_t3_graph([], [{"session_key": key1, "thread_id": "t-settled-turn", "provider_thread_id": "pt-t-settled-turn"}])

    # Case 2: Thread switched from pt-old (which has a running turn) to pt-new (idle, no turns yet).
    key2 = _make_thread(snapshot, "t-switched", "claude", native_id="old-sw", status="running")
    snapshot.provider_turns_by_thread["t-switched"] = [
        ProviderTurnRecord("pturn-old", "t-switched", "pt-t-switched", "claude", "nt-old", 1, "running", _ts(-40), None),
    ]
    pt_new = ProviderThreadRecord("pt-t-switched-2", "t-switched", "codex", "", "new-sw", "idle")
    snapshot.provider_threads["pt-t-switched-2"] = pt_new
    snapshot.provider_threads_by_thread["t-switched"].append(pt_new)
    snapshot.threads["t-switched"].active_provider_thread_id = "pt-t-switched-2"
    store.upsert_sessions([SessionRecord(key2, "claude", "old-sw", last_ts=_ts(-40))])
    store.replace_t3_graph([], [{"session_key": key2, "thread_id": "t-switched", "provider_thread_id": "pt-t-switched"}])

    live = build_live_index(store, snapshot, NOW)
    assert live["t-settled-turn"].status == "idle"
    assert live["t-settled-turn"].current_tool is None
    assert live["t-settled-turn"].output_tps is None

    assert live["t-switched"].status == "idle"
    assert live["t-switched"].current_tool is None
    assert live["t-switched"].output_tps is None
    store.close()


def test_external_explicit_terminal_status_has_no_global_session_count_cliff(tmp_path):
    store = TelemetryStore(tmp_path / "no_cliff.db")
    snapshot = T3StateSnapshot()

    old_ts = utc_iso(NOW - timedelta(days=3))
    store.upsert_sessions([
        SessionRecord("codex:old-done", "codex", "old-done", origin_hint="cli", last_ts=old_ts),
    ])
    store.upsert_turns([
        TurnRecord("codex:old-done", "t1", started_at=old_ts, completed_at=old_ts, status="completed"),
    ])

    before = build_live_index(store, snapshot, NOW)["session:codex:old-done"]
    assert before.status == "completed"

    # Add 520 unrelated sessions (past the former 500-session cliff).
    store.upsert_sessions([
        SessionRecord(f"claude:bulk-{i}", "claude", f"bulk-{i}", origin_hint="cli", last_ts=old_ts)
        for i in range(520)
    ])

    after = build_live_index(store, snapshot, NOW)["session:codex:old-done"]
    assert after.status == "completed"
    store.close()


def test_diamond_and_cycle_descendant_parity_with_detail_tree(tmp_path, monkeypatch):
    from t3_telemetry.aggregator import DescendantIndex

    store = TelemetryStore(tmp_path / "diamond_cycle.db")
    snapshot = T3StateSnapshot()

    root_key = _make_thread(snapshot, "root", "antigravity", status="running")
    a_key = _make_thread(snapshot, "child-a", "antigravity", status="running", parent_thread_id="root", root_thread_id="root")
    b_key = _make_thread(snapshot, "child-b", "antigravity", status="completed", parent_thread_id="root", root_thread_id="root")
    g_key = _make_thread(snapshot, "shared-grand", "antigravity", status="running", parent_thread_id="child-a", root_thread_id="root")

    # Diamond: both child-a and child-b link to shared-grand, AND child-a links to child-b.
    # Cycle: shared-grand links back to root and child-a.
    snapshot.subagents_by_parent["child-a"] = [
        SubagentLinkRecord("sub-ag", "child-a", "shared-grand", "antigravity", None, None, "Grand", "running", started_at=_ts(-20)),
        SubagentLinkRecord("sub-ab", "child-a", "child-b", "antigravity", None, None, "B", "completed", started_at=_ts(-15)),
    ]
    snapshot.subagents_by_parent["child-b"] = [
        SubagentLinkRecord("sub-bg", "child-b", "shared-grand", "antigravity", None, None, "Grand", "completed", started_at=_ts(-10)),
    ]
    snapshot.subagents_by_parent["shared-grand"] = [
        SubagentLinkRecord("sub-gr", "shared-grand", "root", "antigravity", None, None, "Root", "running", started_at=_ts(-5)),
        SubagentLinkRecord("sub-ga", "shared-grand", "child-a", "antigravity", None, None, "A", "running", started_at=_ts(-4)),
    ]

    store.upsert_sessions([
        SessionRecord(root_key, "antigravity", "nat-root", last_ts=_ts(-5)),
        SessionRecord(a_key, "antigravity", "nat-child-a", last_ts=_ts(-4)),
        SessionRecord(b_key, "antigravity", "nat-child-b", last_ts=_ts(-3)),
        SessionRecord(g_key, "antigravity", "nat-shared-grand", last_ts=_ts(-2)),
    ])
    store.replace_t3_graph([], [
        {"session_key": root_key, "thread_id": "root", "provider_thread_id": "pt-root"},
        {"session_key": a_key, "thread_id": "child-a", "provider_thread_id": "pt-child-a"},
        {"session_key": b_key, "thread_id": "child-b", "provider_thread_id": "pt-child-b"},
        {"session_key": g_key, "thread_id": "shared-grand", "provider_thread_id": "pt-shared-grand"},
    ])

    calls: list[tuple[str, str]] = []
    orig_direct_children = DescendantIndex.direct_children

    def _counting_direct_children(self, kind, owner_id):
        calls.append((kind, owner_id))
        return orig_direct_children(self, kind, owner_id)

    monkeypatch.setattr(DescendantIndex, "direct_children", _counting_direct_children)
    live = build_live_index(store, snapshot, NOW)
    monkeypatch.setattr(DescendantIndex, "direct_children", orig_direct_children)

    # Canonical adjacency is cached: direct_children is called at most once per owner key.
    assert len(calls) == len(set(calls))

    for tid in ("root", "child-a", "child-b", "shared-grand"):
        tree = build_thread_node(tid, snapshot, store)
        assert live[tid].total_descendants == tree.rollup_metrics.total_subagents, f"total mismatch for {tid}"
        assert live[tid].running_descendants == tree.rollup_metrics.active_subagents, f"running mismatch for {tid}"

    assert live["root"].total_descendants == 3
    assert live["root"].running_descendants == 2
    store.close()


def test_t3_antigravity_user_turn_id_matches_model_steps(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()
    key = _make_thread(snapshot, "agy-t3", "antigravity", status="running")
    snapshot.provider_turns_by_thread["agy-t3"] = [
        ProviderTurnRecord("pturn-6", "agy-t3", "pt-agy-t3", "antigravity",
                           "nat-agy-t3:turn:6", 6, "running", _ts(-30), None),
    ]
    store.upsert_sessions([SessionRecord(key, "antigravity", "nat-agy-t3", model="gemini-4-neon", last_ts=_ts(-1))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "agy-t3", "provider_thread_id": "pt-agy-t3"}])
    store.upsert_turns([
        TurnRecord(key, "step:10", kind="model_step", started_at=_ts(-20), completed_at=_ts(-15), status="completed"),
        TurnRecord(key, "step:12", kind="model_step", started_at=_ts(-14), completed_at=_ts(-12), status="completed"),
    ])
    store.upsert_steps([
        StepRecord(key, "step:10", _ts(-20), model="gemini-4-neon", output_tokens=300, turn_id="step:10", user_turn_id="turn:6"),
        # The newest step finished without output yet, so the rate comes from step:10.
        StepRecord(key, "step:12", _ts(-14), model="gemini-4-neon", output_tokens=0, turn_id="step:12", user_turn_id="turn:6"),
    ])

    live = build_live_index(store, snapshot, NOW)["agy-t3"]
    assert live.status == "running"
    assert live.output_tps == pytest.approx(60.0)
    assert live.rate_basis == "step"

    # A new user turn with no model steps yet does not inherit the previous turn's rate.
    snapshot.provider_turns_by_thread["agy-t3"].append(
        ProviderTurnRecord("pturn-7", "agy-t3", "pt-agy-t3", "antigravity",
                           "nat-agy-t3:turn:7", 7, "running", _ts(-2), None),
    )
    snapshot.provider_turns_by_thread["agy-t3"][0] = ProviderTurnRecord(
        "pturn-6", "agy-t3", "pt-agy-t3", "antigravity", "nat-agy-t3:turn:6", 6, "completed", _ts(-30), _ts(-3),
    )
    assert build_live_index(store, snapshot, NOW)["agy-t3"].output_tps is None
    store.close()


def test_zero_length_tool_just_before_step_does_not_shrink_window(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    snapshot = T3StateSnapshot()
    key = _make_thread(snapshot, "cdx-instant", "codex", status="running")
    store.upsert_sessions([SessionRecord(key, "codex", "nat-cdx-instant", model="gpt-5.4", last_ts=_ts(-1))])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "cdx-instant", "provider_thread_id": "pt-cdx-instant"}])
    store.upsert_turns([TurnRecord(key, "t1", started_at=_ts(-10), status="running")])
    store.upsert_steps([
        StepRecord(key, "resp-1", _ts(-5), model="gpt-5.4", output_tokens=30, turn_id="t1"),
        StepRecord(key, "resp-2", _ts(-1), model="gpt-5.4", output_tokens=120, turn_id="t1"),
    ])
    store.upsert_items([
        ItemRecord(key, "exec-1", "t1", 1, "run", status="completed",
                   started_at=_ts(-1.05), completed_at=_ts(-1.05)),
    ])
    live = build_live_index(store, snapshot, NOW)["cdx-instant"]
    assert live.output_tps == pytest.approx(30.0)
    store.close()
