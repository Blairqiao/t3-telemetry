from t3_telemetry.db_t3 import T3StateSnapshot
from t3_telemetry.models import AppThreadRecord, ProviderRunRecord, ProviderThreadRecord
from t3_telemetry.store import ItemRecord, SessionRecord, StepRecord, TelemetryStore, TurnRecord
from t3_telemetry.thread_view import build_session_node, build_thread_node


def setup_thread(tmp_path, provider="claude", status="idle"):
    store = TelemetryStore(tmp_path / "store.db")
    key = f"{provider}:native"
    store.upsert_sessions([SessionRecord(key, provider, "native", first_ts="2025-01-01T00:00:00Z", last_ts="2025-01-01T00:00:03Z")])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "thread", "provider_thread_id": "pt"}])
    app = AppThreadRecord("thread", None, "Title", provider, None, "model", None, "pt", None, None, None, None, None)
    pt = ProviderThreadRecord("pt", "thread", provider, "", "native", status)
    snapshot = T3StateSnapshot(threads={"thread": app}, provider_threads={"pt": pt}, provider_threads_by_thread={"thread": [pt]})
    return store, key, snapshot


def test_provider_turns_and_sync_state(tmp_path):
    store, key, snapshot = setup_thread(tmp_path, status="running")
    store.upsert_turns([TurnRecord(key, "a", started_at="2025-01-01T00:00:00Z", completed_at="2025-01-01T00:00:02Z", prompt="hello", reply="world"), TurnRecord(key, "b", started_at="2025-01-01T00:00:03Z")])
    store.upsert_steps([StepRecord(key, "1", "2025-01-01T00:00:00Z", "claude-opus-5-5", 10, 2, 3, 5, 1, turn_id="a"), StepRecord(key, "2", "2025-01-01T00:00:01Z", "claude-opus-5-5", 20, 4, 6, 10, 2, turn_id="a"), StepRecord(key, "3", "2025-01-01T00:00:03Z", "claude-opus-5-5", 30, 6, 9, 15, 3, turn_id="b")])
    store.upsert_items([ItemRecord(key, "i", "a", 1, "run", "command", started_at="2025-01-01T00:00:00Z", completed_at="2025-01-01T00:00:02Z")])
    assert build_thread_node("thread", snapshot, store).store_state == "syncing"
    store.set_meta("last_sync_at", "now")
    node = build_thread_node("thread", snapshot, store)
    assert node.store_state == "ready"
    assert [s.status for s in node.steps] == ["completed", "running"]
    assert node.steps[0].total_tokens == 60
    assert node.steps[0].response_tokens == 12
    assert [t.text for t in node.steps[0].context_texts] == ["hello", "world"]
    assert node.steps[0].timeline[0].duration_seconds == 2
    assert node.self_metrics.total_tokens == 120
    assert node.context_used_tokens == 60
    assert node.context_limit == 1_000_000
    assert node.context_limit_provenance == "measured"
    assert node.current_turn_metrics.turn_id == f"{key}|b"


def test_reasoning_uses_the_current_models_recorded_level(tmp_path):
    store, key, snapshot = setup_thread(tmp_path)
    app = snapshot.threads["thread"]
    app.model = "claude-opus-5-5"
    store.upsert_sessions([SessionRecord(key, "claude", "native", model=app.model, reasoning_level="low")])
    store.upsert_steps([StepRecord(key, "step", "2025-01-01T00:00:01Z", app.model, reasoning_level="low")])
    assert build_session_node(f"session:{key}", store).thinking_level == "low"
    node = build_thread_node("thread", snapshot, store)
    assert node.thinking_level == node.steps[0].reasoning_level == "low"

    snapshot.runs_by_thread["thread"] = [
        ProviderRunRecord("run", "thread", "pt", 1, None, None, app.model, "high"),
    ]
    assert build_thread_node("thread", snapshot, store).thinking_level == "high"
    app.thinking_level = "medium"
    assert build_thread_node("thread", snapshot, store).thinking_level == "medium"

    app.thinking_level = None
    app.model = "claude-sonnet-5"
    assert build_thread_node("thread", snapshot, store).thinking_level is None


def test_antigravity_tool_details_and_orphan(tmp_path):
    store, key, snapshot = setup_thread(tmp_path, "antigravity")
    store.upsert_turns([TurnRecord(key, "a", kind="model_step", started_at="2025-01-01T00:00:00Z")])
    store.upsert_steps([StepRecord(key, "1", "2025-01-01T00:00:00Z", output_tokens=2, turn_id="a"), StepRecord(key, "2", "2025-01-01T00:00:01Z", output_tokens=3)])
    store.upsert_items([ItemRecord(key, "i", "a", 1, "tool", tool_name="shell", fields={"command": "ls"}, truncated_fields=["command"])])
    node = build_thread_node("thread", snapshot, store)
    assert node.steps[0].tool_calls == ["shell"]
    assert node.steps[0].tool_details[0].fields == {"command": "ls"}
    assert node.steps[0].tool_details[0].truncated == ["command"]
    assert node.steps[1].activity_kind == "model_step"
    assert node.self_metrics.total_tokens == 5


def test_codex_recorded_limit_and_missing_session(tmp_path):
    store, key, snapshot = setup_thread(tmp_path, "codex")
    store.upsert_turns([TurnRecord(key, "a", started_at="2025-01-01T00:00:00Z", context_limit=12345)])
    store.upsert_steps([StepRecord(key, "1", "2025-01-01T00:00:00Z", input_tokens=12, turn_id="a")])
    store.set_meta("last_sync_at", "now")
    node = build_thread_node("thread", snapshot, store)
    assert node.context_limit == 12345
    assert node.context_limit_provenance == "measured"
    assert node.context_samples[0].limit == 12345
    snapshot.provider_threads_by_thread["thread"].append(ProviderThreadRecord("other", "thread", "codex", "", "missing", "idle"))
    assert build_thread_node("thread", snapshot, store).store_state == "syncing"


def test_bound_claude_child_rollup_and_no_duplicate_native(tmp_path):
    from t3_telemetry.models import SubagentLinkRecord

    store, key, snapshot = setup_thread(tmp_path)
    child_key = "claude:native/agent-x"
    store.upsert_sessions([SessionRecord(child_key, "claude", "native/agent-x", parent_session_key=key)])
    store.replace_t3_graph([], [
        {"session_key": key, "thread_id": "thread", "provider_thread_id": "pt"},
        {"session_key": child_key, "thread_id": "child", "provider_thread_id": "cpt"},
    ])
    store.upsert_steps([StepRecord(key, "p", "2025-01-01T00:00:02Z", input_tokens=5),
                        StepRecord(child_key, "c", "2025-01-01T00:00:01Z", output_tokens=7)])
    snapshot.subagents_by_parent["thread"] = [SubagentLinkRecord(
        "link", "thread", "child", "claude", None, "child-model", "Child title", "running",
        duration_seconds=3)]
    node = build_thread_node("thread", snapshot, store)
    assert len(node.subagents) == 1
    child = node.subagents[0]
    assert (child.thread_id, child.title, child.model, child.status) == ("child", "Child title", "child-model", "running")
    assert child.self_metrics.total_tokens == 7
    assert child.rollup_metrics.duration_seconds == 3
    assert node.rollup_metrics.total_tokens == 12
    assert (node.rollup_metrics.total_subagents, node.rollup_metrics.active_subagents) == (1, 1)
    assert [step.total_tokens for step in node.combined_steps] == [7, 5]
    assert node.launches[0].child_present


def test_unbound_native_child_and_launch(tmp_path):
    store, key, snapshot = setup_thread(tmp_path, "antigravity")
    child_key = "antigravity:B"
    store.upsert_sessions([SessionRecord(child_key, "antigravity", "B", parent_session_key=key,
                                         title="Native work", model="gemini", first_ts="2025-01-01T00:00:01Z")])
    store.upsert_steps([StepRecord(child_key, "c", "2025-01-01T00:00:01Z", input_tokens=13)])
    node = build_thread_node("thread", snapshot, store)
    child = node.subagents[0]
    assert (child.thread_id, child.title, child.provider, child.model) == ("B", "Native work", "antigravity", "gemini")
    assert child.self_metrics.total_tokens == node.rollup_metrics.total_tokens == 13
    launch = node.launches[0]
    assert (launch.launch_id, launch.child_thread_id, launch.child_native_id, launch.child_present) == ("native:B", "B", "B", True)
    assert (launch.launched_at, launch.launch_time_source, launch.sources) == ("2025-01-01T00:00:01Z", "child session start", ["C"])


def test_thread_cycle_is_guarded(tmp_path):
    from t3_telemetry.models import SubagentLinkRecord

    store, _, snapshot = setup_thread(tmp_path)
    snapshot.subagents_by_parent["thread"] = [SubagentLinkRecord("a", "thread", "child", "claude", None, None, "", "completed")]
    snapshot.subagents_by_parent["child"] = [SubagentLinkRecord("b", "child", "thread", "claude", None, None, "", "completed")]
    node = build_thread_node("thread", snapshot, store)
    assert [child.thread_id for child in node.subagents] == ["child"]
    assert node.subagents[0].subagents == []
    assert node.rollup_metrics.total_subagents == 1


def test_hand_counted_nested_unbound_graph_duplicate_edge_and_cycle(tmp_path):
    import pytest
    from t3_telemetry.models import SubagentLinkRecord
    from t3_telemetry.usage import node_cost

    store, p_key, snapshot = setup_thread(tmp_path, provider="antigravity")
    snapshot.threads["thread"].model = "claude-opus-4-6"
    a_key = "antigravity:A"
    a_nested_key = "antigravity:A1"
    b_key = "antigravity:B"
    store.upsert_sessions([
        SessionRecord(a_key, "antigravity", "A", parent_session_key=p_key, title="Agent A", model="claude-opus-4-6", first_ts="2025-01-01T00:00:01Z"),
        SessionRecord(a_nested_key, "antigravity", "A1", parent_session_key=a_key, title="Nested A1", model="claude-opus-4-6", first_ts="2025-01-01T00:00:02Z"),
        SessionRecord(b_key, "antigravity", "B", parent_session_key=p_key, title="Agent B", model="claude-opus-4-6", first_ts="2025-01-01T00:00:03Z"),
    ])
    # B is bound to T3 child thread_b, referenced by link, lineage, AND native parent_session_key, plus a cycle back to parent.
    store.replace_t3_graph([], [
        {"session_key": p_key, "thread_id": "thread", "provider_thread_id": "pt"},
        {"session_key": b_key, "thread_id": "thread_b", "provider_thread_id": "pt_b"},
    ])
    snapshot.threads["thread_b"] = AppThreadRecord(
        "thread_b", None, "Agent B", "antigravity", None, "claude-opus-4-6", None, "pt_b", "thread", "thread", None, "2025-01-01T00:00:03Z", None,
    )
    pt_b = ProviderThreadRecord("pt_b", "thread_b", "antigravity", "", "B", "completed")
    snapshot.provider_threads["pt_b"] = pt_b
    snapshot.provider_threads_by_thread["thread_b"] = [pt_b]
    snapshot.subagents_by_parent["thread"] = [
        SubagentLinkRecord("l-b1", "thread", "thread_b", "antigravity", None, "claude-opus-4-6", "Agent B", "running"),
        SubagentLinkRecord("l-b2", "thread", "thread_b", "antigravity", None, "claude-opus-4-6", "Agent B", "completed"),
    ]
    snapshot.subagents_by_parent["thread_b"] = [
        SubagentLinkRecord("l-cyc", "thread_b", "thread", "antigravity", None, None, "Cycle", "completed"),
    ]
    store.upsert_steps([
        StepRecord(p_key, "s1", "2025-01-01T00:00:00Z", "claude-opus-4-6", input_tokens=100),
        StepRecord(a_key, "s1", "2025-01-01T00:00:01Z", "claude-opus-4-6", input_tokens=30),
        StepRecord(a_nested_key, "s1", "2025-01-01T00:00:02Z", "claude-opus-4-6", input_tokens=10),
        StepRecord(b_key, "s1", "2025-01-01T00:00:03Z", "claude-opus-4-6", input_tokens=20),
    ])

    node = build_thread_node("thread", snapshot, store)
    by_id = {child.thread_id: child for child in node.subagents}
    assert set(by_id) == {"thread_b", "A"}
    assert node.self_metrics.total_tokens == 100
    assert by_id["A"].self_metrics.total_tokens == 30
    assert by_id["A"].rollup_metrics.total_tokens == 40
    assert [c.thread_id for c in by_id["A"].subagents] == ["A1"]
    assert by_id["thread_b"].self_metrics.total_tokens == 20
    assert by_id["thread_b"].rollup_metrics.total_tokens == 20
    assert by_id["thread_b"].subagents == []
    # Authoritative T3 provider_thread status ("completed") wins over stale running subagent link.
    assert by_id["thread_b"].status == "completed"
    assert node.rollup_metrics.total_tokens == 160
    assert node.rollup_metrics.total_subagents == 3
    assert node_cost(node, rollup=True).total == pytest.approx(
        node_cost(node, rollup=False).total
        + sum(node_cost(child, rollup=True).total for child in node.subagents)
    )


def test_multiparent_diamond_guarded_before_insertion(tmp_path):
    from t3_telemetry.models import SubagentLinkRecord

    store, p_key, snapshot = setup_thread(tmp_path, provider="claude")
    a_key, b_key, c_key = "claude:a", "claude:b", "claude:c"
    store.upsert_sessions([
        SessionRecord(a_key, "claude", "a", first_ts="2025-01-01T00:00:01Z"),
        SessionRecord(b_key, "claude", "b", first_ts="2025-01-01T00:00:02Z"),
        SessionRecord(c_key, "claude", "c", first_ts="2025-01-01T00:00:03Z"),
    ])
    store.replace_t3_graph([], [
        {"session_key": p_key, "thread_id": "thread", "provider_thread_id": "pt"},
        {"session_key": a_key, "thread_id": "child_a", "provider_thread_id": "pt_a"},
        {"session_key": b_key, "thread_id": "child_b", "provider_thread_id": "pt_b"},
        {"session_key": c_key, "thread_id": "shared_c", "provider_thread_id": "pt_c"},
    ])
    snapshot.subagents_by_parent["thread"] = [
        SubagentLinkRecord("la", "thread", "child_a", "claude", None, None, "A", "completed", started_at="2025-01-01T00:00:01Z"),
        SubagentLinkRecord("lb", "thread", "child_b", "claude", None, None, "B", "completed", started_at="2025-01-01T00:00:02Z"),
    ]
    snapshot.subagents_by_parent["child_a"] = [
        SubagentLinkRecord("lac", "child_a", "shared_c", "claude", None, None, "C", "completed", started_at="2025-01-01T00:00:03Z"),
    ]
    snapshot.subagents_by_parent["child_b"] = [
        SubagentLinkRecord("lbc", "child_b", "shared_c", "claude", None, None, "C", "completed", started_at="2025-01-01T00:00:04Z"),
    ]
    store.upsert_steps([
        StepRecord(p_key, "s1", "2025-01-01T00:00:00Z", input_tokens=10),
        StepRecord(a_key, "s1", "2025-01-01T00:00:01Z", input_tokens=20),
        StepRecord(b_key, "s1", "2025-01-01T00:00:02Z", input_tokens=30),
        StepRecord(c_key, "s1", "2025-01-01T00:00:03Z", input_tokens=40),
    ])

    node = build_thread_node("thread", snapshot, store)
    assert [c.thread_id for c in node.subagents] == ["child_a", "child_b"]
    assert [c.thread_id for c in node.subagents[0].subagents] == ["shared_c"]
    assert node.subagents[1].subagents == []
    assert node.subagents[0].rollup_metrics.total_tokens == 60
    assert node.subagents[1].rollup_metrics.total_tokens == 30
    assert node.rollup_metrics.total_tokens == 100
    assert node.rollup_metrics.total_subagents == 3


def test_same_native_event_id_in_different_sessions_and_rebindings(tmp_path):
    from t3_telemetry.models import SubagentLinkRecord

    store, p_key, snapshot = setup_thread(tmp_path, provider="claude")
    p_extra = "claude:extra"
    rebound_key = "claude:rebound"
    other_root_key = "claude:other-root"
    store.upsert_sessions([
        SessionRecord(p_extra, "claude", "extra", parent_session_key=p_key, first_ts="2025-01-01T00:00:01Z"),
        SessionRecord(rebound_key, "claude", "rebound", parent_session_key=p_key, first_ts="2025-01-01T00:00:02Z"),
        SessionRecord(other_root_key, "claude", "other-root", parent_session_key=p_key, first_ts="2025-01-01T00:00:03Z"),
    ])
    # p_extra is rebound to parent thread itself; rebound_key moves from child_old to child_new;
    # other_child_key is bound to a thread owned by other_parent via authoritative lineage and must not be stolen.
    store.replace_t3_graph([], [
        {"session_key": p_key, "thread_id": "thread", "provider_thread_id": "pt"},
        {"session_key": p_extra, "thread_id": "thread", "provider_thread_id": "pt2"},
        {"session_key": rebound_key, "thread_id": "child_new", "provider_thread_id": "pt_new"},
        {"session_key": other_root_key, "thread_id": "other_child", "provider_thread_id": "pt_other"},
    ])
    snapshot.threads["other_parent"] = AppThreadRecord(
        "other_parent", None, "Other Parent", "claude", None, "claude-opus-4-6", None, None, None, None, None, None, None,
    )
    snapshot.threads["other_child"] = AppThreadRecord(
        "other_child", None, "Other Child", "claude", None, "claude-opus-4-6", None, "pt_other", "other_parent", "other_parent", None, None, None,
    )
    snapshot.subagents_by_parent["thread"] = [
        SubagentLinkRecord("l-old", "thread", "child_old", "claude", None, None, "Old", "completed"),
        SubagentLinkRecord("l-new", "thread", "child_new", "claude", None, None, "New", "completed"),
    ]
    # Every session uses the exact same native event_id ("ev-1") and turn_id ("t-1").
    store.upsert_turns([
        TurnRecord(p_key, "t-1", started_at="2025-01-01T00:00:00Z"),
        TurnRecord(p_extra, "t-1", started_at="2025-01-01T00:00:01Z"),
        TurnRecord(rebound_key, "t-1", started_at="2025-01-01T00:00:02Z"),
    ])
    store.upsert_steps([
        StepRecord(p_key, "ev-1", "2025-01-01T00:00:00Z", "claude-opus-4-6", input_tokens=11, turn_id="t-1"),
        StepRecord(p_extra, "ev-1", "2025-01-01T00:00:01Z", "claude-opus-4-6", input_tokens=17, turn_id="t-1"),
        StepRecord(rebound_key, "ev-1", "2025-01-01T00:00:02Z", "claude-opus-4-6", input_tokens=23, turn_id="t-1"),
        StepRecord(other_root_key, "ev-1", "2025-01-01T00:00:03Z", "claude-opus-4-6", input_tokens=99),
    ])

    node = build_thread_node("thread", snapshot, store)
    assert [c.thread_id for c in node.subagents] == ["child_new", "child_old"]
    assert node.self_metrics.total_tokens == 28
    assert node.subagents[0].self_metrics.total_tokens == 23
    assert node.subagents[1].self_metrics.total_tokens == 0
    assert node.rollup_metrics.total_tokens == 51


def test_usage_parts_preserve_request_granularity_and_json_compat(tmp_path):
    from t3_telemetry.models import ModelStep, RequestUsage
    from t3_telemetry.prices import step_cost

    store, key, snapshot = setup_thread(tmp_path, provider="claude")
    store.upsert_turns([
        TurnRecord(key, "t1", started_at="2025-01-01T00:00:00Z", completed_at="2025-01-01T00:00:02Z"),
        TurnRecord(key, "t_empty", started_at="2025-01-01T00:00:03Z"),
    ])
    store.upsert_steps([
        StepRecord(key, "r1", "2025-01-01T00:00:00Z", "claude-opus-4-6", input_tokens=100, cache_read_tokens=20,
                   cache_creation_tokens=30, output_tokens=10, turn_id="t1", speed="fast", cache_write_1h=15),
        StepRecord(key, "r2", "2025-01-01T00:00:01Z", "mystery-unpriced-model", input_tokens=40,
                   output_tokens=5, turn_id="t1", speed=None, cache_write_1h=0),
        StepRecord(key, "orphan", "2025-01-01T00:00:04Z", "claude-opus-4-6", input_tokens=7, speed="standard"),
        StepRecord(key, "dangling", "2025-01-01T00:00:05Z", "claude-opus-4-6", input_tokens=9, output_tokens=3,
                   turn_id="missing-turn", speed="fast", cache_write_1h=4),
    ])

    node = build_thread_node("thread", snapshot, store)
    turn_step, empty_step, orphan_step, dangling_step = node.steps
    assert turn_step.usage_parts == (
        RequestUsage("claude-opus-4-6", "2025-01-01T00:00:00Z", 100, 20, 30, 10, "fast", 15),
        RequestUsage("mystery-unpriced-model", "2025-01-01T00:00:01Z", 40, 0, 0, 5, None, 0),
    )
    assert empty_step.usage_parts == ()
    assert orphan_step.usage_parts == (
        RequestUsage("claude-opus-4-6", "2025-01-01T00:00:04Z", 7, 0, 0, 0, "standard", 0),
    )
    assert dangling_step.activity_kind == "model_step"
    assert dangling_step.provider_turn_id is None
    assert dangling_step.total_tokens == 12
    assert dangling_step.usage_parts == (
        RequestUsage("claude-opus-4-6", "2025-01-01T00:00:05Z", 9, 0, 0, 3, "fast", 4),
    )
    assert node.self_metrics.total_tokens == 224
    assert ModelStep(step_index=1).usage_parts is None

    # Pricing parts independently surfaces unknown-model tokens without losing the priced request.
    priced = step_cost(
        turn_step.usage_parts[0].model, None,
        turn_step.usage_parts[0].input, turn_step.usage_parts[0].cache_read,
        turn_step.usage_parts[0].cache_write, turn_step.usage_parts[0].output,
        speed=turn_step.usage_parts[0].speed or "standard",
        cache_write_1h=turn_step.usage_parts[0].cache_write_1h,
    )
    unknown = step_cost(
        turn_step.usage_parts[1].model, None,
        turn_step.usage_parts[1].input, turn_step.usage_parts[1].cache_read,
        turn_step.usage_parts[1].cache_write, turn_step.usage_parts[1].output,
    )
    assert priced.total > 0 and priced.unpriced_tokens == 0
    assert unknown.total == 0.0 and unknown.unpriced_tokens == 45

    # JSON projections never expose usage_parts and keep existing step fields intact.
    payload = node.to_dict()
    assert all("usage_parts" not in step_dict for step_dict in payload["steps"])
    assert "usage_parts" not in turn_step.to_dict()
    dangling_dict = payload["steps"][-1]
    assert dangling_dict["kind"] == "model_step"
    assert dangling_dict["total_tokens"] == 12
    assert "usage_parts" not in dangling_dict


def test_native_only_bound_children_below_thread_and_unbound_sessions(tmp_path):
    from datetime import datetime, timezone
    from t3_telemetry.models import SubagentLinkRecord

    store, p_key, snapshot = setup_thread(tmp_path, provider="antigravity")
    # Thread -> native-only bound child (missing app lineage), AND
    # Thread -> unbound native session U -> bound app thread C (missing app lineage) with cycle back to U and Thread.
    direct_bound_key = "antigravity:direct-bound"
    unbound_key = "antigravity:unbound"
    nested_bound_key = "antigravity:nested-bound"
    store.upsert_sessions([
        SessionRecord(direct_bound_key, "antigravity", "direct-bound", parent_session_key=p_key,
                      title="Direct Bound", model="claude-opus-4-6", first_ts="2025-01-01T00:00:01Z"),
        SessionRecord(unbound_key, "antigravity", "unbound", parent_session_key=p_key,
                      title="Unbound Mid", model="claude-opus-4-6", first_ts="2025-01-01T00:00:02Z"),
        SessionRecord(nested_bound_key, "antigravity", "nested-bound", parent_session_key=unbound_key,
                      title="Nested Bound", model="claude-opus-4-6", first_ts="2025-01-01T00:00:03Z"),
    ])
    store.replace_t3_graph([], [
        {"session_key": p_key, "thread_id": "thread", "provider_thread_id": "pt"},
        {"session_key": direct_bound_key, "thread_id": "t_direct", "provider_thread_id": "pt_direct"},
        {"session_key": nested_bound_key, "thread_id": "t_nested", "provider_thread_id": "pt_nested"},
    ])
    snapshot.threads["t_direct"] = AppThreadRecord(
        "t_direct", None, "Direct Bound Thread", "antigravity", None, "claude-opus-4-6", None, "pt_direct",
        None, None, None, "2025-01-01T00:00:01Z", None,
    )
    snapshot.threads["t_nested"] = AppThreadRecord(
        "t_nested", None, "Nested Bound Thread", "antigravity", None, "claude-opus-4-6", None, "pt_nested",
        None, None, None, "2025-01-01T00:00:03Z", None,
    )
    pt_direct = ProviderThreadRecord("pt_direct", "t_direct", "antigravity", "", "direct-bound", "running")
    pt_nested = ProviderThreadRecord("pt_nested", "t_nested", "antigravity", "", "nested-bound", "running")
    snapshot.provider_threads["pt_direct"] = pt_direct
    snapshot.provider_threads["pt_nested"] = pt_nested
    snapshot.provider_threads_by_thread["t_direct"] = [pt_direct]
    snapshot.provider_threads_by_thread["t_nested"] = [pt_nested]
    # Cycle back from t_nested to root thread, and duplicate link from t_direct to t_nested.
    snapshot.subagents_by_parent["t_nested"] = [
        SubagentLinkRecord("l-back", "t_nested", "thread", "antigravity", None, None, "Back", "completed"),
    ]
    store.upsert_steps([
        StepRecord(p_key, "s1", "2025-01-01T00:00:00Z", "claude-opus-4-6", input_tokens=50),
        StepRecord(direct_bound_key, "s1", "2025-01-01T00:00:01Z", "claude-opus-4-6", input_tokens=15),
        StepRecord(unbound_key, "s1", "2025-01-01T00:00:02Z", "claude-opus-4-6", input_tokens=20),
        StepRecord(nested_bound_key, "s1", "2025-01-01T00:00:03Z", "claude-opus-4-6", input_tokens=10),
    ])

    node = build_thread_node("thread", snapshot, store)
    assert [c.thread_id for c in node.subagents] == ["t_direct", "unbound"]
    direct_node, unbound_node = node.subagents
    assert direct_node.status == "running"
    assert direct_node.self_metrics.total_tokens == 15
    assert [c.thread_id for c in unbound_node.subagents] == ["t_nested"]
    nested_node = unbound_node.subagents[0]
    assert nested_node.status == "running"
    assert nested_node.self_metrics.total_tokens == 10
    assert nested_node.subagents == []
    assert unbound_node.rollup_metrics.total_tokens == 30
    assert node.rollup_metrics.total_tokens == 95
    assert node.rollup_metrics.total_subagents == 3
    assert node.rollup_metrics.active_subagents == 2

    # Same unbound session as root via build_session_node traverses bound child with authoritative status
    # and guards the cycle back to the root unbound session (unbound -> t_nested -> thread -x-> unbound).
    session_node = build_session_node(
        f"session:{unbound_key}",
        store,
        now=datetime(2025, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
        snapshot=snapshot,
    )
    assert session_node is not None
    assert [c.thread_id for c in session_node.subagents] == ["t_nested"]
    assert session_node.subagents[0].status == "running"
    assert [c.thread_id for c in session_node.subagents[0].subagents] == ["thread"]
    assert [c.thread_id for c in session_node.subagents[0].subagents[0].subagents] == ["t_direct"]
    assert session_node.self_metrics.total_tokens == 20
    assert session_node.rollup_metrics.total_tokens == 95
    assert session_node.rollup_metrics.total_subagents == 3


def test_running_unbound_native_child_and_explicit_terminal_session_turn(tmp_path):
    from datetime import datetime, timezone

    store, p_key, snapshot = setup_thread(tmp_path, provider="antigravity", status="running")
    child_key = "antigravity:native-live"
    store.upsert_sessions([
        SessionRecord(child_key, "antigravity", "native-live", parent_session_key=p_key,
                      title="Live Native", model="gemini-4-neon", first_ts="2026-01-01T00:00:01Z",
                      last_ts="2026-01-01T00:00:05Z"),
    ])
    store.upsert_turns([
        TurnRecord(child_key, "step:1", kind="model_step", started_at="2026-01-01T00:00:01Z", status="running"),
    ])
    node = build_thread_node("thread", snapshot, store, now=datetime(2026, 1, 1, 0, 0, 10, tzinfo=timezone.utc))
    assert len(node.subagents) == 1
    assert node.subagents[0].status == "running"
    assert node.rollup_metrics.active_subagents == 1

    # Explicit terminal turn on an external session wins even when last_ts is recent.
    ext_key = "codex:done-recent"
    store.upsert_sessions([
        SessionRecord(ext_key, "codex", "done-recent", last_ts="2026-01-01T00:00:10Z"),
    ])
    store.upsert_turns([
        TurnRecord(ext_key, "t1", started_at="2026-01-01T00:00:05Z", completed_at="2026-01-01T00:00:10Z", status="completed"),
    ])
    ext_node = build_session_node(
        f"session:{ext_key}",
        store,
        now=datetime(2026, 1, 1, 0, 0, 15, tzinfo=timezone.utc),
    )
    assert ext_node is not None
    assert ext_node.status == "completed"


def test_list_root_threads_restores_lifecycle_fields_from_store(tmp_path):
    from datetime import datetime, timezone
    from t3_telemetry.db_t3 import T3StateSnapshot
    from t3_telemetry.thread_view import list_root_threads

    store = TelemetryStore(tmp_path / "store.db")
    store.replace_t3_graph(
        [
            {
                "thread_id": "t-settled",
                "title": "Settled Remote",
                "driver": "claudeAgent",
                "settled_at": "2026-11-30T01:00:00Z",
                "host": "macbook",
            },
            {
                "thread_id": "t-archived",
                "title": "Archived Remote",
                "driver": "codex",
                "archived_at": "2026-11-30T01:00:00Z",
                "host": "macbook",
            },
            {
                "thread_id": "t-deleted",
                "title": "Deleted Remote",
                "driver": "codex",
                "deleted_at": "2026-11-30T01:00:00Z",
                "host": "macbook",
            },
            {
                "thread_id": "t-active",
                "title": "Active Remote",
                "driver": "claudeAgent",
                "host": "macbook",
            },
        ],
        [],
    )
    roots = {r.thread_id: r for r in list_root_threads(T3StateSnapshot(), store)}
    assert set(roots) == {"t-settled", "t-archived", "t-active"}
    now = datetime(2026, 11, 30, 2, 0, 0, tzinfo=timezone.utc)
    assert roots["t-settled"].is_inactive(now) is True
    assert roots["t-archived"].is_inactive(now) is True
    assert roots["t-active"].is_inactive(now) is False
    store.close()
