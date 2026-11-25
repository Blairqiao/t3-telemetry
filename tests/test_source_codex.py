import json

import pytest

from t3_telemetry.sources.codex import parse_codex_file


def line(kind, payload, timestamp="2026-11-03T22:08:01Z", **extra):
    return (json.dumps({"type": kind, "payload": payload, "timestamp": timestamp, **extra}) + "\n").encode()


def test_usage_and_incremental_model_context(tmp_path):
    path = tmp_path / "rollout-test.jsonl"
    data = (
        line("session_meta", {"id": "session-id", "cwd": "/work", "originator": "codex-tui"})
        + line("turn_context", {"model": "gpt-x"})
        + line("token_usage_record", {"response_id": "r1", "usage": {
            "input_tokens": 100, "cached_input_tokens": 30, "cache_write_input_tokens": 20,
            "output_tokens": 10, "reasoning_output_tokens": 4}})
        + line("event_msg", {"type": "token_count", "usage": {"input_tokens": 999}})
        + line("token_usage_record", {"usage": {"input_tokens": 5, "cached_input_tokens": 8}}, ordinal=4)
        + b"invalid json\n"
    )
    appended = line("token_usage_record", {"response_id": "r3", "usage": {"input_tokens": 7}})
    path.write_bytes(data + appended[:12])
    result = parse_codex_file(path)
    assert result.offset == len(data)
    session = result.sessions[0]
    assert (session.session_key, session.native_id, session.cwd, session.origin_hint, session.model) == (
        "codex:session-id", "session-id", "/work", "cli", "gpt-x")
    assert session.first_ts == session.last_ts == "2026-11-03T22:08:01.000000Z"
    assert [s.event_id for s in result.steps] == ["r1", "ordinal:4"]
    first, second = result.steps
    assert (first.model, first.input_tokens, first.cache_read_tokens, first.cache_creation_tokens,
            first.output_tokens, first.thinking_tokens, first.tool_names) == ("gpt-x", 50, 30, 20, 10, 4, [])
    assert second.input_tokens == 0
    with path.open("ab") as stream:
        stream.write(appended[12:])
    result = parse_codex_file(path, result.offset, session_id="session-id", model=session.model)
    assert result.offset == path.stat().st_size
    assert result.sessions[0].session_key == "codex:session-id"
    assert [(s.event_id, s.model, s.input_tokens) for s in result.steps] == [("r3", "gpt-x", 7)]


@pytest.mark.parametrize(("originator", "expected"), [("T3 Code", "t3"), ("other", "unknown")])
def test_origin_and_filename_fallback(tmp_path, originator, expected):
    native_id = "01234567-89ab-cdef-0123-456789abcdef"
    path = tmp_path / f"rollout-date-{native_id}.jsonl"
    path.write_bytes(line("session_meta", {"originator": originator}))
    session = parse_codex_file(path).sessions[0]
    assert session.session_key == f"codex:{native_id}"
    assert session.origin_hint == expected


def test_forked_subagent_keeps_first_session_meta(tmp_path):
    path = tmp_path / "rollout-child.jsonl"
    path.write_bytes(
        line("session_meta", {"id": "child-id", "cwd": "/child", "originator": "codex-tui", "forked_from_id": "parent-id"})
        + line("session_meta", {"id": "parent-id", "cwd": "/parent", "originator": "T3 Code"})
        + line("token_usage_record", {"response_id": "r1", "usage": {"input_tokens": 5, "output_tokens": 1}})
    )
    result = parse_codex_file(path)
    assert result.sessions[0].session_key == "codex:child-id"
    assert result.sessions[0].cwd == "/child"
    assert result.sessions[0].origin_hint == "cli"
    assert [s.session_key for s in result.steps] == ["codex:child-id"]


def test_turns_items_and_steps(tmp_path):
    path = tmp_path / "rollout.jsonl"
    path.write_bytes(
        line("session_meta", {"id": "s"})
        + line("event_msg", {"type": "task_started", "turn_id": "t", "started_at": 1.5,
                             "model_context_window": 475000})
        + line("event_msg", {"type": "item_completed", "turn_id": "t", "item": {
            "id": "u", "type": "UserMessage", "content": [{"text": "hello"}, {"text": "world"}]}})
        + line("event_msg", {"type": "item_completed", "turn_id": "t", "started_at_ms": 2000,
                             "completed_at_ms": 2500, "item": {"id": "i", "type": "CommandExecution",
                                                               "command": ["sh", "ls"]}})
        + line("token_usage_record", {"turn_id": "t", "response_id": "r1", "usage": {}})
        + line("token_usage_record", {"turn_id": "t", "response_id": "r2", "usage": {}})
        + line("event_msg", {"type": "item_completed", "turn_id": "t", "item": {
            "id": "a", "type": "AgentMessage", "text": "done"}})
        + line("event_msg", {"type": "task_complete", "turn_id": "t", "completed_at": 3})
    )
    result = parse_codex_file(path)
    assert len(result.turns) == 1
    turn = result.turns[0]
    assert (turn.turn_id, turn.started_at, turn.completed_at, turn.context_limit, turn.prompt, turn.reply) == (
        "t", "1970-01-01T00:00:01.500000Z", "1970-01-01T00:00:03.000000Z", 475000,
        "hello\nworld", "done")
    assert [(i.kind, i.text, i.started_at, i.completed_at) for i in result.items] == [
        ("run", "ls", "1970-01-01T00:00:02.000000Z", "1970-01-01T00:00:02.500000Z")]
    assert [step.turn_id for step in result.steps] == ["t", "t"]


def test_fallback_turn_and_timestamp(tmp_path):
    path = tmp_path / "rollout.jsonl"
    path.write_bytes(
        line("session_meta", {"id": "s"})
        + line("token_usage_record", {"turn_id": "t", "response_id": "r", "usage": {}})
        + line("event_msg", {"type": "task_started", "turn_id": "other", "started_at": "bad"})
        + line("event_msg", {"type": "task_complete", "turn_id": "other"})
    )
    turns = {t.turn_id: t for t in parse_codex_file(path).turns}
    for turn in turns.values():
        assert turn.started_at == turn.completed_at == "2026-11-03T22:08:01.000000Z"


def test_records_before_session_meta_are_ignored(tmp_path):
    path = tmp_path / "rollout.jsonl"
    event = {"type": "item_completed", "turn_id": "t", "item": {"id": "i", "type": "Reasoning"}}
    path.write_bytes(line("event_msg", event) + line("session_meta", {"id": "s"}) + line("event_msg", event))
    result = parse_codex_file(path)
    assert len(result.items) == 1
    assert result.items[0].session_key == "codex:s"


def test_file_change_paths_from_dictionary(tmp_path):
    path = tmp_path / "rollout.jsonl"
    path.write_bytes(
        line("session_meta", {"id": "s"})
        + line("event_msg", {"type": "item_completed", "turn_id": "t", "item": {
            "id": "i", "type": "FileChange", "changes": {"first.py": {}, "second.py": {}}}})
    )
    item, = parse_codex_file(path).items
    assert (item.kind, item.text) == ("edit", "first.py (+1 more)")


def test_reasoning_switch_and_resume(tmp_path):
    path = tmp_path / "rollout-test.jsonl"

    def usage(event_id):
        return line("token_usage_record", {"response_id": event_id, "usage": {"input_tokens": 7}})

    path.write_bytes(
        line("session_meta", {"id": "session-id"})
        + line("turn_context", {"effort": "MED", "collaboration_mode": {"settings": {"reasoning_effort": "low"}}})
        + usage("medium")
        + line("turn_context", {"collaboration_mode": {"settings": {"reasoning_effort": "high"}}})
        + usage("high")
        + line("turn_context", {"effort": "xhigh"})
        + line("turn_context", {"effort": {}, "collaboration_mode": {"settings": [1]}})
        + usage("xhigh")
    )
    result = parse_codex_file(path)
    assert [s.reasoning_level for s in result.steps] == ["medium", "high", "xhigh"]
    assert result.sessions[0].reasoning_level == "xhigh"

    with path.open("ab") as stream:
        stream.write(usage("resumed"))
    resumed = parse_codex_file(path, result.offset, "session-id", reasoning_level=result.sessions[0].reasoning_level)
    assert [(s.event_id, s.reasoning_level) for s in resumed.steps] == [("resumed", "xhigh")]
    assert resumed.sessions[0].reasoning_level == "xhigh"


def test_thread_settings_applied_service_tier_without_turn_id_and_resume(tmp_path):
    path = tmp_path / "rollout-tier.jsonl"

    def usage(event_id):
        return line("token_usage_record", {"response_id": event_id, "usage": {"input_tokens": 7}})

    path.write_bytes(
        line("session_meta", {"id": "session-id"})
        + usage("before-setting")
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"service_tier": "priority"}})
        + usage("fast-1")
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"service_tier": "ultrafast"}})
        + usage("ultra-1")
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"service_tier": "default"}})
        + usage("std-1")
    )
    result = parse_codex_file(path)
    assert [(s.event_id, s.speed) for s in result.steps] == [
        ("before-setting", None), ("fast-1", "fast"), ("ultra-1", "ultrafast"), ("std-1", "standard"),
    ]
    assert result.sessions[0].speed == "standard"

    with path.open("ab") as stream:
        stream.write(usage("resumed-std"))
    resumed = parse_codex_file(path, result.offset, "session-id", speed=result.sessions[0].speed)
    assert [(s.event_id, s.speed) for s in resumed.steps] == [("resumed-std", "standard")]
    assert resumed.sessions[0].speed == "standard"


def test_thread_settings_without_service_tier_resets_to_standard(tmp_path):
    path = tmp_path / "rollout-tier-reset.jsonl"

    def usage(event_id):
        return line("token_usage_record", {"response_id": event_id, "usage": {"input_tokens": 7}})

    path.write_bytes(
        line("session_meta", {"id": "session-id"})
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"service_tier": "priority"}})
        + usage("fast-1")
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"service_tier": None}})
        + usage("null-tier")
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"service_tier": "priority"}})
        + usage("fast-2")
        + line("event_msg", {"type": "thread_settings_applied", "thread_settings": {"model": "gpt-6.2-sol"}})
        + usage("absent-tier")
    )
    result = parse_codex_file(path)
    assert [(s.event_id, s.speed) for s in result.steps] == [
        ("fast-1", "fast"), ("null-tier", "standard"), ("fast-2", "fast"), ("absent-tier", "standard"),
    ]
    assert result.sessions[0].speed == "standard"


def test_codex_item_started_completed_parallel_error_and_replay_convergence(tmp_path):
    from t3_telemetry.store import TelemetryStore

    path = tmp_path / "rollout-tools.jsonl"
    chunk1 = (
        line("session_meta", {"id": "s-tools"})
        + line("event_msg", {"type": "task_started", "turn_id": "t1", "started_at": 10}, timestamp="2026-11-03T22:08:01Z")
        + line("event_msg", {"type": "item_started", "turn_id": "t1", "started_at_ms": 11000,
                             "item": {"id": "c1", "type": "CommandExecution", "command": ["sh", "pytest"]}},
               timestamp="2026-11-03T22:08:02Z")
        + line("event_msg", {"type": "item_started", "turn_id": "t1", "started_at_ms": 12000,
                             "item": {"id": "c2", "type": "FileChange", "changes": [{"path": "a.py"}]}},
               timestamp="2026-11-03T22:08:03Z")
    )
    chunk2 = (
        line("event_msg", {"type": "item_completed", "turn_id": "t1", "started_at_ms": 11000, "completed_at_ms": 15000,
                             "item": {"id": "c1", "type": "CommandExecution", "command": ["sh", "pytest"], "status": "failed"}},
               timestamp="2026-11-03T22:08:04Z")
        + line("event_msg", {"type": "item_completed", "turn_id": "t1", "started_at_ms": 12000, "completed_at_ms": 16000,
                             "item": {"id": "c2", "type": "FileChange", "changes": [{"path": "a.py"}]}},
               timestamp="2026-11-03T22:08:05Z")
        + line("event_msg", {"type": "item_completed", "turn_id": "t1", "completed_at_ms": 17000,
                             "item": {"id": "c3", "type": "McpToolCall", "server": "srv", "tool": "ping"}},
               timestamp="2026-11-03T22:08:06Z")
        + line("event_msg", {"type": "task_complete", "turn_id": "t1", "completed_at": 18},
               timestamp="2026-11-03T22:08:07Z")
    )
    path.write_bytes(chunk1)
    first = parse_codex_file(path)
    assert [(i.item_id, i.kind, i.text, i.status) for i in first.items] == [
        ("c1", "run", "pytest", "running"),
        ("c2", "edit", "a.py", "running"),
    ]
    assert first.turns[0].status == "running"

    with path.open("ab") as stream:
        stream.write(chunk2)
    second = parse_codex_file(path, first.offset, "s-tools")
    assert [(i.item_id, i.kind, i.status) for i in second.items] == [
        ("c1", "run", "failed"),
        ("c2", "edit", "completed"),
        ("c3", "tool", "completed"),
    ]
    assert second.turns[0].status == "completed"

    # Incremental store vs reverse-chunk (finish-first, then replayed start) converge to same state.
    store_normal = TelemetryStore(tmp_path / "normal.db")
    for res in (first, second):
        store_normal.upsert_sessions(res.sessions)
        store_normal.upsert_turns(res.turns)
        store_normal.upsert_items(res.items)

    store_reverse = TelemetryStore(tmp_path / "reverse.db")
    for res in (second, first):
        store_reverse.upsert_sessions(res.sessions)
        store_reverse.upsert_turns(res.turns)
        store_reverse.upsert_items(res.items)

    normal_items = [(r["item_id"], r["kind"], r["text"], r["status"], r["started_at"], r["completed_at"])
                    for r in store_normal.items_for(["codex:s-tools"])]
    reverse_items = [(r["item_id"], r["kind"], r["text"], r["status"], r["started_at"], r["completed_at"])
                     for r in store_reverse.items_for(["codex:s-tools"])]
    assert normal_items == reverse_items == [
        ("c1", "run", "pytest", "failed", "1970-01-01T00:00:11.000000Z", "1970-01-01T00:00:15.000000Z"),
        ("c2", "edit", "a.py", "completed", "1970-01-01T00:00:12.000000Z", "1970-01-01T00:00:16.000000Z"),
        ("c3", "tool", "srv.ping", "completed", None, "1970-01-01T00:00:17.000000Z"),
    ]
    assert store_normal.turns_for(["codex:s-tools"])[0]["status"] == "completed"
    assert store_reverse.turns_for(["codex:s-tools"])[0]["status"] == "completed"
    store_normal.close()
    store_reverse.close()


def test_codex_synthesized_turn_has_no_explicit_status(tmp_path):
    path = tmp_path / "rollout-synth.jsonl"
    path.write_bytes(
        line("session_meta", {"id": "s-synth"})
        + line("token_usage_record", {"turn_id": "t-synth", "response_id": "r1", "usage": {"input_tokens": 5}})
    )
    result = parse_codex_file(path)
    assert len(result.turns) == 1
    assert result.turns[0].status is None
    assert result.turns[0].started_at == result.turns[0].completed_at == "2026-11-03T22:08:01.000000Z"


def test_codex_differing_metadata_replay_precedence_and_supported_started_types(tmp_path):
    from t3_telemetry.store import TelemetryStore

    start_chunk = tmp_path / "rollout-start.jsonl"
    start_chunk.write_bytes(
        line("session_meta", {"id": "s-diff"})
        + line("event_msg", {"type": "task_started", "turn_id": "t1", "started_at": 10})
        + line("event_msg", {"type": "item_started", "turn_id": "t1", "started_at_ms": 11000,
                             "item": {"id": "c1", "type": "CommandExecution", "command": ["sh", "pytest"]}})
        # Unsupported/non-tool item types must not become active via item_started.
        + line("event_msg", {"type": "item_started", "turn_id": "t1", "started_at_ms": 11500,
                             "item": {"id": "r1", "type": "Reasoning"}})
        + line("event_msg", {"type": "item_started", "turn_id": "t1", "started_at_ms": 11600,
                             "item": {"id": "u1", "type": "UnknownFutureTool"}})
    )
    finish_chunk = tmp_path / "rollout-finish.jsonl"
    finish_chunk.write_bytes(
        line("session_meta", {"id": "s-diff"})
        + line("event_msg", {"type": "item_completed", "turn_id": "t1", "completed_at_ms": 12000,
                             "item": {"id": "m1", "type": "McpToolCall", "server": "srv", "tool": "ping"}})
        + line("event_msg", {"type": "item_completed", "turn_id": "t1", "completed_at_ms": 15000,
                             "item": {"id": "c1", "type": "CommandExecution", "command": ["sh", "pytest -q"]}})
        # Historical completed-only non-tool / unknown items remain preserved.
        + line("event_msg", {"type": "item_completed", "turn_id": "t1", "completed_at_ms": 16000,
                             "item": {"id": "u1", "type": "UnknownFutureTool"}})
    )

    started = parse_codex_file(start_chunk)
    assert [(i.item_id, i.status) for i in started.items] == [("c1", "running")]

    finished = parse_codex_file(finish_chunk)

    def run_order(name, batches):
        store = TelemetryStore(tmp_path / f"{name}.db")
        for batch in batches:
            store.upsert_sessions(batch.sessions)
            store.upsert_turns(batch.turns)
            store.upsert_items(batch.items)
        rows = [(r["item_id"], r["kind"], r["text"], r["tool_name"], r["status"], r["started_at"], r["completed_at"])
                for r in store.items_for(["codex:s-diff"])]
        store.close()
        return rows

    start_first = run_order("start-first", (started, finished))
    finish_first = run_order("finish-first", (finished, started))
    assert start_first == finish_first == [
        ("c1", "run", "pytest -q", None, "completed", "1970-01-01T00:00:11.000000Z", "1970-01-01T00:00:15.000000Z"),
        ("m1", "tool", "srv.ping", "srv.ping", "completed", None, "1970-01-01T00:00:12.000000Z"),
        ("u1", "tool", "UnknownFutureTool", None, "completed", None, "1970-01-01T00:00:16.000000Z"),
    ]
