from contextlib import closing
import json
from pathlib import Path

from t3_telemetry.collector import Collector, SourceRoots, default_roots
from t3_telemetry.models import ConversationTelemetry, ModelStep
from t3_telemetry.store import TelemetryStore


def line(obj):
    return json.dumps(obj) + "\n"


def assistant(event):
    return {"type": "assistant", "timestamp": "2026-11-03T12:00:00Z", "message": {"id": event, "usage": {"input_tokens": 3}}}


def test_incremental_discovery_and_codex_context(tmp_path):
    projects = tmp_path / "projects"
    main = projects / "project" / "parent.jsonl"
    sub = projects / "project" / "parent" / "subagents" / "agent-child.jsonl"
    codex = tmp_path / "codex" / "rollout-example.jsonl"
    for path in (main, sub, codex):
        path.parent.mkdir(parents=True, exist_ok=True)
    main.write_text(line(assistant("a")))
    sub.write_text(line(assistant("b")))
    codex.write_text(line({"type": "session_meta", "payload": {"id": "native"}}) + line({"type": "turn_context", "payload": {"model": "gpt-test"}}))
    store = TelemetryStore(tmp_path / "store.db")
    collector = Collector(store, SourceRoots(projects, [codex.parent], [], tmp_path))
    first = collector.sync()
    assert (first.files_seen, first.files_read, first.steps_written, first.errors) == (3, 3, 2, 0)
    assert collector.sync().files_read == 0
    with main.open("a") as f:
        f.write(line(assistant("c")))
    assert (s := collector.sync()).files_read == 1 and s.steps_written == 1
    with codex.open("a") as f:
        f.write(line({"type": "token_usage_record", "timestamp": "2026-11-03T12:00:00Z", "payload": {"response_id": "r", "usage": {"input_tokens": 5}}}))
    assert collector.sync().steps_written == 1
    rows = store.steps_between("2026", "2027")
    assert next(row for row in rows if row["event_id"] == "r")["model"] == "gpt-test"
    main.write_text(line(assistant("a")))
    assert collector.sync().files_read == 1
    assert len(store.steps_between("2026", "2027")) == 4
    assert store.get_file_session_key(codex) == "codex:native"
    store.close()


def test_antigravity_wal_and_retry(tmp_path):
    agy = tmp_path / "agy"
    agy.mkdir()
    bad = agy / "bad.db"
    good = agy / "good.db"
    bad.write_bytes(b"db")
    good.write_bytes(b"db")
    calls = []
    def reader(native_id, t3_dir):
        calls.append(native_id)
        if native_id == "bad" and calls.count("bad") == 1:
            raise ValueError("corrupt")
        return ConversationTelemetry(native_id=native_id, steps=[ModelStep(step_index=1, started_at="2026-11-03T00:00:00Z")])
    store = TelemetryStore(tmp_path / "store.db")
    collector = Collector(store, SourceRoots(tmp_path / "none", [], [agy], tmp_path), reader=reader)
    stats = collector.sync()
    assert (stats.files_seen, stats.files_read, stats.steps_written, stats.errors) == (2, 1, 1, 1)
    assert store.get_file(bad) is None
    assert collector.sync().files_read == 1
    assert collector.sync().files_read == 0
    Path(f"{good}-wal").write_bytes(b"wal")
    assert collector.sync().files_read == 1
    assert len(store.steps_between("2026", "2027")) == 2
    store.close()


def test_default_roots_respect_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    agy = tmp_path / "t3/providers/antigravity/instance/antigravity-acp/conversations"
    agy.mkdir(parents=True)
    roots = default_roots(tmp_path / "t3")
    assert roots.claude_projects == tmp_path / "claude/projects"
    assert roots.codex_dirs == [tmp_path / "codex/sessions", tmp_path / "codex/archived_sessions"]
    assert agy in roots.antigravity_dirs


def test_claude_turns_resuming_and_sync_time(tmp_path):
    projects = tmp_path / "projects"
    session_file = projects / "proj" / "session.jsonl"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text(
        line({"type": "user", "timestamp": "2026-11-03T12:00:00Z", "promptId": "turn-1", "message": {"content": "First"}})
        + line({"type": "assistant", "timestamp": "2026-11-03T12:00:01Z", "message": {
            "id": "m1", "usage": {"input_tokens": 1},
            "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}],
        }})
    )
    store = TelemetryStore(tmp_path / "store.db")
    collector = Collector(store, SourceRoots(projects, [], [], tmp_path))

    assert store.get_meta("last_sync_at") is None
    stats1 = collector.sync()
    first_sync_time = store.get_meta("last_sync_at")
    assert first_sync_time is not None
    assert stats1.steps_written == 1
    assert len(store.turns_for(["claude:session"])) == 1
    items = store.items_for(["claude:session"])
    assert len(items) == 1
    assert (items[0]["item_id"], items[0]["kind"], items[0]["text"]) == ("t1", "run", "ls")

    # Append second half to Claude file without starting a new turn
    with session_file.open("a") as f:
        f.write(
            line({"type": "user", "timestamp": "2026-11-03T12:00:02Z", "promptId": "turn-1",
                  "message": {"content": [{"type": "tool_result", "tool_use_id": "t1"}]}})
            + line({"type": "assistant", "timestamp": "2026-11-03T12:00:03Z", "message": {
                "id": "m2", "usage": {"input_tokens": 2},
                "content": [{"type": "text", "text": "Done"}],
            }})
        )

    stats2 = collector.sync()
    assert stats2.steps_written == 1
    steps = store.steps_for(["claude:session"])
    assert len(steps) == 2
    assert [s["event_id"] for s in steps] == ["m1", "m2"]
    # All steps of the second half end on the turn started in the first half
    assert [s["turn_id"] for s in steps] == ["turn-1", "turn-1"]

    items_after = store.items_for(["claude:session"])
    assert len(items_after) == 1
    assert items_after[0]["status"] == "completed"

    second_sync_time = store.get_meta("last_sync_at")
    assert second_sync_time is not None
    assert second_sync_time >= first_sync_time

    # Verify last_sync_at is updated even when a file errors
    bad_dir = projects / "proj" / "dir.jsonl"
    bad_dir.mkdir()
    stats3 = collector.sync()
    assert stats3.errors >= 1
    assert store.get_meta("last_sync_at") is not None
    store.close()



def test_antigravity_origin_and_cli_names(tmp_path):
    import sqlite3

    t3_convs = tmp_path / "t3" / "providers" / "antigravity" / "inst" / "antigravity-acp" / "conversations"
    cli_dir = tmp_path / "agy-cli"
    cli_convs = cli_dir / "conversations"
    for folder, name in ((t3_convs, "from-t3"), (cli_convs, "titled"), (cli_convs, "folder-only"), (cli_convs, "bare")):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.db").write_bytes(b"db")
    index = sqlite3.connect(cli_dir / "conversation_summaries.db")
    index.execute("CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT, workspace_uris TEXT)")
    index.executemany("INSERT INTO conversation_summaries VALUES (?, ?, ?)", [
        ("titled", "Refactor the parser", '["file:///work/app"]'),
        ("folder-only", "", '["file:///work/my%20tool"]'),
        ("bare", "", "[]"),
    ])
    index.commit()
    index.close()

    def reader(native_id, t3_dir):
        return ConversationTelemetry(native_id=native_id, steps=[ModelStep(step_index=1, started_at="2026-11-03T00:00:00Z")])

    store = TelemetryStore(tmp_path / "store.db")
    collector = Collector(store, SourceRoots(tmp_path / "none", [], [t3_convs, cli_convs], tmp_path / "t3"), reader=reader)
    assert collector.agy_cli_dir == cli_dir
    collector.sync()
    sessions = store.sessions_by_key()
    assert sessions["antigravity:from-t3"].origin_hint == "t3"
    assert {k: sessions[k].origin_hint for k in ("antigravity:titled", "antigravity:folder-only", "antigravity:bare")} == {
        "antigravity:titled": "cli", "antigravity:folder-only": "cli", "antigravity:bare": "cli"}
    assert (sessions["antigravity:titled"].title, sessions["antigravity:titled"].cwd) == ("Refactor the parser", "/work/app")
    assert (sessions["antigravity:folder-only"].title, sessions["antigravity:folder-only"].cwd) == (None, "/work/my tool")
    assert (sessions["antigravity:bare"].title, sessions["antigravity:bare"].cwd) == (None, None)

    with sqlite3.connect(cli_dir / "conversation_summaries.db") as index:
        index.execute("UPDATE conversation_summaries SET title=? WHERE conversation_id=?",
                      ("Late title", "bare"))
    stats = collector.sync()
    assert stats.files_read == 0
    assert stats.wrote_data
    assert store.sessions_by_key()["antigravity:bare"].title == "Late title"
    assert not collector.sync().wrote_data
    store.close()



def test_antigravity_app_folder_is_read_with_titles(tmp_path, monkeypatch):
    import sqlite3

    cli_dir, app_dir = tmp_path / "agy-cli", tmp_path / "agy-app"
    monkeypatch.setenv("ANTIGRAVITY_CLI_DIR", str(cli_dir))
    monkeypatch.setenv("ANTIGRAVITY_APP_DIRS", str(app_dir))
    for folder, name in ((cli_dir, "cli-chat"), (app_dir, "app-chat")):
        (folder / "conversations").mkdir(parents=True)
        (folder / "conversations" / f"{name}.db").write_bytes(b"db")
        index = sqlite3.connect(folder / "conversation_summaries.db")
        index.execute("CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT, workspace_uris TEXT)")
        index.execute("INSERT INTO conversation_summaries VALUES (?, ?, '[]')", (name, f"{name} title"))
        index.commit()
        index.close()

    def reader(native_id, t3_dir):
        return ConversationTelemetry(native_id=native_id, steps=[ModelStep(step_index=1, started_at="2026-11-03T00:00:00Z")])

    store = TelemetryStore(tmp_path / "store.db")
    collector = Collector(store, default_roots(tmp_path / "t3"), reader=reader)
    assert collector.agy_cli_dir == cli_dir
    collector.sync()
    sessions = store.sessions_by_key()
    assert sessions["antigravity:app-chat"].title == "app-chat title"
    assert sessions["antigravity:cli-chat"].title == "cli-chat title"
    assert sessions["antigravity:cli-chat"].origin_hint == "cli"
    assert sessions["antigravity:app-chat"].origin_hint == "unknown"
    store.close()


def test_sync_discovers_antigravity_cli_directory_created_after_start(tmp_path, monkeypatch):
    cli_dir = tmp_path / "agy-cli"
    monkeypatch.setenv("ANTIGRAVITY_CLI_DIR", str(cli_dir))

    def reader(native_id, _t3_dir):
        return ConversationTelemetry(
            native_id=native_id,
            steps=[ModelStep(step_index=1, started_at="2026-11-03T00:00:00Z", input_tokens=25)],
        )

    with closing(TelemetryStore(tmp_path / "store.db")) as store:
        collector = Collector(store, default_roots(tmp_path / "t3"), reader=reader)
        assert collector.sync().files_seen == 0

        conversations = cli_dir / "conversations"
        conversations.mkdir(parents=True)
        (conversations / "new-chat.db").touch()

        stats = collector.sync()
        assert (stats.files_seen, stats.steps_written, stats.errors) == (1, 1, 0)
        session_key = "antigravity:new-chat"
        assert store.sessions_by_key()[session_key].origin_hint == "cli"
        assert [row["input_tokens"] for row in store.steps_for([session_key])] == [25]
        assert collector.sync().files_read == 0


def test_collector_notices_t3_antigravity_directory_created_after_start(tmp_path):
    import sqlite3
    from t3_telemetry.protobuf import encode_field, encode_varint

    t3_dir = tmp_path / "t3"
    with closing(TelemetryStore(tmp_path / "store.sqlite")) as store:
        collector = Collector(store, default_roots(t3_dir))
        assert collector.sync().files_seen == 0
        folder = t3_dir / "providers/antigravity/new/antigravity-acp/conversations"
        folder.mkdir(parents=True)
        metadata = (
            encode_field(1, 2, encode_varint(1 << 3) + encode_varint(1_800_000_000))
            + encode_field(9, 2, encode_varint(2 << 3) + encode_varint(25))
        )
        with closing(sqlite3.connect(folder / "chat.db")) as db:
            db.execute("CREATE TABLE steps (idx, step_type, status, metadata)")
            db.execute("INSERT INTO steps VALUES (1, 15, 3, ?)", (metadata,))
            db.commit()

        while_running = collector.sync()
        after_restart = Collector(store, default_roots(t3_dir)).sync()
        assert (while_running.steps_written, after_restart.steps_written) == (1, 0)
        assert store.sessions_by_key()["antigravity:chat"].origin_hint == "t3"


def test_collector_rereads_replacement_codex_rollout(tmp_path):
    def save(path, events):
        rows = [{"type": "session_meta", "payload": {"id": "demo"}}]
        for event, timestamp in events:
            rows.append({
                "type": "token_usage_record", "timestamp": timestamp,
                "payload": {"response_id": event, "usage": {"input_tokens": 25}},
            })
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    path = tmp_path / "rollout-demo.jsonl"
    recorded = ("recorded", "2026-12-10T12:00:00Z")
    save(path, [recorded])
    old_size = path.stat().st_size
    with closing(TelemetryStore(tmp_path / "store.sqlite")) as store:
        collector = Collector(store, SourceRoots(tmp_path / "claude", [tmp_path], [], tmp_path / "t3"))
        assert collector.sync().steps_written == 1
        restored = ("restored-from-backup", "2026-12-10T11:00:00Z")
        later = ("later", "2026-12-10T13:00:00Z")
        replacement = tmp_path / "new.jsonl"
        save(replacement, [restored, recorded, later])
        assert replacement.stat().st_size > old_size
        replacement.replace(path)
        collector.sync()
        assert {row["event_id"] for row in store.steps_for(["codex:demo"])} == {
            "restored-from-backup", "recorded", "later",
        }


def test_untitled_sessions_are_named_by_first_prompt(tmp_path):
    from datetime import datetime, timezone
    from t3_telemetry.store import SessionRecord, StepRecord, TurnRecord
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_sessions([SessionRecord("codex:a", "codex", "a", origin_hint="cli")])
    store.upsert_steps([StepRecord("codex:a", "e", "2026-11-03T00:00:00Z", input_tokens=1)])
    store.upsert_turns([
        TurnRecord("codex:a", "t2", started_at="2026-11-03T00:05:00Z", prompt="second"),
        TurnRecord("codex:a", "t1", started_at="2026-11-03T00:00:00Z", prompt="  Fix the\n  flaky test " + "x" * 100),
    ])
    report = build_store_usage_report(store, datetime(2026, 11, 3, 12, tzinfo=timezone.utc))
    title = report.external[0].title
    assert title.startswith("Fix the flaky test xxx") and title.endswith("…") and len(title) == 80
    assert report.all_time["session:codex:a"].title == title
    store.close()


def test_sync_records_provider_quota_history(tmp_path):
    log = tmp_path / "logs/provider/events.claude.log"
    log.parent.mkdir(parents=True)
    record = {
        "provider": "claudeAgent",
        "event": {"payload": {"type": "rate_limit_event", "rate_limit_info": {
            "rateLimitType": "five_hour", "utilization": 0.43, "resetsAt": "2026-11-18T15:00:00Z",
        }}},
    }
    log.write_text(f"[2026-11-18T12:00:00Z] NTIVE: {line(record)}")
    store = TelemetryStore(tmp_path / "store.db")
    collector = Collector(store, SourceRoots(tmp_path / "projects", [], [], tmp_path))
    assert collector.sync().errors == 0
    assert collector.sync().errors == 0
    rows = store.quota_readings()
    assert [(r["instance_id"], r["source"], r["win"], r["used"]) for r in rows] == [
        ("claudeAgent", "t3_log", "5h", 0.43),
    ]
    store.close()


def test_sync_resumes_claude_and_codex_reasoning_context(tmp_path):
    projects = tmp_path / "projects"
    claude = projects / "project" / "session.jsonl"
    codex = tmp_path / "codex" / "rollout-example.jsonl"
    for path in (claude, codex):
        path.parent.mkdir(parents=True)
    claude.write_text(
        line({"type": "api-request", "params": {"output_config": {"effort": "high"}}})
        + line(assistant("claude-first"))
    )
    codex.write_text(
        line({"type": "session_meta", "payload": {"id": "native"}})
        + line({"type": "turn_context", "payload": {"model": "gpt-test", "effort": "medium"}})
    )

    store_path = tmp_path / "store.db"
    roots = SourceRoots(projects, [codex.parent], [], tmp_path)
    store = TelemetryStore(store_path)
    first = Collector(store, roots).sync()
    assert (first.files_read, first.steps_written, first.errors) == (2, 1, 0)
    store.close()

    with claude.open("a") as stream:
        stream.write(line(assistant("claude-appended")))
    with codex.open("a") as stream:
        stream.write(line({
            "type": "token_usage_record",
            "timestamp": "2026-11-03T12:00:00Z",
            "payload": {"response_id": "codex-appended", "usage": {"input_tokens": 5}},
        }))

    store = TelemetryStore(store_path)
    resumed = Collector(store, roots).sync()
    assert (resumed.files_read, resumed.steps_written, resumed.errors) == (2, 2, 0)
    assert {row["event_id"]: row["reasoning_level"] for row in store.all_steps()} == {
        "claude-first": "high", "claude-appended": "high", "codex-appended": "medium",
    }
    store.close()


def test_codex_split_transcript_fast_then_standard_and_interrupted_replay(tmp_path):
    codex_dir = tmp_path / "codex"
    codex_dir.mkdir(parents=True)
    rollout = codex_dir / "rollout-split.jsonl"

    lines = [
        line({"type": "session_meta", "payload": {"id": "sess-1"}}),
        line({"type": "turn_context", "payload": {"model": "gpt-5.4"}}),
        line({"type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {"service_tier": "priority"}}}),
        line({"type": "token_usage_record", "timestamp": "2026-11-03T12:00:01Z",
              "payload": {"response_id": "r1", "turn_id": "t1", "usage": {"input_tokens": 100, "output_tokens": 10}}}),
        line({"type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {"service_tier": "default"}}}),
        line({"type": "token_usage_record", "timestamp": "2026-11-03T12:00:02Z",
              "payload": {"response_id": "r2", "turn_id": "t2", "usage": {"input_tokens": 200, "output_tokens": 20}}}),
    ]

    # Fresh full import
    rollout.write_text("".join(lines))
    full_store = TelemetryStore(tmp_path / "full.db")
    roots = SourceRoots(tmp_path / "claude", [codex_dir], [], tmp_path)
    Collector(full_store, roots).sync()
    full_rows = [
        (r["event_id"], r["model"], r["input_tokens"], r["output_tokens"], r["turn_id"], r["speed"])
        for r in full_store.all_steps()
    ]
    full_store.close()

    # Split import with interrupted partial line and store restarts between chunks
    split_path = tmp_path / "split.db"
    rollout.write_text("".join(lines[:3]) + lines[3][:20])
    s = TelemetryStore(split_path)
    Collector(s, roots).sync()
    s.close()

    rollout.write_text("".join(lines[:5]))
    s = TelemetryStore(split_path)
    Collector(s, roots).sync()
    s.close()

    rollout.write_text("".join(lines))
    s = TelemetryStore(split_path)
    Collector(s, roots).sync()
    split_rows = [
        (r["event_id"], r["model"], r["input_tokens"], r["output_tokens"], r["turn_id"], r["speed"])
        for r in s.all_steps()
    ]
    assert s.sessions_by_key()["codex:sess-1"].speed == "standard"
    s.close()

    assert split_rows == full_rows == [
        ("r1", "gpt-5.4", 100, 10, "t1", "fast"),
        ("r2", "gpt-5.4", 200, 20, "t2", "standard"),
    ]


def test_v7_migration_rereads_local_files_and_preserves_historical_session_without_source_file(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord

    projects = tmp_path / "projects"
    claude_file = projects / "proj" / "live.jsonl"
    claude_file.parent.mkdir(parents=True)
    claude_file.write_text(line({
        "type": "assistant", "timestamp": "2026-11-03T12:00:00Z",
        "message": {
            "id": "m1", "model": "claude-opus-4-6",
            "usage": {
                "input_tokens": 10, "cache_creation_input_tokens": 500, "output_tokens": 5,
                "speed": "fast", "cache_creation": {"ephemeral_1h_input_tokens": 400},
            },
        },
    }))

    store_path = tmp_path / "store.db"
    roots = SourceRoots(projects, [], [], tmp_path)
    store = TelemetryStore(store_path)
    Collector(store, roots).sync()
    # Add a historical session whose source file no longer exists on disk, then downgrade to v7.
    store.upsert_sessions([SessionRecord("claude:gone", "claude", "gone", model="claude-opus-4-6")])
    store.upsert_steps([StepRecord("claude:gone", "old1", "2026-10-01T00:00:00Z", model="claude-opus-4-6", input_tokens=99)])
    with store.conn:
        store.conn.execute("DROP TRIGGER sync_changes_sessions_au")
        store.conn.execute("DROP TRIGGER sync_changes_steps_au")
        store.conn.execute("ALTER TABLE sessions DROP COLUMN speed")
        store.conn.execute("ALTER TABLE steps DROP COLUMN speed")
        store.conn.execute("ALTER TABLE steps DROP COLUMN cache_write_1h")
        store.conn.execute("UPDATE meta SET value='7' WHERE key='schema_version'")
    store.close()

    store = TelemetryStore(store_path)
    first = Collector(store, roots).sync()
    assert first.files_read == 1
    second = Collector(store, roots).sync()
    assert second.files_read == 0
    by_id = {row["event_id"]: row for row in store.all_steps()}
    assert (by_id["m1"]["speed"], by_id["m1"]["cache_write_1h"]) == ("fast", 400)
    assert (by_id["old1"]["input_tokens"], by_id["old1"]["speed"], by_id["old1"]["cache_write_1h"]) == (99, None, 0)
    store.close()


def test_codex_interrupted_sync_after_tier_change_preserves_cursor_and_prior_tier(tmp_path, monkeypatch):
    import sqlite3

    codex_dir = tmp_path / "codex"
    codex_dir.mkdir(parents=True)
    rollout = codex_dir / "rollout-atomic.jsonl"

    chunk1 = [
        line({"type": "session_meta", "payload": {"id": "sess-atomic"}}),
        line({"type": "turn_context", "payload": {"model": "gpt-5.4"}}),
        line({"type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {"service_tier": "priority"}}}),
        line({"type": "token_usage_record", "timestamp": "2026-11-03T12:00:01Z",
              "payload": {"response_id": "r1", "turn_id": "t1", "usage": {"input_tokens": 100, "output_tokens": 10}}}),
    ]
    chunk2 = [
        # Intervening usage row before the tier change — must remain fast when resumed from chunk1's offset.
        line({"type": "token_usage_record", "timestamp": "2026-11-03T12:00:02Z",
              "payload": {"response_id": "r2", "turn_id": "t1", "usage": {"input_tokens": 150, "output_tokens": 15}}}),
        line({"type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {"service_tier": "default"}}}),
        line({"type": "token_usage_record", "timestamp": "2026-11-03T12:00:03Z",
              "payload": {"response_id": "r3", "turn_id": "t2", "usage": {"input_tokens": 200, "output_tokens": 20}}}),
    ]

    store_path = tmp_path / "atomic.db"
    roots = SourceRoots(tmp_path / "claude", [codex_dir], [], tmp_path)

    # First sync commits chunk1 with nonzero cursor and saved tier = "fast".
    rollout.write_text("".join(chunk1))
    store = TelemetryStore(store_path)
    assert Collector(store, roots).sync().errors == 0
    old_cursor = store.get_file(rollout)
    assert old_cursor is not None and old_cursor[2] > 0
    assert store.sessions_by_key()["codex:sess-atomic"].speed == "fast"

    # Append chunk2 and fail immediately after _upsert_sessions inside commit_file_batch.
    rollout.write_text("".join(chunk1 + chunk2))
    real_upsert_steps = store._upsert_steps

    def fail_once(records):
        raise sqlite3.OperationalError("simulated interruption after session upsert")

    monkeypatch.setattr(store, "_upsert_steps", fail_once)
    failed = Collector(store, roots).sync()
    assert failed.errors == 1
    assert store.get_file(rollout) == old_cursor
    assert store.sessions_by_key()["codex:sess-atomic"].speed == "fast"
    assert [r["event_id"] for r in store.all_steps()] == ["r1"]
    store.close()

    # Reopen and resume from old nonzero cursor: r2 must still get "fast", r3 gets "standard".
    store = TelemetryStore(store_path)
    resumed = Collector(store, roots).sync()
    assert resumed.errors == 0
    assert [(r["event_id"], r["speed"]) for r in store.all_steps()] == [
        ("r1", "fast"),
        ("r2", "fast"),
        ("r3", "standard"),
    ]
    assert store.sessions_by_key()["codex:sess-atomic"].speed == "standard"
    store.close()


def test_sync_avoids_noop_writes(tmp_path):
    from t3_telemetry.db_t3 import T3StateSnapshot, sqlite_file_stamp
    projects = tmp_path / "projects"
    session = projects / "project" / "session.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(line(assistant("a")))
    db = tmp_path / "store.db"
    store = TelemetryStore(db)
    collector = Collector(store, SourceRoots(projects, [], [], tmp_path))
    snapshot = T3StateSnapshot()
    assert collector.sync(snapshot).wrote_data
    stamp = sqlite_file_stamp(db)
    assert not collector.sync(snapshot).wrote_data
    assert sqlite_file_stamp(db) == stamp
    new_snapshot = T3StateSnapshot()
    assert collector.sync(new_snapshot).wrote_data
    session.write_text(line(assistant("a")) + line(assistant("b")))
    assert collector.sync(new_snapshot).wrote_data
    store.close()


def test_sync_backfills_new_steps_with_same_snapshot(tmp_path):
    from t3_telemetry.db_t3 import T3StateSnapshot
    from t3_telemetry.models import AppThreadRecord, ProviderThreadRecord

    projects = tmp_path / "projects"
    session = projects / "project" / "session.jsonl"
    session.parent.mkdir(parents=True)
    snapshot = T3StateSnapshot()
    snapshot.threads["app"] = AppThreadRecord(
        thread_id="app", project_id="project", title="App thread",
        default_provider="claudeAgent", provider_instance_id="claudeAgent",
        model=None, thinking_level="high", active_provider_thread_id="provider",
        parent_thread_id=None, root_thread_id="app", relationship_to_parent=None,
        created_at=None, updated_at=None,
    )
    snapshot.provider_threads["provider"] = ProviderThreadRecord(
        provider_thread_id="provider", thread_id="app", driver="claudeAgent",
        provider_instance_id="claudeAgent", native_id="session", status="idle",
    )

    store = TelemetryStore(tmp_path / "store.db")
    try:
        collector = Collector(store, SourceRoots(projects, [], [], tmp_path))
        collector.sync(snapshot)
        session.write_text(line(assistant("late")))
        assert collector.sync(snapshot).files_read == 1
        assert store.steps_for(["claude:session"])[0]["reasoning_level"] == "high"
        assert not collector.sync(snapshot).wrote_data
    finally:
        store.close()
