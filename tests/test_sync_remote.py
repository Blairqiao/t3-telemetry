"""Tests for multi-host delta export, atomic ingest, and SSH push transport."""

from datetime import datetime, timedelta, timezone
import json
import subprocess

import pytest

from t3_telemetry.quota_log import QuotaReading
from t3_telemetry.store import ItemRecord, SessionRecord, StepRecord, TelemetryStore, TurnRecord
from t3_telemetry.sync_remote import (
    BUNDLE_VERSION,
    LAST_INGEST_PREFIX,
    PUSH_CURSOR_PREFIX,
    IngestStats,
    bundle_is_empty,
    decode_bundle,
    encode_bundle,
    export_bundle,
    ingest_bundle,
    push_to_remote,
)


def _pipe_runner(hub: TelemetryStore, calls: list[list[str]], *, now: datetime | None = None):
    def _run(cmd, *, input=None, capture_output=True, check=False):
        calls.append(list(cmd))
        payload = decode_bundle(input)
        stats = ingest_bundle(hub, payload, now=now)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(stats.to_dict()).encode("utf-8"),
            stderr=b"",
        )

    return _run


def test_encode_decode_gzip_and_plain_json_and_validation():
    payload = {"version": BUNDLE_VERSION, "source_host": "macbook", "sessions": []}
    compressed = encode_bundle(payload, compress=True)
    plain = encode_bundle(payload, compress=False)
    assert compressed[:2] == b"\x1f\x8b"
    assert decode_bundle(compressed) == payload
    assert decode_bundle(plain) == payload

    with pytest.raises(ValueError):
        decode_bundle(b"")
    with pytest.raises(ValueError):
        decode_bundle(b"\x1f\x8bnot-really-gzip")
    with pytest.raises(ValueError):
        decode_bundle(b"{bad json")
    with pytest.raises(ValueError):
        decode_bundle(json.dumps({"version": 999, "source_host": "macbook"}).encode("utf-8"))
    with pytest.raises(ValueError):
        decode_bundle(json.dumps({"version": BUNDLE_VERSION, "source_host": "  "}).encode("utf-8"))


def test_full_push_incremental_delta_idle_skip_and_sql_verification(tmp_path):
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")
    hub = TelemetryStore(tmp_path / "hub.sqlite")

    t0 = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
    spoke.upsert_sessions([
        SessionRecord(
            "claude:s1", "claude", "s1", title="MacBook Chat", cwd="/work/app",
            model="claude-opus-4-6", origin_hint="t3",
            first_ts="2026-11-20T09:00:00.000000Z", last_ts="2026-11-20T09:30:00.000000Z",
            reasoning_level="high", host=None,  # NULL host should be stamped as source_host
        ),
        # Another host's row already in spoke must never be exported.
        SessionRecord(
            "claude:other-host", "claude", "other", title="Other Host",
            last_ts="2026-11-20T09:59:00.000000Z", host="mac-mini",
        ),
    ])
    spoke.upsert_steps([
        StepRecord(
            "claude:s1", "ev1", "2026-11-20T09:10:00.000000Z", model="claude-opus-4-6",
            input_tokens=100, output_tokens=40, tool_names=["Read"], turn_id="turn-1",
        ),
        StepRecord(
            "claude:other-host", "ev-other", "2026-11-20T09:59:00.000000Z", input_tokens=999,
        ),
    ])
    spoke.upsert_turns([
        TurnRecord(
            "claude:s1", "turn-1", started_at="2026-11-20T09:10:00.000000Z",
            completed_at="2026-11-20T09:11:00.000000Z", prompt="Hello", reply="World", status="completed",
        ),
    ])
    spoke.upsert_items([
        ItemRecord(
            "claude:s1", "item-1", "turn-1", 1, "read", text="file.py", status="completed",
            started_at="2026-11-20T09:10:05.000000Z", completed_at="2026-11-20T09:10:06.000000Z",
            tool_name="Read", fields={"path": "file.py"},
        ),
    ])
    spoke.replace_t3_graph(
        [
            {"thread_id": "th-root", "title": "Root", "root_thread_id": "th-root",
             "created_at": "2026-11-20T08:00:00.000000Z", "updated_at": "2026-11-20T08:05:00.000000Z", "host": "macbook"},
            {"thread_id": "th-child", "title": "Child", "parent_thread_id": "th-root", "root_thread_id": "th-root",
             "created_at": "2026-11-20T09:00:00.000000Z", "updated_at": "2026-11-20T09:30:00.000000Z", "host": None},
            {"thread_id": "th-foreign", "title": "Foreign", "host": "mac-mini",
             "created_at": "2026-11-20T09:59:00.000000Z", "updated_at": "2026-11-20T09:59:00.000000Z"},
        ],
        [
            {"session_key": "claude:s1", "thread_id": "th-child", "provider_thread_id": "pt-1"},
        ],
    )
    spoke.insert_quota_readings([
        QuotaReading(
            "claude_main", "all", "5h", 0.25,
            datetime(2026, 11, 20, 14, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 11, 20, 9, 30, 0, tzinfo=timezone.utc),
            "t3_log",
        ),
    ], min_gap_seconds=0)

    calls: list[list[str]] = []
    res1 = push_to_remote(
        spoke, "mac-mini", source_host="macbook", remote_cmd="/opt/t3-top --ingest",
        runner=_pipe_runner(hub, calls, now=t0), now=t0,
    )
    assert not res1.skipped
    assert res1.stats is not None
    assert res1.stats == IngestStats(
        source_host="macbook", sessions=1, steps=1, turns=1, items=1, threads=2, bindings=1, quota_readings=1,
    )
    assert calls == [["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", "mac-mini", "/opt/t3-top --ingest"]]

    # Direct SQL verification on hub
    sess_row = hub.conn.execute("SELECT session_key, title, host FROM sessions").fetchall()
    assert [tuple(r) for r in sess_row] == [("claude:s1", "MacBook Chat", "macbook")]
    step_row = hub.conn.execute("SELECT event_id, input_tokens, tool_names FROM steps").fetchone()
    assert (step_row["event_id"], step_row["input_tokens"], json.loads(step_row["tool_names"])) == ("ev1", 100, ["Read"])
    turn_row = hub.conn.execute("SELECT turn_id, prompt, reply, status FROM turns").fetchone()
    assert tuple(turn_row) == ("turn-1", "Hello", "World", "completed")
    item_row = hub.conn.execute("SELECT item_id, status, fields_json FROM turn_items").fetchone()
    assert (item_row["item_id"], item_row["status"], json.loads(item_row["fields_json"])) == ("item-1", "completed", {"path": "file.py"})
    thread_rows = {
        r["thread_id"]: (r["parent_thread_id"], r["host"])
        for r in hub.conn.execute("SELECT thread_id, parent_thread_id, host FROM t3_threads").fetchall()
    }
    assert thread_rows == {"th-root": (None, "macbook"), "th-child": ("th-root", "macbook")}
    assert hub.bindings() == {"claude:s1": "th-child"}
    assert hub.conn.execute("SELECT COUNT(*) FROM quota_readings").fetchone()[0] == 1
    assert hub.get_meta(f"{LAST_INGEST_PREFIX}macbook") == "2026-11-20T10:00:00.000000Z"
    assert spoke.get_meta(f"{PUSH_CURSOR_PREFIX}mac-mini") is not None

    # Re-running with no new activity skips cleanly and never invokes runner.
    t1 = t0 + timedelta(minutes=5)
    res_idle = push_to_remote(
        spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t1), now=t1,
    )
    assert res_idle.skipped is True
    assert res_idle.stats is None
    assert len(calls) == 1

    # Incremental update: new step + updated tool_names on existing step + new quota reading + child thread update
    spoke.upsert_steps([
        StepRecord(
            "claude:s1", "ev1", "2026-11-20T10:04:00.000000Z", model="claude-opus-4-6",
            input_tokens=100, output_tokens=40, tool_names=["Edit"], turn_id="turn-1",
        ),
        StepRecord(
            "claude:s1", "ev2", "2026-11-20T10:05:00.000000Z", model="claude-opus-4-6",
            input_tokens=50, output_tokens=20, tool_names=["Bash"], turn_id="turn-1",
        ),
    ])
    spoke.insert_quota_readings([
        QuotaReading(
            "claude_main", "all", "5h", 0.30,
            datetime(2026, 11, 20, 14, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 11, 20, 10, 5, 0, tzinfo=timezone.utc),
            "t3_log",
        ),
    ], min_gap_seconds=0)

    t2 = t1 + timedelta(minutes=1)
    res2 = push_to_remote(
        spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t2), now=t2,
    )
    assert not res2.skipped
    assert res2.stats is not None
    assert res2.stats.steps == 2
    assert res2.stats.quota_readings == 1
    # Ancestor th-root must be pulled along with th-child even though th-root wasn't recently updated.
    assert res2.stats.threads == 2
    ev1_tools = json.loads(
        hub.conn.execute("SELECT tool_names FROM steps WHERE event_id='ev1'").fetchone()[0]
    )
    assert ev1_tools == ["Read", "Edit"]
    assert push_to_remote(
        spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls),
        now=t2 + timedelta(seconds=1),
    ).skipped
    assert len(calls) == 2

    # Same rows and timestamps, but a late update within the overlap must ship.
    spoke.upsert_steps([
        StepRecord(
            "claude:s1", "ev2", "2026-11-20T10:05:00.000000Z", model="claude-opus-4-6",
            input_tokens=50, output_tokens=20, tool_names=["Read"], turn_id="turn-1",
        ),
    ])
    assert not push_to_remote(
        spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls),
        now=t2 + timedelta(seconds=2),
    ).skipped
    assert len(calls) == 3
    assert json.loads(hub.conn.execute(
        "SELECT tool_names FROM steps WHERE event_id='ev2'",
    ).fetchone()[0]) == ["Bash", "Read"]
    assert hub.conn.execute("SELECT COUNT(*) FROM steps").fetchone()[0] == 2
    assert hub.conn.execute("SELECT COUNT(*) FROM quota_readings").fetchone()[0] == 2

    spoke.close()
    hub.close()


def test_idempotent_double_ingest_and_monotonic_item_status(tmp_path):
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")
    hub = TelemetryStore(tmp_path / "hub.sqlite")
    spoke.upsert_sessions([SessionRecord("codex:1", "codex", "1", host="macbook")])
    spoke.upsert_items([
        ItemRecord("codex:1", "i1", "t1", 1, "run", text="echo hi", status="completed"),
    ])
    spoke.insert_quota_readings([
        QuotaReading(
            "codex", "all", "5h", 0.10,
            datetime(2026, 11, 20, 15, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc),
            "codex_rollout",
        ),
    ], min_gap_seconds=0)

    payload, _ = export_bundle(spoke, "macbook", full=True)
    first = ingest_bundle(hub, payload)
    second = ingest_bundle(hub, payload)
    assert first.quota_readings == 1
    assert second.quota_readings == 0  # INSERT OR IGNORE deduplicates

    # Downgrade attempt from running must NOT overwrite completed status on hub.
    downgrade = dict(payload)
    downgrade["turn_items"] = [{
        "session_key": "codex:1", "item_id": "i1", "turn_id": "t1", "seq": 1,
        "kind": "run", "text": "", "truncated": False, "status": "running",
        "fields": {}, "truncated_fields": [],
    }]
    ingest_bundle(hub, downgrade)
    status = hub.conn.execute("SELECT status FROM turn_items WHERE item_id='i1'").fetchone()[0]
    assert status == "completed"

    spoke.close()
    hub.close()


def test_failed_ssh_preserves_cursor_for_retry(tmp_path):
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")
    hub = TelemetryStore(tmp_path / "hub.sqlite")
    spoke.upsert_sessions([SessionRecord("claude:retry", "claude", "retry", host="macbook", last_ts="2026-11-20T09:00:00Z")])

    def failing_runner(cmd, *, input=None, capture_output=True, check=False):
        return subprocess.CompletedProcess(cmd, 255, stdout=b"", stderr=b"ssh: connect to host mac-mini timed out")

    with pytest.raises(RuntimeError, match="timed out"):
        push_to_remote(spoke, "mac-mini", source_host="macbook", runner=failing_runner)

    # Cursor must NOT have been saved on failure.
    assert spoke.get_meta(f"{PUSH_CURSOR_PREFIX}mac-mini") is None

    for stdout in (b"[]", b'{"source_host": "somewhere-else"}'):
        def invalid_ack(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout)

        with pytest.raises(RuntimeError, match="Invalid ingest response"):
            push_to_remote(spoke, "mac-mini", source_host="macbook", runner=invalid_ack)
        assert spoke.get_meta(f"{PUSH_CURSOR_PREFIX}mac-mini") is None

    # Subsequent retry succeeds and advances cursor.
    calls: list[list[str]] = []
    result = push_to_remote(spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls))
    assert not result.skipped
    assert result.stats is not None and result.stats.sessions == 1
    assert spoke.get_meta(f"{PUSH_CURSOR_PREFIX}mac-mini") is not None

    spoke.close()
    hub.close()


def test_multi_host_merge_preserves_both_hosts(tmp_path):
    hub = TelemetryStore(tmp_path / "hub.sqlite")
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")

    hub.upsert_sessions([SessionRecord("claude:mini-1", "claude", "mini-1", title="Mini Local", host="mac-mini")])
    hub.replace_t3_graph(
        [{"thread_id": "th-mini", "title": "Mini Thread", "host": "mac-mini"}],
        [{"session_key": "claude:mini-1", "thread_id": "th-mini"}],
    )

    spoke.upsert_sessions([SessionRecord("claude:mb-1", "claude", "mb-1", title="MB Local", host="macbook")])
    spoke.replace_t3_graph(
        [{"thread_id": "th-mb", "title": "MB Thread", "host": "macbook"}],
        [{"session_key": "claude:mb-1", "thread_id": "th-mb"}],
    )

    calls: list[list[str]] = []
    push_to_remote(spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls))

    sessions = hub.sessions_by_key()
    assert set(sessions) == {"claude:mini-1", "claude:mb-1"}
    assert sessions["claude:mini-1"].host == "mac-mini"
    assert sessions["claude:mb-1"].host == "macbook"
    threads = hub.t3_threads()
    assert set(threads) == {"th-mini", "th-mb"}
    assert threads["th-mini"]["host"] == "mac-mini"
    assert threads["th-mb"]["host"] == "macbook"

    assert bundle_is_empty({
        "sessions": [], "steps": [], "turns": [], "turn_items": [],
        "t3_threads": [], "t3_bindings": [], "quota_readings": [],
    })

    hub.close()
    spoke.close()


def test_ingest_rolls_back_rows_when_later_write_fails(tmp_path):
    from contextlib import closing
    import sqlite3

    with closing(TelemetryStore(tmp_path / "hub.sqlite")) as hub:
        with pytest.raises(sqlite3.IntegrityError):
            ingest_bundle(hub, {
                "version": BUNDLE_VERSION,
                "source_host": "macbook",
                "sessions": [{"session_key": "claude:s", "provider": "claude", "native_id": "s"}],
                "t3_bindings": [{"session_key": "claude:s", "thread_id": None}],
            })
        assert hub.sessions() == []
        assert hub.get_meta(f"{LAST_INGEST_PREFIX}macbook") is None
