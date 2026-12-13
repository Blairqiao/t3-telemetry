"""Tests for multi-host delta export, atomic ingest, and SSH push transport."""

from contextlib import closing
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
    assert [r[0] for r in hub.conn.execute("SELECT host FROM quota_readings")] == ["macbook"]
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


def test_incremental_sync_captures_historical_inserts_and_updates_without_advancing_timestamps(tmp_path):
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")
    hub = TelemetryStore(tmp_path / "hub.sqlite")

    t0 = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
    old_ts = "2026-11-19T08:00:00.000000Z"

    # Initial data pushed at t0.
    spoke.upsert_sessions([
        SessionRecord(
            "claude:existing", "claude", "existing", title="Existing Old",
            model="claude-opus-4-6", origin_hint="t3", first_ts=old_ts, last_ts=old_ts, host="macbook",
        ),
    ])
    spoke.upsert_steps([
        StepRecord(
            "claude:existing", "ev-old", old_ts, model="claude-opus-4-6",
            input_tokens=50, output_tokens=10, tool_names=["Read"], turn_id="t-old",
        ),
    ])
    spoke.replace_t3_graph(
        [{"thread_id": "th-old", "title": "Old Thread", "created_at": old_ts, "updated_at": old_ts, "host": "macbook"}],
        [{"session_key": "claude:existing", "thread_id": "th-old", "provider_thread_id": "pt-old"}],
    )

    calls: list[list[str]] = []
    res1 = push_to_remote(spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t0), now=t0)
    assert not res1.skipped
    assert len(calls) == 1

    # 1. Newly discovered day-old native session with a provider turn and item, and NO model step.
    spoke.upsert_sessions([
        SessionRecord(
            "claude:hist-no-step", "claude", "hist-no-step", title="Day Old Turn Only",
            model="claude-opus-4-6", origin_hint="cli", first_ts=old_ts, last_ts=old_ts, host="macbook",
        ),
    ])
    spoke.upsert_turns([
        TurnRecord(
            "claude:hist-no-step", "hist-turn-1", started_at=old_ts, completed_at=old_ts,
            prompt="Historical prompt", reply="Historical reply", status="completed",
        ),
    ])
    spoke.upsert_items([
        ItemRecord(
            "claude:hist-no-step", "hist-item-1", "hist-turn-1", 1, "read", text="old.py",
            status="completed", started_at=old_ts, completed_at=old_ts, tool_name="Read",
        ),
    ])

    t1 = t0 + timedelta(minutes=5)
    res2 = push_to_remote(spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t1), now=t1)
    assert not res2.skipped
    assert len(calls) == 2
    assert "claude:hist-no-step" in hub.sessions_by_key()
    hub_turns = hub.turns_for(["claude:hist-no-step"])
    assert len(hub_turns) == 1 and hub_turns[0]["prompt"] == "Historical prompt"
    hub_items = hub.items_for(["claude:hist-no-step"])
    assert len(hub_items) == 1 and hub_items[0]["item_id"] == "hist-item-1"

    # Immediate idle push must skip.
    res_idle = push_to_remote(
        spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t1 + timedelta(seconds=10)),
        now=t1 + timedelta(seconds=10),
    )
    assert res_idle.skipped
    assert len(calls) == 2

    # 2. Updates to existing old step, session, thread, and a new binding — all keeping old_ts.
    assert spoke.backfill_step_reasoning([("high", "claude:existing", "ev-old")]) == 1
    spoke.upsert_steps([
        StepRecord(
            "claude:existing", "ev-old", old_ts, model="claude-opus-4-6",
            input_tokens=50, output_tokens=10, tool_names=["Edit"], turn_id="t-old",
        ),
    ])
    spoke.upsert_sessions([
        SessionRecord(
            "claude:existing", "claude", "existing", title="Existing Old Renamed",
            last_ts=old_ts, host="macbook",
        ),
    ])
    spoke.replace_t3_graph(
        [{"thread_id": "th-old", "title": "Old Thread Renamed", "created_at": old_ts, "updated_at": old_ts, "host": "macbook"}],
        [{"session_key": "claude:hist-no-step", "thread_id": "th-old", "provider_thread_id": "pt-hist"}],
    )

    t2 = t1 + timedelta(minutes=5)
    res3 = push_to_remote(spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t2), now=t2)
    assert not res3.skipped
    assert len(calls) == 3

    hub_step = hub.conn.execute(
        "SELECT reasoning_level, tool_names FROM steps WHERE session_key='claude:existing' AND event_id='ev-old'"
    ).fetchone()
    assert hub_step["reasoning_level"] == "high"
    assert json.loads(hub_step["tool_names"]) == ["Read", "Edit"]
    assert hub.sessions_by_key()["claude:existing"].title == "Existing Old Renamed"
    assert hub.t3_threads()["th-old"]["title"] == "Old Thread Renamed"
    assert hub.bindings()["claude:hist-no-step"] == "th-old"

    # An unchanged collector replay of historical rows must stay idle.
    spoke.upsert_sessions([spoke.sessions_by_key()["claude:existing"]])
    spoke.upsert_steps([
        StepRecord(
            "claude:existing", "ev-old", old_ts, model="claude-opus-4-6",
            input_tokens=50, output_tokens=10, tool_names=["Read", "Edit"], turn_id="t-old",
            reasoning_level="high",
        ),
    ])
    spoke.replace_t3_graph(
        [{"thread_id": "th-old", "title": "Old Thread Renamed", "created_at": old_ts, "updated_at": old_ts, "host": "macbook"}],
        [
            {"session_key": "claude:existing", "thread_id": "th-old", "provider_thread_id": "pt-old"},
            {"session_key": "claude:hist-no-step", "thread_id": "th-old", "provider_thread_id": "pt-hist"},
        ],
    )
    res_idle2 = push_to_remote(
        spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, calls, now=t2 + timedelta(seconds=10)),
        now=t2 + timedelta(seconds=10),
    )
    assert res_idle2.skipped
    assert len(calls) == 3

    spoke.close()
    hub.close()


def test_concurrent_pushes_share_one_export_and_acknowledgment(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    spoke_path = tmp_path / "spoke.sqlite"
    hub = TelemetryStore(tmp_path / "hub.sqlite")
    spoke = TelemetryStore(spoke_path)
    spoke.upsert_sessions([SessionRecord("claude:one", "claude", "one", host="macbook")])
    calls: list[list[str]] = []
    entered_transport = Event()
    release_transport = Event()
    second_started = Event()
    pipe = _pipe_runner(hub, calls)

    def first_transport(*args, **kwargs):
        entered_transport.set()
        assert release_transport.wait(5)
        return pipe(*args, **kwargs)

    def second_push():
        second = TelemetryStore(spoke_path)
        try:
            second_started.set()
            return push_to_remote(second, "mac-mini", source_host="macbook", runner=pipe)
        finally:
            second.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(push_to_remote, spoke, "mac-mini", source_host="macbook", runner=first_transport)
        try:
            assert entered_transport.wait(5)
            second = executor.submit(second_push)
            assert second_started.wait(5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release_transport.set()
        assert not first.result(timeout=5).skipped
        assert second.result(timeout=5).skipped
    assert len(calls) == 1
    spoke.close()
    hub.close()


def test_sync_preserves_and_updates_thread_lifecycle_fields(tmp_path):
    from t3_telemetry.db_t3 import T3StateSnapshot
    from t3_telemetry.models import AppThreadRecord
    from t3_telemetry.t3_mirror import mirror_t3_graph
    from t3_telemetry.thread_view import list_root_threads

    hub = TelemetryStore(tmp_path / "hub.sqlite")
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")
    calls: list[list[str]] = []
    pipe = _pipe_runner(hub, calls)

    snap = T3StateSnapshot()
    snap.threads["th-mb"] = AppThreadRecord(
        thread_id="th-mb",
        project_id="proj-1",
        title="Active MB Thread",
        default_provider="claudeAgent",
        provider_instance_id="claude",
        model="claude-opus-4-6",
        thinking_level=None,
        active_provider_thread_id=None,
        parent_thread_id=None,
        root_thread_id="th-mb",
        relationship_to_parent=None,
        created_at="2026-11-29T10:00:00Z",
        updated_at="2026-11-29T10:05:00Z",
    )
    mirror_t3_graph(spoke, snap, host="macbook")
    push_to_remote(spoke, "mac-mini", source_host="macbook", runner=pipe)

    roots = list_root_threads(T3StateSnapshot(), hub)
    assert len(roots) == 1
    assert not roots[0].is_inactive()

    # Now mark the thread settled on the spoke and push the delta.
    snap.threads["th-mb"].settled_at = "2026-11-29T10:06:00Z"
    mirror_t3_graph(spoke, snap, host="macbook")
    res = push_to_remote(spoke, "mac-mini", source_host="macbook", runner=pipe)
    assert not res.skipped

    roots_after = list_root_threads(T3StateSnapshot(), hub)
    assert len(roots_after) == 1
    assert roots_after[0].settled_at == "2026-11-29T10:06:00Z"
    assert roots_after[0].is_inactive()

    spoke.close()
    hub.close()


@pytest.mark.parametrize("bad_response", [
    "not JSON",
    json.dumps(IngestStats(source_host="another-host").to_dict()),
])
def test_invalid_ssh_acknowledgment_preserves_cursor_for_retry(tmp_path, bad_response):
    with (closing(TelemetryStore(tmp_path / "spoke.sqlite")) as spoke,
          closing(TelemetryStore(tmp_path / "hub.sqlite")) as hub):
        timestamp = "2026-11-19T08:00:00Z"
        session_key = "claude:demo"
        spoke.upsert_sessions([SessionRecord(session_key, "claude", "demo")])
        spoke.upsert_steps([StepRecord(session_key, "initial", timestamp, input_tokens=10)])
        runner = _pipe_runner(hub, [])
        push_to_remote(spoke, "hub", source_host="laptop", runner=runner)
        cursor_key = f"{PUSH_CURSOR_PREFIX}hub"
        acknowledged = spoke.get_meta(cursor_key)
        assert acknowledged is not None

        spoke.upsert_steps([StepRecord(session_key, "later", timestamp, input_tokens=20)])

        def invalid_ack(command, **_kwargs):
            return subprocess.CompletedProcess(command, 0, bad_response, "")

        with pytest.raises(RuntimeError, match="Invalid ingest response"):
            push_to_remote(spoke, "hub", source_host="laptop", runner=invalid_ack)
        assert spoke.get_meta(cursor_key) == acknowledged
        assert [row["event_id"] for row in hub.steps_for([session_key])] == ["initial"]

        push_to_remote(spoke, "hub", source_host="laptop", runner=runner)
        assert {row["event_id"] for row in hub.steps_for([session_key])} == {"initial", "later"}


def test_prune_keeps_update_during_an_established_push(tmp_path):
    from t3_telemetry.sync_remote import prune_sync_changes

    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    thread = {"thread_id": "history", "title": "Initial", "host": "laptop",
              "updated_at": "2026-11-15T12:00:00Z"}
    with (closing(TelemetryStore(tmp_path / "spoke.sqlite")) as spoke,
          closing(TelemetryStore(spoke.path)) as tracker,
          closing(TelemetryStore(tmp_path / "hub.sqlite")) as hub):
        remote = _pipe_runner(hub, [])
        spoke.replace_t3_graph([thread], [])
        push_to_remote(spoke, "hub", source_host="laptop", runner=remote, now=now)
        spoke.replace_t3_graph([{**thread, "title": "In flight"}], [])

        def update_during_push(command, **kwargs):
            tracker.replace_t3_graph([{**thread, "title": "After export"}], [])
            prune_sync_changes(tracker)
            return remote(command, **kwargs)

        push_to_remote(spoke, "hub", source_host="laptop", runner=update_during_push,
                       now=now + timedelta(minutes=5))
        assert hub.t3_threads()["history"]["title"] == "In flight"

        push_to_remote(spoke, "hub", source_host="laptop", runner=remote,
                       now=now + timedelta(minutes=10))
        assert hub.t3_threads()["history"]["title"] == "After export"


def test_incremental_push_hides_soft_deleted_thread_and_keeps_history(tmp_path):
    from t3_telemetry.db_t3 import T3StateSnapshot
    from t3_telemetry.thread_view import list_root_threads

    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    started = "2026-11-15T12:00:00Z"
    deleted = "2026-12-10T00:02:00Z"
    session_key = "claude:history"
    with (closing(TelemetryStore(tmp_path / "spoke.sqlite")) as spoke,
          closing(TelemetryStore(tmp_path / "hub.sqlite")) as hub):
        spoke.upsert_sessions([SessionRecord(session_key, "claude", "history", host="laptop")])
        spoke.upsert_steps([StepRecord(session_key, "step", started, input_tokens=25)])
        spoke.replace_t3_graph(
            [{"thread_id": "history", "title": "Old chat", "host": "laptop", "updated_at": started}],
            [{"session_key": session_key, "thread_id": "history"}],
        )
        remote = _pipe_runner(hub, [])
        push_to_remote(spoke, "hub", source_host="laptop", runner=remote, now=now)
        assert [thread.thread_id for thread in list_root_threads(T3StateSnapshot(), hub)] == ["history"]

        spoke.replace_t3_graph([], [], deleted={"history": deleted})
        result = push_to_remote(spoke, "hub", source_host="laptop", runner=remote,
                                now=now + timedelta(minutes=5))

        assert result.stats is not None and result.stats.threads == 1
        assert hub.t3_threads()["history"]["deleted_at"] == deleted
        assert list_root_threads(T3StateSnapshot(), hub) == []
        assert hub.bindings()[session_key] == "history"
        assert [row["input_tokens"] for row in hub.steps_for([session_key])] == [25]


def test_prune_sync_changes_keeps_rows_a_push_target_still_needs(tmp_path):
    from t3_telemetry.sync_remote import prune_sync_changes

    store = TelemetryStore(tmp_path / "spoke.sqlite")
    ts = "2026-11-19T08:00:00.000000Z"
    for name in ("a", "b", "c"):
        store.upsert_sessions([SessionRecord(f"claude:{name}", "claude", name, first_ts=ts, last_ts=ts)])
    seqs = [row[0] for row in store.conn.execute("SELECT seq FROM sync_changes ORDER BY seq")]
    store.set_meta(f"{PUSH_CURSOR_PREFIX}hub", json.dumps({"last_exported_at": ts, "last_change_seq": seqs[1]}))
    store.set_meta(f"{PUSH_CURSOR_PREFIX}old", json.dumps({"last_exported_at": ts}))  # pre-change-log cursor
    assert prune_sync_changes(store) == 2
    assert [row[0] for row in store.conn.execute("SELECT seq FROM sync_changes")] == seqs[2:]

    store.conn.execute("DELETE FROM meta WHERE key LIKE ?", (f"{PUSH_CURSOR_PREFIX}%",))
    store.conn.commit()
    assert prune_sync_changes(store) == 1  # no target left: a future first push is a full export
    store.upsert_sessions([SessionRecord("claude:d", "claude", "d", first_ts=ts, last_ts=ts)])
    assert store.conn.execute("SELECT MIN(seq) FROM sync_changes").fetchone()[0] > seqs[-1]
    store.close()


def test_push_prunes_acknowledged_changes(tmp_path):
    spoke = TelemetryStore(tmp_path / "spoke.sqlite")
    hub = TelemetryStore(tmp_path / "hub.sqlite")
    ts = "2026-11-19T08:00:00.000000Z"
    spoke.upsert_sessions([SessionRecord("claude:a", "claude", "a", first_ts=ts, last_ts=ts, host="macbook")])
    now = datetime(2026, 11, 20, 10, tzinfo=timezone.utc)
    push_to_remote(spoke, "mac-mini", source_host="macbook", runner=_pipe_runner(hub, [], now=now), now=now)
    assert spoke.conn.execute("SELECT COUNT(*) FROM sync_changes").fetchone()[0] == 0
    spoke.close()
    hub.close()


def test_first_push_preserves_historical_update_during_prune(tmp_path):
    from contextlib import closing
    from t3_telemetry.sync_remote import PUSH_PENDING_PREFIX, prune_sync_changes

    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    old = "2026-11-15T12:00:00Z"
    thread = {"thread_id": "historical", "title": "Before", "updated_at": old, "host": "laptop"}
    with (
        closing(TelemetryStore(tmp_path / "spoke.sqlite")) as spoke,
        closing(TelemetryStore(spoke.path)) as tracker,
        closing(TelemetryStore(tmp_path / "hub.sqlite")) as hub,
    ):
        spoke.replace_t3_graph([thread], [])
        first = True

        def pipe(command, *, input, **kwargs):
            nonlocal first
            if first:
                first = False
                tracker.replace_t3_graph([{**thread, "title": "After"}], [])
                prune_sync_changes(tracker)
            stats = ingest_bundle(hub, decode_bundle(input))
            return subprocess.CompletedProcess(command, 0, json.dumps(stats.to_dict()), "")

        push_to_remote(spoke, "hub", source_host="laptop", runner=pipe, now=now)
        assert hub.t3_threads()["historical"]["title"] == "Before"
        assert spoke.get_meta(f"{PUSH_PENDING_PREFIX}hub") is None
        push_to_remote(spoke, "hub", source_host="laptop", runner=pipe, now=now + timedelta(minutes=5))
        assert hub.t3_threads()["historical"]["title"] == "After"


def test_prune_sync_changes_expires_stale_pending_floor(tmp_path):
    from t3_telemetry.sync_remote import PENDING_PUSH_TTL, PUSH_PENDING_PREFIX, prune_sync_changes

    store = TelemetryStore(tmp_path / "spoke.sqlite")
    ts = "2026-12-10T10:00:00Z"
    store.upsert_sessions([SessionRecord("claude:a", "claude", "a", first_ts=ts, last_ts=ts)])
    store.set_meta(
        f"{PUSH_PENDING_PREFIX}hub",
        json.dumps({"last_change_seq": 0, "started_at": "2026-12-10T08:00:00Z"}),
    )
    now = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    assert now - datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc) > PENDING_PUSH_TTL
    assert prune_sync_changes(store, now=now) == 1
    assert store.get_meta(f"{PUSH_PENDING_PREFIX}hub") is None
    store.close()
