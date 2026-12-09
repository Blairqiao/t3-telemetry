from pathlib import Path

from t3_telemetry.db_t3 import T3StateSnapshot
from t3_telemetry.models import AppThreadRecord, ProviderRunRecord, ProviderThreadRecord, SubagentLinkRecord
from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore
from t3_telemetry.t3_mirror import mirror_t3_graph


def _make_app_thread(
    thread_id: str,
    title: str = "Test Thread",
    default_provider: str = "claudeAgent",
    provider_instance_id: str | None = "claude_inst",
    parent_thread_id: str | None = None,
    root_thread_id: str | None = None,
    created_at: str | None = "2026-11-03T10:00:00Z",
    updated_at: str | None = "2026-11-03T10:05:00Z",
) -> AppThreadRecord:
    return AppThreadRecord(
        thread_id=thread_id,
        project_id="proj-1",
        title=title,
        default_provider=default_provider,
        provider_instance_id=provider_instance_id,
        model="test-model",
        thinking_level=None,
        active_provider_thread_id=f"pt-{thread_id}",
        parent_thread_id=parent_thread_id,
        root_thread_id=root_thread_id or thread_id,
        relationship_to_parent=None,
        created_at=created_at,
        updated_at=updated_at,
    )


def _make_provider_thread(
    provider_thread_id: str,
    thread_id: str | None,
    driver: str,
    provider_instance_id: str,
    native_id: str | None,
    status: str = "idle",
) -> ProviderThreadRecord:
    return ProviderThreadRecord(
        provider_thread_id=provider_thread_id,
        thread_id=thread_id,  # type: ignore[arg-type]
        driver=driver,
        provider_instance_id=provider_instance_id,
        native_id=native_id,
        status=status,
    )


def test_hand_built_snapshot_three_bindings(tmp_path: Path):
    """A hand-built snapshot with one Claude, one Codex, one pending and one Antigravity

    provider thread gives three bindings with the right keys.
    """
    snap = T3StateSnapshot()
    snap.threads["t-claude"] = _make_app_thread("t-claude", title="Claude Thread", default_provider="claudeAgent")
    snap.threads["t-codex"] = _make_app_thread("t-codex", title="Codex Thread", default_provider="codex")
    snap.threads["t-agy"] = _make_app_thread("t-agy", title="AGY Thread", default_provider="antigravity")
    snap.threads["t-pending"] = _make_app_thread("t-pending", title="Pending Thread", default_provider="claudeAgent")

    snap.provider_threads["pt-claude"] = _make_provider_thread(
        "pt-claude", "t-claude", driver="claudeAgent", provider_instance_id="claude_inst", native_id="c-123"
    )
    snap.provider_threads["pt-codex"] = _make_provider_thread(
        "pt-codex", "t-codex", driver="codex", provider_instance_id="codex_inst", native_id="cdx-456"
    )
    snap.provider_threads["pt-agy"] = _make_provider_thread(
        "pt-agy", "t-agy", driver="antigravity", provider_instance_id="antigravity_gemini", native_id="agy-789"
    )
    snap.provider_threads["pt-pending"] = _make_provider_thread(
        "pt-pending", "t-pending", driver="claudeAgent", provider_instance_id="claude_inst", native_id="pending:temp-001"
    )

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    bindings = store.bindings()
    assert len(bindings) == 3
    assert bindings == {
        "claude:c-123": "t-claude",
        "codex:cdx-456": "t-codex",
        "antigravity:agy-789": "t-agy",
    }

    # Verify provider_thread_id stored in bindings table
    rows = store.conn.execute("SELECT session_key, thread_id, provider_thread_id FROM t3_bindings ORDER BY session_key").fetchall()
    row_tuples = [(r["session_key"], r["thread_id"], r["provider_thread_id"]) for r in rows]
    assert row_tuples == [
        ("antigravity:agy-789", "t-agy", "pt-agy"),
        ("claude:c-123", "t-claude", "pt-claude"),
        ("codex:cdx-456", "t-codex", "pt-codex"),
    ]

    store.close()


def test_driver_mapping_variations(tmp_path: Path):
    """Test driver and provider_instance_id combinations for provider mapping."""
    snap = T3StateSnapshot()

    # Antigravity variants
    snap.provider_threads["pt-agy-1"] = _make_provider_thread(
        "pt-agy-1", "th-1", driver="antigravity", provider_instance_id="custom_inst", native_id="a1"
    )
    snap.provider_threads["pt-agy-2"] = _make_provider_thread(
        "pt-agy-2", "th-2", driver="unknown_driver", provider_instance_id="antigravity_gemini", native_id="a2"
    )
    snap.provider_threads["pt-agy-3"] = _make_provider_thread(
        "pt-agy-3", "th-3", driver="antigravity_harness", provider_instance_id="inst", native_id="a3"
    )

    # Claude variants
    snap.provider_threads["pt-claude-1"] = _make_provider_thread(
        "pt-claude-1", "th-4", driver="claudeAgent", provider_instance_id="inst", native_id="c1"
    )
    snap.provider_threads["pt-claude-2"] = _make_provider_thread(
        "pt-claude-2", "th-5", driver="claude-3-7-sonnet", provider_instance_id="inst", native_id="c2"
    )
    snap.provider_threads["pt-claude-3"] = _make_provider_thread(
        "pt-claude-3", "th-6", driver="custom", provider_instance_id="claude_default", native_id="c3"
    )

    # Codex variants
    snap.provider_threads["pt-codex-1"] = _make_provider_thread(
        "pt-codex-1", "th-7", driver="codex", provider_instance_id="inst", native_id="x1"
    )
    snap.provider_threads["pt-codex-2"] = _make_provider_thread(
        "pt-codex-2", "th-8", driver="codexAgent", provider_instance_id="inst", native_id="x2"
    )
    snap.provider_threads["pt-codex-3"] = _make_provider_thread(
        "pt-codex-3", "th-9", driver="unknown", provider_instance_id="codex_inst", native_id="x3"
    )

    # Unrecognized provider variants (should be skipped)
    snap.provider_threads["pt-other-1"] = _make_provider_thread(
        "pt-other-1", "th-10", driver="other", provider_instance_id="other_inst", native_id="o1"
    )
    snap.provider_threads["pt-other-2"] = _make_provider_thread(
        "pt-other-2", "th-11", driver="", provider_instance_id="", native_id="o2"
    )

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    bindings = store.bindings()
    assert bindings == {
        "antigravity:a1": "th-1",
        "antigravity:a2": "th-2",
        "antigravity:a3": "th-3",
        "claude:c1": "th-4",
        "claude:c2": "th-5",
        "claude:c3": "th-6",
        "codex:x1": "th-7",
        "codex:x2": "th-8",
        "codex:x3": "th-9",
    }
    store.close()


def test_skipped_records(tmp_path: Path):
    """Test that records without native_id, with pending: prefix, or missing thread_id are skipped."""
    snap = T3StateSnapshot()

    # native_id is None
    snap.provider_threads["pt-none"] = _make_provider_thread(
        "pt-none", "th-1", driver="claudeAgent", provider_instance_id="claude_inst", native_id=None
    )
    # native_id is empty string
    snap.provider_threads["pt-empty"] = _make_provider_thread(
        "pt-empty", "th-2", driver="claudeAgent", provider_instance_id="claude_inst", native_id=""
    )
    # native_id starts with pending:
    snap.provider_threads["pt-pending"] = _make_provider_thread(
        "pt-pending", "th-3", driver="claudeAgent", provider_instance_id="claude_inst", native_id="pending:abc"
    )
    # thread_id is None
    snap.provider_threads["pt-nothread"] = _make_provider_thread(
        "pt-nothread", None, driver="claudeAgent", provider_instance_id="claude_inst", native_id="c-valid"
    )
    # thread_id is empty string
    snap.provider_threads["pt-emptythread"] = _make_provider_thread(
        "pt-emptythread", "", driver="claudeAgent", provider_instance_id="claude_inst", native_id="c-valid2"
    )

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    assert store.bindings() == {}
    store.close()


def test_threads_columns_mapping(tmp_path: Path):
    """Verify all columns of t3_threads table are mapped correctly."""
    snap = T3StateSnapshot()
    snap.threads["t-1"] = AppThreadRecord(
        thread_id="t-1",
        project_id="proj-abc",
        title="My Feature Thread",
        default_provider="antigravity",
        provider_instance_id="inst-xyz",
        model="gemini-2.5-pro",
        thinking_level="high",
        active_provider_thread_id="pt-1",
        parent_thread_id="t-parent",
        root_thread_id="t-root",
        relationship_to_parent="child",
        created_at="2026-11-03T10:00:00.000Z",
        updated_at="2026-11-03T10:05:00.000Z",
    )

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    threads = store.t3_threads()
    assert "t-1" in threads
    row = threads["t-1"]
    assert row["thread_id"] == "t-1"
    assert row["title"] == "My Feature Thread"
    assert row["parent_thread_id"] == "t-parent"
    assert row["root_thread_id"] == "t-root"
    assert row["driver"] == "antigravity"
    assert row["provider_instance_id"] == "inst-xyz"
    assert row["created_at"] == "2026-11-03T10:00:00.000Z"
    assert row["updated_at"] == "2026-11-03T10:05:00.000Z"
    store.close()


def test_upsert_only_thread_vanishes(tmp_path: Path):
    """A second mirror run after a thread vanishes from the snapshot still has the thread (upsert only)."""
    store = TelemetryStore(tmp_path / "store.db")

    # Run 1: snapshot has thread A and thread B
    snap1 = T3StateSnapshot()
    snap1.threads["t-a"] = _make_app_thread("t-a", title="Thread A")
    snap1.threads["t-b"] = _make_app_thread("t-b", title="Thread B")
    snap1.provider_threads["pt-a"] = _make_provider_thread(
        "pt-a", "t-a", driver="claudeAgent", provider_instance_id="claude_inst", native_id="c-a"
    )
    snap1.provider_threads["pt-b"] = _make_provider_thread(
        "pt-b", "t-b", driver="codex", provider_instance_id="codex_inst", native_id="x-b"
    )
    mirror_t3_graph(store, snap1)

    assert set(store.t3_threads().keys()) == {"t-a", "t-b"}
    assert store.bindings() == {"claude:c-a": "t-a", "codex:x-b": "t-b"}

    # Run 2: Thread A has vanished from snapshot (e.g. deleted or archived and excluded by read_t3_state),
    # and thread B has updated title
    snap2 = T3StateSnapshot()
    snap2.threads["t-b"] = _make_app_thread("t-b", title="Thread B Updated")
    snap2.provider_threads["pt-b"] = _make_provider_thread(
        "pt-b", "t-b", driver="codex", provider_instance_id="codex_inst", native_id="x-b"
    )
    mirror_t3_graph(store, snap2)

    # Thread A is still present in store (upsert-only)
    threads = store.t3_threads()
    assert set(threads.keys()) == {"t-a", "t-b"}
    assert threads["t-a"]["title"] == "Thread A"
    assert threads["t-b"]["title"] == "Thread B Updated"

    # Binding for thread A also still present
    assert store.bindings() == {"claude:c-a": "t-a", "codex:x-b": "t-b"}

    store.close()


def test_mirror_marks_thread_deleted_in_t3_as_deleted(tmp_path: Path):
    """A thread T3 soft-deletes leaves the live snapshot; the store must record the delete
    instead of keeping its last pre-delete row as a live, unsettled root."""
    from t3_telemetry.thread_view import list_root_threads

    store = TelemetryStore(tmp_path / "store.db")
    snap1 = T3StateSnapshot()
    snap1.threads["t-a"] = _make_app_thread("t-a", title="Thread A")
    snap1.threads["t-b"] = _make_app_thread("t-b", title="Thread B")
    mirror_t3_graph(store, snap1)

    snap2 = T3StateSnapshot()
    snap2.threads["t-b"] = _make_app_thread("t-b", title="Thread B")
    snap2.deleted_threads = {"t-a": "2026-11-03T11:00:00Z", "t-never-mirrored": "2026-11-03T11:00:00Z"}
    mirror_t3_graph(store, snap2)

    threads = store.t3_threads()
    assert threads["t-a"]["deleted_at"] == "2026-11-03T11:00:00Z"
    assert threads["t-b"]["deleted_at"] is None
    assert "t-never-mirrored" not in threads
    assert [t.thread_id for t in list_root_threads(snap2, store)] == ["t-b"]

    store.close()


def test_mirror_native_claude_subagent_bindings(tmp_path: Path):
    """A snapshot with parent thread (native_id='P') and provider-native Claude subagent link
    produces claude:P/agent-<id> binding for child thread. An app_owned link produces none.
    """
    snap = T3StateSnapshot()
    snap.threads["parent"] = _make_app_thread("parent", title="Parent Thread")
    snap.threads["C"] = _make_app_thread("C", title="Child Thread", parent_thread_id="parent")
    snap.threads["app-child"] = _make_app_thread("app-child", title="App Child Thread", parent_thread_id="parent")

    snap.provider_threads["pt-parent"] = _make_provider_thread(
        "pt-parent", "parent", driver="claudeAgent", provider_instance_id="claude_inst", native_id="P"
    )

    snap.subagents_by_parent["parent"] = [
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Aabc",
            parent_thread_id="parent",
            child_thread_id="C",
            driver="claudeAgent",
            provider_instance_id="claude_inst",
            model="claude-3-7-sonnet",
            title="Native Subagent",
            status="completed",
            origin="provider_native",
        ),
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Adef",
            parent_thread_id="parent",
            child_thread_id="app-child",
            driver="claudeAgent",
            provider_instance_id="claude_inst",
            model="claude-3-7-sonnet",
            title="App Owned Subagent",
            status="completed",
            origin="app_owned",
        ),
    ]

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    bindings = store.bindings()
    assert bindings["claude:P/agent-abc"] == "C"
    assert "claude:P/agent-def" not in bindings
    assert bindings["claude:P"] == "parent"

    # Verify provider_thread_id is None for the subagent binding
    rows = store.conn.execute(
        "SELECT session_key, thread_id, provider_thread_id FROM t3_bindings WHERE session_key='claude:P/agent-abc'"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["provider_thread_id"] is None

    store.close()


def test_mirror_native_claude_subagent_skipped_conditions(tmp_path: Path):
    """Verify skipping conditions for subagent links:
    missing/pending native_id on parent, missing child_thread_id, non-claude driver, no task: in id.
    """
    snap = T3StateSnapshot()
    snap.threads["parent-pending"] = _make_app_thread("parent-pending")
    snap.provider_threads["pt-parent-pending"] = _make_provider_thread(
        "pt-parent-pending", "parent-pending", driver="claudeAgent", provider_instance_id="claude_inst", native_id="pending:123"
    )

    snap.threads["parent-no-pt"] = _make_app_thread("parent-no-pt")

    snap.threads["parent-valid"] = _make_app_thread("parent-valid")
    snap.provider_threads["pt-parent-valid"] = _make_provider_thread(
        "pt-parent-valid", "parent-valid", driver="claudeAgent", provider_instance_id="claude_inst", native_id="P_valid"
    )

    snap.subagents_by_parent["parent-pending"] = [
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Askip1",
            parent_thread_id="parent-pending",
            child_thread_id="t-c1",
            driver="claudeAgent",
            provider_instance_id="claude_inst",
            model="claude-3-7-sonnet",
            title="Skip 1",
            status="completed",
            origin="provider_native",
        )
    ]
    snap.subagents_by_parent["parent-no-pt"] = [
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Askip2",
            parent_thread_id="parent-no-pt",
            child_thread_id="t-c2",
            driver="claudeAgent",
            provider_instance_id="claude_inst",
            model="claude-3-7-sonnet",
            title="Skip 2",
            status="completed",
            origin="provider_native",
        )
    ]
    snap.subagents_by_parent["parent-valid"] = [
        # Missing child_thread_id
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Askip3",
            parent_thread_id="parent-valid",
            child_thread_id=None,
            driver="claudeAgent",
            provider_instance_id="claude_inst",
            model="claude-3-7-sonnet",
            title="Skip 3",
            status="completed",
            origin="provider_native",
        ),
        # Non-claude provider
        SubagentLinkRecord(
            subagent_id="node:provider:codex:native-item:task%3Askip4",
            parent_thread_id="parent-valid",
            child_thread_id="t-c4",
            driver="codex",
            provider_instance_id="codex_inst",
            model="o3",
            title="Skip 4",
            status="completed",
            origin="provider_native",
        ),
        # Missing task: in subagent_id
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:other%3Askip5",
            parent_thread_id="parent-valid",
            child_thread_id="t-c5",
            driver="claudeAgent",
            provider_instance_id="claude_inst",
            model="claude-3-7-sonnet",
            title="Skip 5",
            status="completed",
            origin="provider_native",
        ),
    ]

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    bindings = store.bindings()
    assert bindings == {"claude:P_valid": "parent-valid"}
    store.close()


def test_native_claude_child_after_parent_switches_to_codex(tmp_path: Path):
    snap = T3StateSnapshot()
    snap.threads["parent"] = _make_app_thread("parent", default_provider="codex")
    snap.threads["parent"].active_provider_thread_id = "pt-codex"
    for pt in (
        _make_provider_thread("pt-codex", "parent", "codex", "codex_inst", "X"),
        _make_provider_thread("pt-old", "parent", "claudeAgent", "claude_inst", "P-old"),
        _make_provider_thread("pt-other", "parent", "claudeAgent", "claude_inst", "P-other"),
    ):
        snap.provider_threads[pt.provider_thread_id] = pt
        snap.provider_threads_by_thread.setdefault("parent", []).append(pt)
    snap.subagents_by_parent["parent"] = [
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Aabc",
            parent_thread_id="parent", child_thread_id="child", driver="claudeAgent",
            provider_instance_id="claude_inst", model=None, title="Child",
            status="completed", origin="provider_native",
        ),
        SubagentLinkRecord(
            subagent_id="node:provider:claudeAgent:native-item:task%3Adef",
            parent_thread_id="parent", child_thread_id="node:pt-old:child", driver="claudeAgent",
            provider_instance_id="claude_inst", model=None, title="Child with reference",
            status="completed", origin="provider_native",
        ),
    ]
    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_sessions([
        SessionRecord(session_key="claude:P-old/agent-abc", provider="claude", native_id="P-old/agent-abc"),
        SessionRecord(session_key="claude:P-other/agent-def", provider="claude", native_id="P-other/agent-def"),
    ])
    mirror_t3_graph(store, snap)
    bindings = store.bindings()
    assert bindings["claude:P-old/agent-abc"] == "child"
    assert bindings["claude:P-old/agent-def"] == "node:pt-old:child"
    assert "claude:X/agent-abc" not in bindings
    assert "claude:P-other/agent-def" not in bindings
    store.close()


def test_unknown_driver_falls_back_to_t3_turn_usage(tmp_path: Path):
    """A harness with no parser (e.g. OpenCode) keeps its T3-recorded usage, labelled Other."""
    from t3_telemetry.models import ProviderTurnRecord
    from t3_telemetry.providers import family_label, provider_key

    snap = T3StateSnapshot()
    snap.threads["t-oc"] = _make_app_thread("t-oc", title="OpenCode chat", default_provider="opencode",
                                            provider_instance_id="opencode")
    snap.provider_threads["pt-oc"] = _make_provider_thread("pt-oc", "t-oc", "opencode", "opencode", "ses_1")
    snap.threads["t-oc"].thinking_level = "MED"
    snap.runs_by_thread["t-oc"] = [
        ProviderRunRecord("r", "t-oc", "pt-oc", 1, "2026-11-03T10:00:00Z", None, thinking_level="high"),
    ]
    snap.provider_turns_by_thread["t-oc"] = [
        ProviderTurnRecord(provider_turn_id="turn-1", thread_id="t-oc", provider_thread_id="pt-oc",
                           driver="opencode", native_turn_id=None, ordinal=1, status="completed",
                           started_at="2026-11-03T10:00:00Z", completed_at="2026-11-03T10:01:00Z",
                           input_tokens=100, cache_read_tokens=50, output_tokens=20, thinking_tokens=5),
        ProviderTurnRecord(provider_turn_id="turn-2", thread_id="t-oc", provider_thread_id="pt-oc",
                           driver="opencode", native_turn_id=None, ordinal=2, status="running",
                           started_at="2026-11-03T10:02:00Z", completed_at=None),
    ]
    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap)

    sessions = store.sessions_by_key()
    assert set(sessions) == {"other:pt-oc"}
    assert family_label(provider_key(sessions["other:pt-oc"].provider)) == "Other"
    assert sessions["other:pt-oc"].reasoning_level == "medium"
    assert store.bindings() == {"other:pt-oc": "t-oc"}
    steps = store.all_steps()
    assert [(s["event_id"], s["input_tokens"], s["cache_read_tokens"], s["output_tokens"]) for s in steps] == [
        ("turn-1", 100, 50, 20)
    ]
    assert steps[0]["reasoning_level"] == "high"
    mirror_t3_graph(store, snap)  # idempotent
    assert len(store.all_steps()) == 1
    store.close()


def test_backfill_pruned_steps_uses_run_windows_and_preserves_native_levels(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    key = "codex:pruned"
    store.upsert_sessions([SessionRecord(key, "codex", "pruned")])
    store.upsert_steps([
        StepRecord(key, "before", "2026-11-03T10:59:54Z"),
        StepRecord(key, "start-tolerance", "2026-11-03T12:59:55+02:00"),
        StepRecord(key, "medium", "2026-11-03T11:01:00Z"),
        StepRecord(key, "end-tolerance", "2026-11-03T11:02:05Z"),
        StepRecord(key, "between", "2026-11-03T11:03:00Z"),
        StepRecord(key, "high", "2026-11-03T11:05:00Z"),
        StepRecord(key, "latest-open", "2026-11-03T11:07:00Z"),
        StepRecord(key, "native", "2026-11-03T11:07:00Z", reasoning_level="low"),
    ])
    snapshot = T3StateSnapshot()
    snapshot.threads["t"] = _make_app_thread("t", default_provider="codex")
    snapshot.threads["t"].thinking_level = "high"
    snapshot.provider_threads["pt"] = _make_provider_thread("pt", "t", "codex", "codex", "pruned")
    snapshot.runs_by_thread["t"] = [
        ProviderRunRecord("r1", "t", "pt", 1, "2026-11-03T11:00:00Z", "2026-11-03T11:02:00Z", thinking_level="MED"),
        ProviderRunRecord("r2", "t", "pt", 2, "2026-11-03T11:04:00Z", None, thinking_level="high"),
        ProviderRunRecord("r3", "t", "pt", 3, "2026-11-03T11:06:00Z", None, thinking_level="very-high"),
    ]

    mirror_t3_graph(store, snapshot)
    assert {row["event_id"]: row["reasoning_level"] for row in store.all_steps()} == {
        "before": None, "start-tolerance": "medium", "medium": "medium", "end-tolerance": "medium",
        "between": None, "high": "high", "latest-open": "xhigh", "native": "low",
    }
    store.close()


def test_backfill_falls_back_to_thread_level_outside_unambiguous_runs(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    key = "codex:pruned"
    store.upsert_sessions([SessionRecord(key, "codex", "pruned")])
    store.upsert_steps([
        StepRecord(key, "before", "2026-11-03T10:00:00Z"),
        StepRecord(key, "unknown-run", "2026-11-03T11:01:00Z"),
        StepRecord(key, "invalid-bound", "2026-11-03T11:03:00Z"),
    ])

    snapshot = T3StateSnapshot()
    snapshot.threads["t"] = _make_app_thread("t", default_provider="codex")
    snapshot.threads["t"].thinking_level = " MED "
    snapshot.provider_threads["pt"] = _make_provider_thread("pt", "t", "codex", "codex", "pruned")
    snapshot.runs_by_thread["t"] = [
        ProviderRunRecord("r1", "t", "pt", 1, "2026-11-03T11:00:00Z", "2026-11-03T11:02:00Z"),
        ProviderRunRecord("r2", "t", "pt", 2, "2026-11-03T11:03:00Z", "invalid", thinking_level="low"),
    ]
    mirror_t3_graph(store, snapshot)
    assert {row["event_id"]: row["reasoning_level"] for row in store.all_steps()} == {
        "before": "medium", "unknown-run": None, "invalid-bound": "medium",
    }
    store.close()


def test_codex_speed_backfill_agreement_conflicts_ambiguity_and_native_precedence(tmp_path):
    from t3_telemetry.models import ProviderTurnRecord

    store = TelemetryStore(tmp_path / "store.db")
    key = "codex:sess-1"
    store.upsert_sessions([SessionRecord(key, "codex", "sess-1", model="gpt-5.4")])
    store.upsert_steps([
        # Exact binding + turn + model agreement -> fast
        StepRecord(key, "ok-fast", "2026-11-03T11:00:30Z", model="gpt-5.4", turn_id="nt-1"),
        # Explicit native standard must NOT be overwritten by T3 fast
        StepRecord(key, "native-std", "2026-11-03T11:00:35Z", model="gpt-5.4", turn_id="nt-1", speed="standard"),
        # Model mismatch -> stays NULL
        StepRecord(key, "wrong-model", "2026-11-03T11:00:40Z", model="gpt-5.3-codex", turn_id="nt-1"),
        # T3 conflicting tier (turn fast vs run standard) -> stays NULL
        StepRecord(key, "conflict-tier", "2026-11-03T11:02:30Z", model="gpt-5.4", turn_id="nt-2"),
        # T3 option conflict flag on run -> stays NULL
        StepRecord(key, "option-conflict", "2026-11-03T11:04:30Z", model="gpt-5.4", turn_id="nt-3"),
        # Ambiguous turn (missing turn_id overlapping two turns) -> stays NULL
        StepRecord(key, "ambiguous-turn", "2026-11-03T11:06:30Z", model="gpt-5.4", turn_id=None),
        # No matching turn/run (must NOT inherit from app thread) -> stays NULL
        StepRecord(key, "no-evidence", "2026-11-03T11:10:00Z", model="gpt-5.4", turn_id="nt-missing"),
    ])

    snap = T3StateSnapshot()
    snap.threads["t"] = _make_app_thread("t", default_provider="codex")
    snap.provider_threads["pt"] = _make_provider_thread("pt", "t", "codex", "codex", "sess-1")
    snap.provider_turns_by_thread["t"] = [
        ProviderTurnRecord("pturn-1", "t", "pt", "codex", "nt-1", 1, "completed",
                           "2026-11-03T11:00:00Z", "2026-11-03T11:01:00Z", model="gpt-5.4", run_id="r1"),
        ProviderTurnRecord("pturn-2", "t", "pt", "codex", "nt-2", 2, "completed",
                           "2026-11-03T11:02:00Z", "2026-11-03T11:03:00Z", model="gpt-5.4", speed="fast", run_id="r2"),
        ProviderTurnRecord("pturn-3", "t", "pt", "codex", "nt-3", 3, "completed",
                           "2026-11-03T11:04:00Z", "2026-11-03T11:05:00Z", model="gpt-5.4", run_id="r3"),
        ProviderTurnRecord("pturn-4a", "t", "pt", "codex", "nt-4a", 4, "completed",
                           "2026-11-03T11:06:00Z", "2026-11-03T11:07:00Z", model="gpt-5.4", speed="fast"),
        ProviderTurnRecord("pturn-4b", "t", "pt", "codex", "nt-4b", 5, "completed",
                           "2026-11-03T11:06:00Z", "2026-11-03T11:07:00Z", model="gpt-5.4", speed="fast"),
    ]
    snap.runs_by_thread["t"] = [
        ProviderRunRecord("r1", "t", "pt", 1, "2026-11-03T11:00:00Z", "2026-11-03T11:01:00Z", model="gpt-5.4", speed="fast"),
        ProviderRunRecord("r2", "t", "pt", 2, "2026-11-03T11:02:00Z", "2026-11-03T11:03:00Z", model="gpt-5.4", speed="standard"),
        ProviderRunRecord("r3", "t", "pt", 3, "2026-11-03T11:04:00Z", "2026-11-03T11:05:00Z", model="gpt-5.4", speed=None, speed_conflict=True),
    ]

    mirror_t3_graph(store, snap)
    assert {row["event_id"]: row["speed"] for row in store.all_steps()} == {
        "ok-fast": "fast",
        "native-std": "standard",
        "wrong-model": None,
        "conflict-tier": None,
        "option-conflict": None,
        "ambiguous-turn": None,
        "no-evidence": None,
    }
    store.close()


def test_codex_speed_backfill_rejects_time_only_and_unrelated_overlapping_runs(tmp_path):
    from t3_telemetry.models import ProviderTurnRecord

    store = TelemetryStore(tmp_path / "store.db")
    key = "codex:sess-2"
    store.upsert_sessions([SessionRecord(key, "codex", "sess-2", model="gpt-5.4")])
    store.upsert_steps([
        # No matching native provider turn, even though a run overlaps in time -> stays NULL
        StepRecord(key, "no-turn-time-overlap", "2026-11-03T12:00:30Z", model="gpt-5.4", turn_id="nt-missing"),
        # Missing native turn_id on step, even though a single turn and run overlap in time -> stays NULL
        StepRecord(key, "missing-turn-id", "2026-11-03T12:00:30Z", model="gpt-5.4", turn_id=None),
        # Exact turn without run link, overlapping an unrelated run in time -> stays NULL
        StepRecord(key, "exact-turn-unlinked-run", "2026-11-03T12:00:30Z", model="gpt-5.4", turn_id="nt-unlinked"),
        # Exact turn linked via root_node_id / active_attempt_id while an unrelated run overlaps -> resolves linked run only
        StepRecord(key, "exact-turn-node-linked", "2026-11-03T12:00:30Z", model="gpt-5.4", turn_id="nt-linked"),
    ])

    snap = T3StateSnapshot()
    snap.threads["t"] = _make_app_thread("t", default_provider="codex")
    snap.provider_threads["pt"] = _make_provider_thread("pt", "t", "codex", "codex", "sess-2")
    snap.provider_turns_by_thread["t"] = [
        ProviderTurnRecord("pturn-unlinked", "t", "pt", "codex", "nt-unlinked", 1, "completed",
                           "2026-11-03T12:00:00Z", "2026-11-03T12:01:00Z", model="gpt-5.4", node_id="node:other"),
        ProviderTurnRecord("pturn-linked", "t", "pt", "codex", "nt-linked", 2, "completed",
                           "2026-11-03T12:00:00Z", "2026-11-03T12:01:00Z", model="gpt-5.4",
                           node_id="node:run:r-linked:root", run_attempt_id="att:r-linked:1"),
    ]
    snap.runs_by_thread["t"] = [
        ProviderRunRecord("r-unrelated", "t", "pt", 1, "2026-11-03T12:00:00Z", "2026-11-03T12:01:00Z",
                          model="gpt-5.4", speed="fast", root_node_id="node:run:r-unrelated:root",
                          active_attempt_id="att:r-unrelated:1"),
        ProviderRunRecord("r-linked", "t", "pt", 2, "2026-11-03T12:00:00Z", "2026-11-03T12:01:00Z",
                          model="gpt-5.4", speed="ultrafast", root_node_id="node:run:r-linked:root",
                          active_attempt_id="att:r-linked:1"),
    ]

    mirror_t3_graph(store, snap)
    assert {row["event_id"]: row["speed"] for row in store.all_steps()} == {
        "no-turn-time-overlap": None,
        "missing-turn-id": None,
        "exact-turn-unlinked-run": None,
        "exact-turn-node-linked": "ultrafast",
    }
    store.close()


def test_mirror_t3_graph_stamps_host_on_threads_and_fallback_sessions(tmp_path: Path):
    from t3_telemetry.models import ProviderTurnRecord

    snap = T3StateSnapshot()
    snap.threads["t-mini"] = _make_app_thread("t-mini", title="Mini Thread", default_provider="customDriver")
    snap.provider_threads["pt-other"] = _make_provider_thread(
        "pt-other", "t-mini", driver="customDriver", provider_instance_id="custom_inst", native_id="nat-1"
    )
    snap.provider_turns_by_thread["t-mini"] = [
        ProviderTurnRecord(
            "turn-1", "t-mini", "pt-other", "customDriver", "nt-1", 1, "completed",
            "2026-11-10T10:00:00Z", "2026-11-10T10:01:00Z",
            input_tokens=10, output_tokens=5,
        )
    ]

    store = TelemetryStore(tmp_path / "store.db")
    mirror_t3_graph(store, snap, host="mini")

    assert store.t3_threads()["t-mini"]["host"] == "mini"
    fallback = store.sessions_by_key()["other:pt-other"]
    assert fallback.host == "mini"
    store.close()
