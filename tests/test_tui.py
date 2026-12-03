
"""Tests for terminal adapter, navigation state, and viewport rendering."""

from __future__ import annotations

import pytest

import io
import os
import pty
import termios
import time

from rich.console import Console
from rich.text import Text

from t3_telemetry.cli import _browser_frame
from t3_telemetry.models import AppThreadRecord
from t3_telemetry.terminal import PosixTerminalAdapter
from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter, Viewport


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def test_navigation_keeps_selection_by_id_on_reorder_and_removal():
    nav = NavigationState()
    nav.reconcile(["a", "b", "c"])
    nav.move(1)
    nav.reconcile(["c", "b", "a"])
    assert nav.selected_id == "b"
    nav.reconcile(["c", "a"])
    assert nav.selected_id in nav.ids
    nav.reconcile([])
    assert nav.selected_id is None


def test_browser_key_navigation():
    class Adapter:
        def draw(self, value):
            pass

    browser = TelemetryBrowser(Adapter())
    browser.navigation.reconcile(["a", "b"])
    browser.handle_key("DOWN")
    browser.handle_key("ENTER")
    assert browser.navigation.detail_id == "b"
    browser.handle_key("ESC")
    assert browser.navigation.detail_id is None


def test_selection_retains_nearest_position_when_selected_id_removed():
    nav = NavigationState()
    nav.reconcile(["a", "b", "c"])
    nav.move(2)
    nav.reconcile(["a", "b"])
    assert nav.selected_id == "b"


def test_escape_after_query_does_not_implicitly_reopen():
    nav = NavigationState()
    nav.reconcile(["a"])
    nav.detail_id = "a"
    browser = TelemetryBrowser(type("Adapter", (), {"draw": lambda *_: None})(), nav)
    browser.handle_key("ESC")
    assert nav.detail_id is None


def test_escape_sequence_adapter_reads_up_from_pty():
    master, slave = pty.openpty()

    class Stream:
        def fileno(self):
            return slave

        def read(self, n):
            return os.read(slave, n).decode()

    adapter = PosixTerminalAdapter(Stream())
    try:
        adapter.begin()
        os.write(master, b"[A")
        assert adapter.read_key(0.2) == "UP"
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_real_pty_split_arrow_delayed():
    master, slave = pty.openpty()

    class Stream:
        def fileno(self):
            return slave

    adapter = PosixTerminalAdapter(Stream())
    try:
        adapter.begin()
        # 1. Send only partial ESC byte
        os.write(master, b"")
        res1 = adapter.read_key(0.01)
        # Should not prematurely consume ESC
        assert res1 is None
        # 2. Delayed remainder arrives
        os.write(master, b"[A")
        res2 = adapter.read_key(0.06)
        assert res2 == "UP"
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_real_pty_standalone_escape_after_ambiguity_window():
    master, slave = pty.openpty()

    class Stream:
        def fileno(self):
            return slave

    adapter = PosixTerminalAdapter(Stream())
    try:
        adapter.begin()
        os.write(master, b"")
        res1 = adapter.read_key(0.01)
        assert res1 is None
        # Wait beyond the 50ms ambiguity window
        time.sleep(0.06)
        res2 = adapter.read_key(0.02)
        assert res2 == "ESC"
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_real_pty_multiple_queued_keys_stream():
    master, slave = pty.openpty()

    class Stream:
        def fileno(self):
            return slave

    adapter = PosixTerminalAdapter(Stream())
    try:
        adapter.begin()
        # Queue text and escape sequence together
        os.write(master, b"jk" + bytes([13]) + b"[B")
        time.sleep(0.02)
        assert adapter.read_key(0.05) == "j"
        assert adapter.read_key(0.05) == "k"
        assert adapter.read_key(0.05) == "ENTER"
        assert adapter.read_key(0.05) == "DOWN"
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_real_pty_eof_graceful():
    master, slave = pty.openpty()

    class Stream:
        def fileno(self):
            return slave

    adapter = PosixTerminalAdapter(Stream())
    try:
        adapter.begin()
        os.close(master)
        assert adapter.read_key(0.05) is None
    finally:
        adapter.end()
        os.close(slave)


def test_real_pty_cbreak_restoration():
    master, slave = pty.openpty()

    class Stream:
        def fileno(self):
            return slave

    adapter = PosixTerminalAdapter(Stream())
    try:
        orig = termios.tcgetattr(slave)
        adapter.begin()
        current = termios.tcgetattr(slave)
        # In cbreak, ICANON and ECHO are cleared
        assert (current[3] & (termios.ECHO | termios.ICANON)) == 0
        adapter.end()
        restored = termios.tcgetattr(slave)
        # Verify canonical modes and control chars restored
        assert (restored[3] & (termios.ECHO | termios.ICANON)) == (orig[3] & (termios.ECHO | termios.ICANON))
        assert restored[6] == orig[6]
    finally:
        os.close(master)
        os.close(slave)


def test_viewport_clipping_and_scrolling():
    console = Console(width=40, height=20, color_system=None)
    content = Text(chr(10).join(f"Row {i}" for i in range(30)))

    # Height 5, scroll 0
    vp0 = Viewport(content, height=5, scroll=0)
    buf0 = io.StringIO()
    c0 = Console(file=buf0, width=40, height=10)
    c0.print(vp0)
    lines0 = [l for l in buf0.getvalue().splitlines() if l.strip()]
    assert len(lines0) == 5
    assert "Row 0" in lines0[0]
    assert "Row 4" in lines0[-1]

    # Height 5, scroll 10
    vp10 = Viewport(content, height=5, scroll=10)
    buf10 = io.StringIO()
    c10 = Console(file=buf10, width=40, height=10)
    c10.print(vp10)
    lines10 = [l for l in buf10.getvalue().splitlines() if l.strip()]
    assert len(lines10) == 5
    assert "Row 10" in lines10[0]
    assert "Row 14" in lines10[-1]


def test_list_viewport_row_budget_60x24_select_30th_chat():
    roots = [
        AppThreadRecord(
            thread_id=f"th-{i:03d}",
            project_id=None,
            title=f"Chat {i:03d} - Very Long Thread Title That Exceeds Normal Terminal Width Extensively",
            default_provider="t3",
            provider_instance_id=None,
            model="gemini-3.8-flash",
            thinking_level=None,
            active_provider_thread_id=None,
            parent_thread_id=None,
            root_thread_id=None,
            relationship_to_parent=None,
            created_at=None,
            updated_at=None,
        )
        for i in range(50)
    ]

    nav = NavigationState()
    nav.reconcile([r.thread_id for r in roots])
    # Select the 30th chat (index 29)
    nav.selected_id = roots[29].thread_id

    layout = _browser_frame(roots, node=None, nav=nav, height=24, width=60)
    buf = io.StringIO()
    console = Console(file=buf, width=60, height=24, force_terminal=True, color_system=None)
    console.print(layout)
    output = buf.getvalue()
    lines = output.splitlines()

    # The layout must not overflow 24 lines
    assert len(lines) == 24
    # The 30th chat must be visible with selection marker ▶
    assert any("▶" in line and "029" in line for line in lines)
    # Long titles must be ellipsized to stay on one row
    assert any("…" in line for line in lines)


def test_breadcrumb_parent_child_grandchild_navigation_and_restoration():
    nav = NavigationState()
    nav.reconcile(["root-1"])
    assert nav.selected_id == "root-1"
    assert nav.detail_id is None

    # 1. Enter root thread -> depth 1
    nav.enter()
    assert nav.detail_id == "root-1"
    assert len(nav.stack) == 1
    screen1 = nav.current_screen
    screen1.title = "Root Thread"
    screen1.child_ids = ["child-1", "child-2"]
    screen1.selected_child_id = "child-1"
    screen1.focus = "activity"
    screen1.activity_offset = 3

    # 2. Tab to switch focus to subagents
    nav.tab()
    assert screen1.focus == "subagents"
    nav.move(1)
    assert screen1.selected_child_id == "child-2"

    # 3. Enter child-2 -> depth 2
    nav.enter()
    assert nav.detail_id == "child-2"
    assert len(nav.stack) == 2
    screen2 = nav.current_screen
    screen2.title = "Child 2"
    screen2.child_ids = ["gc-1"]
    screen2.selected_child_id = "gc-1"
    screen2.focus = "activity"
    screen2.activity_offset = 5

    # 4. Tab and enter gc-1 -> depth 3
    nav.tab()
    assert screen2.focus == "subagents"
    nav.enter()
    assert nav.detail_id == "gc-1"
    assert len(nav.stack) == 3
    screen3 = nav.current_screen
    screen3.title = "Grandchild 1"

    # 5. Escape back to depth 2: exact state restored
    nav.escape()
    assert nav.detail_id == "child-2"
    assert len(nav.stack) == 2
    restored2 = nav.current_screen
    assert restored2.focus == "subagents"
    assert restored2.selected_child_id == "gc-1"
    assert restored2.activity_offset == 5

    # 6. Escape back to depth 1: exact state restored
    nav.escape()
    assert nav.detail_id == "root-1"
    assert len(nav.stack) == 1
    restored1 = nav.current_screen
    assert restored1.focus == "subagents"
    assert restored1.selected_child_id == "child-2"
    assert restored1.activity_offset == 3

    # 7. Escape back to root list: depth 0
    nav.escape()
    assert nav.detail_id is None
    assert len(nav.stack) == 0
    assert nav.selected_id == "root-1"


def test_disappearance_reconciliation_to_nearest_available_ancestor():
    nav = NavigationState()
    nav.reconcile(["root-1"])
    nav.enter()
    nav.current_screen.title = "Root Thread"
    nav.current_screen.child_ids = ["child-1"]
    nav.current_screen.selected_child_id = "child-1"
    nav.current_screen.focus = "subagents"

    nav.enter()
    nav.current_screen.title = "Child 1"
    nav.current_screen.child_ids = ["gc-1"]
    nav.current_screen.selected_child_id = "gc-1"
    nav.current_screen.focus = "subagents"

    nav.enter()
    nav.current_screen.title = "Grandchild 1"
    assert len(nav.stack) == 3

    # Grandchild disappears: reconcile to nearest available ancestor (Child 1)
    available_tree = {"root-1", "child-1"}
    titles = {"root-1": "Root Thread", "child-1": "Child 1"}
    nav.reconcile_tree(available_tree, titles)

    assert len(nav.stack) == 2
    assert nav.detail_id == "child-1"
    assert nav.notice is not None
    assert "Grandchild 1" in nav.notice
    assert "Child 1" in nav.notice

    # Child disappears: reconcile to Root
    nav.reconcile_tree({"root-1"}, {"root-1": "Root Thread"})
    assert len(nav.stack) == 1
    assert nav.detail_id == "root-1"
    assert "Child 1" in nav.notice
    assert "Root Thread" in nav.notice

    # Root disappears: reconcile back to list
    nav.reconcile([])
    assert len(nav.stack) == 0
    assert nav.detail_id is None
    assert "no longer available" in nav.notice


def test_logical_scroll_clamping_prevents_overscroll():
    nav = NavigationState()
    nav.reconcile(["root-1"])
    nav.enter()
    screen = nav.current_screen
    screen.detail_activity_id = "a1"
    screen.max_detail_scroll = 5
    screen.detail_scroll = 0

    # Overscroll downwards by 20 moves
    for _ in range(20):
        nav.move(1)

    # Must be clamped strictly at 5, NOT 20
    assert screen.detail_scroll == 5

    # A single Up move immediately decrements to 4
    nav.move(-1)
    assert screen.detail_scroll == 4


def test_detail_viewport_row_budget_60x24_with_subagents():
    from t3_telemetry.models import ThreadTelemetryNode, TokenMetricsSummary, ModelStep

    child = ThreadTelemetryNode(
        thread_id="child-1",
        title="Immediate Subagent 1",
        driver="antigravity",
        provider_instance_id=None,
        model="gemini-3.8-flash",
        status="running",
        self_metrics=TokenMetricsSummary(input_tokens=1000, step_count=2, duration_seconds=1.0),
        rollup_metrics=TokenMetricsSummary(input_tokens=1000, step_count=2, duration_seconds=1.0),
        steps=[ModelStep(step_index=1, tool_calls=["search"], input_tokens=1000, duration_seconds=1.0)],
    )

    root = ThreadTelemetryNode(
        thread_id="th-root",
        title="Root Thread With Long Name Exceeding Width",
        driver="codex",
        provider_instance_id=None,
        model="gpt-5-codex",
        status="running",
        self_metrics=TokenMetricsSummary(input_tokens=2000, step_count=5, duration_seconds=3.0),
        rollup_metrics=TokenMetricsSummary(input_tokens=3000, step_count=7, duration_seconds=4.0, total_subagents=1),
        steps=[
            ModelStep(step_index=i, tool_calls=[f"step_{i}"], input_tokens=400, duration_seconds=0.6)
            for i in range(1, 6)
        ],
        subagents=[child],
    )

    nav = NavigationState()
    nav.reconcile(["th-root"])
    nav.enter()
    nav.current_screen.title = root.title
    nav.current_screen.child_ids = [child.thread_id]
    nav.current_screen.selected_child_id = child.thread_id
    nav.current_screen.focus = "subagents"

    layout = _browser_frame([], node=root, nav=nav, height=24, width=60)
    buf = io.StringIO()
    console = Console(file=buf, width=60, height=24, force_terminal=True, color_system=None)
    console.print(layout)
    lines = buf.getvalue().splitlines()

    assert len(lines) == 24
    # Immediate subagent must be visible with selection marker ▶ on dedicated tab
    assert any("▶" in line and "Immediate Subagent" in line for line in lines)
    # Border tab has subagents tab active
    assert any("3 ● Subagents 1" in line for line in lines)

    # In overview, subagents table is not in body
    nav.current_screen.focus = "overview"
    layout_ov = _browser_frame([], node=root, nav=nav, height=24, width=60)
    buf_ov = io.StringIO()
    Console(file=buf_ov, width=60, height=24, force_terminal=True, color_system=None).print(layout_ov)
    lines_ov = buf_ov.getvalue().splitlines()
    assert len(lines_ov) == 24
    assert not any("Immediate Subagent" in line for line in lines_ov)
    assert any("Subagents 1" in line for line in lines_ov)


# --- Task 5: Live loop context history integration, navigation retention & summary isolation ---

from pathlib import Path
import json
import sqlite3
import pytest
from t3_telemetry.cli import build_parser, run_live_loop
from t3_telemetry.context_history import ContextHistoryStore, make_agent_key
def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE orchestration_v2_projection_threads (
        thread_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        title TEXT NOT NULL,
        default_provider TEXT NOT NULL,
        runtime_mode TEXT NOT NULL,
        interaction_mode TEXT NOT NULL,
        active_provider_thread_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        archived_at TEXT,
        deleted_at TEXT,
        payload_json TEXT NOT NULL,
        provider_instance_id TEXT
    );

    CREATE TABLE orchestration_v2_projection_provider_threads (
        provider_thread_id TEXT PRIMARY KEY,
        thread_id TEXT,
        owner_node_id TEXT,
        provider TEXT NOT NULL,
        provider_session_id TEXT,
        status TEXT NOT NULL,
        first_run_ordinal INTEGER,
        last_run_ordinal INTEGER,
        updated_at TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        driver TEXT,
        provider_instance_id TEXT
    );

    CREATE TABLE orchestration_v2_projection_provider_turns (
        provider_turn_id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        provider_thread_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        run_attempt_id TEXT,
        ordinal INTEGER NOT NULL,
        status TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        payload_json TEXT NOT NULL
    );

    CREATE TABLE orchestration_v2_projection_subagents (
        subagent_id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        run_id TEXT,
        parent_node_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        provider_thread_id TEXT,
        child_thread_id TEXT,
        origin TEXT NOT NULL,
        status TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        updated_at TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        driver TEXT,
        provider_instance_id TEXT,
        completion_delivery_state TEXT
    );
    """)


def setup_test_db(db_path: Path):
    conn = sqlite3.connect(db_path)
    create_schema(conn)
    return conn


class CaptureLive:
    def __init__(self):
        self.updates = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def update(self, renderable, refresh=True):
        self.updates.append(renderable)


class ScriptedAdapter(TerminalAdapter):
    def __init__(self, actions, initial_size=(24, 80)):
        self.actions = list(actions)
        self.current_size = initial_size
        self.began = False
        self.ended = False

    def begin(self):
        self.began = True

    def end(self):
        self.ended = True

    def size(self):
        return self.current_size

    def read_key(self, timeout):
        if not self.actions:
            return "q"
        action = self.actions.pop(0)
        if isinstance(action, tuple):
            self.current_size, key = action
            return key
        if isinstance(action, BaseException):
            raise action
        return action


def seed_store(path, rows):
    from t3_telemetry.store import TelemetryStore, SessionRecord, StepRecord
    store = TelemetryStore(path)
    try:
        for thread_id, tokens in rows:
            key = "session:" + thread_id
            store.upsert_sessions([SessionRecord(key, "claude", key)])
            store.upsert_steps([StepRecord(key, "event", "2026-11-03T10:00:00Z", input_tokens=tokens)])
            store.replace_t3_graph([], [{"session_key": key, "thread_id": thread_id}])
    finally:
        store.close()


def test_live_loop_context_history_retention_across_rebuilds(tmp_path: Path):
    db_file = tmp_path / "statev2.sqlite"
    conn = setup_test_db(db_file)

    th_payload = {"modelSelection": {"model": "claude-3-7-sonnet"}, "lineage": {"parentThreadId": None}}
    conn.execute("""
    INSERT INTO orchestration_v2_projection_threads
    (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
     active_provider_thread_id, created_at, updated_at, deleted_at, payload_json, provider_instance_id)
    VALUES ('th-root', 'proj', 'Root Thread', 'claudeAgent', 'full-access', 'default',
            'pt-root', '2026-11-03T10:00:00Z', '2026-11-03T10:00:00Z', NULL,
            ?, 'claude_inst')
    """, (json.dumps(th_payload),))

    pt_payload = {
        "nativeThreadRef": {"driver": "claudeAgent", "nativeId": "c-1"},
        "contextUsage": {"usedTokens": 10000, "maxTokens": 200000}
    }
    conn.execute("""
    INSERT INTO orchestration_v2_projection_provider_threads
    (provider_thread_id, thread_id, owner_node_id, provider, status, updated_at, payload_json, driver, provider_instance_id)
    VALUES ('pt-root', 'th-root', 'th-root', 'claudeAgent', 'running', '2026-11-03T10:00:00Z', ?, 'claudeAgent', 'claude_inst')
    """, (json.dumps(pt_payload),))
    conn.commit()

    seed_store(tmp_path / "store.sqlite", [("th-root", 10000)])
    history_store = ContextHistoryStore()
    args = build_parser().parse_args(["--store", str(tmp_path / "store.sqlite"), "--no-store", "--t3-dir", str(tmp_path), "--interval", "0.01"])
    adapter = ScriptedAdapter(["q"])

    # First run: 1 poll -> records 10,000 tokens
    run_live_loop(args, _adapter=adapter, _max_iterations=1, _live_cls=lambda **kw: CaptureLive(), _history_store=history_store)
    agent_key = ("th-root", "pt-root")
    samples1 = history_store.get(agent_key)
    assert {sample.used_tokens for sample in samples1} == {10000}

    # Simulate provider thread updating context to 25,000 tokens in database
    pt_payload2 = {
        "nativeThreadRef": {"driver": "claudeAgent", "nativeId": "c-1"},
        "contextUsage": {"usedTokens": 25000, "maxTokens": 200000}
    }
    conn.execute("""
    UPDATE orchestration_v2_projection_provider_threads
    SET payload_json = ?, updated_at = '2026-11-03T10:01:00Z'
    WHERE provider_thread_id = 'pt-root'
    """, (json.dumps(pt_payload2),))
    conn.commit()
    conn.close()

    from t3_telemetry.store import TelemetryStore, StepRecord
    store = TelemetryStore(tmp_path / "store.sqlite")
    store.upsert_steps([StepRecord("session:th-root", "event2", "2026-11-03T10:01:00Z", input_tokens=25000)])
    store.close()

    # Second run: another poll with same persistent history_store across snapshot/cache rebuild
    adapter2 = ScriptedAdapter(["q"])
    run_live_loop(args, _adapter=adapter2, _max_iterations=1, _live_cls=lambda **kw: CaptureLive(), _history_store=history_store)

    samples2 = history_store.get(agent_key)
    # Both 10,000 and 25,000 are retained in history store across rebuilds!
    assert {sample.used_tokens for sample in samples2} == {10000, 25000}


def test_navigation_retention_reopening_screen_preserves_context_history(tmp_path: Path):
    db_file = tmp_path / "statev2.sqlite"
    conn = setup_test_db(db_file)

    for idx, (tid, ptid, tok) in enumerate([("th-a", "pt-a", 12000), ("th-b", "pt-b", 34000)]):
        th_payload = {"modelSelection": {"model": "claude-3-7-sonnet"}, "lineage": {"parentThreadId": None}}
        conn.execute("""
        INSERT INTO orchestration_v2_projection_threads
        (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
         active_provider_thread_id, created_at, updated_at, deleted_at, payload_json, provider_instance_id)
        VALUES (?, 'proj', ?, 'claudeAgent', 'full-access', 'default', ?,
                '2026-11-03T10:00:00Z', ?, NULL, ?, 'claude_inst')
        """, (tid, f"Thread {tid.upper()}", ptid, f"2026-11-03T10:0{idx}:00Z", json.dumps(th_payload)))

        pt_payload = {
            "nativeThreadRef": {"driver": "claudeAgent", "nativeId": f"c-{tid}"},
            "contextUsage": {"usedTokens": tok, "maxTokens": 200000}
        }
        conn.execute("""
        INSERT INTO orchestration_v2_projection_provider_threads
        (provider_thread_id, thread_id, owner_node_id, provider, status, updated_at, payload_json, driver, provider_instance_id)
        VALUES (?, ?, ?, 'claudeAgent', 'running', ?, ?, 'claudeAgent', 'claude_inst')
        """, (ptid, tid, tid, f"2026-11-03T10:0{idx}:00Z", json.dumps(pt_payload)))
    conn.commit()
    conn.close()

    seed_store(tmp_path / "store.sqlite", [("th-a", 12000), ("th-b", 34000)])
    history_store = ContextHistoryStore()
    args = build_parser().parse_args(["--store", str(tmp_path / "store.sqlite"), "--no-store", "--t3-dir", str(tmp_path), "--interval", "10.0"])

    # Navigation actions:
    # 1. ENTER (open Thread A detail)
    # 2. ESC (back to list)
    # 3. DOWN (select Thread B)
    # 4. ENTER (open Thread B detail)
    # 5. ESC (back to list)
    # 6. UP (select Thread A)
    # 7. ENTER (reopen Thread A detail)
    # 8. q (quit)
    actions = ["ENTER", "ESC", "DOWN", "ENTER", "ESC", "UP", "ENTER", "q"]
    adapter = ScriptedAdapter(actions)
    capture = CaptureLive()

    run_live_loop(args, _adapter=adapter, _live_cls=lambda **kw: capture, _history_store=history_store)

    # Both threads have their context history in the persistent history store
    key_a = ("th-a", "pt-a")
    key_b = ("th-b", "pt-b")
    assert len(history_store.get(key_a)) >= 1
    assert history_store.get(key_a)[0].used_tokens == 12000
    assert len(history_store.get(key_b)) >= 1
    assert history_store.get(key_b)[0].used_tokens == 34000




def test_avoid_timestamp_only_observation_causing_redraw_every_unchanged_poll(tmp_path: Path):
    db_file = tmp_path / "statev2.sqlite"
    conn = setup_test_db(db_file)

    th_payload = {"modelSelection": {"model": "claude-3-7-sonnet"}, "lineage": {"parentThreadId": None}}
    conn.execute("""
    INSERT INTO orchestration_v2_projection_threads
    (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
     active_provider_thread_id, created_at, updated_at, deleted_at, payload_json, provider_instance_id)
    VALUES ('th-1', 'proj', 'Thread 1', 'claudeAgent', 'full-access', 'default',
            'pt-1', '2026-11-03T10:00:00Z', '2026-11-03T10:00:00Z', NULL,
            ?, 'claude_inst')
    """, (json.dumps(th_payload),))

    pt_payload = {
        "nativeThreadRef": {"driver": "claudeAgent", "nativeId": "c-1"},
        "contextUsage": {"usedTokens": 15000, "maxTokens": 200000}
    }
    conn.execute("""
    INSERT INTO orchestration_v2_projection_provider_threads
    (provider_thread_id, thread_id, owner_node_id, provider, status, updated_at, payload_json, driver, provider_instance_id)
    VALUES ('pt-1', 'th-1', 'th-1', 'claudeAgent', 'running', '2026-11-03T10:00:00Z', ?, 'claudeAgent', 'claude_inst')
    """, (json.dumps(pt_payload),))
    conn.commit()
    conn.close()

    args = build_parser().parse_args(["--no-store", "--t3-dir", str(tmp_path), "--interval", "0.01"])
    adapter = ScriptedAdapter(["q"])
    capture = CaptureLive()

    t = 0.0

    def clock():
        nonlocal t
        t += 0.05
        return t

    # Run for 3 poll iterations where data in database is unchanged
    code = run_live_loop(args, _adapter=adapter, _clock=clock, _max_iterations=3, _live_cls=lambda **kw: capture)
    assert code == 0
    # Initial render drew the frame once. Because context observations in poll 2 and 3 were unchanged,
    # signature did not change, avoiding timestamp-only observations causing redraw every unchanged poll!
    assert len(capture.updates) == 1


def test_graph_correction_repaints_with_unchanged_count_and_peak(monkeypatch):
    from t3_telemetry.models import ThreadTelemetryNode, ContextSample
    from types import SimpleNamespace
    from t3_telemetry import cli
    monkeypatch.setattr(cli, "UsageCache", lambda **kw: _EmptyUsageCache())

    root = SimpleNamespace(active_provider_thread_id=None, thread_id="root", title="Root", model="model",
                           parent_thread_id=None, deleted_at=None,
                           updated_at="2026-11-03T10:00:00Z", created_at=None)
    snapshot = SimpleNamespace(provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, threads={"root": root},
                               get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    builds = 0

    def build(*args, **kwargs):
        nonlocal builds
        builds += 1
        return ThreadTelemetryNode(
            thread_id="root", title="Root", driver="codex",
            provider_instance_id="codex", model="model", context_used_tokens=10000,
            context_samples=[ContextSample(source_id="first", used_tokens=1000),
                             ContextSample(source_id="middle", used_tokens=5000 if builds == 1 else 8000),
                             ContextSample(source_id="last", used_tokens=10000)],
        )

    monkeypatch.setattr(cli, "build_thread_node", build)
    tick = 0.0

    def clock():
        nonlocal tick
        tick += 0.05
        return tick

    capture = CaptureLive()
    adapter = ScriptedAdapter([None, None, None])
    args = build_parser().parse_args(["--no-store", "--interval", "0.01"])
    assert run_live_loop(args, _adapter=adapter, _clock=clock, _max_iterations=3,
                         _live_cls=lambda **kw: capture) == 0
    assert builds == 3
    assert len(capture.updates) == 2


@pytest.mark.parametrize("change", ["metrics", "tool", "child", "limit", "provenance", "turn", "tool_detail", "context"])
def test_live_values_repaint_without_row_count_changes(monkeypatch, change):
    from types import SimpleNamespace
    from t3_telemetry import cli
    monkeypatch.setattr(cli, "UsageCache", lambda **kw: _EmptyUsageCache())
    from t3_telemetry.models import ThreadTelemetryNode, ModelStep, TurnMetrics, ToolCallDetail, RecordedText

    root = SimpleNamespace(active_provider_thread_id=None, thread_id="root", title="Root", model="model",
                           parent_thread_id=None, deleted_at=None,
                           updated_at="2026-11-03T10:00:00Z", created_at=None)
    snapshot = SimpleNamespace(provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, threads={"root": root}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    builds = 0

    def build(*args, **kwargs):
        nonlocal builds
        builds += 1
        node = ThreadTelemetryNode(
            thread_id="root", title="Root", driver="codex", provider_instance_id="codex",
            model="model", steps=[ModelStep(step_index=1, tool_calls=["read_file"])],
            current_turn_metrics=TurnMetrics(),
            subagents=[ThreadTelemetryNode(thread_id="child", title="Child", driver="codex",
                                          provider_instance_id="codex", model="model", status="running")],
        )
        if builds > 1:
            if change == "metrics":
                node.self_metrics.input_tokens = 2500
            elif change == "tool":
                node.steps[0].tool_calls = ["run_command"]
            elif change == "child":
                node.subagents[0].status = "completed"
            elif change == "limit":
                node.context_limit = 200000
            elif change == "provenance":
                node.context_uncertainty = True
            elif change == "turn":
                node.current_turn_metrics.output_tokens = 200
            elif change == "tool_detail":
                node.steps[0].tool_details = [ToolCallDetail(name="read_file", fields={"path": "src/b.py"})]
            elif change == "context":
                node.steps[0].context_texts = [RecordedText(role="user", text="new prompt")]
        return node

    monkeypatch.setattr(cli, "build_thread_node", build)
    tick = 0.0

    def clock():
        nonlocal tick
        tick += 0.05
        return tick

    capture = CaptureLive()
    args = build_parser().parse_args(["--no-store", "--interval", "0.01"])
    assert run_live_loop(args, _adapter=ScriptedAdapter([None, None, None]), _clock=clock,
                         _max_iterations=3, _live_cls=lambda **kw: capture) == 0
    assert builds == 3
    assert len(capture.updates) == 2


# --- Activity selection, detail screen, and list visibility ---


def _activity_step(i, **kw):
    from t3_telemetry.models import ModelStep

    return ModelStep(step_index=i, source="main", tool_calls=[f"tool_{i}"], input_tokens=100,
                     output_tokens=50, duration_seconds=1.0, **kw)


def _activity_node(n_steps=12, n_children=5, steps=None):
    from t3_telemetry.models import ThreadTelemetryNode

    kids = [
        ThreadTelemetryNode(thread_id=f"c{i}", title=f"Child {i}", driver="claude",
                            provider_instance_id="x", model="m", status="running")
        for i in range(1, n_children + 1)
    ]
    return ThreadTelemetryNode(
        thread_id="th", title="Parent", driver="claude", provider_instance_id="x", model="m",
        status="running", steps=steps if steps is not None else [_activity_step(i) for i in range(1, n_steps + 1)],
        subagents=kids,
    )


def _open_overview(node):
    nav = NavigationState()
    nav.reconcile([node.thread_id])
    nav.enter()
    nav.current_screen.focus = "activity"
    nav.current_screen.child_ids = [c.thread_id for c in node.subagents]
    nav.current_screen.selected_child_id = node.subagents[0].thread_id if node.subagents else None
    return nav


def _render_lines(node, nav, height, width, max_steps=50):
    buf = io.StringIO()
    layout = _browser_frame([node], node=node, nav=nav, height=height, width=width, max_steps=max_steps)
    Console(file=buf, width=width, height=height, color_system=None).print(layout)
    lines = buf.getvalue().splitlines()
    assert len(lines) == height
    return lines


@pytest.mark.parametrize("height,width", [(30, 100), (24, 60), (40, 120)])
def test_child_selection_is_visible_after_every_key_across_all_children(height, width):
    node = _activity_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, height, width)
    browser.handle_key("TAB")
    assert nav.current_screen.focus == "subagents"

    visible_rows_seen = set()
    for expected in range(1, 6):
        lines = _render_lines(node, nav, height, width)
        assert any("▶" in line and f"Child {expected}" in line for line in lines), (expected, lines)
        visible_rows_seen.add(sum(1 for line in lines if "Child " in line and "0.0s" in line))
        browser.handle_key("DOWN")
    # Tall sizes expand the list to show all five rows.
    if height >= 30:
        assert visible_rows_seen == {5}
    for expected in range(5, 0, -1):
        browser.handle_key("UP") if expected < 5 else None
        lines = _render_lines(node, nav, height, width)
        assert any("▶" in line and f"Child {expected}" in line for line in lines)


@pytest.mark.parametrize("height,width", [(30, 100), (24, 60)])
def test_activity_selection_is_visible_and_range_label_tracks_window(height, width):
    node = _activity_node(n_steps=12, n_children=0)
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    lines = _render_lines(node, nav, height, width)
    assert any("▶" in line and "tool_12" in line for line in lines)  # defaults to the latest entry
    assert any("of 12" in line and "Activity" in line for line in lines)
    for step in range(11, 0, -1):
        browser.handle_key("k")
        lines = _render_lines(node, nav, height, width)
        assert any("▶" in line and f"tool_{step}" in line and f"#{step}" in line for line in lines), step
    for step in range(2, 13):
        browser.handle_key("j")
        lines = _render_lines(node, nav, height, width)
        assert any("▶" in line and f"tool_{step}" in line for line in lines), step


def test_enter_dispatches_strictly_by_focus():
    node = _activity_node(n_steps=3, n_children=2)
    nav = _open_overview(node)
    _render_lines(node, nav, 30, 100)
    screen = nav.current_screen
    assert screen.focus == "activity" and screen.selected_child_id == "c1"

    nav.enter()  # activity focus must not open the selected child
    assert nav.detail_id == "th" and len(nav.stack) == 1
    assert screen.detail_activity_id == screen.selected_activity_id
    nav.enter()  # ordinary activity detail ignores Enter
    assert len(nav.stack) == 1 and screen.detail_activity_id is not None
    nav.tab()  # and Tab
    assert screen.focus == "activity"
    nav.escape()
    assert screen.detail_activity_id is None and len(nav.stack) == 1

    nav.tab()
    nav.enter()
    assert nav.detail_id == "c1" and len(nav.stack) == 2


def test_activity_detail_opens_selected_entry_scrolls_and_escape_restores_overview():
    steps = [_activity_step(i) for i in range(1, 13)]
    steps[4].tool_calls = [f"long_tool_name_{k}" for k in range(40)]
    node = _activity_node(steps=steps, n_children=3)
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    screen = nav.current_screen
    _render_lines(node, nav, 24, 60)
    browser.handle_key("TAB")
    browser.handle_key("DOWN")
    browser.handle_key("TAB")
    browser.handle_key("TAB")  # back to activity
    for _ in range(7):
        browser.handle_key("UP")  # select step 5
    before = _render_lines(node, nav, 24, 60)
    saved = (screen.focus, screen.selected_activity_id, screen.activity_offset,
             screen.selected_child_id, screen.child_scroll)

    browser.handle_key("ENTER")
    assert len(nav.stack) == 1 and nav.detail_id == "th"
    lines = _render_lines(node, nav, 24, 60)
    text = "\n".join(lines)
    assert "Activity detail" in text and "Model step #5" in text
    assert "Child 2" not in text
    assert screen.max_detail_scroll > 0 and screen.detail_scroll == 0

    browser.handle_key("TAB")  # from the action list to page scrolling
    for _ in range(100):
        browser.handle_key("j")
    assert screen.detail_scroll == screen.max_detail_scroll
    scrolled = "\n".join(_render_lines(node, nav, 24, 60))
    assert scrolled != text and "Source " in scrolled
    browser.handle_key("k")
    assert screen.detail_scroll == screen.max_detail_scroll - 1
    assert screen.selected_activity_id == saved[1]  # detail scroll never moved list selection

    browser.handle_key("ESC")
    assert (screen.focus, screen.selected_activity_id, screen.activity_offset,
            screen.selected_child_id, screen.child_scroll) == saved
    assert len(nav.stack) == 1 and screen.detail_activity_id is None
    assert _render_lines(node, nav, 24, 60) == before


def test_activity_identity_is_stable_across_updates_and_removal():
    from t3_telemetry.activity import build_activity_entries

    node = _activity_node(n_steps=5, n_children=0)
    nav = _open_overview(node)
    screen = nav.current_screen
    _render_lines(node, nav, 30, 100)
    ids = [e.entry_id for e in build_activity_entries(node, 50)]
    assert len(set(ids)) == 5
    screen.selected_activity_id = ids[2]

    # New entries and changed values keep the selected ID and do not redirect it
    node.steps.append(_activity_step(6))
    node.steps[2].input_tokens = 999
    _render_lines(node, nav, 30, 100)
    assert screen.selected_activity_id == ids[2]

    # Window sliding (--max-steps) keeps identity by ID, not position
    assert build_activity_entries(node, 3)[0].entry_id == ids[3]

    # Removing the selected entry reconciles to the nearest remaining entry
    del node.steps[2]
    lines = _render_lines(node, nav, 30, 100)
    assert screen.selected_activity_id == ids[3]
    assert any("▶" in line and "tool_4" in line for line in lines)

    # An open detail whose entry disappears closes with a notice instead of crashing
    nav.enter()
    assert screen.detail_activity_id == ids[3]
    del node.steps[2]
    _render_lines(node, nav, 30, 100)
    assert screen.detail_activity_id is None
    assert nav.notice and "no longer available" in nav.notice
    assert nav.detail_id == "th" and len(nav.stack) == 1  # node identity untouched

    node.steps.clear()
    lines = _render_lines(node, nav, 30, 100)
    assert screen.selected_activity_id is None
    assert any("No recorded activity" in line for line in lines)


def test_activity_identity_uses_provider_turn_id_and_agent_not_position():
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep

    a = _activity_node(steps=[ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1")], n_children=0)
    b = _activity_node(steps=[ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1")], n_children=0)
    b.thread_id = "other"
    b.active_provider_thread_id = "prov-b"
    ea, eb = build_activity_entries(a)[0], build_activity_entries(b)[0]
    assert ea.entry_id != eb.entry_id and "pt-1" in ea.entry_id
    assert ea.accounting_scope == "provider turn" and ea.detail is a.steps[0]
    assert ea.child_thread_id is None


def test_running_turn_without_usage_is_not_shown_as_zero_tokens():
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep

    running = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="p", status="running")
    done = ModelStep(step_index=2, activity_kind="provider_turn", provider_turn_id="q", status="completed")
    node = _activity_node(steps=[running, done], n_children=0)
    first, second = build_activity_entries(node)
    assert first.total_tokens is None
    assert second.total_tokens == 0


def test_live_loop_activity_keys_do_not_read_data(monkeypatch):
    from types import SimpleNamespace
    from t3_telemetry import cli
    monkeypatch.setattr(cli, "UsageCache", lambda **kw: _EmptyUsageCache())

    root = SimpleNamespace(active_provider_thread_id=None, thread_id="th", title="Parent", model="m", parent_thread_id=None,
                           deleted_at=None, updated_at="2026-11-03T10:00:00Z", created_at=None)
    snapshot = SimpleNamespace(provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, threads={"th": root}, get_provider_thread=lambda _: None)
    reads = 0
    builds = 0

    def read(_):
        nonlocal reads
        reads += 1
        return snapshot

    def build(*args, **kwargs):
        nonlocal builds
        builds += 1
        return _activity_node()

    monkeypatch.setattr(cli, "read_t3_state", read)
    monkeypatch.setattr(cli, "build_thread_node", build)
    tick = 0.0

    def clock():
        nonlocal tick
        tick += 0.001
        return tick

    keys = ["ENTER", "k", "k", "ENTER", "j", "j", "ESC", "TAB", "j", "j", "j", "TAB", "ENTER", "ESC",
            (( 20, 50), "j"), "UP"]
    capture = CaptureLive()
    args = build_parser().parse_args(["--no-store", "--interval", "1000"])
    assert run_live_loop(args, _adapter=ScriptedAdapter(keys, initial_size=(30, 100)), _clock=clock,
                         _max_iterations=5, _live_cls=lambda **kw: capture) == 0
    assert reads == 1 and builds == 1
    assert len(capture.updates) > len(keys) // 2


def test_focus_stays_on_overview_when_subagents_disappear():
    from t3_telemetry.activity import build_activity_entries

    node = _activity_node()
    nav = _open_overview(node)
    nav.sync_activities([e.entry_id for e in build_activity_entries(node, 50)])
    nav.tab()
    nav.tab()
    assert nav.current_screen.focus == "overview"

    node.subagents.clear()
    nav.sync_children([c.thread_id for c in node.subagents])
    screen = nav.current_screen
    assert screen.focus == "overview"
    last = screen.selected_activity_id
    nav.move(-1)
    assert screen.selected_activity_id == last
    nav.tab()
    nav.enter()
    assert screen.detail_activity_id == screen.selected_activity_id


# --- Recorded context in activity titles and detail screens ---


def _detail_text(step, node=None, **kwargs):
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    node = node or ThreadTelemetryNode(thread_id="th", title="T", driver="codex",
                                       provider_instance_id="codex", model="m", steps=[step])
    entry = build_activity_entries(node)[0]
    return entry, "\n".join(line.plain for line in build_activity_detail_lines(entry, node, **kwargs))


def _span_is_dim(line, needle):
    """True when the text `needle` in a (possibly boxed) line renders dim."""
    start = line.plain.index(needle)
    end = start + len(needle)
    if line.style == "dim":
        return True
    return any(str(span.style) == "dim" and span.start <= start and span.end >= end for span in line.spans)


def _box_flat(text):
    """Box contents joined into one string, with borders stripped, so wrapped text reads contiguously."""
    return " ".join(line.strip(" │") for line in text.splitlines())


def test_recorded_command_gives_title_and_inspectable_details():
    from t3_telemetry.models import ModelStep, ToolCallDetail

    step = ModelStep(step_index=3, tool_calls=["run_command", "view_file"], tool_details=[
        ToolCallDetail(name="run_command", fields={"command": "uv run pytest", "cwd": "/repo"}),
        ToolCallDetail(name="view_file", fields={"path": "src/app.py"}),
    ])
    entry, text = _detail_text(step)
    assert entry.title == "Run command · uv run pytest (+1 more) · #3"
    assert "[Run] uv run pytest" in text
    assert "[Read] src/app.py" in text
    assert "Source " in text


def test_name_only_and_undescribed_turn_fallbacks():
    from t3_telemetry.models import ModelStep

    entry, text = _detail_text(ModelStep(step_index=2, tool_calls=["run_command"]))
    assert entry.title == "run_command · details unavailable · #2"
    turn = ModelStep(step_index=4, activity_kind="provider_turn", provider_turn_id="pt", input_tokens=5, thinking_tokens=10)
    entry, text = _detail_text(turn)
    assert entry.title == "Provider turn #4 · action details unavailable"
    assert "No actions recorded for this turn." in text
    assert "Source " in text


def test_control_characters_neutralized_in_title_and_detail():
    from t3_telemetry.models import ModelStep, RecordedText, ToolCallDetail

    step = ModelStep(step_index=1, tool_calls=["run_command"], tool_details=[
        ToolCallDetail(name="run_command", fields={"command": "echo \x1b[31mred\nnext\x07"}),
    ], context_texts=[RecordedText(role="user", text="ok\x1b]0;title\x07\nline2\x9b")])
    entry, text = _detail_text(step)
    assert "\x1b" not in entry.title and "\n" not in entry.title
    assert "\\x1b[31mred next\\x07" in entry.title
    assert "\x1b" not in text and "\x07" not in text and "\x9b" not in text
    assert "\\x1b]0;title" in text and "line2" in text


def test_truncated_text_is_marked():
    from t3_telemetry.models import ModelStep, RecordedText, ToolCallDetail

    step = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt",
                     tool_details=[ToolCallDetail(name="view_file", fields={"path": "a" * 10}, truncated=["path"])],
                     tool_calls=["view_file"],
                     context_texts=[RecordedText(role="user", text="long prompt", truncated=True)])
    entry, text = _detail_text(step)
    assert entry.title.endswith("aaaaaaaaaa… · #1")
    assert "(truncated)" in text and "─ Execution Story" in text


def test_prompt_section_collapsed_and_expanded_ten_lines():
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, RecordedText, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    prompt_lines = [f"line {i}" for i in range(1, 11)]
    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-1",
        context_texts=[RecordedText(role="user", text="\n".join(prompt_lines))],
    )
    node = ThreadTelemetryNode(thread_id="th", title="T", driver="codex",
                               provider_instance_id="codex", model="m", steps=[step])
    entry = build_activity_entries(node)[0]

    # Collapsed rendering (default prompt_expanded=False)
    lines_collapsed = build_activity_detail_lines(entry, node, prompt_expanded=False)
    text_collapsed = "\n".join(line.plain for line in lines_collapsed)

    # Section order: header -> Resource & Reasoning -> Tokens -> Execution Story -> Details
    rr_idx = text_collapsed.index("─ Resource & Reasoning")
    tokens_idx = text_collapsed.index("─ Tokens")
    story_idx = text_collapsed.index("─ Execution Story")
    details_idx = text_collapsed.index("─ Details")
    assert 0 < rr_idx < tokens_idx < story_idx < details_idx

    assert "  line 1" in text_collapsed
    assert "  line 2" in text_collapsed
    assert "  line 3" in text_collapsed
    assert "  … 7 more lines · P to expand" in text_collapsed
    assert "  line 4" not in text_collapsed
    assert "  line 10" not in text_collapsed

    hint_line = next(l for l in lines_collapsed if "more lines" in l.plain)
    assert _span_is_dim(hint_line, "… 7 more lines · P to expand")

    # Expanded rendering (prompt_expanded=True)
    lines_expanded = build_activity_detail_lines(entry, node, prompt_expanded=True)
    text_expanded = "\n".join(line.plain for line in lines_expanded)

    assert 0 < text_expanded.index("─ Resource & Reasoning") < text_expanded.index("─ Tokens") < text_expanded.index("─ Execution Story") < text_expanded.index("─ Details")
    for i in range(1, 11):
        assert f"  line {i}" in text_expanded
    assert "more lines · P to expand" not in text_expanded


def test_prompt_section_no_section_without_prompt():
    from t3_telemetry.models import ModelStep, RecordedText

    # 1. No context_texts
    step1 = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1")
    _, text1 = _detail_text(step1)
    assert "─ Prompt" not in text1
    assert "─ Execution Story" in text1 and "─ Details" in text1

    # 2. Empty context_texts
    step2 = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-2", context_texts=[])
    _, text2 = _detail_text(step2)
    assert "─ Prompt" not in text2

    # 3. Only assistant context_texts (no user role)
    step3 = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-3",
                      context_texts=[RecordedText(role="assistant", text="assistant reply")])
    _, text3 = _detail_text(step3)
    assert "─ Prompt" not in text3

    # 4. User role with empty text
    step4 = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-4",
                      context_texts=[RecordedText(role="user", text="")])
    _, text4 = _detail_text(step4)
    assert "─ Prompt" not in text4


def test_prompt_section_truncation_collapsed_and_expanded():
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, RecordedText, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    # Collapsed with truncated=True and <= 3 lines
    short_step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-1",
        context_texts=[RecordedText(role="user", text="short prompt 1\nshort prompt 2", truncated=True)],
    )
    node_short = ThreadTelemetryNode(thread_id="th", title="T", driver="codex", provider_instance_id="codex", model="m", steps=[short_step])
    entry_short = build_activity_entries(node_short)[0]
    lines_short_col = build_activity_detail_lines(entry_short, node_short, prompt_expanded=False)
    text_short_col = "\n".join(l.plain for l in lines_short_col)
    assert "  short prompt 1" in text_short_col
    assert "  short prompt 2" in text_short_col
    assert "  … (truncated)" in text_short_col
    assert "more lines · P to expand" not in text_short_col
    trunc_line = next(l for l in lines_short_col if "(truncated)" in l.plain)
    assert _span_is_dim(trunc_line, "… (truncated)")

    # Expanded with truncated=True and 10 lines
    long_lines = [f"line {i}" for i in range(1, 11)]
    long_step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-2",
        context_texts=[RecordedText(role="user", text="\n".join(long_lines), truncated=True)],
    )
    node_long = ThreadTelemetryNode(thread_id="th", title="T", driver="codex", provider_instance_id="codex", model="m", steps=[long_step])
    entry_long = build_activity_entries(node_long)[0]
    lines_long_exp = build_activity_detail_lines(entry_long, node_long, prompt_expanded=True)
    text_long_exp = "\n".join(l.plain for l in lines_long_exp)
    for i in range(1, 11):
        assert f"  line {i}" in text_long_exp
    assert "  … (truncated)" in text_long_exp
    assert "more lines · P to expand" not in text_long_exp
    trunc_line_exp = next(l for l in lines_long_exp if "(truncated)" in l.plain)
    assert _span_is_dim(trunc_line_exp, "… (truncated)")


def test_prompt_section_picks_first_user_role():
    from t3_telemetry.models import ModelStep, RecordedText

    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-1",
        context_texts=[
            RecordedText(role="system", text="system prompt"),
            RecordedText(role="user", text="first user prompt"),
            RecordedText(role="assistant", text="assistant reply"),
            RecordedText(role="user", text="second user prompt"),
        ],
    )
    _, text = _detail_text(step)
    assert "  first user prompt" in text
    assert "system prompt" not in text
    assert "second user prompt" not in text


def test_provider_turn_prompt_title_and_usage_labels():
    from t3_telemetry.models import ModelStep, RecordedText

    turn = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt", status="running",
                     usage_status="unavailable", usage_provenance="unavailable",
                     context_texts=[RecordedText(role="user", text="Fix the\nbug")])
    entry, text = _detail_text(turn)
    assert entry.title == "Prompt · Fix the bug · #1"
    assert entry.total_tokens is None and "usage unavailable" in text
    zero = ModelStep(step_index=2, activity_kind="provider_turn", provider_turn_id="pz")
    entry, text = _detail_text(zero)
    assert entry.total_tokens == 0
    assert next(line for line in text.splitlines() if line.strip(" │").startswith("Total")).strip(" │").split() == ["Total", "0"]
    fb = ModelStep(step_index=3, activity_kind="provider_turn", provider_turn_id="pf", input_tokens=9,
                   usage_provenance="cumulative_fallback")
    entry, text = _detail_text(fb)
    assert entry.usage_provenance == "cumulative_fallback" and "cumulative thread usage fallback" in text


def test_activity_tokens_cell_marks_approximate_totals():
    from t3_telemetry.models import ModelStep
    from t3_telemetry.ui import activity_tokens_cell

    def cell(**kw):
        step = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt", status="completed",
                         input_tokens=1000, **kw)
        return activity_tokens_cell(_detail_text(step)[0])

    assert not cell(usage_status="complete", usage_provenance="exact").endswith("~")
    assert cell(usage_status="complete", usage_provenance="cumulative_fallback").endswith("~")
    assert cell(usage_status="partial", usage_provenance="exact").endswith("~")
    assert cell(usage_status="unavailable", usage_provenance="unavailable") == "—"


def _launch_node():
    from t3_telemetry.models import SubagentLaunch

    node = _activity_node(n_steps=3, n_children=2)
    for i, step in enumerate(node.steps):
        step.started_at = f"2026-11-03T10:0{i}:00Z"
    node.launches = [
        SubagentLaunch(launch_id="subagent:s1", title="review the diff", origin="app_owned", status="running",
                       child_thread_id="c2", child_present=True, launched_at="2026-11-03T10:00:30Z",
                       launch_time_source="subagent record start", sources=["A", "B"]),
        SubagentLaunch(launch_id="subagent:s9", title="lost child", origin="app_owned", status="failed",
                       child_thread_id="gone", sources=["A"]),
    ]
    return node


def _select(nav, browser, entry_id):
    screen = nav.current_screen
    while screen.selected_activity_id != entry_id:
        before = screen.selected_activity_id
        browser.handle_key("UP")
        assert screen.selected_activity_id != before, entry_id


def test_launch_detail_opens_child_and_escape_restores_detail_then_parent():
    node = _launch_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    lines = _render_lines(node, nav, 30, 100)
    text = "\n".join(lines)
    assert "Subagent launched · review the diff" in text and "Undated · Subagent launched · lost child" in text
    parent = nav.current_screen
    launch_id = "th|launch:subagent:s1"
    assert parent.activity_ids.index(launch_id) == 2  # after step 1 (10:00), before step 2 (10:01)
    _select(nav, browser, launch_id)
    saved = (parent.selected_activity_id, parent.activity_offset, parent.focus)

    browser.handle_key("ENTER")
    detail = "\n".join(_render_lines(node, nav, 30, 100))
    for expected in ("Subagent launch", "review the diff", "Child thread: c2", "2026-11-03T10:00:30Z",
                     "running", "not applicable", "Open subagent", "Source A, Source B"):
        assert expected in detail, expected

    browser.handle_key("ENTER")  # Open subagent
    assert [s.node_id for s in nav.stack] == ["th", "c2"]
    child = node.subagents[1]
    child_text = "\n".join(_render_lines(child, nav, 30, 100))
    assert "Child 2" in child_text and "tool_1" not in child_text  # parent steps never leak into the child

    browser.handle_key("ESC")
    assert [s.node_id for s in nav.stack] == ["th"] and parent.detail_activity_id == launch_id
    assert "review the diff" in "\n".join(_render_lines(node, nav, 30, 100))
    browser.handle_key("ESC")
    assert parent.detail_activity_id is None
    assert (parent.selected_activity_id, parent.activity_offset, parent.focus) == saved


def test_launch_without_child_telemetry_is_inspectable_but_not_openable():
    node = _launch_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 30, 100)
    _select(nav, browser, "th|launch:subagent:s9")
    browser.handle_key("ENTER")
    text = "\n".join(_render_lines(node, nav, 30, 100))
    assert "launch time not recorded" in text and "Child telemetry not found" in text
    browser.handle_key("ENTER")
    assert len(nav.stack) == 1 and nav.current_screen.detail_activity_id == "th|launch:subagent:s9"


def test_launch_status_change_repaints_and_launch_rows_show_no_tokens():
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.ui import activity_tokens_cell

    node = _launch_node()
    markers = [e for e in build_activity_entries(node) if e.is_launch]
    assert [activity_tokens_cell(e) for e in markers] == ["—", "—"]
    before = node.to_dict()
    node.launches[0].status = "completed"
    assert node.to_dict() != before  # the repaint signature serializes the node


def test_shift_tab_decodes_and_reverses_focus_without_leaving_overview():
    master, slave = pty.openpty()
    class Stream:
        def fileno(self):
            return slave
    adapter = PosixTerminalAdapter(Stream())
    node = _activity_node()
    nav = _open_overview(node)
    nav.current_screen.focus = "overview"
    browser = TelemetryBrowser(adapter, navigation=nav)
    try:
        adapter.begin()
        os.write(master, b"\x1b[Z")
        key = adapter.read_key(0.2)
        assert key == "SHIFT_TAB"
        browser.handle_key(key)
        assert nav.current_screen.focus == "subagents"
        browser.handle_key(key)
        assert nav.current_screen.focus == "activity"
        browser.handle_key(key)
        assert nav.current_screen.focus == "overview"
        assert nav.detail_id == node.thread_id
        # Tab goes forward: overview -> activity
        browser.handle_key("TAB")
        assert nav.current_screen.focus == "activity"
        # Shift-Tab goes reverse: activity -> overview
        browser.handle_key(key)
        assert nav.current_screen.focus == "overview"
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_list_ranges_and_focus_are_in_section_rules():
    node = _activity_node(n_children=12)
    nav = _open_overview(node)
    for focus in ("activity", "subagents"):
        nav.current_screen.focus = focus
        lines = _render_lines(node, nav, 24, 60)
        labels = ("Activity",) if focus == "activity" else ("Subagents",)
        for label in labels:
            rules = [i for i, line in enumerate(lines) if label in line and "of 12" in line]
            assert len(rules) == 1
            rule = lines[rules[0]]
            assert "─" in rule
            # Column names sit on the line directly under the box border.
            assert "Total" in lines[rules[0] + 1] and "Time" in lines[rules[0] + 1]


def test_every_overview_section_uses_a_box():
    node = _activity_node(n_children=3)
    nav = _open_overview(node)
    nav.current_screen.focus = "overview"
    text = "\n".join(_render_lines(node, nav, 40, 100))
    for label in ("Usage", "Context", "Providers & models"):
        assert label in text
    nav.current_screen.focus = "subagents"
    text_sub = "\n".join(_render_lines(node, nav, 40, 100))
    assert "Subagents" in text_sub


def test_subagent_table_shows_total_tokens_not_in_out():
    node = _activity_node(n_children=3)
    nav = _open_overview(node)
    nav.current_screen.focus = "subagents"
    nav.inspector = False
    lines = _render_lines(node, nav, 30, 120)
    header = next(line for line in lines if "Total" in line and "Steps" in line)
    # The shared usage order: Mix, Total, then each kind; never a combined In column.
    assert header.index("Mix") < header.index("Total") < header.index("Uncached")
    assert " In " not in header


def test_focus_switch_preserves_table_capacity_and_section_rules():
    node = _activity_node(n_steps=40, n_children=40)
    nav = _open_overview(node)
    for height, width in ((24, 60), (30, 80), (40, 120), (55, 140)):
        ranges = []
        for focus in ("activity", "subagents", "activity"):
            nav.current_screen.focus = focus
            lines = _render_lines(node, nav, height, width)
            headers = [i for i, line in enumerate(lines) if "of 40" in line]
            assert len(headers) == 1
            ranges.append([" ".join(lines[i].replace("▌", "─").split()) for i in headers])
            for i in headers:
                assert "───" in lines[i] and "Time" in lines[i + 1]
        # Ignore the focus marker, which replaces the rule's first dash.
        assert ranges[0] == ranges[2]


def test_activity_tab_full_height_and_tab_strip():
    node = _activity_node(n_steps=20, n_children=5)
    nav = _open_overview(node)
    nav.inspector = False
    # 1. On Activity tab at height 30, activity list fills body and shows 1–20 of 20
    nav.current_screen.focus = "activity"
    lines_act = _render_lines(node, nav, 30, 100)
    text_act = "\n".join(lines_act)
    assert "1–20 of 20" in text_act
    tab_strip_act = next(line for line in lines_act if "Overview" in line and "Activity 20" in line)
    assert "2 ● Activity 20" in tab_strip_act

    # 2. On Overview tab, tab strip text appears with Overview active
    nav.current_screen.focus = "overview"
    lines_ov = _render_lines(node, nav, 30, 100)
    tab_strip_ov = next(line for line in lines_ov if "Overview" in line and "Activity 20" in line)
    assert "1 ● Overview" in tab_strip_ov
    text_ov = "\n".join(lines_ov)
    assert "Usage" in text_ov
    assert "Context" in text_ov
    assert "Subagents" in text_ov
    assert "Activity" in text_ov


def test_w_s_move_selection_and_scroll_activity_details():
    node = _activity_node()
    for step in node.steps:
        step.tool_calls = [f"tool_{step.step_index}_{k}" for k in range(3)]
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 15, 60)
    original = nav.current_screen.selected_activity_id
    browser.handle_key("w")
    assert nav.current_screen.selected_activity_id != original
    browser.handle_key("s")
    assert nav.current_screen.selected_activity_id == original
    browser.handle_key("ENTER")
    _render_lines(node, nav, 15, 60)
    screen = nav.current_screen
    assert screen.max_detail_scroll > 0
    # Unified scrolling: W/S vertically scrolls the detail page directly
    assert screen.detail_item_count > 1
    page_scroll = screen.detail_scroll
    browser.handle_key("s")
    assert screen.detail_scroll == page_scroll + 1
    browser.handle_key("w")
    assert screen.detail_scroll == page_scroll
    # Tab toggles prompt expansion
    assert screen.detail_prompt_expanded is False
    browser.handle_key("TAB")
    assert screen.detail_prompt_expanded is True
    browser.handle_key("TAB")
    assert screen.detail_prompt_expanded is False


def test_e_opens_selection_and_ordinary_detail_ignores_e():
    node = _activity_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 24, 60)
    selected = nav.current_screen.selected_activity_id
    browser.handle_key("e")
    assert nav.current_screen.detail_activity_id == selected
    browser.handle_key("E")
    assert len(nav.stack) == 1
    assert nav.current_screen.detail_activity_id == selected


def test_p_toggles_prompt_on_and_off_in_activity_detail():
    node = _activity_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 24, 60)
    browser.handle_key("ENTER")
    screen = nav.current_screen
    assert screen.detail_activity_id is not None
    assert screen.detail_prompt_expanded is False

    browser.handle_key("p")
    assert screen.detail_prompt_expanded is True
    browser.handle_key("p")
    assert screen.detail_prompt_expanded is False
    browser.handle_key("P")
    assert screen.detail_prompt_expanded is True


def test_p_noop_on_activity_list_and_launch_details():
    # 1. Activity list: p does nothing
    node = _activity_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 24, 60)
    screen = nav.current_screen
    assert screen.detail_activity_id is None
    assert screen.detail_prompt_expanded is False
    browser.handle_key("p")
    assert screen.detail_prompt_expanded is False
    browser.handle_key("P")
    assert screen.detail_prompt_expanded is False

    # 2. Launch details: p does nothing
    node_launch = _launch_node()
    nav_launch = _open_overview(node_launch)
    browser_launch = TelemetryBrowser(TerminalAdapter(), navigation=nav_launch)
    _render_lines(node_launch, nav_launch, 30, 100)
    launch_id = "th|launch:subagent:s1"
    _select(nav_launch, browser_launch, launch_id)
    browser_launch.handle_key("ENTER")
    launch_screen = nav_launch.current_screen
    assert launch_screen.detail_activity_id == launch_id
    assert launch_id in launch_screen.activity_targets
    assert launch_screen.detail_prompt_expanded is False
    browser_launch.handle_key("p")
    assert launch_screen.detail_prompt_expanded is False
    browser_launch.handle_key("P")
    assert launch_screen.detail_prompt_expanded is False


def test_p_resets_after_escape_and_reentering():
    node = _activity_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 24, 60)
    browser.handle_key("ENTER")
    screen = nav.current_screen
    assert screen.detail_prompt_expanded is False

    browser.handle_key("p")
    assert screen.detail_prompt_expanded is True

    browser.handle_key("ESC")
    assert screen.detail_activity_id is None
    assert screen.detail_prompt_expanded is False

    browser.handle_key("ENTER")
    assert screen.detail_activity_id is not None
    assert screen.detail_prompt_expanded is False


def test_footer_line_shows_p_prompt_in_activity_detail_only():
    node = _activity_node()
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    lines = _render_lines(node, nav, 24, 80)
    assert "Tab prompt" not in lines[-1]

    browser.handle_key("ENTER")
    lines = _render_lines(node, nav, 24, 80)
    assert "W/S scroll  E/Enter payload  Tab prompt" in lines[-1]
    browser.handle_key("TAB")
    lines = _render_lines(node, nav, 24, 80)
    assert "W/S scroll  E/Enter payload  Tab prompt" in lines[-1]


def test_detail_token_split_context_and_reply_filter():
    from t3_telemetry.models import ModelStep, RecordedText

    step = ModelStep(step_index=1, activity_kind="provider_turn", input_tokens=6,
                     cache_read_tokens=241250, cache_creation_tokens=943,
                     output_tokens=907, thinking_tokens=249,
                     context_texts=[RecordedText(role="assistant", text="secret reply")])
    _, text = _detail_text(step)
    for value in ("Cache hit", "241,250", "99.2%", "Uncached", "943", "Total", "243,106"):
        assert value in text
    assert "Context at end" not in text
    assert "secret reply" not in text and "Recorded reply" not in text
    step.context_used_tokens = 100
    step.context_max_tokens = 1000
    _, text = _detail_text(step)
    assert "Context at end" not in text


def test_detail_view_claude_turn_with_mixed_timeline():
    from t3_telemetry.models import ModelStep, TurnItem

    items = [
        TurnItem(kind="run", text="uv run pytest", started_at="2026-11-04T10:00:00Z", duration_seconds=1.5),
        TurnItem(kind="edit", text="src/ui.py", started_at="2026-11-04T10:00:02Z", duration_seconds=0.8),
        TurnItem(kind="search", text="find pattern", started_at="2026-11-04T10:00:03Z", duration_seconds=0.2),
        TurnItem(kind="tool", text="inspect", started_at="2026-11-04T10:00:04Z", duration_seconds=0.5),
        TurnItem(kind="subagent", text="reviewer", started_at="2026-11-04T10:00:05Z", duration_seconds=3.0),
        TurnItem(kind="think", started_at="2026-11-04T10:00:08Z", duration_seconds=2.0),
        TurnItem(kind="error", text="timeout", started_at="2026-11-04T10:00:10Z", duration_seconds=0.1),
        TurnItem(kind="compact", text="context", started_at="2026-11-04T10:00:11Z", duration_seconds=0.0),
        TurnItem(kind="run", text="git status", started_at="2026-11-04T10:00:12Z", status="running", duration_seconds=0.0),
    ]
    step = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1", timeline=items)
    entry, text = _detail_text(step)

    assert "─ Execution Story" in text
    assert "2 commands · 1 edit · 1 tool · 1 search · 1 subagent · 1 thinking · 1 error · 1 compaction" in _box_flat(text)
    assert "[Run] uv run pytest" in text
    assert "1.5s" in text
    assert "[Edit] src/ui.py" in text
    assert "0.8s" in text
    assert "[Search] find pattern" in text
    assert "0.2s" in text
    assert "[Tool] inspect" in text
    assert "0.5s" in text
    assert "[Task] reviewer" in text
    assert "3.0s" in text
    assert "[Think]" in text
    assert "2.0s" in text
    assert "[Error] timeout" in text
    assert "0.1s" in text
    assert "[Compact] context" in text
    assert "[Run] git status (running)" in text


def test_detail_view_lists_every_item_without_a_view():
    from t3_telemetry.models import ModelStep, TurnItem
    from t3_telemetry.ui import _actions_lines

    items = [
        TurnItem(kind="run", text=f"command_{i}", started_at=f"2026-11-04T10:{i:02d}:00Z", duration_seconds=1.0)
        for i in range(35)
    ]
    step = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1", timeline=items)
    lines = _actions_lines(step, width=80)
    assert len(lines) == 36
    assert "35 commands" in lines[0].plain
    assert "command_34" in lines[-1].plain


def _long_timeline_step():
    from t3_telemetry.models import ModelStep, TurnItem

    long_text = "pytest " + " ".join(f"tests/test_module_{i}.py" for i in range(30))
    items = [
        TurnItem(kind="run", text=(long_text if i == 20 else f"command_{i}"),
                 started_at=f"2026-11-04T10:{i:02d}:00Z", duration_seconds=1.0)
        for i in range(35)
    ]
    return ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1", timeline=items), long_text


def test_action_window_scrolls_and_truncates_selected_rows_like_the_rest():
    from t3_telemetry.ui import ActionsView, SELECTED_ROW_STYLE, _actions_lines

    step, _ = _long_timeline_step()
    view = ActionsView(selected=0, rows=8)
    lines = _actions_lines(step, width=60, view=view)
    assert view.count == 35 and view.scroll == 0
    assert view.range_label == "1–8 of 35"
    assert len(lines) == 9  # summary + 8 rows
    assert all(line.cell_len <= 60 for line in lines)

    view = ActionsView(selected=25, scroll=0, rows=8)
    lines = _actions_lines(step, width=60, view=view)
    assert view.scroll == 18 and view.range_label == "19–26 of 35"
    row20 = next(line for line in lines if "pytest tests/test_module" in line.plain)
    assert row20.plain.rstrip().endswith("1.0s") and "…" in row20.plain
    # A clear gutter separates the cut-off text from the duration column.
    assert row20.plain.index("…") <= 60 - len("1.0s") - 4 - 1

    # Selecting the long row keeps it on one identically truncated line, highlighted.
    view = ActionsView(selected=20, scroll=18, rows=8)
    selected = _actions_lines(step, width=60, view=view)
    assert len(selected) == 9 and view.selected_height == 1
    sel = selected[view.selected_line]
    assert sel.plain.startswith("▶ ") and sel.plain[2:] == row20.plain[2:]
    assert any(span.style == SELECTED_ROW_STYLE for span in sel.spans)

    view = ActionsView(selected=20, scroll=18, rows=8, focused=False)
    lines = _actions_lines(step, width=60, view=view)
    assert not any(span.style == SELECTED_ROW_STYLE for line in lines for span in line.spans)


def test_action_detail_page_shows_full_command_and_tool_fields():
    from t3_telemetry.models import ModelStep, ToolCallDetail
    from t3_telemetry.ui import build_action_detail_lines

    step, long_text = _long_timeline_step()
    lines = build_action_detail_lines(step, 20, width=60)
    plain = "\n".join(line.plain for line in lines)
    assert lines[0].plain.startswith("run · completed · 1.0s")
    assert "─ Command ─" in plain and long_text in plain
    assert build_action_detail_lines(step, 35, width=60) is None

    tool_step = ModelStep(step_index=1, activity_kind="model_step", tool_calls=["run_command"], tool_details=[
        ToolCallDetail(name="run_command", fields={"command": "cargo test --all", "cwd": "/repo"}, truncated=["command"]),
    ])
    plain = "\n".join(line.plain for line in build_action_detail_lines(tool_step, 0, width=60))
    assert "─ Command ─" in plain and "cargo test --all" in plain
    assert "─ Working dir ─" in plain and "/repo" in plain
    assert "cut at the retention limit" in plain


def test_enter_opens_action_page_and_escape_returns_to_the_same_row():
    from t3_telemetry.models import ThreadTelemetryNode

    step, long_text = _long_timeline_step()
    node = ThreadTelemetryNode(thread_id="th", title="Parent", driver="claude", provider_instance_id="x",
                               model="m", status="idle", steps=[step])
    nav = _open_overview(node)
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 24, 60)
    browser.handle_key("ENTER")  # open the activity detail
    _render_lines(node, nav, 24, 60)
    screen = nav.current_screen
    while screen.detail_item < 20:
        browser.handle_key("s")
    assert screen.detail_item == 20

    browser.handle_key("ENTER")
    assert screen.action_open
    page = "\n".join(_render_lines(node, nav, 24, 60))
    assert "Action detail · 21 of 35" in page and "tests/test_module_1.py" in page
    assert "W/S scroll  Esc back" in page
    for _ in range(50):
        browser.handle_key("s")
    assert screen.action_scroll == screen.max_action_scroll
    assert screen.detail_item == 20  # scrolling the page never moves the selection

    browser.handle_key("ESC")
    assert not screen.action_open and screen.detail_activity_id is not None
    assert screen.detail_item == 20
    browser.handle_key("ESC")
    assert screen.detail_activity_id is None


def test_detail_view_antigravity_step_with_thinking_and_two_tools():
    from t3_telemetry.models import ModelStep, ToolCallDetail
    from t3_telemetry.ui import _actions_lines

    step = ModelStep(
        step_index=1,
        activity_kind="model_step",
        thinking_tokens=1500,
        tool_calls=["run_command", "view_file"],
        tool_details=[
            ToolCallDetail(name="run_command", fields={"command": "cargo test"}),
            ToolCallDetail(name="view_file", fields={"path": "src/main.rs"}),
        ],
    )
    entry, text = _detail_text(step)
    lines = _actions_lines(step, width=80)

    assert len(lines) == 3
    assert lines[0].plain == "1 Run command · 1 Read file"
    assert lines[1].plain == "[Run] cargo test"
    assert lines[2].plain == "[Read] src/main.rs"

    assert "1 Run command · 1 Read file" in text
    assert "[Think]" not in text
    assert "[Run] cargo test" in text
    assert "[Read] src/main.rs" in text


def test_detail_view_timeline_row_formatting_and_gotchas():
    from t3_telemetry.models import ModelStep, TurnItem
    from t3_telemetry.ui import _actions_lines, _timeline_item_line

    # 1. Neutralize control chars and newlines in item text
    item_escape = TurnItem(
        kind="run",
        text="echo \x1b[31mred\nnewline\x07",
        started_at="2026-11-04T10:00:00Z",
        duration_seconds=1.2,
    )
    line_esc = _timeline_item_line(item_escape, width=80)
    assert "\x1b" not in line_esc.plain and "\n" not in line_esc.plain
    assert "\\x1b[31mred newline\\x07" in line_esc.plain

    # 2. Truncated item text gets marked with …
    item_trunc = TurnItem(
        kind="edit",
        text="src/very/long/path/to/some/nested/file.py",
        truncated=True,
        started_at="2026-11-04T10:00:00Z",
        duration_seconds=0.5,
    )
    line_trunc = _timeline_item_line(item_trunc, width=80)
    assert "file.py…" in line_trunc.plain

    # 3. Text elided to fit narrow width before right-aligned duration
    item_long = TurnItem(
        kind="run",
        text="a" * 100,
        started_at="2026-11-04T10:00:00Z",
        duration_seconds=2.5,
    )
    line_narrow = _timeline_item_line(item_long, width=50)
    assert len(line_narrow.plain) == 50
    assert line_narrow.plain.endswith("2.5s")
    assert "…" in line_narrow.plain
    item_long.text = "界" * 100
    line_wide_chars = _timeline_item_line(item_long, width=50)
    assert line_wide_chars.cell_len == 50
    assert line_wide_chars.plain.endswith("2.5s")
    assert "…" in line_wide_chars.plain

    # 4. Running tag in yellow for both text items and think items
    item_running_run = TurnItem(kind="run", text="cargo build", status="running", duration_seconds=0.0)
    line_rr = _timeline_item_line(item_running_run, width=60)
    assert "(running)" in line_rr.plain
    assert any(span.style == "yellow" for span in line_rr.spans)

    item_running_think = TurnItem(kind="think", status="running", duration_seconds=0.0)
    line_rt = _timeline_item_line(item_running_think, width=60)
    assert "(running)" in line_rt.plain
    assert any(span.style == "yellow" for span in line_rt.spans)

    # 5. Nothing recorded for empty step
    empty_step = ModelStep(step_index=1, activity_kind="model_step")
    empty_lines = _actions_lines(empty_step, width=80)
    assert len(empty_lines) == 1
    assert empty_lines[0].plain == "No actions recorded for this turn."
    assert empty_lines[0].style == "dim"


def test_usage_navigation_round_trip():
    nav = NavigationState(home_focus="usage")
    nav.move(1)
    nav.enter()
    assert nav.period == "week"
    nav.sync_top(["first", "second"])
    nav.move(1)
    nav.enter()
    assert nav.detail_id == "second"
    nav.escape()
    assert nav.period == "week"
    assert nav.selected_top_id == "second"
    nav.escape()
    assert nav.period is None
    assert nav.home_focus == "usage"
    assert nav.selected_period == "week"


def test_usage_navigation_clamps_and_tabs():
    nav = NavigationState(home_focus="usage")
    nav.move(-10)
    assert nav.selected_period == "today"
    nav.move(10)
    assert nav.selected_period == "lifetime"
    nav.tab()
    assert nav.home_focus == "threads"
    nav.tab()
    nav.enter()
    nav.tab()
    nav.tab()
    assert nav.home_focus == "usage"
    nav.enter()
    assert not nav.stack
    nav.sync_top(["a", "b"])
    nav.move(-10)
    assert nav.selected_top_id == "a"
    nav.move(10)
    assert nav.selected_top_id == "b"


def test_sync_top_preserves_selection_and_nearest_index():
    nav = NavigationState()
    nav.sync_top(["a", "b", "c"])
    nav.selected_top_id = "b"
    nav.sync_top(["c", "a", "b"])
    assert nav.selected_top_id == "b"
    nav.sync_top(["c", "a"])
    assert nav.selected_top_id == "a"
    nav.sync_top([])
    assert nav.selected_top_id is None
    nav.sync_top(["x"])
    assert nav.selected_top_id == "x"


def test_reconcile_missing_period_thread_preserves_period():
    nav = NavigationState(period="week")
    nav.sync_top(["a"])
    nav.enter()
    nav.reconcile([])
    assert not nav.stack
    assert nav.period == "week"
    assert nav.selected_top_id == "a"


class _EmptyUsageCache:
    def get(self, *args, **kwargs):
        return None


def test_period_live_flow_and_frame_size(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from t3_telemetry import cli
    from t3_telemetry.usage import ThreadUsage, TokenBreakdown, build_store_usage_report
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 4, tzinfo=timezone.utc)
    report = build_store_usage_report(TelemetryStore(":memory:"), now)
    report.periods["month"].stats.add("claude-sonnet-4-5", now, 1000, 2000, 300, 400, True)
    for period in report.periods.values():
        period.threads.append(ThreadUsage("th", "Parent", "idle", ["Codex"], TokenBreakdown(input_tokens=100)))
    class FakeCache:
        def get(self, *args, **kwargs):
            return report
    root = SimpleNamespace(active_provider_thread_id=None, thread_id="th", title="Parent", model="m", parent_thread_id=None, deleted_at=None, updated_at="", created_at=None)
    snapshot = SimpleNamespace(provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, threads={"th": root}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    monkeypatch.setattr(cli, "build_thread_node", lambda *a, **kw: _activity_node())
    capture = CaptureLive()
    tick = iter(range(1000))
    args = build_parser().parse_args(["--no-store", "--interval", "1000"])
    assert run_live_loop(args, _adapter=ScriptedAdapter(["TAB", "DOWN", "ENTER", "ENTER", "ESC", "ESC"]), _clock=lambda: next(tick) / 1000, _max_iterations=5, _live_cls=lambda **kw: capture, _usage_cache=FakeCache()) == 0
    def render(frame, width=80, height=24):
        output = io.StringIO()
        Console(file=output, width=width, height=height, force_terminal=True, color_system=None).print(frame)
        return output.getvalue()
    frames = [render(frame) for frame in capture.updates]
    assert any("This week" in f and "Providers & models" in f and "Top threads" in f for f in frames)
    assert any("This week ›" in f for f in frames)
    assert "Top threads" in frames[-2] and "1 ● All" in frames[-1]
    for width, height in [(60, 24), (120, 40)]:
        nav = NavigationState(period="month")
        frame = cli._browser_frame([], None, nav, height, width, usage=report, now=now)
        output = render(frame, width, height)
        assert len(output.splitlines()) == height
        assert "Breakdown" in output and "Top threads" in output
        assert "█" in output
        if width == 120:
            assert "Cache hit 2.0k" in output and "Hit % 61%" in output
        nav.measure = "usd"
        output = render(cli._browser_frame([], None, nav, height, width, usage=report, now=now), width, height)
        assert "est. $" in output and "Top threads" in output

    # At the 60-column minimum, the widest provider row keeps every token value intact.
    big = TokenBreakdown(input_tokens=8_980_000, cache_read_tokens=217_530_000, cache_creation_tokens=2_670_000, output_tokens=1_910_000)
    report.periods["month"].stats.add("gemini-2-5-pro", now, 8_980_000, 217_530_000, 2_670_000, 1_910_000, False, family="Antigravity")
    report.periods["month"].by_provider = {"Antigravity": big}
    frame = cli._browser_frame([], None, NavigationState(period="month"), 24, 60, usage=report, now=now)
    row = next(line for line in render(frame, 60, 24).splitlines() if "Antigravity" in line and "231.1M" in line)
    assert "…" not in row and "231.1M" in row


def test_period_provider_model_table_expansion_and_top_threads_budget():
    from datetime import datetime, timezone
    from t3_telemetry import cli
    from t3_telemetry.usage import ThreadUsage, TokenBreakdown, build_store_usage_report
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 4, tzinfo=timezone.utc)
    report = build_store_usage_report(TelemetryStore(":memory:"), now)
    p = report.periods["month"]
    p.stats.add("claude-sonnet-4-5", now, 1000, 2000, 300, 400, False, family="Claude", thinking=25)
    p.stats.add("claude-haiku-3-5", now, 500, 1000, 100, 200, False, family="Claude")
    p.stats.add("o3", now, 2000, 3000, 400, 500, False, family="Codex", thinking=15)
    p.by_provider = {
        "Claude": TokenBreakdown(1500, 3000, 400, 600),
        "Codex": TokenBreakdown(2000, 3000, 400, 500),
    }
    for i in range(10):
        p.threads.append(ThreadUsage(f"t{i}", f"Thread {i}", "idle", ["Claude"], TokenBreakdown(input_tokens=100 * (10 - i))))

    def render(frame, width, height):
        output = io.StringIO()
        Console(file=output, width=width, height=height, force_terminal=True, color_system=None).print(frame)
        return output.getvalue()

    nav = NavigationState(period="month")
    collapsed = render(cli._browser_frame([], None, nav, 40, 120, usage=report, now=now), 120, 40)
    assert "▸ Claude · 2 models" in collapsed and "claude-sonnet-4-5" not in collapsed
    assert "M/F models" in collapsed
    nav.models_expanded = True
    frame40 = cli._browser_frame([], None, nav, 40, 120, usage=report, now=now)
    out40 = render(frame40, 120, 40)
    assert len(out40.splitlines()) == 40
    assert "Providers & models" in out40
    assert "├ claude-sonnet-4-5" in out40
    assert "└ claude-haiku-3-5" in out40
    assert "Codex · o3" in out40
    for col in ("Cache hit", "Cache write", "Uncached", "Output", "Total", "Hit %"):
        assert col in out40
    assert "Thinking" not in out40

    frame24 = cli._browser_frame([], None, nav, 24, 80, usage=report, now=now)
    out24 = render(frame24, 80, 24)
    assert len(out24.splitlines()) == 24
    assert "Providers & models" in out24
    assert "▸ Claude · 2 models" in out24  # no room to expand at this height
    assert "Codex · o3" in out24
    assert "Thinking" not in out24
    thread_rows = [l for l in out24.splitlines() if "Thread " in l]
    assert len(thread_rows) >= 3



def test_idle_home_does_not_repaint_on_unchanged_polls(monkeypatch):
    from types import SimpleNamespace
    from t3_telemetry import cli
    snapshot = SimpleNamespace(threads={}, provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    capture = CaptureLive()
    tick = iter(range(1000))
    args = build_parser().parse_args(["--no-store", "--interval", "0.01"])
    run_live_loop(args, _adapter=ScriptedAdapter([None, None, None]), _clock=lambda: next(tick) * 0.05,
                  _max_iterations=3, _live_cls=lambda **kw: capture, _usage_cache=_EmptyUsageCache())
    assert len(capture.updates) == 1


def test_home_polish_empty_list_naive_clock_and_single_today_date():
    from datetime import datetime, timezone
    from t3_telemetry.usage import build_store_usage_report
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    frame = _browser_frame([], None, NavigationState(), 24, 80,
                           usage=build_store_usage_report(TelemetryStore(":memory:"), now), now=now)
    buf = io.StringIO()
    Console(file=buf, width=80, height=24, force_terminal=True, color_system=None).print(frame)
    output = buf.getvalue()
    assert "No chats found" in output
    today = next(line for line in output.splitlines() if "Today " in line and "Nov" in line)
    assert "Nov 04" in today and "–" not in today


@pytest.mark.parametrize("width,height", [(60, 24), (120, 40)])
def test_home_sections(width, height):
    from datetime import datetime, timezone, timedelta
    from t3_telemetry.limits import LimitRow
    from t3_telemetry.usage import build_store_usage_report
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    limits = [LimitRow("claude", "claude", "Claude", 0.43, now + timedelta(hours=1), now)]
    frame = _browser_frame([], None, NavigationState(), height, width,
                           usage=build_store_usage_report(TelemetryStore(":memory:"), now), now=now, limits=limits)
    buf = io.StringIO()
    Console(file=buf, width=width, height=height, force_terminal=True, color_system=None).print(frame)
    output = buf.getvalue()
    assert len(output.splitlines()) == height
    for text in ("Today", "This week", "This month", "Lifetime", "Chats", "● T3 0", "All 0"):
        assert text in output
    if height >= 40:
        assert "Limits" in output
    assert "Live" not in output


def test_period_top_threads_align_columns():
    from datetime import datetime, timezone
    from t3_telemetry.usage import ThreadUsage, TokenBreakdown, build_store_usage_report
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    report = build_store_usage_report(TelemetryStore(":memory:"), now)
    report.periods["week"].threads = [
        ThreadUsage("a", "Alpha", "idle", ["Codex", "Antigravity"], TokenBreakdown(input_tokens=139_210_000)),
        ThreadUsage("b", "A much longer thread title that must be cut", "idle", ["Claude"], TokenBreakdown(input_tokens=45_370_000)),
    ]
    nav = NavigationState(period="week")
    nav.sync_top(["a", "b"])
    for width in (60, 120):
        frame = _browser_frame([], None, nav, 30, width, usage=report, now=now)
        buf = io.StringIO()
        Console(file=buf, width=width, height=30, force_terminal=True, color_system=None).print(frame)
        rows = [line for line in buf.getvalue().splitlines() if "139.2M" in line or "45.4M" in line]
        assert len(rows) == 2
        assert rows[0].index("Codex") == rows[1].index("Claude")
        assert rows[0].index("139.2M") + len("139.2M") == rows[1].index("45.4M") + len("45.4M")


def test_period_session_row_opens_detail():
    nav = NavigationState(period="today", selected_top_id="session:codex:abc")
    nav.enter()
    assert [s.node_id for s in nav.stack] == ["session:codex:abc"]


def test_store_workers_are_nonblocking_and_join_before_close(tmp_path, monkeypatch):
    import threading
    import t3_telemetry.cli as cli
    from types import SimpleNamespace

    started = threading.Event()
    release = threading.Event()
    calls = []
    closed = []
    real_store = cli.TelemetryStore

    class Store(real_store):
        def close(self):
            assert release.is_set()
            assert reader_finished.is_set()
            closed.append(True)
            super().close()

    reader_finished = threading.Event()
    class Collector:
        def sync(self, snapshot):
            calls.append(snapshot)
            started.set()
            assert release.wait(2)

    def reader(store, snapshot):
        assert release.is_set()
        reader_finished.set()
        raise OSError("test")

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            assert started.wait(1)
            if len(self.actions) == 1:
                assert len(calls) == 1
                assert not reader_finished.is_set()
                release.set()
            return super().read_key(timeout)

    snapshot = SimpleNamespace(threads={}, provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "TelemetryStore", Store)
    monkeypatch.setattr(cli, "read_store_usage_report", reader)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    ticks = iter(range(1000))
    with_store = real_store(tmp_path / "store.sqlite")
    with_store.set_meta("last_sync_at", "previous")
    with_store.close()
    args = build_parser().parse_args(["--store", str(tmp_path / "store.sqlite"), "--t3-dir", str(tmp_path), "--interval", "0.01"])
    adapter = Adapter([None, "q"])
    assert run_live_loop(args, _adapter=adapter, _clock=lambda: next(ticks), _live_cls=lambda **kw: CaptureLive(), _collector=Collector()) == 0
    assert len(calls) == 1
    assert closed == [True]


def test_models_toggle_key_handling():
    browser = TelemetryBrowser(TerminalAdapter(), NavigationState(period="week"))
    assert browser.navigation.models_expanded is False
    browser.handle_key("m")
    assert browser.navigation.models_expanded is True
    browser.handle_key("M")
    assert browser.navigation.models_expanded is False


def test_f_is_an_alias_for_m():
    from datetime import datetime, timezone
    from t3_telemetry.tui import ScreenState
    from t3_telemetry.usage import period_window

    session = TelemetryBrowser(TerminalAdapter(), NavigationState())
    session.navigation.stack = [ScreenState(node_id="p1", focus="overview")]
    session.handle_key("f")
    assert session.navigation.models_expanded is True
    session.handle_key("F")
    assert session.navigation.models_expanded is False

    nav = NavigationState(period="week")
    nav.sync_period_models([("claude", "opus"), ("codex", "gpt")], period_window("week", datetime.now(timezone.utc)))
    period = TelemetryBrowser(TerminalAdapter(), nav)
    period.handle_key("F")
    assert nav.period_focus == "models" and nav.models_expanded
    period.handle_key("M")
    assert nav.period_focus == "threads" and not nav.models_expanded

    quota = TelemetryBrowser(TerminalAdapter(), NavigationState(quota_view=True))
    quota.handle_key("f")
    assert quota.navigation.quota_expanded is True


def test_m_on_home_leaves_models_collapsed():
    browser = TelemetryBrowser(TerminalAdapter())
    browser.handle_key("m")
    assert browser.navigation.models_expanded is False
    browser.handle_key("M")
    assert browser.navigation.models_expanded is False


def test_measure_toggle_key_handling():
    browser = TelemetryBrowser(TerminalAdapter())
    assert browser.navigation.measure == "tokens"

    # $ toggles on home screen
    browser.handle_key("$")
    assert browser.navigation.measure == "usd"
    browser.handle_key("$")
    assert browser.navigation.measure == "tokens"

    # c and C toggle measure
    browser.handle_key("c")
    assert browser.navigation.measure == "usd"
    browser.handle_key("C")
    assert browser.navigation.measure == "tokens"

    # $ toggles on period screen
    browser.navigation.period = "week"
    browser.handle_key("$")
    assert browser.navigation.measure == "usd"
    browser.handle_key("$")
    assert browser.navigation.measure == "tokens"

    # $ toggles in detail view (with stack)
    from t3_telemetry.tui import ScreenState
    browser.navigation.stack = [ScreenState(node_id="th-1")]
    browser.handle_key("$")
    assert browser.navigation.measure == "usd"
    browser.handle_key("c")
    assert browser.navigation.measure == "tokens"


def test_graph_split_key_handling():
    browser = TelemetryBrowser(TerminalAdapter())
    assert browser.navigation.graph_split == "provider"

    # On home screen (period is None), g and G are no-ops
    browser.handle_key("g")
    assert browser.navigation.graph_split == "provider"
    browser.handle_key("G")
    assert browser.navigation.graph_split == "provider"

    # On period screen with empty stack, g and G toggle graph_split
    browser.navigation.period = "week"
    browser.handle_key("g")
    assert browser.navigation.graph_split == "scope"
    browser.handle_key("g")
    assert browser.navigation.graph_split == "provider"
    browser.handle_key("G")
    assert browser.navigation.graph_split == "scope"
    browser.handle_key("G")
    assert browser.navigation.graph_split == "provider"

    # In thread detail opened from period screen (stack not empty), g is a no-op
    from t3_telemetry.tui import ScreenState
    browser.navigation.stack = [ScreenState(node_id="th-top")]
    browser.handle_key("g")
    assert browser.navigation.graph_split == "provider"
    browser.handle_key("G")
    assert browser.navigation.graph_split == "provider"


def test_measure_toggle_repaints_in_live_loop(monkeypatch):
    from types import SimpleNamespace
    from t3_telemetry import cli
    snapshot = SimpleNamespace(threads={}, provider_turns_by_thread={}, subagents_by_parent={}, provider_threads={}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    capture = CaptureLive()
    tick = iter(range(1000))
    args = build_parser().parse_args(["--no-store", "--interval", "0.01"])
    run_live_loop(args, _adapter=ScriptedAdapter(["$"]), _clock=lambda: next(tick) * 0.05,
                  _max_iterations=2, _live_cls=lambda **kw: capture, _usage_cache=_EmptyUsageCache())
    # Initial render drew the frame once; pressing "$" toggles measure and triggers an extra update
    assert len(capture.updates) == 2


def test_footer_line_cost_and_split():
    from t3_telemetry.cli import _footer_line
    from t3_telemetry.models import ThreadTelemetryNode
    from t3_telemetry.tui import ScreenState

    # Period screen with empty stack
    nav = NavigationState(period="week")
    assert _footer_line(nav, None, 140).plain == "Tab models  W/S move  A/D period  V rolling  $ cost  [/] dates  E/Enter open  T now  M/F models  G split  1-4 provider  Esc home  q quit"
    nav.measure = "usd"
    assert _footer_line(nav, None, 140).plain == "Tab models  W/S move  A/D period  V rolling  $ tokens  [/] dates  E/Enter open  T now  M/F models  G split  1-4 provider  Esc home  q quit"
    # Home offers the toggle too.
    assert _footer_line(NavigationState(), None, 100).plain == "Tab usage  W/S move  A/D tab  E/Enter open  I inspector  $ cost  5 quota  1-4 provider  q quit"

    # Overview screens: with subagents, focus == "overview"
    child = ThreadTelemetryNode(thread_id="c1", title="Child", driver="codex", provider_instance_id="codex", model="m")
    parent = ThreadTelemetryNode(thread_id="p1", title="Parent", driver="codex", provider_instance_id="codex", model="m", subagents=[child])
    nav_detail = NavigationState()
    nav_detail.stack = [ScreenState(node_id="p1", focus="overview")]
    assert _footer_line(nav_detail, parent, 100).plain == "1-3 tab  Tab activity  $ cost  M/F models  Esc back  q quit"

    # Overview screens: with subagents, focus == "activity"
    nav_detail.stack = [ScreenState(node_id="p1", focus="activity")]
    assert _footer_line(nav_detail, parent, 100).plain == "1-3 tab  Tab subagents  W/S move  E/Enter details  I inspector  $ cost  Esc back  q quit"
    assert _footer_line(nav_detail, parent, 120).plain == "1-3 tab  Tab subagents  W/S move  E/Enter details  I inspector  $ cost  Esc back  q quit"

    # Overview screens: with subagents, focus == "subagents"
    nav_detail.stack = [ScreenState(node_id="p1", focus="subagents")]
    assert _footer_line(nav_detail, parent, 100).plain == "1-3 tab  Tab overview  W/S move  E/Enter open subagent  I inspector  $ cost  Esc back  q quit"
    assert _footer_line(nav_detail, parent, 120).plain == "1-3 tab  Tab overview  W/S move  E/Enter open subagent  I inspector  $ cost  Esc back  q quit"

    # Overview screens: without subagents
    lone = ThreadTelemetryNode(thread_id="l1", title="Lone", driver="codex", provider_instance_id="codex", model="m")
    nav_lone = NavigationState()
    nav_lone.stack = [ScreenState(node_id="l1")]
    assert _footer_line(nav_lone, lone, 100).plain == "1-2 tab  Tab activity  $ cost  M/F models  Esc back  q quit"


def _priced_tree():
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode, TokenMetricsSummary

    def agent(tid, title, tokens, children=()):
        step = ModelStep(step_index=1, started_at="2026-11-05T02:00:00+00:00", input_tokens=tokens)
        n = ThreadTelemetryNode(thread_id=tid, title=title, driver="claudeAgent", provider_instance_id="claude",
                                model="claude-opus-5-5", steps=[step], subagents=list(children))
        n.self_metrics.add_step(step)
        n.rollup_metrics = TokenMetricsSummary()
        n.rollup_metrics.add_summary(n.self_metrics)
        for c in children:
            n.rollup_metrics.add_summary(c.rollup_metrics)
        return n

    child = agent("kid1", "Kid task", 500_000)
    return agent("root1", "Root chat", 1_000_000, [child])


def test_dollar_toggle_reaches_overview_subagents_and_activity():
    from t3_telemetry.tui import ScreenState

    root = _priced_tree()
    nav = NavigationState(measure="usd")
    nav.stack = [ScreenState(node_id=root.thread_id)]
    text = "\n".join(_render_lines(root, nav, 40, 120))
    # Identity carries the agent's total (self + subagents): $4 + $2.
    assert "Total $6.00" in text
    assert "est. $" in text

    # On dedicated subagents tab, the kid cost is visible and the box names the unit
    nav.current_screen.focus = "subagents"
    text_sub = "\n".join(_render_lines(root, nav, 40, 120))
    assert "$2.00" in text_sub and "of 1 · est. $" in text_sub

    # On activity tab, activity row shows root spend
    nav.current_screen.focus = "activity"
    text_act = "\n".join(_render_lines(root, nav, 40, 120))
    assert "$4.00" in text_act  # the root's own activity row

    nav.measure = "tokens"
    text_tokens = "\n".join(_render_lines(root, nav, 40, 120))
    assert "Total 1.50M" in text_tokens and "of 1 · tokens" in text_tokens


def test_chat_list_shows_lifetime_totals_in_active_measure():
    from datetime import datetime, timezone
    from rich.console import Console
    import io
    from t3_telemetry.cli import _browser_frame
    from t3_telemetry.models import AppThreadRecord
    from t3_telemetry.prices import CostBreakdown
    from t3_telemetry.store import TelemetryStore
    from t3_telemetry.usage import ThreadUsage, TokenBreakdown, build_store_usage_report

    record = AppThreadRecord(
        thread_id="root1", title="Root chat", model="claude-opus-5-5", project_id="p", default_provider="claude",
        provider_instance_id="claude", thinking_level=None, active_provider_thread_id=None, parent_thread_id=None,
        root_thread_id=None, relationship_to_parent=None, created_at=None, updated_at=None,
    )
    usage = build_store_usage_report(TelemetryStore(":memory:"), datetime(2026, 11, 5, 3, tzinfo=timezone.utc))
    usage.all_time["root1"] = ThreadUsage(
        "root1", "Root chat", "idle", ["Claude"],
        TokenBreakdown(input_tokens=1_500_000),
        CostBreakdown(input=6.0),
    )

    def render(measure):
        nav = NavigationState(ids=["root1"], selected_id="root1", measure=measure)
        buf = io.StringIO()
        frame = _browser_frame([record], None, nav, 30, 100, usage=usage, now=usage.generated_at)
        Console(file=buf, width=100, height=30, color_system=None).print(frame)
        return [line for line in buf.getvalue().splitlines() if "▶ Root chat" in line]

    assert render("tokens")[0].rstrip(" │").endswith("1.50M")
    assert render("usd")[0].rstrip(" │").endswith("$6.00")


def test_chats_pointer_stays_but_highlight_only_when_focused():
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.tui import home_chats

    root = AppThreadRecord(
        thread_id="th-1", project_id=None, title="Only chat", default_provider="claudeAgent",
        provider_instance_id=None, model="m", thinking_level=None, active_provider_thread_id=None,
        parent_thread_id=None, root_thread_id=None, relationship_to_parent=None,
        created_at=None, updated_at=None,
    )
    nav = NavigationState()
    nav.selected_id = "th-1"
    focused = _root_list_rows(home_chats([root]), nav, 5, 60, None, True)
    unfocused = _root_list_rows(home_chats([root]), nav, 5, 60, None, False)
    assert "▶ Only chat" in focused[0].plain
    # The pointer stays (dim) so the selection is visible from the Usage section.
    assert "▶ Only chat" in unfocused[0].plain
    assert not any("bright_yellow" in str(span.style) for span in unfocused[0].spans)


def test_root_list_shows_syncing_for_missing_usage():
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.tui import home_chats
    root = AppThreadRecord(
        thread_id="root", project_id=None, title="Chat", default_provider="claudeAgent",
        provider_instance_id=None, model=None, thinking_level=None, active_provider_thread_id=None,
        parent_thread_id=None, root_thread_id=None, relationship_to_parent=None,
        created_at=None, updated_at=None,
    )
    assert "syncing…" in _root_list_rows(home_chats([root]), NavigationState(), 5, 60, None, True)[0].plain


def test_session_tabs_without_children_and_activity_escape():
    nav = NavigationState()
    nav.reconcile(["root"])
    nav.enter()
    screen = nav.current_screen
    assert screen.focus == "overview"
    nav.tab()
    assert screen.focus == "activity"
    nav.sync_activities(["entry"])
    nav.enter()
    assert screen.detail_activity_id == "entry"
    nav.escape()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "overview"
    nav.sync_children(["child"])
    nav.tab()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "subagents"
    nav.enter()
    assert nav.detail_id == "child"


def test_detail_token_rows_and_step_pricing():
    from t3_telemetry.models import ModelStep
    from t3_telemetry.usage import step_usd

    step = ModelStep(step_index=1, activity_kind="provider_turn", model="claude-opus-5-5", provider="claude", input_tokens=49, cache_read_tokens=241250, cache_creation_tokens=900, output_tokens=907, thinking_tokens=207, response_tokens=700)
    _, text = _detail_text(step)
    for value in ("Claude", "Cache hit", "241,250", "99.2%", "Cache write", "900", "0.4%", "Uncached", "49", "Output", "907"):
        assert value in text
    assert "Thinking" not in text and "Response" not in text
    cost = step_usd(step.model, step)
    assert abs(sum(round(getattr(cost, kind), 2) for kind in ("cache_read", "cache_write", "input", "output")) - cost.total) <= 0.02
    for kind in ("cache_read", "cache_write", "input", "output"):
        assert f"${getattr(cost, kind):.2f}" in text
    step.cache_creation_tokens = 0
    step.thinking_tokens = 0
    _, text = _detail_text(step)
    assert "Cache write" in text and "Output" in text
    assert "Thinking" not in text and "Response" not in text


def test_home_chat_navigation():
    nav = NavigationState()
    nav.reconcile(["t3-a", "t3-b"])
    nav.move(1)
    nav.enter()
    assert nav.detail_id == "t3-b"
    # T3 reconciliation leaves an outside chat opened from a period screen alone.
    nav.stack.clear()
    nav.period = "today"
    nav.selected_top_id = "session:codex:abc"
    nav.enter()
    nav.reconcile(["t3-a"])
    assert nav.detail_id == "session:codex:abc"


def test_home_lists_outside_chats_with_origin_and_lifetime(tmp_path):
    from datetime import datetime, timezone
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore
    from t3_telemetry.usage import build_store_usage_report

    store = TelemetryStore(tmp_path / "s.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:cli", "claude", "cli-1", title="Terminal refactor", origin_hint="cli", last_ts="2026-11-04T09:00:00Z"),
        SessionRecord("claude:sdk", "claude", "sdk-1", origin_hint="sdk", last_ts="2026-11-04T08:00:00Z"),
        SessionRecord("codex:cli", "codex", "cx-1", origin_hint="cli", last_ts="2026-11-04T07:00:00Z"),
        SessionRecord("claude:t3", "claude", "t3-1", origin_hint="t3"),
    ])
    store.upsert_steps([
        StepRecord("claude:cli", "a", "2026-11-04T09:00:00Z", input_tokens=1_000_000),
        StepRecord("claude:sdk", "b", "2026-11-04T08:00:00Z", input_tokens=500_000),
        StepRecord("codex:cli", "c", "2026-11-04T07:00:00Z", output_tokens=250_000),
        StepRecord("claude:t3", "d", "2026-11-04T07:00:00Z", output_tokens=9_000_000),
    ])
    now = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    report = build_store_usage_report(store, now)
    store.close()
    from t3_telemetry.usage import filter_period_stats
    assert report.lifetime_stats.tokens.total == 10_750_000
    assert filter_period_stats(report.lifetime_stats, "claude").tokens.total == 10_500_000

    def render(nav, usage=report, width=80):
        buf = io.StringIO()
        Console(file=buf, width=width, height=24, force_terminal=True, color_system=None).print(
            _browser_frame([], None, nav, 24, width, usage=usage, now=now))
        return buf.getvalue()

    nav = NavigationState()
    # Default tab is T3-only; external CLI chats appear on the All tab.
    assert "Terminal refactor" not in render(nav)
    nav.home_chat_scope = "all"
    out = render(nav)
    assert "Terminal refactor" in out
    assert "10.8M" in next(line for line in out.splitlines() if "Lifetime" in line)
    nav.home_provider = "claude"
    out = render(nav)
    assert "10.5M" in next(line for line in out.splitlines() if "Lifetime" in line)
    assert "cx-1" not in out
    assert "…" in next(line for line in render(nav, usage=None).splitlines() if "Lifetime" in line)
    wide = render(nav, width=120)
    assert all(label in wide for label in ("Today", "This week", "This month", "Lifetime"))


def test_live_loop_opens_outside_chat_from_home(tmp_path: Path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, TurnRecord, utc_iso
    from t3_telemetry.usage import UsageCache, build_store_usage_report
    from datetime import datetime, timezone

    setup_test_db(tmp_path / "statev2.sqlite").close()
    store = TelemetryStore(tmp_path / "store.sqlite")
    ts = utc_iso(datetime.now(timezone.utc))
    store.upsert_sessions([
        SessionRecord("claude:cli", "claude", "cli-1", title="Terminal refactor", origin_hint="cli", first_ts=ts, last_ts=ts),
        SessionRecord("claude:sub", "claude", "sub-1", parent_session_key="claude:cli", title="Explore code", first_ts=ts, last_ts=ts),
    ])
    store.upsert_steps([
        StepRecord("claude:cli", "a", ts, input_tokens=4000, turn_id="t1"),
        StepRecord("claude:sub", "b", ts, output_tokens=600),
    ])
    store.upsert_turns([TurnRecord("claude:cli", "t1", started_at=ts, prompt="refactor the terminal")])
    report = build_store_usage_report(store, datetime.now(timezone.utc))
    store.close()

    args = build_parser().parse_args(["--store", str(tmp_path / "store.sqlite"), "--no-store", "--t3-dir", str(tmp_path), "--interval", "0.01"])
    capture = CaptureLive()
    adapter = ScriptedAdapter([None, "d", "ENTER", "TAB", "TAB", "ENTER", "q"])
    run_live_loop(args, _adapter=adapter, _max_iterations=20, _live_cls=lambda **kw: capture,
                  _usage_cache=UsageCache(reader=lambda *_: report))

    def render(frame):
        buf = io.StringIO()
        Console(file=buf, width=100, height=30, force_terminal=True, color_system=None).print(frame)
        return buf.getvalue()

    frames = [render(f) for f in capture.updates]
    opened = [f for f in frames if "Terminal refactor" in f and "Subagents 1" in f]
    assert opened
    assert "Subagents 1" in opened[0]
    assert any("Explore code" in f for f in frames)


def test_session_three_tab_cycling_and_subagent_navigation():
    nav = NavigationState()
    nav.reconcile(["root"])
    nav.enter()
    screen = nav.current_screen
    assert screen is not None
    assert screen.focus == "overview"
    assert screen.child_ids == []

    # 1. Two-tab cycling without subagents: overview <-> activity
    nav.tab()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "overview"
    nav.tab()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "overview"

    # 2. Three-tab cycling with subagents: overview -> activity -> subagents -> overview
    nav.sync_children(["c1", "c2", "c3"])
    assert screen.child_ids == ["c1", "c2", "c3"]
    assert screen.selected_child_id == "c1"
    assert screen.focus == "overview"

    nav.tab()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "subagents"
    assert screen.selected_child_id == "c1"
    nav.tab()
    assert screen.focus == "overview"
    nav.tab()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "subagents"

    # Reverse cycling: subagents -> activity -> overview -> subagents
    nav.tab(reverse=True)
    assert screen.focus == "activity"
    nav.tab(reverse=True)
    assert screen.focus == "overview"
    nav.tab(reverse=True)
    assert screen.focus == "subagents"

    # 3. Move cursor on subagents tab
    nav.move(-1)  # clamped at top
    assert screen.selected_child_id == "c1"
    nav.move(1)
    assert screen.selected_child_id == "c2"
    nav.move(1)
    assert screen.selected_child_id == "c3"
    nav.move(1)  # clamped at bottom
    assert screen.selected_child_id == "c3"
    nav.move(-1)
    assert screen.selected_child_id == "c2"

    screen.child_scroll = 5

    # 4. Enter on subagents drills down into selected child
    nav.enter()
    assert len(nav.stack) == 2
    assert nav.detail_id == "c2"
    child_screen = nav.current_screen
    assert child_screen.node_id == "c2"
    assert child_screen.focus == "overview"

    # 5. Escape from child overview restores parent subagents focus and preserves child_scroll
    nav.escape()
    assert len(nav.stack) == 1
    assert nav.detail_id == "root"
    restored_parent = nav.current_screen
    assert restored_parent.focus == "subagents"
    assert restored_parent.selected_child_id == "c2"
    assert restored_parent.child_scroll == 5

    # 6. Escape from child activity also restores parent subagents focus without corrupting child_scroll
    nav.enter()
    assert len(nav.stack) == 2
    child_screen = nav.current_screen
    nav.tab()
    assert child_screen.focus == "activity"
    nav.escape()
    assert len(nav.stack) == 1
    assert nav.detail_id == "root"
    restored_parent = nav.current_screen
    assert restored_parent.focus == "subagents"
    assert restored_parent.selected_child_id == "c2"
    assert restored_parent.child_scroll == 5

    # 7. Multi-level subagent drill-down and restoration
    nav.enter()
    child_screen = nav.current_screen
    child_screen.child_ids = ["gc1"]
    child_screen.selected_child_id = "gc1"
    child_screen.focus = "subagents"
    child_screen.child_scroll = 2
    nav.enter()
    assert len(nav.stack) == 3
    assert nav.detail_id == "gc1"

    # Escape back to child
    nav.escape()
    assert len(nav.stack) == 2
    assert nav.detail_id == "c2"
    assert nav.current_screen.focus == "subagents"
    assert nav.current_screen.selected_child_id == "gc1"
    assert nav.current_screen.child_scroll == 2

    # Escape back to root
    nav.escape()
    assert len(nav.stack) == 1
    assert nav.detail_id == "root"
    assert nav.current_screen.focus == "subagents"
    assert nav.current_screen.selected_child_id == "c2"
    assert nav.current_screen.child_scroll == 5


def test_subagents_tab_returns_to_overview_when_last_child_disappears():
    nav = NavigationState()
    nav.reconcile(["root"])
    nav.enter()
    nav.sync_children(["child"])
    nav.tab()
    nav.tab()
    screen = nav.current_screen
    assert screen.focus == "subagents"
    screen.child_scroll = 4
    nav.sync_children([])
    assert screen.focus == "overview"
    assert screen.selected_child_id is None
    assert screen.child_scroll == 0
    nav.enter()
    assert nav.detail_id == "root"
    nav.tab()
    assert screen.focus == "activity"
    nav.tab()
    assert screen.focus == "overview"


def test_home_provider_keys_switch_tab():
    from types import SimpleNamespace
    nav = NavigationState()
    roots = [SimpleNamespace(thread_id=p, default_provider=p) for p in ("claude", "codex", "antigravity")]
    nav.reconcile_roots(roots)
    browser = TelemetryBrowser(TerminalAdapter(), nav)
    for key, provider in (("2", "claude"), ("3", "codex"), ("4", "antigravity"), ("1", "all")):
        nav.list_scroll = 10
        browser.handle_key(key)
        assert nav.home_provider == provider
        assert nav.selected_id == ("claude" if provider == "all" else provider)
        assert nav.list_scroll == 0
        nav.move(1)
        assert nav.selected_id in nav.ids
    nav.enter()
    browser.handle_key("4")
    assert nav.home_provider == "all"
    nav.escape()
    nav.period = "today"
    browser.handle_key("4")
    assert nav.home_provider == "antigravity"


def test_session_overview_context_graph_fills_spare_height():
    from test_cli_and_ui import _graph_node
    node = _activity_node()
    node.context_samples = _graph_node([1000 * i for i in range(1, 20)], limit=200_000).context_samples
    nav = _open_overview(node)
    nav.current_screen.focus = "overview"

    lines = _render_lines(node, nav, 80, 100)
    assert len(lines) == 80
    # Find line index of Context section and Providers & models section
    ctx_idx = next(i for i, line in enumerate(lines) if "Context" in line)
    pm_idx = next(i for i, line in enumerate(lines) if "Providers & models" in line)
    graph_lines = pm_idx - ctx_idx - 1
    # Graph height absorbs spare height
    assert graph_lines > 50
    assert pm_idx >= 70


def test_tab_reverse_direction_on_overview_activity_subagents():
    node = _activity_node()
    nav = _open_overview(node)
    nav.current_screen.focus = "overview"
    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)

    # 3 tabs with children: overview <-> activity <-> subagents
    # Forward: overview -> activity -> subagents -> overview
    browser.handle_key("TAB")
    assert nav.current_screen.focus == "activity"
    browser.handle_key("TAB")
    assert nav.current_screen.focus == "subagents"
    browser.handle_key("TAB")
    assert nav.current_screen.focus == "overview"

    # Reverse: overview -> subagents -> activity -> overview
    browser.handle_key("SHIFT_TAB")
    assert nav.current_screen.focus == "subagents"
    browser.handle_key("SHIFT_TAB")
    assert nav.current_screen.focus == "activity"
    browser.handle_key("SHIFT_TAB")
    assert nav.current_screen.focus == "overview"

    # Tab and Shift-Tab are exact opposites
    browser.handle_key("TAB")
    assert nav.current_screen.focus == "activity"
    browser.handle_key("SHIFT_TAB")
    assert nav.current_screen.focus == "overview"

    # Without children (2 tabs: overview <-> activity)
    nav.current_screen.child_ids = []
    nav.current_screen.focus = "overview"
    browser.handle_key("SHIFT_TAB")
    assert nav.current_screen.focus == "activity"
    browser.handle_key("SHIFT_TAB")
    assert nav.current_screen.focus == "overview"


def test_home_chats_merge_sources_and_map_real_providers():
    from types import SimpleNamespace
    from t3_telemetry.usage import ExternalChat
    from t3_telemetry.tui import home_chats, home_roots

    roots = [
        SimpleNamespace(
            thread_id="t1",
            title="Claude thread",
            default_provider="claudeAgent",
            model="claude-3-7-sonnet",
            thinking_level="high",
            created_at="2026-11-01T00:00:00Z",
            updated_at="2026-11-02T07:34:06.425Z",
        ),
        SimpleNamespace(
            thread_id="t2",
            default_provider="antigravity_gemini_main",
            created_at="2026-11-03T10:00:00Z",
        ),
        SimpleNamespace(
            thread_id="t3",
            default_provider="codex_e2b9c7",
            created_at="2026-11-01T12:00:00Z",
        ),
        SimpleNamespace(
            thread_id="t_none",
            default_provider="unknown_provider",
        ),
    ]
    external = [
        ExternalChat(
            thread_id="session:claude:cli",
            title="Outside Claude",
            origin="CLI",
            provider="Claude",
            model="claude-3-5-sonnet",
            last_active="2026-11-04T09:00:00Z",
        ),
        ExternalChat(
            thread_id="session:codex:sdk",
            title="Outside Codex",
            origin="SDK",
            provider="Codex",
            model="o3",
            last_active="2026-11-02T12:00:00Z",
        ),
        ExternalChat(
            thread_id="session:other:cli",
            title="Other CLI",
            origin="CLI",
            provider="Other",
            model=None,
            last_active=None,
        ),
    ]

    chats = home_chats(roots, external)

    # Ordering: newest first by parsed timestamp; None goes last, stable tie-breaking
    assert [c.thread_id for c in chats] == [
        "session:claude:cli",
        "t2",
        "session:codex:sdk",
        "t1",
        "t3",
        "t_none",
        "session:other:cli",
    ]

    # Verify field population and canonical provider mapping
    t1_chat = next(c for c in chats if c.thread_id == "t1")
    assert t1_chat.provider == "claude"
    assert t1_chat.title == "Claude thread"
    assert t1_chat.model == "claude-3-7-sonnet"
    assert t1_chat.origin == "T3"
    assert t1_chat.last_active == "2026-11-02T07:34:06.425Z"
    assert t1_chat.created_at == "2026-11-01T00:00:00Z"
    assert t1_chat.reasoning == "high"

    t2_chat = next(c for c in chats if c.thread_id == "t2")
    assert t2_chat.provider == "antigravity"
    assert t2_chat.title == "t2"
    assert t2_chat.model is None
    assert t2_chat.origin == "T3"
    assert t2_chat.last_active == "2026-11-03T10:00:00Z"

    t3_chat = next(c for c in chats if c.thread_id == "t3")
    assert t3_chat.provider == "codex"

    ext_claude = next(c for c in chats if c.thread_id == "session:claude:cli")
    assert ext_claude.provider == "claude"
    assert ext_claude.origin == "CLI"
    assert ext_claude.created_at is None
    assert ext_claude.reasoning is None

    ext_other = next(c for c in chats if c.thread_id == "session:other:cli")
    assert ext_other.provider is None

    # Filtering with home_roots
    assert [c.thread_id for c in home_roots(chats, "all")] == [c.thread_id for c in chats]
    assert [c.thread_id for c in home_roots(chats, "claude")] == ["session:claude:cli", "t1"]
    assert [c.thread_id for c in home_roots(chats, "antigravity")] == ["t2"]
    assert [c.thread_id for c in home_roots(chats, "codex")] == ["session:codex:sdk", "t3"]


def test_home_provider_tab_selects_outside_chat():
    from t3_telemetry.usage import ExternalChat
    from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter

    nav = NavigationState()

    external = [
        ExternalChat(
            thread_id="session:claude:cli-123",
            title="Terminal refactor",
            origin="CLI",
            provider="Claude",
            model="claude-3-5-sonnet",
            last_active="2026-11-04T09:00:00Z",
        )
    ]
    nav.home_chat_scope = "all"
    nav.reconcile_roots([], external=external)
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    # Pressing '2' switches to the "claude" provider tab
    browser.handle_key("2")
    assert nav.home_provider == "claude"
    assert nav.selected_id == "session:claude:cli-123"

    # Enter pushes ScreenState with the session: id
    browser.handle_key("ENTER")
    assert len(nav.stack) == 1
    assert nav.stack[0].node_id == "session:claude:cli-123"
    assert nav.detail_id == "session:claude:cli-123"


def test_navigation_state_inspector_toggle():
    nav = NavigationState()
    assert nav.inspector is True
    nav.toggle_inspector()
    assert nav.inspector is False
    nav.toggle_inspector()
    assert nav.inspector is True


def test_home_usage_period_navigation_and_clamping():
    nav = NavigationState(home_focus="usage")
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    assert nav.selected_period == "today"

    # Clamping at left end: today
    for key in ("LEFT", "a", "A", "h"):
        browser.handle_key(key)
        assert nav.selected_period == "today"

    # Moving right: today -> week -> month -> lifetime
    browser.handle_key("RIGHT")
    assert nav.selected_period == "week"
    browser.handle_key("d")
    assert nav.selected_period == "month"
    browser.handle_key("d")
    assert nav.selected_period == "lifetime"

    # Clamping at right end: lifetime
    for key in ("RIGHT", "d", "D"):
        browser.handle_key(key)
        assert nav.selected_period == "lifetime"

    # Moving left: lifetime -> month -> week -> today
    browser.handle_key("LEFT")
    assert nav.selected_period == "month"
    browser.handle_key("LEFT")
    assert nav.selected_period == "week"
    browser.handle_key("a")
    assert nav.selected_period == "today"
    browser.handle_key("A")
    assert nav.selected_period == "today"
    browser.handle_key("h")
    assert nav.selected_period == "today"


def test_home_inspector_toggle_keys():
    nav = NavigationState(home_focus="usage")
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    assert nav.inspector is True
    browser.handle_key("i")
    assert nav.inspector is False
    browser.handle_key("I")
    assert nav.inspector is True

    # Also toggles when chats are focused on Home
    nav.home_focus = "threads"
    browser.handle_key("i")
    assert nav.inspector is False
    browser.handle_key("I")
    assert nav.inspector is True


def test_home_chats_focus_period_keys_switch_chat_scope_tab():
    nav = NavigationState(home_focus="threads")
    nav.ids = ["chat1", "chat2", "chat3"]
    nav.selected_id = "chat2"
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    assert nav.home_chat_scope == "t3"
    for i, key in enumerate(("LEFT", "a", "A", "h", "RIGHT", "d", "D", "l"), 1):
        browser.handle_key(key)
        assert nav.selected_period == "today"
        assert nav.home_chat_scope == ("all" if i % 2 == 1 else "t3")
        assert nav.selected_id == "chat2"


def test_period_keys_are_noop_outside_home_and_period_inspector_is_noop():
    from t3_telemetry.tui import ScreenState

    # 1. In a session (stack not empty)
    nav_session = NavigationState()
    nav_session.stack = [ScreenState(node_id="session:s1")]
    browser_session = TelemetryBrowser(TerminalAdapter(), nav_session)

    assert nav_session.inspector is True
    for key in ("a", "A", "d", "D", "h", "l", "LEFT", "RIGHT"):
        handled = browser_session.handle_key(key)
        assert handled is True
        assert nav_session.inspector is True
        assert nav_session.selected_period == "today"

    # 2. In a period screen (period is not None), inspector keys are no-ops
    nav_period = NavigationState(period="week")
    browser_period = TelemetryBrowser(TerminalAdapter(), nav_period)

    assert nav_period.inspector is True
    for key in ("i", "I"):
        handled = browser_period.handle_key(key)
        assert handled is True
        assert nav_period.inspector is True
        assert nav_period.period == "week"


def test_period_offset_navigation_and_clamping():
    from datetime import datetime, timezone
    NOW = datetime(2026, 4, 15, 12, 0, tzinfo=timezone.utc)
    browser = TelemetryBrowser(TerminalAdapter(), NavigationState(period="week"), clock=lambda: NOW)
    nav = browser.navigation

    # [ twice gives offset -2
    browser.handle_key("[")
    assert nav.period_offset == -1
    browser.handle_key("[")
    assert nav.period_offset == -2

    # ] three times clamps to 0
    browser.handle_key("]")
    assert nav.period_offset == -1
    browser.handle_key("]")
    assert nav.period_offset == 0
    browser.handle_key("]")
    assert nav.period_offset == 0

    # With sync_period_bounds({"week": -1}), [ twice stops at -1
    nav.sync_period_bounds({"week": -1})
    browser.handle_key("[")
    assert nav.period_offset == -1
    browser.handle_key("[")
    assert nav.period_offset == -1

    # sync_period_bounds re-clamps an offset that is already lower
    nav.period_offset = -3
    nav.sync_period_bounds({"week": -1})
    assert nav.period_offset == -1


def test_period_granularity_cycling_and_anchors():
    from datetime import datetime, timezone
    NOW = datetime(2026, 4, 15, 12, 0, tzinfo=timezone.utc)  # Wednesday Apr 15, 2026
    browser = TelemetryBrowser(TerminalAdapter(), NavigationState(period="week"), clock=lambda: NOW)
    nav = browser.navigation

    # A / LEFT from week at offset -1 gives today at the offset of that week's Monday
    nav.period_offset = -1
    browser.handle_key("LEFT")
    assert nav.period == "today"
    # Week at offset -1 for Apr 15 2026 has Monday on Apr 6 2026. Apr 6 - Apr 15 = -9 days.
    assert nav.period_offset == -9

    # D / RIGHT from today at offset 0 gives week at offset 0
    nav.period = "today"
    nav.period_offset = 0
    browser.handle_key("d")
    assert nav.period == "week"
    assert nav.period_offset == 0

    # D / RIGHT from month at offset -1 gives lifetime at offset 0
    nav.period = "month"
    nav.period_offset = -1
    browser.handle_key("RIGHT")
    assert nav.period == "lifetime"
    assert nav.period_offset == 0

    # D / RIGHT from lifetime gives today at offset 0
    browser.handle_key("D")
    assert nav.period == "today"
    assert nav.period_offset == 0


def test_period_provider_keys_and_escape():
    from datetime import datetime, timezone
    NOW = datetime(2026, 4, 15, 12, 0, tzinfo=timezone.utc)
    nav = NavigationState(period="week", selected_top_id="th-1", top_scroll=5)
    browser = TelemetryBrowser(TerminalAdapter(), nav, clock=lambda: NOW)

    # Pressing 2 on the period screen sets home_provider == "claude" and clears selected_top_id
    browser.handle_key("2")
    assert nav.home_provider == "claude"
    assert nav.selected_top_id is None
    assert nav.top_scroll == 0

    # Esc returns Home with selected_period equal to the period that was shown and period_offset == 0
    nav.period_offset = -3
    browser.handle_key("ESC")
    assert nav.period is None
    assert nav.selected_period == "week"
    assert nav.period_offset == 0


def test_period_reset_offset_keys():
    from datetime import datetime, timezone
    NOW = datetime(2026, 4, 15, 12, 0, tzinfo=timezone.utc)
    nav = NavigationState(period="week", period_offset=-3, selected_top_id="th-1", top_scroll=4)
    browser = TelemetryBrowser(TerminalAdapter(), nav, clock=lambda: NOW)

    browser.handle_key("t")
    assert nav.period_offset == 0
    assert nav.selected_top_id is None
    assert nav.top_scroll == 0

    nav.period_offset = -2
    nav.selected_top_id = "th-2"
    nav.top_scroll = 2
    browser.handle_key("T")
    assert nav.period_offset == 0
    assert nav.selected_top_id is None
    assert nav.top_scroll == 0


def test_home_keys_unaffected_by_period_navigation():
    # Home behaviour must not change: A/D still move selected card, Tab switches usage/chats
    nav = NavigationState(home_focus="usage", selected_period="today")
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    browser.handle_key("d")
    assert nav.selected_period == "week"
    browser.handle_key("a")
    assert nav.selected_period == "today"

    browser.handle_key("TAB")
    assert nav.home_focus == "threads"
    browser.handle_key("TAB")
    assert nav.home_focus == "usage"

    # Enter from home usage sets period_offset = 0
    nav.period_offset = -5
    browser.handle_key("ENTER")
    assert nav.period == "today"
    assert nav.period_offset == 0


def test_home_mixed_chat_survives_filter_refresh():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _home_body, _home_model_label
    from t3_telemetry.tui import home_chats
    from t3_telemetry.usage import ChatModelHistory

    root = SimpleNamespace(thread_id="mixed", title="日本語 🧪", model="gemini-neon", driver="antigravity")
    models = ("gemini-4-argon", "gemini-neon", "gemini-flash")
    history = {"mixed": ChatModelHistory("antigravity", models[0], ("antigravity", "codex", "claude"),
                                        {"antigravity": models, "codex": ("gpt-5",), "claude": ("claude-opus",)})}
    chat = home_chats([root], history=history)[0]
    assert _home_model_label(chat).plain == "argon-4+Codex+Claude"
    assert _home_model_label(home_chats([root])[0]).plain.endswith("neon")
    child_only = {"mixed": ChatModelHistory(None, None, ("codex",), {"codex": ("gpt-5",)})}
    assert _home_model_label(home_chats([root], history=child_only)[0]).plain == "neon+Codex"
    # Narrow rows shorten the starter, then drop providers, but never erase the starter.
    assert _home_model_label(chat, 14).plain == "argon-4+Codex"
    assert _home_model_label(chat, 10).plain == "arg…+Codex"
    unknown = {"mixed": ChatModelHistory("antigravity", None, ("antigravity", "codex"), {"codex": ("gpt-5",)})}
    assert _home_model_label(home_chats([root], history=unknown)[0], 14).plain == "Antig.+Codex"
    nav = NavigationState()
    browser = TelemetryBrowser(None, nav)
    nav.reconcile_roots([root], history=history)
    for key in "234":
        browser.handle_key(key)
        nav.reconcile_roots([root], history=history)
        assert nav.ids == ["mixed"]
        browser.handle_key("ENTER")
        assert nav.detail_id == "mixed"
        browser.handle_key("ESC")
    usage = SimpleNamespace(external=[], chat_history=history)
    lines = _home_body([root], usage, nav, None, 4, 56, now := datetime.now(timezone.utc))
    browser.handle_key("V")  # no history page: V is inert
    assert nav.selected_id == "mixed" and not nav.stack


def test_rolling_calendar_window_mode_and_period_focus_flow():
    from datetime import datetime, timezone
    from t3_telemetry.usage import period_window

    NOW = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)
    nav = NavigationState(home_focus="usage")
    assert nav.window_mode == "calendar"
    browser = TelemetryBrowser(TerminalAdapter(), nav, clock=lambda: NOW)

    # V on Overview usage switches calendar <-> rolling using corresponding slots
    browser.handle_key("d")
    assert nav.selected_period == "week"
    browser.handle_key("v")
    assert nav.window_mode == "rolling"
    assert nav.selected_period == "7d"

    # A/D on Overview usage moves across rolling keys and clamps
    browser.handle_key("d")
    assert nav.selected_period == "30d"
    browser.handle_key("d")
    assert nav.selected_period == "90d"
    browser.handle_key("d")
    assert nav.selected_period == "90d"
    browser.handle_key("a")
    browser.handle_key("a")
    assert nav.selected_period == "7d"

    # V on Overview chats is a no-op
    browser.handle_key("TAB")
    assert nav.home_focus == "threads"
    browser.handle_key("v")
    assert nav.window_mode == "rolling"
    browser.handle_key("TAB")
    assert nav.home_focus == "usage"

    # Enter opens rolling 7d, [ shifts to -1, T resets, provider filter works
    browser.handle_key("ENTER")
    assert nav.period == "7d"
    assert nav.period_offset == 0
    browser.handle_key("[")
    assert nav.period_offset == -1
    browser.handle_key("2")
    assert nav.home_provider == "claude"
    browser.handle_key("t")
    assert nav.period_offset == 0

    # Tab/Shift-Tab in Usage toggles focus between threads and models; empty models stays threads
    browser.handle_key("TAB")
    assert nav.period_focus == "threads"
    nav.sync_period_models([("claude", "claude-opus-4-5")], period_window("7d", NOW))
    browser.handle_key("TAB")
    assert nav.period_focus == "models" and nav.models_expanded
    browser.handle_key("SHIFT_TAB")
    assert nav.period_focus == "threads"

    # V in Usage resets comparison offset and maps slot
    browser.handle_key("[")
    assert nav.period_offset == -1
    browser.handle_key("V")
    assert nav.window_mode == "calendar"
    assert nav.period == "week"
    assert nav.period_offset == 0

    # Esc preserves selected key and resets offset
    browser.handle_key("[")
    browser.handle_key("ESC")
    assert nav.period is None
    assert nav.selected_period == "week"
    assert nav.period_offset == 0

    # Switching back to rolling works with monkeypatched shorter key tuple (no global PERIODS length assumption)
    import t3_telemetry.tui as tui_mod
    orig = tui_mod.period_keys
    try:
        tui_mod.period_keys = lambda mode: ("today", "week") if mode == "calendar" else ("24h", "7d")
        nav2 = NavigationState(home_focus="usage", selected_period="week")
        b2 = TelemetryBrowser(TerminalAdapter(), nav2, clock=lambda: NOW)
        b2.handle_key("d")
        assert nav2.selected_period == "week"
        b2.handle_key("v")
        assert nav2.selected_period == "7d"
    finally:
        tui_mod.period_keys = orig


def test_browser_frame_threads_live_index_through_every_screen_and_alias():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _home_header
    from t3_telemetry.live_activity import LiveActivity

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    node = _activity_node(n_children=2)
    live = {"th": LiveActivity("running", "Bash", now - timedelta(seconds=7), 40.0, "step", 2, 2)}

    def frame_text(nav, **kwargs):
        buf = io.StringIO()
        layout = _browser_frame([node], node=node, nav=nav, height=61, width=110, max_steps=50,
                                now=now, live_index=live, **kwargs)
        Console(file=buf, width=110, height=61, color_system=None).print(layout)
        return buf.getvalue()

    home = NavigationState()
    home.reconcile([node.thread_id])
    for kwargs in ({}, {"quota_effort": None}, {"period_effort": None}, {"effort": None}, {"unknown_metric": 1}):
        text = frame_text(home, **kwargs)
        assert " 40 " in next(line for line in text.splitlines() if "▶ Parent" in line)  # the list row
        assert "Bash" in text and "40 output tok/s" in text and "2 running" in text and "7s ago" in text  # Inspector
    # Session precedence: the detail view renders its own screen; Overview live detail stays off it.
    detail = _open_overview(node)
    assert "tok/s" not in frame_text(detail)

    # Multiple providers: the running count follows the provider tab, external sessions included.
    external = SimpleNamespace(thread_id="session:codex:ext", title="Ext", model="gpt-5-codex", provider="codex",
                               origin="CLI", last_active="2026-11-20T13:59:00Z")
    usage = SimpleNamespace(external=[external], chat_history=None, all_time={})
    both = {**live, "session:codex:ext": LiveActivity("running", "exec_command", now)}
    counts = {}
    for provider in ("all", "claude", "codex", "antigravity"):
        nav = NavigationState(home_provider=provider)
        counts[provider] = _home_header([node], usage, nav, None, now, 110, live_index=both).plain
    assert "● 2 running" in counts["all"]
    assert "● 1 running" in counts["claude"] and "● 1 running" in counts["codex"]
    assert "running" not in counts["antigravity"]


def test_focus_events_and_terminal_lifecycle():
    import signal

    master, slave = pty.openpty()
    class Stream:
        def fileno(self):
            return slave
    adapter = PosixTerminalAdapter(Stream())
    previous_handler = signal.getsignal(signal.SIGWINCH)
    try:
        os.set_blocking(master, False)
        adapter.begin()
        assert os.read(master, 100) == b"\x1b[?1004h"
        selector = adapter._selector
        os.write(master, b"\x1b[I\x1b[O")
        assert adapter.read_key(0.2) == "FOCUS_IN"
        assert adapter.read_key(0.2) == "FOCUS_OUT"
        assert adapter._selector is selector
        signal.raise_signal(signal.SIGWINCH)
        assert any(key.fileobj == adapter._wake_r for key, _ in selector.select(0.2))
        assert adapter.read_key(0.2) is None
        adapter.end()
        assert signal.getsignal(signal.SIGWINCH) == previous_handler
        assert os.read(master, 100) == b"\x1b[?1004l"
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_wake_interrupts_read():
    import threading
    master, slave = pty.openpty()
    class Stream:
        def fileno(self):
            return slave
    adapter = PosixTerminalAdapter(Stream())
    try:
        adapter.begin()
        result = []
        thread = threading.Thread(target=lambda: result.append(adapter.read_key(2.0)))
        thread.start()
        time.sleep(0.02)
        start = time.monotonic()
        adapter.wake()
        thread.join(0.2)
        assert not thread.is_alive()
        assert time.monotonic() - start < 0.2
        assert result == [None]
    finally:
        adapter.end()
        os.close(master)
        os.close(slave)


def test_focus_preserves_notice():
    browser = TelemetryBrowser(TerminalAdapter())
    browser.navigation.notice = "notice"
    for key in ("FOCUS_IN", "FOCUS_OUT"):
        assert browser.handle_key(key) is True
        assert browser.navigation.notice == "notice"


@pytest.mark.parametrize("headless", [False, True])
def test_live_loop_leaves_syncing_to_a_running_headless_tracker(tmp_path, monkeypatch, headless):
    from types import SimpleNamespace
    import t3_telemetry.cli as cli
    from t3_telemetry.quota_log import mark_tracker
    from t3_telemetry.store import TelemetryStore

    calls = []

    class Collector:
        def sync(self, snapshot):
            calls.append(snapshot)

    snapshot = SimpleNamespace(threads={}, provider_turns_by_thread={}, subagents_by_parent={},
                               provider_threads={}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)
    store = TelemetryStore(tmp_path / "store.sqlite")
    store.set_meta("last_sync_at", "previous")
    if headless:
        mark_tracker(store)
    store.close()
    ticks = iter(range(1000))
    args = build_parser().parse_args(["--store", str(tmp_path / "store.sqlite"), "--t3-dir", str(tmp_path),
                                      "--interval", "0.01"])
    assert run_live_loop(args, _adapter=ScriptedAdapter([None, "q"]), _clock=lambda: next(ticks),
                         _live_cls=lambda **kw: CaptureLive(), _collector=Collector()) == 0
    deadline = time.monotonic() + 2
    while not headless and not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert bool(calls) is not headless


def test_view_only_never_syncs_or_polls(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import t3_telemetry.cli as cli

    snapshot = SimpleNamespace(threads={}, provider_turns_by_thread={}, subagents_by_parent={},
                               provider_threads={}, get_provider_thread=lambda _: None)
    monkeypatch.setattr(cli, "read_t3_state", lambda _: snapshot)

    class Collector:
        def sync(self, _snapshot):
            raise AssertionError("view-only must not sync")

    monkeypatch.setattr(cli, "Collector", lambda *a, **k: Collector())
    monkeypatch.setattr(cli, "default_poller", lambda *a, **k: (_ for _ in ()).throw(AssertionError("polled")))
    ticks = iter(range(1000))
    args = build_parser().parse_args(["--store", str(tmp_path / "store.sqlite"), "--t3-dir", str(tmp_path),
                                      "--interval", "0.01", "--view-only"])
    assert args.view_only
    assert run_live_loop(args, _adapter=ScriptedAdapter([None, "q"]), _clock=lambda: next(ticks),
                         _live_cls=lambda **kw: CaptureLive()) == 0
