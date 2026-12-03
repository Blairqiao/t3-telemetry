from contextlib import closing
import sys
import io
import json
import sqlite3
from pathlib import Path
import pytest
from rich.console import Console

from t3_telemetry.models import (
    ModelStep,
    ThreadTelemetryNode,
    TokenMetricsSummary,
)
from t3_telemetry.ui import (
    format_tokens,
    format_duration,
    render_context_bar,
    build_dashboard_renderable,
    build_threads_list_table,
    build_sessions_table,
)
from t3_telemetry.cli import _browser_frame, build_parser, main, run_live_loop
from t3_telemetry.store import TelemetryStore
from t3_telemetry.tui import NavigationState, ScreenState, TerminalAdapter


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def test_format_tokens():
    assert format_tokens(None) == "0"
    assert format_tokens(0) == "0"
    assert format_tokens(-5) == "0"
    assert format_tokens(500) == "500"
    assert format_tokens(999) == "999"
    assert format_tokens(1000) == "1.0k"
    assert format_tokens(1540) == "1.5k"
    # Decimals drop as values grow, so millions are never narrower than thousands.
    assert format_tokens(99_949) == "99.9k"
    assert format_tokens(99_950) == "100k"
    assert format_tokens(146_300) == "146k"
    assert format_tokens(999_499) == "999k"
    assert format_tokens(999_999) == "1.00M"
    assert format_tokens(1_000_000) == "1.00M"
    assert format_tokens(1_048_576) == "1.05M"
    assert format_tokens(9_994_999) == "9.99M"
    assert format_tokens(41_800_000) == "41.8M"
    assert format_tokens(231_090_000) == "231.1M"
    assert len(format_tokens(146_300)) < len(format_tokens(3_120_000))
    # Billions
    assert format_tokens(999_949_999) == "999.9M"
    assert format_tokens(999_950_000) == "1.00B"
    assert format_tokens(1_000_000_000) == "1.00B"
    assert format_tokens(1_250_000_000) == "1.25B"
    assert format_tokens(9_994_999_999) == "9.99B"
    assert format_tokens(9_995_000_000) == "10.0B"
    assert format_tokens(12_400_000_000) == "12.4B"
    assert format_tokens(231_090_000_000) == "231.1B"


def test_magnitude_text_styles_by_unit():
    from t3_telemetry.ui import TOKEN_MILLIONS_STYLE, UNIT_MILLIONS_STYLE, magnitude_text, token_text

    billions = token_text(1_250_000_000)
    assert billions.plain == "1.25B"
    assert [(span.start, span.end, span.style) for span in billions.spans] == [(0, 4, "bold"), (4, 5, UNIT_MILLIONS_STYLE)]
    millions = token_text(3_120_000)
    assert millions.plain == "3.12M"
    assert TOKEN_MILLIONS_STYLE == "bold"
    assert [(span.start, span.end, span.style) for span in millions.spans] == [(0, 4, "bold"), (4, 5, UNIT_MILLIONS_STYLE)]
    assert token_text(146_300).plain == "146k" and [(span.start, span.end, span.style) for span in token_text(146_300).spans] == [(3, 4, "dim")]
    small = token_text(850)
    assert small.plain == "850" and small.spans[0].style == "dim"
    approx = magnitude_text("2.50M~")
    assert approx.plain == "2.50M~" and any(span.style == TOKEN_MILLIONS_STYLE for span in approx.spans)
    approx_b = magnitude_text("1.50B~")
    assert approx_b.plain == "1.50B~" and any(span.style == TOKEN_MILLIONS_STYLE for span in approx_b.spans)
    for other in ("$2.04", "unpriced", "syncing…", "—"):
        assert magnitude_text(other).plain == other and not magnitude_text(other).spans


def test_format_axis_tokens():
    from t3_telemetry.ui import format_axis_tokens

    assert format_axis_tokens(0) == "0"
    assert format_axis_tokens(500) == "500"
    assert format_axis_tokens(2500) == "2.5k"
    assert format_axis_tokens(100_000) == "100k"
    assert format_axis_tokens(1_000_000) == "1M"
    assert format_axis_tokens(2_500_000) == "2.5M"
    assert format_axis_tokens(1_000_000_000) == "1B"
    assert format_axis_tokens(2_500_000_000) == "2.5B"


def test_format_duration():
    assert format_duration(None) == "0.0s"
    assert format_duration(0.0) == "0.0s"
    assert format_duration(-1.0) == "0.0s"
    assert format_duration(5.23) == "5.2s"
    assert format_duration(59.9) == "59.9s"
    assert format_duration(59.94) == "59.9s"
    assert format_duration(60.0) == "1m00s"
    assert format_duration(75.5) == "1m15s"
    assert format_duration(3599) == "59m59s"
    assert format_duration(3600) == "1h00m"
    assert format_duration(3665.0) == "1h01m"
    assert format_duration(85302) == "23h41m"


def test_render_context_bar():
    # Green (< 60%)
    bar_green = render_context_bar(300_000, 1_000_000, width=20)
    assert "green" in bar_green
    assert "300k / 1.00M" in bar_green
    assert "30.0%" in bar_green

    # Yellow (60% - 85%)
    bar_yellow = render_context_bar(700_000, 1_000_000, width=20)
    assert "yellow" in bar_yellow
    assert "700k / 1.00M" in bar_yellow
    assert "70.0%" in bar_yellow

    # Red (> 85%)
    bar_red = render_context_bar(900_000, 1_000_000, width=20)
    assert "red" in bar_red
    assert "900k / 1.00M" in bar_red
    assert "90.0%" in bar_red

    # Zero max tokens edge case
    bar_zero = render_context_bar(100, 0, width=20)
    assert "0.0%" in bar_zero


def test_build_dashboard_renderable_self_only():
    step1 = ModelStep(
        step_index=1,
        source="main",
        tool_calls=["read_file"],
        input_tokens=1000,
        cache_read_tokens=500,
        thinking_tokens=200,
        response_tokens=100,
        output_tokens=300,
        duration_seconds=1.2,
    )
    self_summary = TokenMetricsSummary(
        input_tokens=1000,
        cache_read_tokens=500,
        thinking_tokens=200,
        response_tokens=100,
        output_tokens=300,
        step_count=1,
        duration_seconds=1.2,
    )
    node = ThreadTelemetryNode(
        thread_id="th-1234567890abcdef",
        title="Main Thread Working On Telemetry",
        driver="antigravity",
        provider_instance_id="antigravity_gemini",
        model="gemini-3.8-flash",
        thinking_level="high",
        status="running",
        context_used_tokens=1500,
        context_max_tokens=1048576,
        self_metrics=self_summary,
        rollup_metrics=self_summary,
        steps=[step1],
        combined_steps=[step1],
    )

    renderable = build_dashboard_renderable(node, max_steps=10)

    # Render to narrow 60-col console
    buf_narrow = io.StringIO()
    console_narrow = Console(file=buf_narrow, width=60, color_system=None)
    console_narrow.print(renderable)
    output_narrow = buf_narrow.getvalue()
    assert "Main Thread" in output_narrow
    assert "th-12345" in output_narrow
    assert "RUNNING" in output_narrow
    assert "Whole chat" in output_narrow

    # Render to standard wide console
    buf_wide = io.StringIO()
    console_wide = Console(file=buf_wide, width=120, color_system=None)
    console_wide.print(renderable)
    output_wide = buf_wide.getvalue()
    assert "read_file" in output_wide
    assert "Whole chat · this agent" in output_wide
    assert "Current turn (running)" in output_wide
    assert "Chat + subagents" in output_wide


def test_build_dashboard_renderable_with_subagents():
    child_step = ModelStep(
        step_index=1,
        source="sub-1",
        tool_calls=["pytest"],
        input_tokens=2000,
        cache_read_tokens=1000,
        thinking_tokens=300,
        response_tokens=150,
        output_tokens=450,
        duration_seconds=2.5,
    )
    child_summary = TokenMetricsSummary(
        input_tokens=2000,
        cache_read_tokens=1000,
        thinking_tokens=300,
        response_tokens=150,
        output_tokens=450,
        step_count=1,
        duration_seconds=2.5,
    )
    child_node = ThreadTelemetryNode(
        thread_id="child-subagent-1",
        title="Research Subagent",
        driver="antigravity",
        provider_instance_id="antigravity_gemini",
        model="gemini-3.8-flash",
        status="completed",
        self_metrics=child_summary,
        rollup_metrics=child_summary,
        steps=[child_step],
        combined_steps=[child_step],
    )

    parent_summary = TokenMetricsSummary(
        input_tokens=1000,
        cache_read_tokens=500,
        thinking_tokens=100,
        response_tokens=50,
        output_tokens=150,
        step_count=1,
        duration_seconds=1.0,
    )
    rollup_summary = TokenMetricsSummary(
        input_tokens=3000,
        cache_read_tokens=1500,
        thinking_tokens=400,
        response_tokens=200,
        output_tokens=600,
        step_count=2,
        total_subagents=1,
        duration_seconds=3.5,
    )
    parent_step = ModelStep(
        step_index=1,
        source="main",
        tool_calls=["delegate_task"],
        input_tokens=1000,
        cache_read_tokens=500,
        thinking_tokens=100,
        response_tokens=50,
        output_tokens=150,
        duration_seconds=1.0,
    )
    parent_node = ThreadTelemetryNode(
        thread_id="parent-thread-id",
        title="Root Orchestrator",
        driver="codex",
        provider_instance_id="codex",
        model="gpt-5-codex",
        status="idle",
        self_metrics=parent_summary,
        rollup_metrics=rollup_summary,
        steps=[parent_step],
        combined_steps=[parent_step, child_step],
        subagents=[child_node],
    )

    renderable = build_dashboard_renderable(parent_node, max_steps=10)
    buf = io.StringIO()
    console = Console(file=buf, width=120, color_system=None)
    console.print(renderable)
    output = buf.getvalue()

    assert "Subagents & Delegated Runs" in output
    assert "Research Subagent" in output
    assert "sub-1" in output
    assert "gpt-5-codex" in output
    assert "IDLE" in output


def test_build_threads_list_table():
    summary = TokenMetricsSummary(
        input_tokens=5000,
        cache_read_tokens=2500,
        thinking_tokens=600,
        response_tokens=300,
        output_tokens=900,
        step_count=5,
        total_subagents=2,
        duration_seconds=15.0,
    )
    node = ThreadTelemetryNode(
        thread_id="th-abcdef123456",
        title="Feature Thread",
        driver="claude",
        provider_instance_id="claude",
        model="claude-opus-5-5",
        status="running",
        context_used_tokens=12000,
        context_max_tokens=200000,
        self_metrics=summary,
        rollup_metrics=summary,
    )

    table = build_threads_list_table([node])
    buf = io.StringIO()
    console = Console(file=buf, width=120, color_system=None)
    console.print(table)
    output = buf.getvalue()

    assert "Recent T3 Code App Threads" in output
    assert "th-abcde" in output
    assert "Feature" in output and "Thread" in output
    assert "claude" in output
    assert "5.0k" in output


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


@pytest.fixture
def synthetic_t3_dir(tmp_path: Path):
    db_file = tmp_path / "statev2.sqlite"
    conn = sqlite3.connect(db_file)
    create_schema(conn)

    t1_payload = {"modelSelection": {"model": "gemini-3.8-flash", "thinkingLevel": "high"}, "lineage": {"parentThreadId": None}}
    conn.execute("""
    INSERT INTO orchestration_v2_projection_threads
    (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
     active_provider_thread_id, created_at, updated_at, archived_at, deleted_at, payload_json, provider_instance_id)
    VALUES ('th-root-alpha', 'proj-1', 'Alpha Implementation', 'antigravity', 'full-access', 'default',
            'pt-alpha', '2026-11-03T10:00:00Z', '2026-11-03T10:30:00Z', NULL, NULL, ?, 'antigravity_gemini')
    """, (json.dumps(t1_payload),))

    pt_alpha = {"contextUsage": {"usedTokens": 45000, "maxTokens": 1048576}}
    conn.execute("""
    INSERT INTO orchestration_v2_projection_provider_threads
    (provider_thread_id, thread_id, owner_node_id, provider, status, updated_at, payload_json, driver, provider_instance_id)
    VALUES ('pt-alpha', 'th-root-alpha', 'node-1', 'antigravity', 'idle', '2026-11-03T10:30:00Z',
            ?, 'antigravity', 'antigravity_gemini')
    """, (json.dumps(pt_alpha),))

    t2_payload = {"modelSelection": {"model": "claude-opus-5-5"}, "lineage": {"parentThreadId": None}}
    conn.execute("""
    INSERT INTO orchestration_v2_projection_threads
    (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
     active_provider_thread_id, created_at, updated_at, archived_at, deleted_at, payload_json, provider_instance_id)
    VALUES ('th-root-beta', 'proj-1', 'Beta Architecture Design', 'claude', 'full-access', 'default',
            'pt-beta', '2026-11-03T09:00:00Z', '2026-11-03T09:30:00Z', NULL, NULL, ?, 'claude')
    """, (json.dumps(t2_payload),))

    conn.commit()
    conn.close()
    return tmp_path


def test_cli_list(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    from t3_telemetry.store import TelemetryStore, SessionRecord, StepRecord
    path = synthetic_t3_dir / "store.sqlite"
    store = TelemetryStore(path)
    store.upsert_sessions([SessionRecord("agy:1", "antigravity", "1")])
    store.upsert_steps([StepRecord("agy:1", "e", "2026-11-03T10:00:00Z", input_tokens=45000)])
    store.replace_t3_graph([], [{"session_key": "agy:1", "thread_id": "th-root-alpha"}])
    store.close()
    code = main(["--list", "--store", str(path), "--no-store", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 0
    captured = capsys.readouterr().out
    assert "Recent T3 Code App Threads" in captured
    assert "th-root-" in captured
    assert "45.0k" in captured



def test_cli_json_uses_store_usage(synthetic_t3_dir: Path, capsys):
    with sqlite3.connect(synthetic_t3_dir / "statev2.sqlite") as conn:
        conn.execute("UPDATE orchestration_v2_projection_threads SET title = 'Root' WHERE thread_id = 'th-root-alpha'")
    from t3_telemetry.store import TelemetryStore, SessionRecord, StepRecord
    path = synthetic_t3_dir / "store.sqlite"
    store = TelemetryStore(path)
    store.upsert_sessions([SessionRecord("claude:1", "claude", "1"), SessionRecord("codex:2", "codex", "2")])
    store.upsert_steps([StepRecord("claude:1", "a", "2026-11-03T10:00:00Z", input_tokens=123, output_tokens=7),
                        StepRecord("codex:2", "b", "2026-11-03T10:00:00Z", cache_read_tokens=40)])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "th-root-alpha"} for key in ("claude:1", "codex:2")])
    store.close()
    assert main(["--json", "--store", str(path), "--no-store", "--t3-dir", str(synthetic_t3_dir), "Root"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["rollup_metrics"]["total_tokens"] == 170
    assert data["by_provider"]["claude"]["total_tokens"] == 130
    assert data["by_provider"]["codex"]["total_tokens"] == 40

def test_cli_list_json(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["--list", "--json", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["thread_id"] == "th-root-alpha"


def test_cli_once_default_latest(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["--once", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 0
    captured = capsys.readouterr().out
    assert "Alpha Implementation" in captured
    assert "gemini-3.8-flash" in captured


def test_cli_once_query_by_id_prefix(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["th-root-b", "--once", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 0
    captured = capsys.readouterr().out
    assert "Beta Architecture Design" in captured
    assert "claude-opus-5-5" in captured


def test_home_footer_keys():
    from t3_telemetry.cli import _footer_line

    # 1. Usage focused at width 140
    nav_usage = NavigationState(home_focus="usage")
    assert _footer_line(nav_usage, None, 140).plain == "Tab chats  A/D period  E/Enter open  V rolling  $ cost  5 quota  1-4 provider  q quit"
    foot_usage_80 = _footer_line(nav_usage, None, 80).plain
    for hint in ("A/D period", "V roll", "$ cost"):
        assert hint in foot_usage_80

    # 2. The inspector toggle is available for side-by-side and stacked layouts.
    nav_t3 = NavigationState(home_focus="threads")
    foot_140 = _footer_line(nav_t3, None, 140).plain
    assert foot_140 == "Tab usage  W/S move  A/D tab  E/Enter open  I inspector  $ cost  5 quota  1-4 provider  q quit"

    foot_90 = _footer_line(nav_t3, None, 90).plain
    assert foot_90 == "Tab usage  W/S move  A/D tab  E/Enter open  I inspector  $ cost  5 quota  q quit"




def test_cli_once_query_by_title_substring(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["architecture", "--once", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 0
    captured = capsys.readouterr().out
    assert "Beta Architecture Design" in captured


def test_cli_once_not_found(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["nonexistent", "--once", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 1
    err = capsys.readouterr().err
    assert "No thread found" in err


def test_cli_json_found(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["th-root-alpha", "--json", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["thread_id"] == "th-root-alpha"
    assert data["title"] == "Alpha Implementation"
    assert "rollup_metrics" in data


def test_cli_json_not_found(synthetic_t3_dir: Path, capsys: pytest.CaptureFixture):
    code = main(["unknown-id", "--json", "--t3-dir", str(synthetic_t3_dir)])
    assert code == 1
    err = capsys.readouterr().err
    assert "No thread found" in err


def test_cli_live_loop_max_iterations(synthetic_t3_dir: Path):
    parser = build_parser()
    args = parser.parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "0.01"])
    buf = io.StringIO()
    test_console = Console(file=buf, width=120, color_system=None)
    # Live loop with _max_iterations=2 must exit cleanly with code 0
    code = run_live_loop(args, console=test_console, _max_iterations=2)
    assert code == 0


# ==============================================================================
# Comprehensive Event Loop, Viewport, and CLI Behavior Tests
# ==============================================================================

class CaptureLive:
    def __init__(self, *args, **kwargs):
        self.updates = []
        self.console = kwargs.get("console")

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


def test_cli_invalid_intervals_fail_cleanly(capsys: pytest.CaptureFixture):
    for bad in ["0", "-1", "nan", "inf"]:
        with pytest.raises(SystemExit) as exc_info:
            main(["--interval", bad])
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "--interval must be a finite positive number" in err


def test_event_loop_input_repaint_promptly_without_extra_db_poll(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import t3_telemetry.cli as cli_mod

    poll_count = 0
    orig_read_t3_state = cli_mod.read_t3_state

    def counted_read_t3_state(p):
        nonlocal poll_count
        poll_count += 1
        return orig_read_t3_state(p)

    monkeypatch.setattr(cli_mod, "read_t3_state", counted_read_t3_state)

    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "10.0"])
    adapter = ScriptedAdapter(["DOWN", "q"])
    capture = CaptureLive()

    t = 0.0

    def clock():
        nonlocal t
        t += 0.01
        return t

    code = run_live_loop(args, _adapter=adapter, _clock=clock, _live_cls=lambda **kw: capture)
    assert code == 0
    # Must have polled DB only once for the scheduled poll, not for the input key
    assert poll_count == 1
    # Must have rendered initial frame and repainted on DOWN key
    assert len(capture.updates) >= 2
    assert adapter.ended is True


def test_event_loop_resize_repaint_promptly_without_extra_db_poll(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import t3_telemetry.cli as cli_mod

    poll_count = 0
    orig_read_t3_state = cli_mod.read_t3_state

    def counted_read_t3_state(p):
        nonlocal poll_count
        poll_count += 1
        return orig_read_t3_state(p)

    monkeypatch.setattr(cli_mod, "read_t3_state", counted_read_t3_state)

    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "10.0"])
    adapter = ScriptedAdapter([((30, 100), None), "q"], initial_size=(24, 80))
    capture = CaptureLive()

    t = 0.0

    def clock():
        nonlocal t
        t += 0.01
        return t

    code = run_live_loop(args, _adapter=adapter, _clock=clock, _live_cls=lambda **kw: capture)
    assert code == 0
    assert poll_count == 1
    # Live update was triggered for the resize promptly
    assert len(capture.updates) >= 2


def test_event_loop_one_snapshot_per_scheduled_poll_including_query(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import t3_telemetry.cli as cli_mod

    poll_count = 0
    orig_read_t3_state = cli_mod.read_t3_state

    def counted_read_t3_state(p):
        nonlocal poll_count
        poll_count += 1
        return orig_read_t3_state(p)

    monkeypatch.setattr(cli_mod, "read_t3_state", counted_read_t3_state)

    args = build_parser().parse_args(["--no-store", "Beta", "--t3-dir", str(synthetic_t3_dir), "--interval", "0.5"])
    capture = CaptureLive()

    t = 0.0

    def clock():
        nonlocal t
        t += 0.6
        return t

    code = run_live_loop(
        args, _adapter=ScriptedAdapter([None, None]), _clock=clock, _max_iterations=2, _live_cls=lambda **kw: capture
    )
    assert code == 0
    # Exactly one snapshot per scheduled poll, and query resolved from that snapshot
    assert poll_count == 2


def test_event_loop_same_root_build_reuse(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import t3_telemetry.cli as cli_mod

    build_counts = {}
    orig_build = cli_mod.build_thread_node

    def counted_build(tid, snapshot, store, **kwargs):
        build_counts[tid] = build_counts.get(tid, 0) + 1
        return orig_build(tid, snapshot, store, **kwargs)

    monkeypatch.setattr(cli_mod, "build_thread_node", counted_build)

    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "10.0"])
    adapter = ScriptedAdapter(["q"])
    run_live_loop(args, _adapter=adapter, _max_iterations=1, _live_cls=lambda **kw: CaptureLive())

    # th-root-alpha is the selected root, so it must be built once per poll
    assert build_counts.get("th-root-alpha") == 1


def test_event_loop_unchanged_poll_no_redraw(synthetic_t3_dir: Path):
    from t3_telemetry.quota_report import QuotaCache
    from t3_telemetry.usage import UsageCache

    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "1.0"])
    capture = CaptureLive()

    t = 0.0

    def clock():
        nonlocal t
        t += 1.5
        return t

    adapter = ScriptedAdapter([None, None])
    code = run_live_loop(
        args, _adapter=adapter, _clock=clock, _max_iterations=2, _live_cls=lambda **kw: capture,
        _quota_cache=QuotaCache(), _usage_cache=UsageCache(reader=lambda *_: None)
    )
    assert code == 0
    # Redrawn on poll 1, but poll 2 has identical data so no redundant redraw
    assert len(capture.updates) == 1


def test_event_loop_selected_follow_pin_independence(synthetic_t3_dir: Path):
    db_file = synthetic_t3_dir / "statev2.sqlite"
    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "1.0"])
    capture = CaptureLive()

    t = 0.0

    class FollowAdapter(TerminalAdapter):
        def __init__(self):
            self.calls = 0

        def read_key(self, timeout):
            nonlocal t
            self.calls += 1
            if self.calls == 1:
                conn = sqlite3.connect(db_file)
                conn.execute(
                    "UPDATE orchestration_v2_projection_threads SET updated_at = '2026-11-03T11:00:00Z' WHERE thread_id = 'th-root-beta'"
                )
                conn.commit()
                conn.close()
                t += 2.0
                return None
            return "q"

    run_live_loop(
        args, _adapter=FollowAdapter(), _clock=lambda: t, _max_iterations=2, _live_cls=lambda **kw: capture
    )
    assert len(capture.updates) >= 2
    frame2 = capture.updates[-1]
    buf = io.StringIO()
    Console(file=buf, width=80, height=24).print(frame2)
    out = buf.getvalue()
    assert "Beta Architecture Design" in out




def test_event_loop_cleanup_on_interrupt_and_error(synthetic_t3_dir: Path):
    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir), "--interval", "1.0"])

    adapter_interrupt = ScriptedAdapter([KeyboardInterrupt()])
    code = run_live_loop(args, _adapter=adapter_interrupt, _live_cls=lambda **kw: CaptureLive())
    assert code == 0
    assert adapter_interrupt.ended is True

    adapter_error = ScriptedAdapter([RuntimeError("terminal read failure")])
    with pytest.raises(RuntimeError, match="terminal read failure"):
        run_live_loop(args, _adapter=adapter_error, _live_cls=lambda **kw: CaptureLive())
    assert adapter_error.ended is True


def test_noninteractive_fallback(synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch):
    args = build_parser().parse_args(["--no-store", "--t3-dir", str(synthetic_t3_dir)])
    buf = io.StringIO()
    fake_console = Console(file=buf, force_terminal=False, color_system=None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    code = run_live_loop(args, console=fake_console)
    assert code == 0
    out = buf.getvalue()
    assert "Alpha Implementation" in out


def test_activity_isolation_parent_child_grandchild():
    step_gc = ModelStep(step_index=1, tool_calls=["act_gamma"], input_tokens=100)
    grandchild = ThreadTelemetryNode(
        thread_id="th-grandchild",
        title="Grandchild Node",
        driver="antigravity",
        provider_instance_id=None,
        model="gemini-flash",
        steps=[step_gc],
    )

    step_child = ModelStep(step_index=1, tool_calls=["act_beta"], input_tokens=200)
    child = ThreadTelemetryNode(
        thread_id="th-child",
        title="Child Node",
        driver="antigravity",
        provider_instance_id=None,
        model="gemini-flash",
        steps=[step_child],
        subagents=[grandchild],
    )

    step_parent = ModelStep(step_index=1, tool_calls=["act_alpha"], input_tokens=500)
    parent = ThreadTelemetryNode(
        thread_id="th-parent",
        title="Parent Root Node",
        driver="codex",
        provider_instance_id=None,
        model="gpt-5-codex",
        steps=[step_parent],
        combined_steps=[step_parent, step_child, step_gc],
        subagents=[child],
    )

    nav = NavigationState()
    nav.reconcile(["th-parent"])
    nav.enter()

    # 1. Render Parent View: Only parent's own steps appear, NOT child or grandchild steps
    nav.current_screen.focus = "activity"
    layout_parent = _browser_frame([], node=parent, nav=nav, height=30, width=100)
    buf_p = io.StringIO()
    Console(file=buf_p, width=100, height=30).print(layout_parent)
    out_p = buf_p.getvalue()
    assert "act_alpha" in out_p
    assert "act_beta" not in out_p
    assert "act_gamma" not in out_p

    # 2. Render Child View: Only child's own steps appear
    nav.stack.append(ScreenState(node_id="th-child", title="Child Node", focus="activity"))
    layout_child = _browser_frame([], node=child, nav=nav, height=30, width=100)
    buf_c = io.StringIO()
    Console(file=buf_c, width=100, height=30).print(layout_child)
    out_c = buf_c.getvalue()
    assert "act_beta" in out_c
    assert "act_alpha" not in out_c
    assert "act_gamma" not in out_c

    # 3. Render Grandchild View: Only grandchild's own steps appear
    nav.stack.append(ScreenState(node_id="th-grandchild", title="Grandchild Node", focus="activity"))
    layout_gc = _browser_frame([], node=grandchild, nav=nav, height=30, width=100)
    buf_gc = io.StringIO()
    Console(file=buf_gc, width=100, height=30).print(layout_gc)
    out_gc = buf_gc.getvalue()
    assert "act_gamma" in out_gc
    assert "act_alpha" not in out_gc
    assert "act_beta" not in out_gc


def test_missing_child_telemetry_renders_usable_screen():
    empty_child = ThreadTelemetryNode(
        thread_id="th-empty-child",
        title="Empty Native Child",
        driver="antigravity",
        provider_instance_id=None,
        model="gemini-flash",
        status="completed",
        steps=[],
    )

    nav = NavigationState()
    nav.stack = [ScreenState(node_id="th-empty-child", title=empty_child.title, focus="activity")]

    layout = _browser_frame([], node=empty_child, nav=nav, height=24, width=80)
    buf = io.StringIO()
    Console(file=buf, width=80, height=24).print(layout)
    out = buf.getvalue()

    assert "Empty Native Child" in out
    assert "No recorded activity for this agent." in out
    assert "COMPLETED" in out


def test_query_sets_selected_id_so_escape_lands_on_queried_chat(synthetic_t3_dir: Path):
    args = build_parser().parse_args(["--no-store",
        "--t3-dir", str(synthetic_t3_dir),
        "Beta",
    ])
    capture = CaptureLive()

    class EscAdapter(TerminalAdapter):
        def __init__(self):
            self.calls = 0

        def read_key(self, timeout):
            self.calls += 1
            if self.calls == 1:
                return "ESC"
            return "q"

    adapter = EscAdapter()
    run_live_loop(args, _adapter=adapter, _max_iterations=2, _live_cls=lambda **kw: capture)

    # After ESC, user is back on the list view and selection is on the queried chat th-root-beta
    last_frame = capture.updates[-1]
    buf = io.StringIO()
    Console(file=buf, width=80, height=24).print(last_frame)
    out = buf.getvalue()
    # The selection marker ▶ must be next to Beta Architecture Design
    assert any("▶" in line and "Beta Architecture" in line for line in out.splitlines())


def test_snapshot_list_and_subagent_table_title_status_colors_no_status_column():
    running_node = ThreadTelemetryNode(
        thread_id="th-run-1234",
        title="Running Thread",
        driver="codex",
        provider_instance_id=None,
        model="gpt-5-codex",
        status="running",
    )
    failed_node = ThreadTelemetryNode(
        thread_id="th-fail-1234",
        title="Failed Thread",
        driver="claude",
        provider_instance_id=None,
        model="claude-opus-5-5",
        status="failed",
    )

    # 1. Snapshot list table: No dedicated Status column
    table = build_threads_list_table([running_node, failed_node])
    col_names = [col.header for col in table.columns]
    assert "Status" not in col_names

    # 2. Subagents table in dashboard renderable: No dedicated Status column
    parent = ThreadTelemetryNode(
        thread_id="th-parent",
        title="Parent Thread",
        driver="codex",
        provider_instance_id=None,
        model="gpt-5-codex",
        status="idle",
        subagents=[running_node, failed_node],
    )
    renderable = build_dashboard_renderable(parent)
    buf = io.StringIO()
    Console(file=buf, width=120).print(renderable)
    out = buf.getvalue()

    assert "Running Thread" in out
    assert "Failed Thread" in out


def test_live_renderer_scopes_running_with_exact_turn():
    """Live renderer _browser_frame displays the 3 scopes with Current turn (running) when running."""
    from t3_telemetry.models import TurnMetrics

    turn = TurnMetrics(
        ordinal=2,
        turn_id="pturn-2",
        status="running",
        availability="available",
        input_tokens=1500,
        output_tokens=300,
        duration_seconds=2.0,
        step_count=1,
        provider_turn_count=1,
    )
    self_sum = TokenMetricsSummary(
        input_tokens=4000,
        output_tokens=800,
        step_count=2,
        provider_turn_count=2,
        duration_seconds=5.0,
    )
    step1 = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pturn-1",
        input_tokens=2500,
        output_tokens=500,
        duration_seconds=3.0,
        tool_calls=[],
    )
    step2 = ModelStep(
        step_index=2,
        activity_kind="provider_turn",
        provider_turn_id="pturn-2",
        input_tokens=1500,
        output_tokens=300,
        duration_seconds=2.0,
        tool_calls=[],
    )
    node = ThreadTelemetryNode(
        thread_id="th-running-prov",
        title="Running Provider Thread",
        driver="claudeAgent",
        provider_instance_id="claude_inst",
        model="claude-3-7-sonnet",
        status="running",
        self_metrics=self_sum,
        rollup_metrics=self_sum,
        current_turn_metrics=turn,
        turn_metrics_availability="available",
        steps=[step1, step2],
    )

    nav = NavigationState()
    nav.reconcile(["th-running-prov"])
    nav.enter()

    layout = _browser_frame([], node=node, nav=nav, height=28, width=100)
    buf = io.StringIO()
    Console(file=buf, width=100, height=28).print(layout)
    out = buf.getvalue()

    # The turn row is gone; the grid shows the chat and its rollup only.
    assert "Current turn" not in out
    # Scope 2: Whole chat · this agent
    assert "Whole chat · this agent" in out
    # Scope 3: Chat + subagents
    assert "Chat + subagents" in out

    nav.current_screen.focus = "activity"
    buf = io.StringIO()
    Console(file=buf, width=100, height=28).print(_browser_frame([], node=node, nav=nav, height=28, width=100))
    out = buf.getvalue()

    # Activity stream shows explicit Provider turn #N when no tools are provided.
    assert "Provider turn #1" in out
    assert "Provider turn #2" in out


def test_live_renderer_scopes_idle_with_unavailable_turn():
    """Live renderer _browser_frame displays Latest completed turn (idle) as unavailable for Antigravity."""
    self_sum = TokenMetricsSummary(
        input_tokens=2000,
        output_tokens=400,
        step_count=2,
        model_step_count=2,
        duration_seconds=3.0,
    )
    step1 = ModelStep(
        step_index=1,
        activity_kind="model_step",
        input_tokens=1000,
        output_tokens=200,
        tool_calls=["read_file"],
    )
    step2 = ModelStep(
        step_index=2,
        activity_kind="model_step",
        input_tokens=1000,
        output_tokens=200,
        tool_calls=[],
        thinking_tokens=100,
        response_tokens=100,
    )
    node = ThreadTelemetryNode(
        thread_id="th-idle-agy",
        title="Idle Antigravity Chat",
        driver="antigravity",
        provider_instance_id="agy_gemini",
        model="gemini-flash",
        status="idle",
        self_metrics=self_sum,
        rollup_metrics=self_sum,
        turn_metrics_availability="unavailable",
        latest_step_label="Model step #2",
        steps=[step1, step2],
    )

    nav = NavigationState()
    nav.reconcile(["th-idle-agy"])
    nav.enter()

    layout = _browser_frame([], node=node, nav=nav, height=28, width=100)
    buf = io.StringIO()
    Console(file=buf, width=100, height=28).print(layout)
    out = buf.getvalue()

    # No turn row and no step counts in the usage grid.
    assert "Latest completed turn" not in out
    assert "Whole chat · this agent" in out
    assert "2 steps" not in out
    # Scope 3: Chat + subagents
    assert "Chat + subagents" in out

    nav.current_screen.focus = "activity"
    buf = io.StringIO()
    Console(file=buf, width=100, height=28).print(_browser_frame([], node=node, nav=nav, height=28, width=100))
    out = buf.getvalue()

    # Steps have compact #N identity and correct action summary
    assert "· #1" in out
    assert "read_file" in out
    assert "· #2" in out
    assert "think + reply" in out


def test_render_context_graph_states_and_transitions():
    """Context graph renders honest states: multi-sample drops, single point, no-data, and gaps."""
    from t3_telemetry.models import ContextSample, ThreadTelemetryNode, TokenMetricsSummary
    from t3_telemetry.ui import render_context_graph

    # 1. Multi-point with context drop and known limit
    samples = [
        ContextSample(source_id="turn-1", used_tokens=75000, limit=200000, timestamp="2026-11-03T10:01:00Z", provenance="measured"),
        ContextSample(source_id="turn-2", used_tokens=25000, limit=200000, timestamp="2026-11-03T10:02:15Z", provenance="measured"),
    ]
    node = ThreadTelemetryNode(
        thread_id="th-graph",
        title="Graph Node",
        driver="claudeAgent",
        provider_instance_id="claude",
        model="claude-3-7-sonnet",
        context_used_tokens=25000,
        context_limit=200000,
        context_provenance="measured",
        context_samples=samples,
    )

    chart = render_context_graph(node, width=60, as_panel=True)
    buf = io.StringIO()
    Console(file=buf, width=60, color_system=None).print(chart)
    out = buf.getvalue()

    assert "Measured" in out
    assert "Current: 25.0k" in out
    assert "Peak: 75.0k" in out
    assert "Limit: 200k" in out
    assert "Context drop" in out
    assert "10:01:00" in out
    assert "10:02:15" in out

    # 2. Single reading honest display
    node_single = ThreadTelemetryNode(
        thread_id="th-single",
        title="Single Point",
        driver="claudeAgent",
        provider_instance_id="claude",
        model="claude-3-7-sonnet",
        context_used_tokens=45000,
        context_limit=200000,
        context_provenance="measured",
        context_samples=[samples[0]],
    )
    chart_single = render_context_graph(node_single, width=60, as_panel=False)
    buf_single = io.StringIO()
    Console(file=buf_single, width=60, color_system=None).print(chart_single)
    out_single = buf_single.getvalue()
    assert "single reading" in out_single
    assert "█" in out_single  # single reading drawn as a bar on the auto axis

    # 3. No data honest display
    node_empty = ThreadTelemetryNode(
        thread_id="th-empty",
        title="Empty",
        driver="antigravity",
        provider_instance_id="agy",
        model="gemini",
        context_used_tokens=0,
        context_limit=None,
        context_provenance="unknown",
        context_samples=[],
    )
    chart_empty = render_context_graph(node_empty, width=60, as_panel=False)
    buf_empty = io.StringIO()
    Console(file=buf_empty, width=60, color_system=None).print(chart_empty)
    out_empty = buf_empty.getvalue()
    assert "No context history recorded" in out_empty
    assert "Limit: unknown" in out_empty

    # 4. Provenance gap and uncertainty label
    gap_samples = [
        ContextSample(source_id="turn-1", used_tokens=50000, limit=200000, timestamp="2026-11-03T10:01:00Z", provenance="measured"),
        ContextSample(source_id="step-1", used_tokens=15000, limit=None, timestamp="2026-11-03T10:05:00Z", provenance="estimated"),
    ]
    node_gap = ThreadTelemetryNode(
        thread_id="th-gap",
        title="Gap Node",
        driver="antigravity",
        provider_instance_id="agy",
        model="gemini",
        context_used_tokens=15000,
        context_limit=None,
        context_provenance="measured",
        context_uncertainty=True,
        context_samples=gap_samples,
    )
    chart_gap = render_context_graph(node_gap, width=60, as_panel=False)
    buf_gap = io.StringIO()
    Console(file=buf_gap, width=60, color_system=None).print(chart_gap)
    out_gap = buf_gap.getvalue()
    assert "Measured (uncertain recency)" in out_gap
    assert "┊" in out_gap


def test_build_dashboard_renderable_includes_context_graph():
    """Snapshot dashboard renderable includes Context History chart."""
    from t3_telemetry.models import ContextSample, ThreadTelemetryNode, TokenMetricsSummary
    from t3_telemetry.ui import build_dashboard_renderable

    sample = ContextSample(source_id="t-1", used_tokens=12000, limit=128000, timestamp="2026-11-03T10:01:00Z", provenance="measured")
    node = ThreadTelemetryNode(
        thread_id="th-dash-graph",
        title="Dash Graph",
        driver="codex",
        provider_instance_id="codex-1",
        model="gpt-5-codex",
        status="running",
        context_used_tokens=12000,
        context_limit=128000,
        context_limit_provenance="measured",
        context_samples=[sample],
    )

    renderable = build_dashboard_renderable(node, max_steps=10)
    buf = io.StringIO()
    Console(file=buf, width=100, color_system=None).print(renderable)
    out = buf.getvalue()
    assert "Context History" in out
    assert "12.0k" in out


def test_browser_frame_60x24_usability():
    """Terminal browser frame remains fully legible and functional at strict 60x24 geometry."""
    from t3_telemetry.models import ContextSample, ModelStep, ThreadTelemetryNode, TokenMetricsSummary, TurnMetrics
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.cli import _browser_frame

    child = ThreadTelemetryNode(
        thread_id="child-th-1",
        title="Worker Subagent",
        driver="codex",
        provider_instance_id="codex",
        model="gpt-5-codex",
        status="running",
    )
    step1 = ModelStep(step_index=1, source="main", tool_calls=["search"], duration_seconds=1.2)
    sample = ContextSample(source_id="t-1", used_tokens=15000, limit=200000, timestamp="2026-11-03T10:01:00Z", provenance="measured")

    parent = ThreadTelemetryNode(
        thread_id="parent-60x24",
        title="Parent Orchestrator",
        driver="claudeAgent",
        provider_instance_id="claude",
        model="claude-3-7-sonnet",
        status="running",
        context_used_tokens=15000,
        context_limit=200000,
        context_provenance="measured",
        context_samples=[sample],
        current_turn_metrics=TurnMetrics(ordinal=1, status="running", availability="available", step_count=1, input_tokens=5000, output_tokens=1000),
        subagents=[child],
        steps=[step1],
    )

    nav = NavigationState()
    nav.reconcile(["parent-60x24"])
    nav.enter()

    # Construct frame at strict 60x24
    layout = _browser_frame([], node=parent, nav=nav, height=24, width=60)
    buf = io.StringIO()
    Console(file=buf, width=60, height=24, color_system=None).print(layout)
    out = buf.getvalue()

    # Verify all components render cleanly within 60x24
    assert "Parent Orchestrator" in out
    assert "RUNNING" in out
    assert "Whole chat · this agent" in out
    assert "Subagents" in out
    assert "Worker Subage" not in out
    assert "Activity" in out
    assert "Context" in out

    # Dedicated subagents tab shows child
    nav.current_screen.focus = "subagents"
    layout_sub = _browser_frame([], node=parent, nav=nav, height=24, width=60)
    buf_sub = io.StringIO()
    Console(file=buf_sub, width=60, height=24, color_system=None).print(layout_sub)
    assert "Worker Subagent" in buf_sub.getvalue()


def test_scope_grid_has_two_scopes_and_no_step_counts():
    """The usage grid lists the chat and chat + subagents, with tokens and time only."""
    from t3_telemetry.models import ThreadTelemetryNode, TokenMetricsSummary, TurnMetrics
    from t3_telemetry.ui import build_scopes_summary

    sm = TokenMetricsSummary(step_count=3, input_tokens=1000, output_tokens=200)
    node = ThreadTelemetryNode(
        thread_id="t-comp", title="Completed Thread", driver="codex", provider_instance_id="codex",
        model="gpt-5-codex", status="completed", self_metrics=sm, rollup_metrics=sm,
        current_turn_metrics=TurnMetrics(ordinal=1, status="completed", availability="available", input_tokens=1000, output_tokens=200),
    )
    lines = [line.plain for line in build_scopes_summary(node, width=60)]
    assert len(lines) == 3
    assert lines[0].split() == ["Scope", "Total", "Time"]
    assert lines[1].startswith("Whole chat · this agent") and "1.2k" in lines[1]
    assert lines[2].startswith("Chat + subagents")
    assert not any("turn" in line or "step" in line for line in lines)
    # Numbers right-align in one column.
    assert lines[1].index("1.2k") + 4 == lines[2].index("1.2k") + 4 == lines[0].index("Total") + 5


def test_browser_frame_60x24_repro_parent_claude_child_worker_scopes_context_activity_visible():
    """Repro from Task 4 review round 1:

    parent running claude, child Worker, 5 own tool steps, two measured ContextSample
    25000/45000 limit 200000 time 10:01/10:02. At Console 60x24, Recent Activity and
    a useful activity row must be visible, subagent visible and selectable, and 120x40
    shows both tables cleanly.
    """
    from t3_telemetry.models import ThreadTelemetryNode, ContextSample, ModelStep
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.cli import _browser_frame

    parent = ThreadTelemetryNode(
        thread_id="p-repro-claude",
        title="Parent Orchestrator Claude",
        driver="claude",
        provider_instance_id="claude-inst",
        model="claude-3-5-sonnet-20241022",
        status="running",
        context_used_tokens=45000,
        context_limit=200000,
        context_provenance="measured",
        context_samples=[
            ContextSample(source_id="s1", used_tokens=25000, timestamp="2026-11-03T10:01:00Z", limit=200000, provenance="measured"),
            ContextSample(source_id="s2", used_tokens=45000, timestamp="2026-11-03T10:02:00Z", limit=200000, provenance="measured"),
        ],
        steps=[
            ModelStep(step_index=i, source="claude", status="completed", tool_calls=[f"tool_{i}"], input_tokens=100, output_tokens=50)
            for i in range(1, 6)
        ],
    )
    for s in parent.steps:
        parent.self_metrics.add_step(s)
    parent.rollup_metrics.add_summary(parent.self_metrics)

    child = ThreadTelemetryNode(
        thread_id="c-repro-worker",
        title="Worker Subagent",
        driver="claude",
        provider_instance_id="claude-inst",
        model="claude-3-5-sonnet-20241022",
        status="running",
        steps=[ModelStep(step_index=1, source="claude", status="completed", tool_calls=["child_tool"], input_tokens=50, output_tokens=20)],
    )
    for s in child.steps:
        child.self_metrics.add_step(s)
    child.rollup_metrics.add_summary(child.self_metrics)
    parent.subagents.append(child)
    parent.rollup_metrics.add_summary(child.rollup_metrics)
    parent.rollup_metrics.total_subagents = 1

    nav = NavigationState()
    nav.reconcile(["p-repro-claude"])
    nav.enter()
    nav.current_screen.child_ids = [child.thread_id]
    nav.current_screen.selected_child_id = child.thread_id
    nav.current_screen.focus = "activity"

    # 1. 60x24 activity focus: Recent Activity and useful activity row are guaranteed visible
    layout = _browser_frame([parent], node=parent, nav=nav, height=24, width=60)
    buf = io.StringIO()
    Console(file=buf, width=60, height=24, force_terminal=True, color_system=None).print(layout)
    lines_act = buf.getvalue().splitlines()
    assert len(lines_act) == 24
    out_act = chr(10).join(lines_act)
    assert "Activity" in out_act
    assert "Subagents 1" in out_act
    assert "Worker Subagent" not in out_act
    # Default selection is the most recent entry
    assert any("tool_5" in line or "Model step #5" in line for line in lines_act)

    # 2. Activity selection works: selecting an earlier entry brings it into view
    nav.current_screen.selected_activity_id = nav.current_screen.activity_ids[2]
    layout_scrolled = _browser_frame([parent], node=parent, nav=nav, height=24, width=60)
    buf_scrolled = io.StringIO()
    Console(file=buf_scrolled, width=60, height=24, force_terminal=True, color_system=None).print(layout_scrolled)
    lines_scrolled = buf_scrolled.getvalue().splitlines()
    assert len(lines_scrolled) == 24
    assert any("tool_3" in line or "Model step #3" in line for line in lines_scrolled)
    nav.current_screen.selected_activity_id = nav.current_screen.activity_ids[-1]

    # 3. 60x24 subagents focus: selected child is visible with marker ▶ and Enter usable
    nav.tab()
    assert nav.current_screen.focus == "subagents"
    layout_sub = _browser_frame([parent], node=parent, nav=nav, height=24, width=60)
    buf_sub = io.StringIO()
    Console(file=buf_sub, width=60, height=24, force_terminal=True, color_system=None).print(layout_sub)
    lines_sub = buf_sub.getvalue().splitlines()
    assert len(lines_sub) == 24
    out_sub = chr(10).join(lines_sub)
    assert any("▶" in line and "Worker Subagent" in line for line in lines_sub)
    assert "Activity" in out_sub

    # 4. 120x40 geometry: both subagents and activity tables fully visible
    nav.tab()
    assert nav.current_screen.focus == "overview"
    layout_120 = _browser_frame([parent], node=parent, nav=nav, height=40, width=120)
    buf_120 = io.StringIO()
    Console(file=buf_120, width=120, height=40, force_terminal=True, color_system=None).print(layout_120)
    lines_120 = buf_120.getvalue().splitlines()
    assert len(lines_120) == 40
    out_120 = chr(10).join(lines_120)
    assert "Subagents" in out_120
    assert "Activity" in out_120
    assert "Worker Subagent" not in out_120
    assert "Providers & models" in out_120

    # Dedicated subagents tab shows Worker Subagent
    nav.tab()
    nav.tab()
    assert nav.current_screen.focus == "subagents"
    layout_sub_120 = _browser_frame([parent], node=parent, nav=nav, height=40, width=120)
    buf_sub_120 = io.StringIO()
    Console(file=buf_sub_120, width=120, height=40, force_terminal=True, color_system=None).print(layout_sub_120)
    assert "Worker Subagent" in buf_sub_120.getvalue()


def test_browser_frame_content_accessibility_with_long_model_and_title():
    """Content accessibility with very long title and model name at 60x24 and 120x40 geometry."""
    from t3_telemetry.models import ThreadTelemetryNode, ContextSample, ModelStep
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.cli import _browser_frame

    long_title = "Parent Orchestrator Thread With Exceptionally Long Title For Testing Line Wrapping"
    long_model = "claude-3-5-sonnet-20241022-extended-long-name-identifier-preview"
    node = ThreadTelemetryNode(
        thread_id="t-long-info",
        title=long_title,
        driver="claudeAgent",
        provider_instance_id="claude-inst",
        model=long_model,
        status="running",
        context_used_tokens=55000,
        context_limit=200000,
        context_provenance="measured",
        context_samples=[
            ContextSample(source_id="s1", used_tokens=30000, timestamp="2026-11-03T10:01:00Z", limit=200000, provenance="measured"),
            ContextSample(source_id="s2", used_tokens=55000, timestamp="2026-11-03T10:02:00Z", limit=200000, provenance="measured"),
        ],
        steps=[ModelStep(step_index=1, tool_calls=["execute_task"], input_tokens=500, output_tokens=200)],
    )

    nav = NavigationState()
    nav.reconcile(["t-long-info"])
    nav.enter()

    # Strict 60x24 layout
    layout_60 = _browser_frame([node], node=node, nav=nav, height=24, width=60)
    buf_60 = io.StringIO()
    Console(file=buf_60, width=60, height=24, force_terminal=True, color_system=None).print(layout_60)
    lines_60 = buf_60.getvalue().splitlines()
    assert len(lines_60) == 24
    out_60 = chr(10).join(lines_60)
    assert "Activity" in out_60
    assert "Providers & models" in out_60

    # 120x40 layout
    layout_120 = _browser_frame([node], node=node, nav=nav, height=40, width=120)
    buf_120 = io.StringIO()
    Console(file=buf_120, width=120, height=40, force_terminal=True, color_system=None).print(layout_120)
    lines_120 = buf_120.getvalue().splitlines()
    assert len(lines_120) == 40
    out_120 = chr(10).join(lines_120)
    assert "Activity" in out_120
    assert "Providers & models" in out_120


def _graph_node(values, limit=None, provenances=None, timestamps=True, current=None):
    from t3_telemetry.models import ContextSample, ThreadTelemetryNode

    samples = [
        ContextSample(
            source_id=f"s{i}",
            used_tokens=v,
            limit=limit,
            timestamp=(f"2026-11-03T10:{i // 60:02d}:{i % 60:02d}Z" if timestamps else None),
            provenance=(provenances[i] if provenances else "measured"),
        )
        for i, v in enumerate(values)
    ]
    return ThreadTelemetryNode(
        thread_id="th-axis",
        title="Axis",
        driver="codex",
        provider_instance_id="c",
        model="m",
        context_used_tokens=values[-1] if current is None and values else (current or 0),
        context_limit=limit,
        context_provenance="measured",
        context_samples=samples,
    )


def _plot(lines, rows):
    """Return the plot rows (top first) located by their axis glyph."""
    plot = [ln.plain for ln in lines if "┤" in ln.plain or "│" in ln.plain]
    assert len(plot) == rows
    return plot


def _column_heights(plot):
    """Count filled cells per column, from the axis glyph onward."""
    start = plot[0].index("┤") + 1
    width = max(len(r) for r in plot)
    heights = []
    for col in range(start, width):
        cells = [r[col] if col < len(r) else " " for r in plot]
        if any(c not in " " for c in cells):
            heights.append(sum(1 for c in cells if c == "█"))
    return heights


def test_nice_ceiling_rounding():
    from t3_telemetry.ui import nice_ceiling

    assert nice_ceiling(0) == 1000  # all-zero data still gets a nonzero axis
    assert nice_ceiling(1) == 1
    assert nice_ceiling(3) == 5
    assert nice_ceiling(80_000) == 100_000
    assert nice_ceiling(40_000) == 50_000
    assert nice_ceiling(100_000) == 100_000
    assert nice_ceiling(150_001) == 200_000
    assert nice_ceiling(1_200_000) == 2_000_000


def test_context_graph_example_scale_and_geometry():
    """25k, 80k, 40k under a 200k limit: axis tops at 100k, limit shown separately."""
    from t3_telemetry.ui import context_graph_lines

    node = _graph_node([25_000, 80_000, 40_000], limit=200_000)
    for width, rows in ((56, 3), (116, 5)):
        lines = context_graph_lines(node, width, rows)
        assert all(ln.cell_len <= width for ln in lines)
        plot = _plot(lines, rows)
        assert plot[0].lstrip().startswith("100k┤")
        assert plot[-1].lstrip().startswith("0┤")
        assert plot[rows // 2].lstrip().startswith("50k┤")
        text = "\n".join(ln.plain for ln in lines)
        assert "Limit: 200k" in text and "Current: 40.0k" in text and "Peak: 80.0k" in text
    # 5 rows of 20k: 25k -> 1 full row, 80k -> 4, 40k -> 2.
    assert _column_heights(_plot(context_graph_lines(node, 116, 5), 5)) == [1, 4, 2]


def test_context_graph_low_usage_visible_under_large_limit():
    from t3_telemetry.ui import context_graph_lines

    node = _graph_node([300, 500], limit=1_000_000)
    plot = _plot(context_graph_lines(node, 60, 3), 3)
    assert plot[0].lstrip().startswith("500┤")
    assert _column_heights(plot)[-1] == 3  # latest reading fills the auto axis


def test_context_graph_zero_single_and_unknown_limit():
    from t3_telemetry.ui import context_graph_lines

    zero = context_graph_lines(_graph_node([0, 0]), 60, 3)
    plot = _plot(zero, 3)
    assert plot[0].lstrip().startswith("1k┤")
    assert "Limit: unknown" in "\n".join(ln.plain for ln in zero)

    single = context_graph_lines(_graph_node([12_000], limit=128_000), 60, 3)
    plot = _plot(single, 3)
    assert plot[0].lstrip().startswith("20k┤")
    assert _column_heights(plot) == [1]  # 12k of 20k: one full row of three plus a partial
    assert "at 10:00:00" in "\n".join(ln.plain for ln in single)


def test_bucket_context_samples_preserves_spikes_drops_and_latest():
    from t3_telemetry.models import ContextSample
    from t3_telemetry.ui import bucket_context_samples

    values = [1000 * i for i in range(256)]
    values[100] = 900_000  # spike
    values[200] = 5  # drop
    samples = [ContextSample(source_id=str(i), used_tokens=v) for i, v in enumerate(values)]
    buckets = bucket_context_samples(samples, 50)
    assert len(buckets) == 50
    assert sum(b.count for b in buckets) == 256
    assert [b.first_index for b in buckets] == sorted(b.first_index for b in buckets)
    assert max(b.high for b in buckets) == 900_000
    assert min(b.low for b in buckets) == 0
    assert any(b.has_drop and b.low == 5 for b in buckets)
    assert buckets[-1].latest == values[-1]
    assert bucket_context_samples(samples, 300)[-1].count == 1  # no bucketing when it fits


def test_context_graph_full_history_mixed_provenance_bounded():
    from t3_telemetry.ui import context_graph_lines, render_context_graph

    values = [(i * 700) % 90_000 for i in range(256)]
    provs = ["measured"] * 200 + ["estimated"] * 56
    node = _graph_node(values, provenances=provs, timestamps=False)
    for width in (40, 56, 116):
        lines = context_graph_lines(node, width, 3)
        assert all(ln.cell_len <= width for ln in lines)
        text = "\n".join(ln.plain for ln in lines)
        assert "█ latest ░ col peak" in text
        assert "↓ drop" in text and "┊ source switch" in text
        assert "#1 … #256 (no times)" in text
    # Exact height budget is honored, and rendering stays within console width.
    for height in (8, 12):
        buf = io.StringIO()
        Console(file=buf, width=60, color_system=None).print(render_context_graph(node, width=60, as_panel=False, height=height))
        out = buf.getvalue().splitlines()
        assert len(out) == height
        assert all(len(ln) <= 60 for ln in out)


def test_context_graph_range_fills_only_half_covered_cells():
    from t3_telemetry.ui import ContextBucket, RANGE_CHAR, _bar_cell

    def bucket(high):
        return ContextBucket(0, 2, 10_000, high, 10_000, frozenset({"measured"}), "measured", False, False)

    # 3 rows on a 100k axis: the middle row spans ~33k-67k.
    assert _bar_cell(bucket(34_000), 1, 3, 100_000)[0] == " "
    assert _bar_cell(bucket(60_000), 1, 3, 100_000)[0] == RANGE_CHAR
    assert _bar_cell(bucket(60_000), 2, 3, 100_000)[0] == " "


def test_context_graph_tight_heights_exact_and_keep_scale():
    from t3_telemetry.ui import context_graph_lines

    nodes = [
        _graph_node([25_000, 80_000, 40_000], limit=200_000),
        _graph_node([(i * 700) % 90_000 for i in range(256)], provenances=["measured"] * 200 + ["estimated"] * 56),
    ]
    for node in nodes:
        for width in (40, 60):
            for height in range(3, 9):
                lines = context_graph_lines(node, width, 3, height)
                assert len(lines) == height
                assert all(ln.cell_len <= width for ln in lines)
                text = "\n".join(ln.plain for ln in lines)
                assert "not limit" in text
                assert "100k┤" in text
                if width >= 60:
                    assert "Limit:" in text


def test_context_graph_single_row_labels_ceiling_and_narrow_width():
    from t3_telemetry.ui import context_graph_lines

    node = _graph_node([25_000, 80_000, 40_000], limit=200_000)
    plot = _plot(context_graph_lines(node, 60, 1), 1)
    assert plot[0].lstrip().startswith("100k┤")
    for width in (8, 12, 16):
        lines = context_graph_lines(node, width, 3)
        assert all(ln.cell_len <= width for ln in lines)


def test_usage_graph_helpers_and_rendering():
    from datetime import datetime, timedelta, timezone
    from io import StringIO

    from rich.console import Console

    from t3_telemetry.ui import merge_buckets, stack_column, usage_graph_lines
    from t3_telemetry.usage import PeriodUsage, TokenBreakdown, period_window

    now = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    starts = [now + timedelta(days=i) for i in range(31)]
    merged = merge_buckets([{"Claude": 1, "Codex": 2}] * 31, starts, 27)
    assert len(merged) <= 27
    assert merged[0][0] == starts[0]
    assert sum(values["Claude"] for _, values in merged) == 31
    assert sum(values["Codex"] for _, values in merged) == 62
    assert stack_column({"Claude": 75, "Codex": 25}, 100, 4) == ["Claude", "Claude", "Claude", "Codex"]
    assert stack_column({"Codex": 1}, 100, 4) == ["Codex", None, None, None]
    assert stack_column({}, 100, 4) == [None] * 4

    for key in ("week", "month"):
        window = period_window(key, now)
        period = PeriodUsage(window, TokenBreakdown(input_tokens=10), {"Claude": TokenBreakdown(input_tokens=10)},
                             [{"Claude": 10} for _ in window.bucket_starts], [])
        lines = usage_graph_lines(period, 60, 5, now)
        assert len(lines) == 7
        output = StringIO()
        console = Console(file=output, width=60, color_system=None)
        for line in lines:
            console.print(line)
        rendered = output.getvalue().splitlines()
        assert len(rendered) == 7
        assert all(len(line) <= 60 for line in rendered)
        assert "·" in rendered[-2]

    # At 80 columns the month gets 1-cell bars; day labels must stay separated.
    window = period_window("month", now)
    period = PeriodUsage(window, TokenBreakdown(), {}, [{} for _ in window.bucket_starts], [])
    x_labels = usage_graph_lines(period, 80, 4, now)[-1].plain.split()
    assert all(label.isdigit() and int(label) <= 31 for label in x_labels)

    from t3_telemetry.usage import UsageStats
    w_week = period_window("week", now)
    stats = UsageStats()
    stats.add("claude-sonnet", now, 35, 0, 0, 0, subagent=False)
    stats.add("claude-sonnet", now, 35, 0, 0, 0, subagent=True)
    p = PeriodUsage(
        w_week,
        TokenBreakdown(input_tokens=70),
        {},
        [{} for _ in w_week.bucket_starts],
        [],
        stats=stats,
        scope_buckets=[{"Main": 5, "Subagents": 5} for _ in w_week.bucket_starts],
    )
    scope_lines = usage_graph_lines(p, 60, 5, now, split="scope")
    assert len(scope_lines) == 7
    assert "Main" in scope_lines[0].plain and "Subagents" in scope_lines[0].plain
    assert any("▓" in line.plain for line in scope_lines[1:-1])


def test_breakdown_lines_and_kpis():
    from datetime import datetime, timezone
    from io import StringIO

    from rich.console import Console

    from t3_telemetry.insights import Kpi, headline
    from t3_telemetry.ui import KIND_MEANINGS, breakdown_lines, format_usd, kind_legend_lines, kpi_lines
    from t3_telemetry.usage import UsageStats

    assert format_usd(12.5) == "$12.50"
    assert len(KIND_MEANINGS) == 4

    now = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
    stats = UsageStats()
    stats.add("claude-sonnet-4-5", now, input=1000, cache_read=2000, cache_write=500, output=300, subagent=False)

    for w in (58, 78, 118):
        for measure in ("tokens", "usd"):
            lines = breakdown_lines(stats, measure, w, "Main", kpis_on=True, legend="detailed")
            output = StringIO()
            console = Console(file=output, width=w, color_system=None)
            for line in lines:
                console.print(line)
            rendered = output.getvalue().splitlines()
            assert all(len(line) <= w for line in rendered)
            assert any("Cache hit" in line for line in rendered)
            h = headline(stats, measure, "Main")
            expected_h = h if len(h) <= w else h[:w - 1] + "…"
            assert any(expected_h in line for line in rendered)
            if w == 118:
                # Wide: the legend is a grid in bar order, and KPIs are named rows.
                grid = next(line for line in rendered if "Cache hit" in line and "Total" in line)
                assert grid.index("Cache hit") < grid.index("Cache write") < grid.index("Uncached") < grid.index("Output") < grid.index("Total")
                assert any(line.startswith("Share") for line in rendered)
                assert any(line.startswith("Cost") and "est. at API list prices" in line for line in rendered)

    # Narrow KPI grid: three name/value pairs per row, labels dropped, nothing lost.
    items5 = [Kpi(f"v{i}", f"label{i}", f"n{i}") for i in range(5)]
    klines = kpi_lines(items5, 58)
    assert [line.plain.split() for line in klines] == [["n0", "v0", "n1", "v1", "n2", "v2"], ["n3", "v3", "n4", "v4"]]
    # Wide: two per row with labels, columns aligned.
    wide = kpi_lines(items5, 100)
    assert len(wide) == 3 and "label0" in wide[0].plain
    assert wide[0].plain.index("n1") == wide[1].plain.index("n3")


def test_sync_creates_store_with_empty_roots(tmp_path, monkeypatch, capsys):
    from t3_telemetry.collector import SourceRoots
    monkeypatch.setattr("t3_telemetry.cli.default_roots", lambda d: SourceRoots(tmp_path / "empty", [], [], d))
    path = tmp_path / "store.sqlite"
    assert main(["--sync", "--store", str(path), "--t3-dir", str(tmp_path)]) == 0
    assert path.exists()
    assert "files_seen=0 files_read=0 steps_written=0 errors=0" in capsys.readouterr().out


def test_build_sessions_table():
    rows = [
        {
            "session_key": "claude:1",
            "thread_id": "th-1",
            "origin": "T3",
            "provider": "claude",
            "title": "T3 Main Session",
            "model": "claude-3-5-sonnet",
            "last_active": "2026-11-04T12:00:00Z",
            "subagents": 2,
            "tokens": 1540,
            "status": "running",
        },
        {
            "session_key": "codex:2",
            "thread_id": None,
            "origin": "cli",
            "provider": "codex",
            "title": "Standalone Session",
            "model": "gpt-4o",
            "last_active": "2026-11-03T10:00:00Z",
            "subagents": 0,
            "tokens": 500,
        },
    ]
    table = build_sessions_table(rows)
    assert table.title == "Recent Sessions"
    assert len(table.columns) == 7
    col_names = [str(col.header) for col in table.columns]
    assert col_names == ["Origin", "Providers", "Title", "Model", "Last active", "Subagents", "Tokens"]

    console = Console(file=io.StringIO(), color_system="truecolor", width=120)
    console.print(table)
    rendered = console.file.getvalue()
    assert "T3 Main Session" in rendered
    assert "Standalone Session" in rendered
    assert "1.5k" in rendered
    assert "500" in rendered


def test_cli_sessions_table_and_json(tmp_path, monkeypatch, capsys):
    from t3_telemetry.collector import SourceRoots
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore

    monkeypatch.setattr("t3_telemetry.cli.default_roots", lambda d: SourceRoots(tmp_path / "empty", [], [], d))
    db_path = tmp_path / "store.sqlite"
    store = TelemetryStore(db_path)
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "main", origin_hint="sdk", model="sonnet", first_ts="2026-11-01", last_ts="2026-11-04T12:00:00Z"),
        SessionRecord("claude:child", "claude", "child", parent_session_key="claude:main"),
        SessionRecord("codex:free", "codex", "free", origin_hint="cli", cwd="/work/repo", first_ts="2026-11-02", last_ts="2026-11-05T12:00:00Z"),
    ])
    store.replace_t3_graph([
        {"thread_id": "th-root", "title": "Bound Root Thread"},
    ], [
        {"session_key": "claude:main", "thread_id": "th-root"},
    ])
    store.upsert_steps([
        StepRecord("claude:main", "s1", "2026-11-04T10:00:00Z", input_tokens=100, output_tokens=50),
        StepRecord("claude:child", "s2", "2026-11-04T11:00:00Z", input_tokens=20, output_tokens=30),
        StepRecord("codex:free", "s3", "2026-11-05T10:00:00Z", input_tokens=500, output_tokens=500),
    ])
    store.close()

    # 1. Test table mode (--sessions)
    rc = main(["--sessions", "--store", str(db_path), "--t3-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "files_seen=" not in out
    assert "Recent Sessions" in out
    assert "Bound" in out
    assert "repo" in out
    assert "T3" in out
    assert "CLI" in out

    # 2. Test JSON mode (--sessions --json)
    rc_json = main(["--sessions", "--json", "--store", str(db_path), "--t3-dir", str(tmp_path)])
    assert rc_json == 0
    json_out = capsys.readouterr().out
    assert "files_seen=" not in json_out
    parsed = json.loads(json_out)
    assert isinstance(parsed, list)
    assert len(parsed) == 2
    # Most recent first: codex:free (2026-11-05), then claude:main (2026-11-04)
    assert parsed[0]["session_key"] == "codex:free"
    assert parsed[0]["origin"] == "CLI"
    assert parsed[0]["tokens"] == 1000

    assert parsed[1]["session_key"] == "claude:main"
    assert parsed[1]["origin"] == "T3"
    assert parsed[1]["thread_id"] == "th-root"
    assert parsed[1]["subagents"] == 1
    assert parsed[1]["tokens"] == 200


def test_kind_bar_allocation():
    from t3_telemetry.prices import KINDS
    from t3_telemetry.ui import allocate_cells, kind_bar_line

    values = {"cache_read": 57, "cache_write": 21, "output": 16, "input": 0.3}
    cells = allocate_cells(values, 100, KINDS)
    assert sum(cells.values()) == 100
    assert cells["input"] == 1
    assert allocate_cells({}, 100, KINDS) == dict.fromkeys(KINDS, 0)
    assert allocate_cells(values, 0, KINDS) == dict.fromkeys(KINDS, 0)
    assert sum(allocate_cells(values, 3, KINDS).values()) == 3
    assert allocate_cells(dict.fromkeys(KINDS, 1), 3, KINDS) == dict(zip(KINDS, (1, 1, 1, 0)))
    for sample in (values, dict.fromkeys(KINDS, 1), dict(zip(KINDS, (1, 13, 37, 101)))):
        for width in range(1, 201):
            assert sum(allocate_cells(sample, width, KINDS).values()) == width
            assert kind_bar_line(sample, width).cell_len == width
    empty = kind_bar_line({}, 10)
    assert empty.plain == "░" * 10
    assert empty.style == "dim"


def test_overview_120x40_shows_usage_breakdown():
    from t3_telemetry.cli import _browser_frame
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    from t3_telemetry.tui import NavigationState

    node = ThreadTelemetryNode(
        thread_id="priced-thread", title="Priced chat", driver="claude", provider_instance_id="claude-inst",
        model="claude-sonnet-5-5", status="running",
        steps=[ModelStep(step_index=1, input_tokens=100, cache_read_tokens=900, output_tokens=100)],
    )
    nav = NavigationState()
    nav.reconcile([node.thread_id])
    nav.enter()
    layout = _browser_frame([node], node=node, nav=nav, height=40, width=120)
    buf = io.StringIO()
    Console(file=buf, width=120, height=40, force_terminal=True, color_system=None).print(layout)
    output = buf.getvalue()
    assert "of this chat's tokens" in output
    assert "Cache hit" in output


def test_provider_lines_mixed_and_single():
    from t3_telemetry.ui import provider_lines
    from t3_telemetry.usage import UsageStats

    stats = UsageStats()
    stats.add("gpt-6.1-sol", None, 1_000_000, 0, 0, 0, False, family="Claude")
    assert provider_lines(stats, "tokens", 40) == []
    stats.add("gpt-6.1-sol", None, 500_000, 0, 0, 0, True, family="Codex")
    lines = provider_lines(stats, "tokens", 40)
    assert len(lines) == 2
    assert lines[0].cell_len == 40
    assert "Claude" in lines[1].plain and "Codex" in lines[1].plain
    assert "$" in provider_lines(stats, "usd", 80)[1].plain


def test_syncing_scope_and_activity_placeholders():
    from unittest.mock import MagicMock
    from t3_telemetry.ui import activity_tokens_cell, build_scopes_summary

    node = MagicMock()
    node.status = "idle"
    node.store_state = "syncing"
    node.turn_metrics_availability = "unavailable"
    node.latest_step_label = None
    node.self_metrics.steps_display = "0 steps"
    node.self_metrics.total_tokens = 0
    node.self_metrics.duration_seconds = 0
    node.rollup_metrics.steps_display = "0 steps"
    node.rollup_metrics.total_tokens = 0
    node.rollup_metrics.duration_seconds = 0
    node.rollup_metrics.total_subagents = 0
    assert all("syncing…" in line.plain for line in build_scopes_summary(node)[1:])
    assert activity_tokens_cell(MagicMock(), syncing=True) == "syncing…"


def test_provider_model_table_rows_and_widths():
    from rich.console import Console
    from t3_telemetry.ui import build_provider_model_table, provider_model_row_count
    from t3_telemetry.usage import UsageStats

    stats = UsageStats()
    stats.add('claude-opus-5-5', None, 100, 200, 20, 50, False, family='Claude')
    stats.add('claude-sonnet-5', None, 10, 20, 0, 5, False, family='Claude')
    stats.add('unknown-model', None, 10, 0, 0, 0, False, family='Codex')
    for width in (60, 80, 120):
        table = build_provider_model_table(stats, 'tokens', width, max_rows=4, expanded=True)
        console = Console(width=width, record=True)
        console.print(table)
        output = console.export_text()
        assert output.index('▾ Claude · 2 models') < output.index('├ claude-opus') < output.index('└ claude-sonnet') < output.index('Codex')
        assert table.row_count == provider_model_row_count(stats, 4, expanded=True) == 4
        assert len(output.splitlines()) == 5
        # The expanded provider row is a label only: its totals live in the model rows.
        header_row = next(line for line in output.splitlines() if '▾ Claude' in line)
        assert header_row.replace('▾ Claude · 2 models', '').strip() == ''
    # Collapsed (the default): one row of totals per provider, even with room to spare.
    table = build_provider_model_table(stats, 'tokens', 120, max_rows=10)
    console = Console(width=120, record=True)
    console.print(table)
    output = console.export_text()
    assert '▸ Claude · 2 models' in output and 'claude-opus' not in output
    assert table.row_count == provider_model_row_count(stats, 10) == 2
    # Active Total precedes the kind columns, which follow the Mix bar's order.
    head = output.splitlines()[0]
    assert head.index('Mix') < head.index('Total') < head.index('Cache hit') < head.index('Cache write') < head.index('Uncached') < head.index('Output') < head.index('Hit %')
    table = build_provider_model_table(stats, 'usd', 120, max_rows=2)
    console = Console(width=120, record=True)
    console.print(table)
    output = console.export_text()
    assert '▸ Claude · 2 models' in output
    assert '$' in output and 'unpriced' in output
    assert table.row_count == provider_model_row_count(stats, 2) == 2
    assert provider_model_row_count(UsageStats(), 2) == 1


def test_overview_budget_priorities_and_line_accounting():
    from t3_telemetry.cli import _overview_budget
    from t3_telemetry.usage import UsageStats

    stats = UsageStats()
    stats.add('claude-opus-5-5', None, 100, 200, 20, 50, False, family='Claude')
    stats.add('claude-sonnet-5', None, 10, 20, 0, 5, False, family='Claude')
    stats.add('unknown-model', None, 10, 0, 0, 0, False, family='Codex')
    for height in (24, 40, 80):
        budget = _overview_budget(height, stats, 2, 5, 5, 7, 4, True, expanded=True)
        used = (6 + 3 + 1 + budget['headline'] + 2 * budget['legend']
                + budget['graph'] + 1 + budget['pm_rows'] + budget['sub_rows'])
        assert used + budget['spare'] == height
        assert budget['sub_rows'] == 0
        if height == 24:
            assert budget['pm_rows'] == 4
            assert budget['graph'] >= 5
        else:
            assert budget['headline'] and budget['legend']
            assert budget['pm_rows'] == 4
            assert budget['graph'] >= 7


def test_overview_budget_syncing_replaces_usage_blocks():
    from t3_telemetry.cli import _overview_budget
    from t3_telemetry.usage import UsageStats

    budget = _overview_budget(40, UsageStats(), 2, 3, 5, 7, 0, True, syncing=True)
    assert budget['pm_rows'] == 0
    assert not budget['headline'] and not budget['legend']


def test_overview_budget_context_graph_height_limit():
    from t3_telemetry.cli import _overview_budget
    from t3_telemetry.usage import UsageStats

    stats = UsageStats()
    stats.add('claude-opus-5-5', None, 100, 200, 20, 50, False, family='Claude')
    # By default the graph absorbs all remaining space.
    b_80 = _overview_budget(80, stats, 2, 5, 5, 7, 0, has_samples=True)
    assert b_80['graph'] > 7
    assert b_80['spare'] == 0

    # Explicit graph_max allows controlled growth up to that limit
    b_custom = _overview_budget(80, stats, 2, 5, 5, 7, 0, has_samples=True, graph_max=10)
    assert b_custom['graph'] == 10

    # Explicit graph_max tighter than graph_natural caps graph at that tighter limit
    b_tight = _overview_budget(80, stats, 2, 5, 5, 7, 0, has_samples=True, graph_max=6)
    assert b_tight['graph'] == 6


def test_render_context_graph_max_height():
    from rich.console import Console
    import io
    from t3_telemetry.ui import render_context_graph
    from test_cli_and_ui import _graph_node

    node = _graph_node([1000 * i for i in range(1, 10)], limit=200_000)
    # Without max_height, height=20 produces 20 lines
    buf20 = io.StringIO()
    Console(file=buf20, width=60, color_system=None).print(render_context_graph(node, width=60, as_panel=False, height=20))
    assert len(buf20.getvalue().splitlines()) == 20

    # With max_height=8, height is capped at 8 lines
    buf8 = io.StringIO()
    Console(file=buf8, width=60, color_system=None).print(render_context_graph(node, width=60, as_panel=False, height=20, max_height=8))
    assert len(buf8.getvalue().splitlines()) == 8


def test_activity_table_detailed_columns_by_width():
    from rich.console import Console
    from t3_telemetry.activity import ActivityEntry
    from t3_telemetry.models import ModelStep
    from t3_telemetry.ui import build_activity_table

    step1 = ModelStep(
        step_index=1,
        model="claude-3-5-sonnet",
        input_tokens=100,
        cache_read_tokens=500,
        cache_creation_tokens=50,
        output_tokens=25,
    )
    step2 = ModelStep(
        step_index=2,
        model="gpt-4o",
        input_tokens=200,
        cache_read_tokens=1000,
        cache_creation_tokens=100,
        output_tokens=50,
    )
    e1 = ActivityEntry(
        entry_id="1",
        title="Turn 1",
        kind="turn",
        status="done",
        total_tokens=675,
        duration_seconds=1.5,
        accounting_scope="self",
        detail=step1,
    )
    e2 = ActivityEntry(
        entry_id="2",
        title="Turn 2",
        kind="turn",
        status="done",
        total_tokens=1350,
        duration_seconds=2.0,
        accounting_scope="self",
        detail=step2,
    )

    # 1. Width 120 with two models: shows Model column, Mix, Tokens, Hit, Write, Uncached, Out, Hit %, Time
    table120_two = build_activity_table([e1, e2], interactive=True, detailed=True, width=120)
    col_names_two = [c.header for c in table120_two.columns]
    assert col_names_two == ["", "Model", "Mix", "Total", "Hit", "Write", "Uncached", "Out", "Hit %", "Time"]
    c120_two = Console(width=120, record=True)
    c120_two.print(table120_two)
    out120_two = c120_two.export_text()
    assert "Model" in out120_two
    assert "claude-3-5-sonnet" in out120_two
    assert "gpt-4o" in out120_two
    assert "Hit" in out120_two
    assert "Write" in out120_two
    assert "Uncached" in out120_two
    assert "Out" in out120_two
    assert "500" in out120_two  # Cache hit for step 1
    assert "100" in out120_two  # Uncached for step 1
    assert "50" in out120_two   # Cache write for step 1
    assert "25" in out120_two   # Out for step 1

    # 2. Width 120 with one model: hides Model column
    step3 = ModelStep(
        step_index=3,
        model="claude-3-5-sonnet",
        input_tokens=200,
        cache_read_tokens=1000,
        output_tokens=50,
    )
    e3 = ActivityEntry(
        entry_id="3",
        title="Turn 3",
        kind="turn",
        status="done",
        total_tokens=1250,
        duration_seconds=2.0,
        accounting_scope="self",
        detail=step3,
    )
    table120_one = build_activity_table([e1, e3], interactive=True, detailed=True, width=120)
    col_names_one = [c.header for c in table120_one.columns]
    assert col_names_one == ["", "Mix", "Total", "Cache hit", "Cache write", "Uncached", "Output", "Hit %", "Time"]
    c120_one = Console(width=120, record=True)
    c120_one.print(table120_one)
    out120_one = c120_one.export_text()
    assert "Model" not in out120_one
    assert "Hit" in out120_one
    assert "Uncached" in out120_one
    assert "Out" in out120_one

    # 3. Width 120 with step.model=None falling back to node model: shows Model column when distinct
    step4 = ModelStep(
        step_index=4,
        model=None,
        input_tokens=100,
        cache_read_tokens=200,
        output_tokens=10,
    )
    e4 = ActivityEntry(
        entry_id="4",
        title="Turn 4",
        kind="turn",
        status="done",
        total_tokens=310,
        duration_seconds=1.0,
        accounting_scope="self",
        detail=step4,
    )
    table120_fallback = build_activity_table(
        [e4, e2],
        model="claude-3-5-sonnet",
        interactive=True,
        detailed=True,
        width=120,
    )
    col_names_fb = [c.header for c in table120_fallback.columns]
    assert "Model" in col_names_fb

    # 4. Width 60 output is unchanged from detailed=False
    table60_det = build_activity_table([e1, e2], interactive=True, detailed=True, width=60)
    table60_nodet = build_activity_table([e1, e2], interactive=True, detailed=False, width=60)
    col_names_60 = [c.header for c in table60_det.columns]
    assert col_names_60 == ["", "Total", "Time"]
    c60_a = Console(width=60, record=True)
    c60_b = Console(width=60, record=True)
    c60_a.print(table60_det)
    c60_b.print(table60_nodet)
    assert c60_a.export_text() == c60_b.export_text()

    # 5. Medium width (70 <= width < 100): shows "" | Mix | Tokens | Time
    table80 = build_activity_table([e1, e2], interactive=True, detailed=True, width=80)
    col_names_80 = [c.header for c in table80.columns]
    assert col_names_80 == ["", "Mix", "Total", "Hit %", "Time"]
    c80 = Console(width=80, record=True)
    c80.print(table80)
    out80 = c80.export_text()
    assert "Mix" in out80
    assert "Cache hit" not in out80
    assert "Model" not in out80

    # 6. Non-interactive calls (e.g. --once snapshot) ignore detailed
    table_once_det = build_activity_table([e1, e2], interactive=False, detailed=True, width=120)
    table_once_nodet = build_activity_table([e1, e2], interactive=False, detailed=False, width=120)
    col_names_once = [c.header for c in table_once_det.columns]
    assert col_names_once == ["Activity", "Total", "Time"]
    c_once_a = Console(width=120, record=True)
    c_once_b = Console(width=120, record=True)
    c_once_a.print(table_once_det)
    c_once_b.print(table_once_nodet)
    assert c_once_a.export_text() == c_once_b.export_text()


def test_activity_table_launch_and_empty_rows_and_syncing():
    from rich.console import Console
    from t3_telemetry.activity import ActivityEntry
    from t3_telemetry.models import ModelStep, SubagentLaunch
    from t3_telemetry.ui import build_activity_table

    step1 = ModelStep(step_index=1, model="m1", input_tokens=100, cache_read_tokens=200, output_tokens=30)
    step2 = ModelStep(step_index=2, model="m2", input_tokens=100, cache_read_tokens=200, output_tokens=30)
    e1 = ActivityEntry(entry_id="1", title="Turn 1", kind="turn", status="done", total_tokens=330, duration_seconds=1.0, accounting_scope="self", detail=step1)
    e2 = ActivityEntry(entry_id="2", title="Turn 2", kind="turn", status="done", total_tokens=330, duration_seconds=1.0, accounting_scope="self", detail=step2)
    launch = SubagentLaunch(launch_id="l1", title="Worker", origin="app_owned", status="running", child_thread_id="c1", child_present=True, launched_at=None)
    e_launch = ActivityEntry(entry_id="l1", title="Launch Worker", kind="launch", status="running", total_tokens=None, duration_seconds=0.0, accounting_scope="launch", detail=None, launch=launch)
    e_no_detail = ActivityEntry(entry_id="nd", title="No detail", kind="turn", status="done", total_tokens=50, duration_seconds=0.5, accounting_scope="self", detail=None)

    table = build_activity_table([e1, e2, e_launch, e_no_detail], interactive=True, detailed=True, width=120, syncing=True)
    c = Console(width=120, record=True)
    c.print(table)
    out = c.export_text()
    # syncing shows "syncing…" in Tokens column
    assert "syncing…" in out
    # Launch row and no-detail row duration / token handling
    assert "Launch Worker" in out
    assert "No detail" in out


def test_activity_tab_body_detailed_at_120_and_compact_at_60():
    from rich.console import Console
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.cli import _activity_tab_body
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    from t3_telemetry.tui import NavigationState, ScreenState

    node = ThreadTelemetryNode(
        thread_id="th1",
        title="Test Chat",
        driver="antigravity",
        provider_instance_id="p1",
        model="claude-3-5-sonnet",
        steps=[
            ModelStep(
                step_index=1,
                activity_kind="model_step",
                model="claude-3-5-sonnet",
                input_tokens=1000,
                cache_read_tokens=4000,
                cache_creation_tokens=500,
                output_tokens=200,
                duration_seconds=2.5,
            ),
        ],
    )
    entries = build_activity_entries(node, max_steps=10)
    nav = NavigationState()
    screen = ScreenState(node_id="th1", focus="activity")

    # Width 120 Activity tab shows Cache hit and Out columns
    body_120 = _activity_tab_body(node, nav, screen, entries, inner_height=20, inner_width=120)
    c_120 = Console(width=120, record=True)
    for item in body_120:
        c_120.print(item)
    out_120 = c_120.export_text()
    assert "Cache hit" in out_120
    assert "Out" in out_120

    # Width 60 Activity tab matches compact output (no Cache hit, no Out)
    body_60 = _activity_tab_body(node, nav, screen, entries, inner_height=20, inner_width=60)
    c_60 = Console(width=60, record=True)
    for item in body_60:
        c_60.print(item)
    out_60 = c_60.export_text()
    listing, preview = out_60.split("Inspector", 1)
    assert "Cache hit" not in listing
    assert "Out" not in listing
    assert "Total" in listing
    assert "Cache hit" in preview and "Total" in preview



def test_usage_graph_axis_labels_are_evenly_spaced_and_legend_has_no_glyph():
    from datetime import datetime, timezone
    from t3_telemetry.prices import CostBreakdown
    from t3_telemetry.store import TelemetryStore
    from t3_telemetry.ui import usage_graph_lines
    from t3_telemetry.usage import _add_to_period, build_store_usage_report

    now = datetime(2026, 11, 20, 15, tzinfo=timezone.utc)
    p = build_store_usage_report(TelemetryStore(":memory:"), now).periods["month"]
    _add_to_period(p, 0, "Claude", "Main", (10, 100, 0, 5), CostBreakdown())
    for width in (60, 80, 100, 120):
        lines = usage_graph_lines(p, width, 4, now)
        assert "(█)" not in lines[0].plain and "Claude" in lines[0].plain
        axis = lines[-1].plain
        starts = [i for i, ch in enumerate(axis) if ch.isdigit() and (i == 0 or axis[i - 1] == " ")]
        gaps = {b - a for a, b in zip(starts, starts[1:])}
        assert len(gaps) == 1, (width, axis)  # one stride: no 9 10 · 12 · 14 jumps
        assert axis[starts[0]] == "1"


def test_dedicated_subagents_table_and_tab_body():
    from t3_telemetry.ui import build_subagents_table
    from t3_telemetry.cli import _subagents_tab_body

    # 1. build_subagents_table column structure and rendering (wide >= 76)
    c1 = ThreadTelemetryNode(
        thread_id="c1",
        title="Subagent One",
        driver="antigravity",
        provider_instance_id="p1",
        model="gemini-3.8-flash",
        status="running",
        rollup_metrics=TokenMetricsSummary(
            step_count=5,
            thinking_tokens=1500,
            response_tokens=600,
            input_tokens=2000,
            output_tokens=2100,
            duration_seconds=12.5,
        ),
    )
    c2 = ThreadTelemetryNode(
        thread_id="c2",
        title="Subagent Two No Think",
        driver="codex",
        provider_instance_id="p1",
        model="gpt-5-codex",
        status="completed",
        rollup_metrics=TokenMetricsSummary(
            step_count=2,
            thinking_tokens=0,
            response_tokens=400,
            input_tokens=800,
            output_tokens=400,
            duration_seconds=3.2,
        ),
    )
    table_tokens = build_subagents_table([c1, c2], selected_id="c1", focused=True, width=100, measure="tokens")
    col_names = [col.header for col in table_tokens.columns]
    assert col_names == ["", "Model", "Steps", "Tokens", "Time"]

    console = Console(width=100, record=True)
    console.print(table_tokens)
    text_tokens = console.export_text()
    assert "▶ Subagent One" in text_tokens
    assert "gemini-3.8-flash" in text_tokens
    assert "Thinking" not in text_tokens
    assert "Response" not in text_tokens

    # Verify USD measure switches header to Cost
    table_usd = build_subagents_table([c1, c2], selected_id="c2", focused=False, width=100, measure="usd")
    col_names_usd = [col.header for col in table_usd.columns]
    assert col_names_usd == ["", "Model", "Steps", "Cost", "Time"]

    # Narrow width uses the same clean columns
    table_narrow = build_subagents_table([c1, c2], selected_id="c1", focused=True, width=70, measure="tokens")
    col_names_narrow = [col.header for col in table_narrow.columns]
    assert col_names_narrow == ["", "Model", "Steps", "Tokens", "Time"]

    # 2. _subagents_tab_body rendering
    parent = ThreadTelemetryNode(
        thread_id="p-sub-test",
        title="Parent Thread",
        driver="antigravity",
        provider_instance_id="p1",
        model="gemini-3.8-flash",
        status="running",
        subagents=[c1, c2],
    )
    nav = NavigationState()
    nav.reconcile(["p-sub-test"])
    nav.enter()
    nav.current_screen.focus = "subagents"
    nav.current_screen.child_ids = ["c1", "c2"]
    nav.current_screen.selected_child_id = "c1"

    body = _subagents_tab_body(parent, nav, nav.current_screen, inner_height=20, inner_width=100)
    c_sub = Console(width=100, record=True)
    for item in body:
        c_sub.print(item)
    out_sub = c_sub.export_text()
    assert "Subagents" in out_sub and "1–2 of 2" in out_sub
    assert "Subagent One" in out_sub
    assert "Subagent Two No Think" in out_sub
    assert "Thinking" not in out_sub
    assert "Response" not in out_sub

    # 3. _browser_frame routing to _subagents_tab_body when focus == 'subagents'
    frame = _browser_frame([parent], node=parent, nav=nav, height=24, width=100)
    c_frame = Console(width=100, record=True)
    c_frame.print(frame)
    frame_text = c_frame.export_text()
    assert "Subagents" in frame_text and "1–2 of 2" in frame_text
    assert "Subagent One" in frame_text


def test_identity_line_displays_reasoning_level():
    from t3_telemetry.cli import _identity_line
    from t3_telemetry.models import ThreadTelemetryNode

    # 1. Node with reasoning level specified: displays in identity line at width >= 76
    node_with_reasoning = ThreadTelemetryNode(
        thread_id="th-think",
        title="Reasoning Session",
        driver="antigravity",
        provider_instance_id="p1",
        model="gemini-3.8-flash",
        status="running",
        thinking_level="high",
    )
    line_wide = _identity_line(node_with_reasoning, width=100).plain
    assert "reasoning: high" in line_wide
    assert "gemini-3.8-flash" in line_wide

    line_med = _identity_line(node_with_reasoning, width=80).plain
    assert "reasoning: high" in line_med

    # 2. Narrow width (< 76) drops reasoning level to avoid breaking layout
    line_narrow = _identity_line(node_with_reasoning, width=60).plain
    assert "reasoning:" not in line_narrow

    # 3. Node without reasoning level does not display reasoning
    node_no_reasoning = ThreadTelemetryNode(
        thread_id="th-plain",
        title="Standard Session",
        driver="codex",
        provider_instance_id="p1",
        model="gpt-5-codex",
        status="completed",
        thinking_level=None,
    )
    line_plain = _identity_line(node_no_reasoning, width=100).plain
    assert "reasoning:" not in line_plain


def test_scopes_summary_and_models_table_thinking_tokens():
    from t3_telemetry.activity import ActivityEntry
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode, TokenMetricsSummary
    from t3_telemetry.ui import build_activity_table, build_provider_model_table, build_scopes_summary
    from t3_telemetry.usage import UsageStats

    # 1. build_scopes_summary includes Thinking column when width >= 76
    sm = TokenMetricsSummary(step_count=5, input_tokens=1000, output_tokens=3000, thinking_tokens=2500, duration_seconds=10.0)
    rm = TokenMetricsSummary(step_count=8, input_tokens=2000, output_tokens=7000, thinking_tokens=6000, total_subagents=1, duration_seconds=18.0)
    node = ThreadTelemetryNode(
        thread_id="th-scopes",
        title="Scopes Test",
        driver="antigravity",
        provider_instance_id="p1",
        model="gemini-3.8-flash",
        status="running",
        self_metrics=sm,
        rollup_metrics=rm,
    )
    scopes_wide = [line.plain for line in build_scopes_summary(node, width=80)]
    assert len(scopes_wide) == 3
    assert "Thinking" not in scopes_wide[0]
    assert "4.0k" in scopes_wide[1]
    assert "9.0k" in scopes_wide[2]

    scopes_narrow = [line.plain for line in build_scopes_summary(node, width=60)]
    assert "Thinking" not in scopes_narrow[0]

    # 2. build_provider_model_table omits Thinking column
    stats = UsageStats()
    stats.add("gemini-3.8-flash", None, 1000, 500, 0, 3000, False, family="Antigravity", thinking=2500)
    table_wide = build_provider_model_table(stats, measure="tokens", width=100, max_rows=5)
    col_names = [col.header for col in table_wide.columns]
    assert "Thinking" not in col_names
    assert "Total" in col_names

    # 3. build_activity_table omits [th ...] badge
    step_think = ModelStep(step_index=1, model="gemini-3.8-flash", input_tokens=1000, output_tokens=3000, thinking_tokens=2500)
    step_nothink = ModelStep(step_index=2, model="gemini-3.8-flash", input_tokens=1000, output_tokens=500, thinking_tokens=0)
    e_think = ActivityEntry(
        entry_id="e1",
        title="Model step #1",
        kind="step",
        status="done",
        total_tokens=4000,
        duration_seconds=2.0,
        accounting_scope="self",
        detail=step_think,
    )
    e_nothink = ActivityEntry(
        entry_id="e2",
        title="Model step #2",
        kind="step",
        status="done",
        total_tokens=1500,
        duration_seconds=1.0,
        accounting_scope="self",
        detail=step_nothink,
    )
    act_table = build_activity_table([e_think, e_nothink], interactive=True, width=80)
    c_act = Console(width=80, record=True)
    c_act.print(act_table)
    text_act = c_act.export_text()
    assert "[th" not in text_act



def test_home_chats_filtered_by_provider_and_dynamic_height():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _home_body
    from t3_telemetry.limits import LimitRow
    from t3_telemetry.usage import UsageStats, period_window

    now = datetime(2026, 11, 4, tzinfo=timezone.utc)
    roots = [SimpleNamespace(thread_id=f"{p}-{i}", title=f"{p}-chat-{i}",
                             default_provider=p, model="m")
             for p in ("claude", "codex") for i in range(50)]
    stats = UsageStats()
    stats.add("claude-sonnet-4", now, 100, 0, 0, 20, False, family="Claude", thinking=10)
    stats.add("gpt-5", now, 500, 0, 0, 40, False, family="Codex")
    usage = SimpleNamespace(periods={key: SimpleNamespace(stats=stats, window=period_window(key, now), buckets=[], cost_buckets=[])
                                     for key in ("today", "week", "month")},
                            all_time={}, external=[], lifetime_stats=stats)
    limits = [LimitRow("c", "claude", "Claude account"), LimitRow("x", "codex", "Codex account")]
    nav = NavigationState(home_provider="claude", list_scroll=40)
    nav.selected_id = "codex-45"
    def render(height):
        sections = _home_body(roots, usage, nav, None, height, 100, now, limits=limits)
        return "\n".join(section.plain for section in sections), sections
    small, _ = render(20)
    large, sections = render(40)
    assert "Claude account" in large and "Codex account" not in large
    assert "120" in large and "think 10" not in large
    assert "codex-chat" not in large
    assert large.count("claude-chat") > small.count("claude-chat")
    assert nav.selected_id.startswith("claude-")
    assert len(sections) == 40
    nav.home_provider = "antigravity"
    empty, _ = render(20)
    assert "No chats found" in empty
    assert nav.selected_id is None
    assert nav.list_scroll == 0


def test_home_header_parts_and_dropping():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _home_header
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import UsageStats, period_window

    now = datetime(2026, 11, 4, 15, 30, tzinfo=timezone.utc)
    roots = [
        SimpleNamespace(thread_id="c1", title="c1", default_provider="claude", status="running"),
        SimpleNamespace(thread_id="c2", title="c2", default_provider="claude", status="running"),
        SimpleNamespace(thread_id="c3", title="c3", default_provider="claude", status="idle"),
        SimpleNamespace(thread_id="x1", title="x1", default_provider="codex", status="running"),
    ]
    stats = UsageStats()
    stats.add("claude-sonnet-4", now, 100, 0, 0, 20, False, family="Claude")
    usage = SimpleNamespace(
        periods={"today": SimpleNamespace(stats=stats, window=period_window("today", now))},
        external=[], hour_value=lambda now, measure, provider: 50,
    )
    nav = NavigationState(home_provider="claude")

    # At width 120: contains today, this hour, and 2 running
    hdr_120 = _home_header(roots, usage, nav, None, now, 120, syncing=False)
    assert hdr_120.cell_len == 120
    assert "t3-top" in hdr_120.plain
    assert "today" in hdr_120.plain
    assert "this hour" in hdr_120.plain
    assert "idle" in hdr_120.plain
    assert f"{now:%a} {now.day} {now:%b}" in hdr_120.plain

    # At width 40: drops parts without exceeding the width
    hdr_40 = _home_header(roots, usage, nav, None, now, 40, syncing=False)
    assert hdr_40.cell_len == 40
    assert "today" in hdr_40.plain
    assert "this hour" not in hdr_40.plain
    assert "running" not in hdr_40.plain
    assert f"{now:%a} {now.day} {now:%b}" in hdr_40.plain

    # Idle when no running roots
    idle_roots = [SimpleNamespace(thread_id="c3", title="c3", default_provider="claude", status="idle")]
    hdr_idle = _home_header(idle_roots, usage, nav, None, now, 120, syncing=False)
    assert "idle" in hdr_idle.plain
    assert "running" not in hdr_idle.plain

    # Syncing flag adds syncing…
    hdr_sync = _home_header(roots, usage, nav, None, now, 120, syncing=True)
    assert "syncing…" in hdr_sync.plain

    # When usage is None, today shows …
    hdr_no_usage = _home_header(roots, None, nav, None, now, 120, syncing=False)
    assert "today …" in hdr_no_usage.plain


def test_provider_tabs_title():
    from t3_telemetry.cli import _footer_line, _provider_tabs_title
    from t3_telemetry.tui import NavigationState

    nav_all = NavigationState(home_provider="all")
    title_all = _provider_tabs_title(nav_all)
    assert title_all.plain == " 1 ● All │ 2 Claude │ 3 Codex │ 4 Antigravity "

    nav_claude = NavigationState(home_provider="claude")
    title_claude = _provider_tabs_title(nav_claude)
    assert title_claude.plain == " 1 All │ 2 ● Claude │ 3 Codex │ 4 Antigravity "

    nav_codex = NavigationState(home_provider="codex")
    title_codex = _provider_tabs_title(nav_codex)
    assert title_codex.plain == " 1 All │ 2 Claude │ 3 ● Codex │ 4 Antigravity "

    nav_agy = NavigationState(home_provider="antigravity")
    title_agy = _provider_tabs_title(nav_agy)
    assert title_agy.plain == " 1 All │ 2 Claude │ 3 Codex │ 4 ● Antigravity "

    for nav in (NavigationState(), NavigationState(home_focus="usage")):
        footer = _footer_line(nav, None, 60).plain
        assert "L limits" not in footer and "E/Enter open" in footer
    assert "V history" not in _footer_line(NavigationState(), None, 60).plain


def test_browser_frame_home_header_and_provider_tabs():
    import io
    from datetime import datetime, timezone, timedelta
    from types import SimpleNamespace
    from rich.console import Console
    from t3_telemetry.cli import _browser_frame
    from t3_telemetry.limits import LimitRow
    from t3_telemetry.models import ThreadTelemetryNode
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import UsageStats, period_window

    now = datetime(2026, 11, 4, tzinfo=timezone.utc)
    limits = [LimitRow("c", "claude", "Claude account", used=0.45, resets_at=now + timedelta(hours=1), observed_at=now)]
    roots = [SimpleNamespace(thread_id="c-1", title="chat 1", default_provider="claude", model="claude-sonnet-4", status="running")]
    stats = UsageStats()
    stats.add("claude-sonnet-4", now, 100, 0, 0, 20, False, family="Claude")
    usage = SimpleNamespace(
        periods={key: SimpleNamespace(stats=stats, window=period_window(key, now), buckets=[], cost_buckets=[])
                 for key in ("today", "week", "month")},
        all_time={},
        external=[], lifetime_stats=stats,
        hour_value=lambda now, measure, provider: 10,
    )
    nav = NavigationState(home_provider="all")

    # Render Home frame
    buf = io.StringIO()
    console = Console(file=buf, width=120, height=30, color_system=None)
    frame = _browser_frame(roots, None, nav, height=30, width=120, usage=usage, now=now, limits=limits)
    console.print(frame)
    output = buf.getvalue()
    lines = output.splitlines()

    # The header has no `Claude account` limit text and no `%` limit values
    assert "Claude account" not in lines[0]
    assert "%" not in lines[0]
    assert "t3-top" in lines[0]

    # The provider tabs are in the top border line
    border_line = lines[1]
    assert "1 ● All" in border_line
    assert "2 Claude" in border_line
    assert "3 Codex" in border_line
    assert "4 Antigravity" in border_line

    # Period frames still have limits_strip headers
    nav_period = NavigationState(period="today")
    buf_p = io.StringIO()
    Console(file=buf_p, width=120, height=30, color_system=None).print(
        _browser_frame(roots, None, nav_period, height=30, width=120, usage=None, now=now, limits=limits)
    )
    p_lines = buf_p.getvalue().splitlines()
    assert "Claude account" in p_lines[0]
    assert "45%" in p_lines[0]

    # Session/detail frames have session_header and border tabs
    node = ThreadTelemetryNode(
        thread_id="c-1",
        title="chat 1",
        driver="claude",
        provider_instance_id="claude",
        model="claude-sonnet-4",
    )
    nav_session = NavigationState()
    nav_session.detail_id = "c-1"
    buf_s = io.StringIO()
    Console(file=buf_s, width=120, height=30, color_system=None).print(
        _browser_frame([node], node, nav_session, height=30, width=120, usage=usage, now=now, limits=limits)
    )
    s_lines = buf_s.getvalue().splitlines()
    assert "t3-top" in s_lines[0]
    assert "chat 1" in s_lines[0]
    assert "1 ● Overview │ 2 Activity" in s_lines[1]


def test_browser_frame_accepts_extra_kwargs_and_effort_aliases():
    """Ensure _browser_frame never crashes if unexpected kwargs or legacy effort aliases are passed."""
    from t3_telemetry.cli import _browser_frame
    from t3_telemetry.tui import NavigationState

    nav = NavigationState()
    # Should accept quota_effort, period_effort, effort, and arbitrary extra kwargs safely
    layout = _browser_frame(
        [],
        None,
        nav,
        height=24,
        width=80,
        quota_effort=None,
        period_effort=None,
        effort=None,
        summary=None,
        running_ids=set(),
        extra_param=123,
    )
    assert layout is not None



@pytest.mark.parametrize("height,width", [(40, 100), (40, 160), (24, 70), (14, 60)])
def test_home_size_budget(height, width):
    from datetime import datetime, timezone
    from t3_telemetry.cli import _home_body
    from t3_telemetry.limits import LimitRow

    lines = _home_body([], None, NavigationState(), None, height, width,
                       datetime(2026, 11, 4, tzinfo=timezone.utc),
                       limits=[LimitRow(f"c-{i}", "claude", "Claude account") for i in range(12)])
    assert len(lines) == height
    assert all(line.cell_len <= width and "\n" not in line.plain for line in lines)
    text = "\n".join(line.plain for line in lines)
    assert "Today" in text and "This week" in text
    assert "╭" in text
    if height == 24:
        assert "Limits" not in text


def test_home_chats_inspector():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _home_body
    from t3_telemetry.usage import ExternalChat, ThreadUsage, UsageReport
    from t3_telemetry.usage import TokenBreakdown

    now = datetime(2026, 11, 4, tzinfo=timezone.utc)
    roots = [SimpleNamespace(thread_id=str(i), title=f"Chat {i}", model="claude-opus-5-5", default_provider="claudeAgent") for i in range(2)]
    usage = UsageReport(now, {key: None for key in ("today", "week", "month")})
    usage.all_time = {
        str(i): ThreadUsage(str(i), f"Chat {i}", "idle", [], TokenBreakdown(cache_read_tokens=2000))
        for i in range(2)
    }
    nav = NavigationState(home_focus="threads")
    def render(width):
        return "\n".join(line.plain for line in _home_body(roots, usage, nav, None, 40, width, now))
    wide = render(160)
    assert "opus-5.5" in wide and "[claude" not in wide
    assert "Inspector" in wide and "Cache hit" in wide
    assert "T3" in wide and "of" in wide
    stacked = render(106).splitlines()
    list_index = next(i for i, line in enumerate(stacked) if "Chats" in line)
    listing = stacked[list_index]
    assert "Inspector" not in listing
    inspector_index = next(i for i, line in enumerate(stacked) if line.startswith("╭") and "Inspector" in line)
    assert list_index - inspector_index <= 10
    nav.move(1)
    assert "Chat 1" in render(160).split("Inspector", 1)[1]
    assert "Chat 1" in render(106).split("Inspector", 1)[1].split("Chats", 1)[0]
    nav.inspector = False
    assert "Inspector" not in render(160)
    assert "Inspector" not in render(106)
    usage.external.append(ExternalChat("session:cli", "Outside chat", "CLI", "Claude", None, None))
    nav.inspector = True
    nav.home_chat_scope = "all"
    nav.selected_id = "session:cli"
    assert "Outside chat" in render(160).split("Inspector", 1)[1]


def test_home_header_and_inspector_count_t3_active_threads_as_running():
    """A working T3 thread has provider status "active" and a running turn; Home must show it as running."""
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _chats_body, _home_header
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.ui import CHART_AQUA

    now = datetime(2026, 11, 4, 15, 30, tzinfo=timezone.utc)
    roots = [SimpleNamespace(thread_id="c1", title="Busy chat", default_provider="claudeAgent", model="claude-opus-5-5",
                             active_provider_thread_id="p1", provider_instance_id=None, thinking_level=None, created_at=None),
             SimpleNamespace(thread_id="c2", title="Quiet chat", default_provider="claudeAgent", model="claude-opus-5-5",
                             active_provider_thread_id="p2", provider_instance_id=None, thinking_level=None, created_at=None)]
    pts = {"p1": SimpleNamespace(provider_thread_id="p1", status="active"),
           "p2": SimpleNamespace(provider_thread_id="p2", status="idle")}
    snapshot = SimpleNamespace(
        threads={r.thread_id: r for r in roots}, provider_threads=pts, subagents_by_parent={},
        provider_turns_by_thread={"c1": [SimpleNamespace(provider_thread_id="p1", status="running")]},
        get_provider_thread=lambda tid: pts["p1" if tid == "c1" else "p2"])
    nav = NavigationState(selected_id="c1")
    assert "1 running" in _home_header(roots, None, nav, snapshot, now, 120).plain
    from t3_telemetry.tui import home_chats
    chats = home_chats(roots)
    lines = _chats_body(chats, nav, 12, 140, snapshot, usage=None, now=now)
    active = next(line for line in lines if "active now" in line.plain)
    style = active.get_style_at_offset(Console(), active.plain.index("active now"))
    assert style.color == Console().get_style(CHART_AQUA).color and not style.dim
    nav.selected_id = "c2"
    lines = _chats_body(chats, nav, 12, 140, snapshot, usage=None, now=now)
    inactive = next(line for line in lines if "active —" in line.plain)
    assert inactive.get_style_at_offset(Console(), inactive.plain.index("active —")).dim


def test_run_quota_poll_records_new_rows_per_round(tmp_path, monkeypatch):
    import re
    from datetime import datetime, timedelta, timezone

    from t3_telemetry.cli import run_quota_poll
    from t3_telemetry.limits import Observation
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    reset = now + timedelta(hours=5)
    codex_home = tmp_path / "codex"
    rollout = codex_home / "sessions/rollout-sample.jsonl"
    rollout.parent.mkdir(parents=True)
    rollout.write_text(json.dumps({"type": "event_msg", "timestamp": now.isoformat(), "payload": {
        "type": "token_count", "rate_limits": {
            "primary": {"used_percent": 20, "window_minutes": 300, "resets_at": reset.isoformat()},
        },
    }}) + "\n")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    class Poller:
        on_result = None
        rounds = 0

        def poll_once(self):
            self.rounds += 1
            self.on_result("claudeAgent", Observation(
                0.2 + 0.01 * self.rounds, reset, now + timedelta(minutes=self.rounds),
            ))

    output, sleeps = [], []
    store = TelemetryStore(tmp_path / "store.db")
    poller = Poller()
    assert run_quota_poll(store, poller, tmp_path, sleep=sleeps.append, max_rounds=2, out=output.append) == 0
    assert poller.on_result is None
    assert len(output) == 2
    assert all(re.fullmatch(r"\d{2}:\d{2}:\d{2} recorded \d+ readings", line) for line in output)
    assert [line.split(" recorded ")[1] for line in output] == ["2 readings", "1 readings"]
    assert sleeps == [60]
    assert [(r["instance_id"], r["source"]) for r in store.quota_readings()] == [
        ("claudeAgent", "live"), ("claudeAgent", "live"), ("codex", "codex_rollout"),
    ]
    store.close()


def test_run_quota_poll_reports_accounts_that_start_and_stop_failing(tmp_path, monkeypatch):
    from t3_telemetry import cli
    from t3_telemetry.agy_quota import AgyResult
    from t3_telemetry.store import TelemetryStore

    monkeypatch.setattr(cli, "ingest_quota_files", lambda *_args: 0)
    errors = iter([("codex not installed", None), ("codex not installed", None), (None, None)])

    class Poller:
        on_result = None
        current = (None, None)

        def poll_once(self):
            self.current = next(errors)

        def instances(self):
            return ["codex", "claudeAgent"]

        def result(self, instance):
            return AgyResult(None, self.current[0] if instance == "codex" else self.current[1])

    output = []
    store = TelemetryStore(tmp_path / "store.db")
    assert cli.run_quota_poll(store, Poller(), tmp_path, sleep=lambda _s: None, max_rounds=3,
                              out=output.append) == 0
    notes = [line.split(" ", 1)[1] for line in output if " recorded " not in line]
    assert notes == ["codex: codex not installed", "codex: ok"]
    from t3_telemetry.quota_log import quota_poll_running
    assert quota_poll_running(store)
    store.close()


def test_run_quota_poll_keeps_polling_when_history_ingest_fails(tmp_path, monkeypatch):
    import sqlite3
    from datetime import datetime, timedelta, timezone

    from t3_telemetry import cli
    from t3_telemetry.limits import Observation
    from t3_telemetry.store import TelemetryStore

    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)

    def locked(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cli, "ingest_quota_files", locked)

    class Poller:
        on_result = None
        rounds = 0

        def poll_once(self):
            self.rounds += 1
            self.on_result("claudeAgent", Observation(
                0.1 * self.rounds, now + timedelta(hours=5), now + timedelta(minutes=self.rounds),
            ))

    output = []
    store = TelemetryStore(tmp_path / "store.db")
    poller = Poller()
    assert cli.run_quota_poll(store, poller, tmp_path, sleep=lambda _s: None, max_rounds=2,
                              out=output.append) == 0
    assert poller.rounds == 2
    assert sum("history ingest failed: database is locked" in line for line in output) == 2
    assert [line.split(" recorded ")[1] for line in output if " recorded " in line] == ["1 readings", "1 readings"]
    store.close()


def test_quota_poll_rejects_offline(tmp_path, capsys):
    db = tmp_path / "store.db"
    assert main(["--quota-poll", "--offline", "--t3-dir", str(tmp_path), "--store", str(db)]) == 2
    assert capsys.readouterr().err == "t3-top: --quota-poll needs network access (drop --offline)\n"
    assert not db.exists()


@pytest.mark.parametrize("flags,record", [([], True), (["--no-store"], False), (["--offline"], False)])
def test_limits_records_live_readings_when_store_enabled(tmp_path, monkeypatch, flags, record):
    from datetime import timedelta

    from t3_telemetry.agy_quota import AgyQuotaPoller
    from t3_telemetry.limits import Observation

    calls = []

    class Client:
        def fetch(self, instance, now):
            calls.append(instance)
            return Observation(0.42, now + timedelta(hours=2), now)

    def fake_poller(t3_dir, on_result=None):
        return AgyQuotaPoller(t3_dir, live={"codex": Client()}, on_result=on_result)

    monkeypatch.setenv("T3_TELEMETRY_OFFLINE", "0")
    monkeypatch.setattr("t3_telemetry.cli.default_poller", fake_poller)
    db = tmp_path / "store.db"
    assert main(["--limits", "--json", "--t3-dir", str(tmp_path), "--store", str(db), *flags]) == 0
    assert calls == ([] if "--offline" in flags else ["codex"])
    assert db.exists() == record
    if record:
        with sqlite3.connect(db) as conn:
            assert conn.execute("SELECT instance_id, used, source FROM quota_readings").fetchall() == [
                ("codex", 0.42, "live"),
            ]


def test_quota_cli_prints_offline_json(tmp_path, capsys, monkeypatch):
    def unexpected_poll(*args, **kwargs):
        pytest.fail("offline quota report must not poll")

    monkeypatch.setattr("t3_telemetry.cli.default_poller", unexpected_poll)
    db = tmp_path / "store.db"
    assert main(["--quota", "--json", "--no-store", "--offline", "--store", str(db),
                 "--t3-dir", str(tmp_path)]) == 0
    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert payload["generated_at"].endswith("Z")
    assert payload["days"] == 14
    assert payload["fits"] == payload["collecting"] == payload["headroom"] == []
    assert payload["unmapped_steps"] == 0
    assert not output.err


@pytest.fixture
def reasoning_cli_args(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso

    def unexpected_call(*args, **kwargs):
        pytest.fail("reasoning report with --no-store must read the saved steps without syncing or polling")

    monkeypatch.setattr("t3_telemetry.cli.default_poller", unexpected_call)
    monkeypatch.setattr("t3_telemetry.cli.LimitsReader", unexpected_call)
    monkeypatch.setattr("t3_telemetry.cli.Collector", unexpected_call)
    db = tmp_path / "store.db"
    store = TelemetryStore(db)
    try:
        store.upsert_sessions([
            SessionRecord("codex", "codex", "codex"),
            SessionRecord("claude", "claude", "claude"),
        ])
        now = datetime.now(timezone.utc)
        recent = utc_iso(now - timedelta(hours=1))
        older = utc_iso(now - timedelta(days=2))
        store.upsert_steps([
            StepRecord("codex", "old", older, "gpt-6.2-sol", reasoning_level="low", turn_id="old"),
            StepRecord("codex", "low", recent, "gpt-6.2-sol", output_tokens=200,
                       reasoning_level="low", turn_id="low"),
            StepRecord("codex", "high", recent, "gpt-6.2-sol", output_tokens=400,
                       reasoning_level="high", turn_id="high"),
            StepRecord("claude", "medium", recent, "claude-sonnet-5-5", output_tokens=500,
                       reasoning_level="medium", turn_id="medium"),
        ])
    finally:
        store.close()
    return ["--reasoning", "--no-store", "--store", str(db), "--t3-dir", str(tmp_path)]


def test_reasoning_cli_renders_text(reasoning_cli_args, capsys):
    assert main(reasoning_cli_args) == 0
    output = capsys.readouterr().out
    assert "baseline: medium = 1.00×" in output
    assert "Per turn" in output and "Per step" not in output
    assert "gpt-6.2-sol" in output and "claude-sonnet-5-5" in output


def test_reasoning_cli_renders_both_units_with_filters(reasoning_cli_args, capsys):
    assert main([*reasoning_cli_args, "--unit", "both", "--provider", "codex", "--baseline", "low",
                 "--days", "1"]) == 0
    output = capsys.readouterr().out
    assert "baseline: low = 1.00×" in output and "last 1 days · Codex" in output
    assert "Per turn" in output and "Per step" in output
    assert output.count("2.00×") >= 2
    assert "Claude" not in output


def test_reasoning_cli_json_always_contains_both_units(reasoning_cli_args, capsys):
    assert main([*reasoning_cli_args, "--json", "--unit", "step"]) == 0
    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert payload["generated_at"].endswith("Z")
    assert payload["provider_filter"] == "all" and payload["baseline_level"] == "medium"
    assert payload["total_steps"] == 4
    for unit in ("per_turn", "per_step"):
        assert [model["provider"] for model in payload[unit]] == ["claude", "codex"]
        assert payload[unit][1]["levels"][0]["output_ratio"] is None
    assert not output.err


def test_reasoning_cli_rejects_nonpositive_days(tmp_path, capsys):
    db = tmp_path / "store.db"
    assert main(["--reasoning", "--days", "0", "--json", "--store", str(db)]) == 2
    output = capsys.readouterr()
    assert output.err == "t3-top: --days must be a positive integer\n"
    assert not output.out
    assert not db.exists()


def test_home_cache_badges_alert_strip_and_geometry():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.cli import _home_body
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import TokenBreakdown, ThreadUsage, UsageReport

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    roots = [
        SimpleNamespace(
            thread_id="t-expiring",
            title="Expiring Chat",
            default_provider="claudeAgent",
            model="claude-opus-5-5",
            origin="T3",
            history=None,
            active_provider_thread_id="t-expiring",
            provider_instance_id=None,
            thinking_level=None,
            created_at=None,
            last_active=None,
        ),
        SimpleNamespace(
            thread_id="t-warm",
            title="Warm Chat",
            default_provider="claudeAgent",
            model="claude-opus-5-5",
            origin="T3",
            history=None,
            active_provider_thread_id="t-warm",
            provider_instance_id=None,
            thinking_level=None,
            created_at=None,
            last_active=None,
        ),
    ]
    usage = UsageReport(now, {key: None for key in ("today", "week", "month")})
    usage.all_time = {
        "t-expiring": ThreadUsage("t-expiring", "Expiring Chat", "idle", [], TokenBreakdown(cache_read_tokens=100_000)),
        "t-warm": ThreadUsage("t-warm", "Warm Chat", "idle", [], TokenBreakdown(cache_read_tokens=50_000)),
    }
    usage.cache_snapshots = {
        "t-expiring": ChatCacheSnapshot(
            family="Claude",
            model="claude-opus-5-5",
            context_tokens=100_000,
            last_step_ts=now - timedelta(minutes=75),
        ),
        "t-warm": ChatCacheSnapshot(
            family="Claude",
            model="claude-opus-5-5",
            context_tokens=50_000,
            last_step_ts=now - timedelta(minutes=5),
        ),
    }

    pts = {
        "t-expiring": SimpleNamespace(provider_thread_id="t-expiring", status="idle"),
        "t-warm": SimpleNamespace(provider_thread_id="t-warm", status="idle"),
    }
    snapshot = SimpleNamespace(
        threads={r.thread_id: r for r in roots},
        provider_threads=pts,
        subagents_by_parent={},
        provider_turns_by_thread={},
        get_provider_thread=lambda tid: pts.get(tid),
    )
    nav = NavigationState(home_focus="threads", selected_id="t-expiring")

    # (1) 110x57 and 80x24 render cache badges and show the ▲ 1 cold cache strip
    for w, h in [(110, 57), (80, 24)]:
        lines = _home_body(roots, usage, nav, snapshot, h, w, now)
        # (3) every rendered line has cell_len <= width and len(lines) == height
        assert len(lines) == h
        assert all(line.cell_len <= w and "\n" not in line.plain for line in lines)
        text = "\n".join(line.plain for line in lines)
        assert "▲ 1 cold cache" in text
        assert any("Expiring Chat" in line.plain and "COLD $" in line.plain for line in lines)

    # (2) Alert strip is absent when:
    # 2a. All chats are warm
    usage.cache_snapshots = {
        "t-expiring": ChatCacheSnapshot(
            family="Claude",
            model="claude-opus-5-5",
            context_tokens=100_000,
            last_step_ts=now - timedelta(minutes=5),
        ),
    }
    lines = _home_body(roots[:1], usage, nav, snapshot, 57, 110, now)
    assert len(lines) == 57
    assert all(line.cell_len <= 110 for line in lines)
    assert "cold cache" not in "\n".join(line.plain for line in lines)

    # 2b. Running chats
    pts["t-expiring"] = SimpleNamespace(provider_thread_id="t-expiring", status="running")
    snapshot.provider_turns_by_thread = {"t-expiring": [SimpleNamespace(provider_thread_id="t-expiring", status="running")]}
    usage.cache_snapshots = {
        "t-expiring": ChatCacheSnapshot(
            family="Claude",
            model="claude-opus-5-5",
            context_tokens=100_000,
            last_step_ts=now - timedelta(minutes=55),
        ),
    }
    lines = _home_body(roots[:1], usage, nav, snapshot, 57, 110, now)
    assert len(lines) == 57
    assert all(line.cell_len <= 110 for line in lines)
    assert "▲ Cache" not in "\n".join(line.plain for line in lines)
    snapshot.provider_turns_by_thread = {}
    pts["t-expiring"] = SimpleNamespace(provider_thread_id="t-expiring", status="idle")

    # 2c. Cheap (<$0.25)
    usage.cache_snapshots = {
        "t-expiring": ChatCacheSnapshot(
            family="Claude",
            model="claude-opus-5-5",
            context_tokens=1_000,
            last_step_ts=now - timedelta(minutes=55),
        ),
    }
    lines = _home_body(roots[:1], usage, nav, snapshot, 57, 110, now)
    assert len(lines) == 57
    assert all(line.cell_len <= 110 for line in lines)
    assert "▲ Cache" not in "\n".join(line.plain for line in lines)

    # 2d. Older than 24h
    usage.cache_snapshots = {
        "t-expiring": ChatCacheSnapshot(
            family="Claude",
            model="claude-opus-5-5",
            context_tokens=100_000,
            last_step_ts=now - timedelta(hours=25),
        ),
    }
    lines = _home_body(roots[:1], usage, nav, snapshot, 57, 110, now)
    assert len(lines) == 57
    assert all(line.cell_len <= 110 for line in lines)
    assert "▲ Cache" not in "\n".join(line.plain for line in lines)


def test_home_chats_column_shedding_with_cache():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import TokenBreakdown, ThreadUsage

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    root = SimpleNamespace(
        thread_id="t-1",
        title="My long chat title here",
        default_provider="claudeAgent",
        provider="claudeAgent",
        model="claude-opus-5-5",
        origin="T3",
        history=None,
    )
    usage = SimpleNamespace(
        all_time={"t-1": ThreadUsage("t-1", "My long chat title here", "idle", [], TokenBreakdown(input_tokens=10000))},
        cache_snapshots={
            "t-1": ChatCacheSnapshot(
                family="Claude",
                model="claude-opus-5-5",
                context_tokens=100_000,
                last_step_ts=now - timedelta(minutes=55),
            )
        },
    )
    nav = NavigationState()
    wide = _root_list_rows([root], nav, 5, 80, None, False, usage=usage, now=now)[0].plain
    assert "T3" not in wide  # the source column is gone
    assert "opus-5.5" in wide
    assert "5m → $" in wide

    # Column shedding: test across various narrow widths
    for w in range(20, 75, 5):
        row = _root_list_rows([root], nav, 5, w, None, False, usage=usage, now=now)[0]
        assert row.cell_len <= w


def test_home_cold_cache_title_uses_badge_color():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import TokenBreakdown, ThreadUsage

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    root = SimpleNamespace(
        thread_id="t-1", title="Cold chat", default_provider="claudeAgent", provider="claudeAgent",
        model="claude-opus-5-5", origin="T3", history=None,
    )
    usage = SimpleNamespace(
        all_time={"t-1": ThreadUsage("t-1", "Cold chat", "idle", [], TokenBreakdown(input_tokens=10000))},
        cache_snapshots={
            "t-1": ChatCacheSnapshot(
                family="Claude", model="claude-opus-5-5", context_tokens=200_000,
                last_step_ts=now - timedelta(hours=2),
            )
        },
    )
    row = _root_list_rows([root], NavigationState(), 5, 100, None, False, usage=usage, now=now)[0]
    assert "COLD $" in row.plain
    start = row.plain.index("Cold chat")
    styles = {str(span.style) for span in row.spans if span.start <= start < span.end}
    assert "bold bright_red" in styles


def test_home_cold_cache_title_and_badge_respect_alert_idle_window():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cache_cost import ChatCacheSnapshot, cache_alert_items
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import TokenBreakdown, ThreadUsage

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    roots = [
        SimpleNamespace(
            thread_id="t-recent", title="Recent cold T3", default_provider="claudeAgent", provider="claudeAgent",
            model="claude-opus-5-5", origin="T3", history=None, settled=False,
        ),
        SimpleNamespace(
            thread_id="t-stale", title="Stale cold T3", default_provider="claudeAgent", provider="claudeAgent",
            model="claude-opus-5-5", origin="T3", history=None, settled=False,
        ),
        SimpleNamespace(
            thread_id="ext-stale", title="Stale cold CLI", default_provider="claudeAgent", provider="claudeAgent",
            model="claude-opus-5-5", origin="CLI", history=None, settled=False,
        ),
        SimpleNamespace(
            thread_id="t-settled", title="Settled cold T3", default_provider="claudeAgent", provider="claudeAgent",
            model="claude-opus-5-5", origin="T3", history=None, settled=True,
        ),
    ]
    usage = SimpleNamespace(
        all_time={
            r.thread_id: ThreadUsage(r.thread_id, r.title, "idle", [], TokenBreakdown(input_tokens=10_000))
            for r in roots
        },
        cache_snapshots={
            "t-recent": ChatCacheSnapshot(
                family="Claude", model="claude-opus-5-5", context_tokens=200_000,
                last_step_ts=now - timedelta(hours=2),
            ),
            "t-stale": ChatCacheSnapshot(
                family="Claude", model="claude-opus-5-5", context_tokens=200_000,
                last_step_ts=now - timedelta(hours=25),
            ),
            "ext-stale": ChatCacheSnapshot(
                family="Claude", model="claude-opus-5-5", context_tokens=200_000,
                last_step_ts=now - timedelta(hours=3),
            ),
            "t-settled": ChatCacheSnapshot(
                family="Claude", model="claude-opus-5-5", context_tokens=200_000,
                last_step_ts=now - timedelta(hours=2),
            ),
        },
    )

    alerts = cache_alert_items(roots, usage.cache_snapshots, now)
    assert [c.thread_id for c, est in alerts if est.status == "cold"] == ["t-recent"]

    rows = _root_list_rows(roots, NavigationState(), 5, 100, None, False, usage=usage, now=now)
    recent_row, stale_t3_row, stale_cli_row, settled_row = rows

    assert "COLD $" in recent_row.plain
    assert "bold bright_red" in _span_styles_at(recent_row, recent_row.plain.index("Recent cold T3"))

    for row, title in (
        (stale_t3_row, "Stale cold T3"),
        (stale_cli_row, "Stale cold CLI"),
        (settled_row, "Settled cold T3"),
    ):
        assert "COLD $" not in row.plain
        styles = _span_styles_at(row, row.plain.index(title))
        assert "bold bright_red" not in styles
        assert "bold #ffd75f" not in styles


def test_home_cache_badges_share_one_column():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage import TokenBreakdown, ThreadUsage

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)

    def root(tid, model):
        return SimpleNamespace(thread_id=tid, title=f"Chat {tid}", default_provider="claudeAgent",
                               provider="claudeAgent", model=model, origin="T3", history=None)

    roots = [root("a", "claude-opus-5-5"), root("b", "claude-sonnet-5-5")]
    usage = SimpleNamespace(
        all_time={r.thread_id: ThreadUsage(r.thread_id, r.title, "idle", [], TokenBreakdown(input_tokens=10_000)) for r in roots},
        cache_snapshots={
            "a": ChatCacheSnapshot(family="Claude", model="claude-opus-5-5", context_tokens=100_000,
                                   last_step_ts=now - timedelta(minutes=55)),
            "b": ChatCacheSnapshot(family="Claude", model="claude-sonnet-5-5", context_tokens=100_000,
                                   last_step_ts=now - timedelta(hours=2)),
        },
    )
    from t3_telemetry.cache_cost import estimate_cache, format_cache_badge

    rows = [r.plain for r in _root_list_rows(roots, NavigationState(), 5, 100, None, False, usage=usage, now=now)]
    badges = [format_cache_badge(estimate_cache(usage.cache_snapshots[r.thread_id], now)).plain for r in roots]
    assert badges[0] != badges[1] and all(badges)
    ends = [row.index(badge) + len(badge) for row, badge in zip(rows, badges)]
    assert ends[0] == ends[1], rows


def test_cli_two_userdata_dirs_and_explicit_db_path(tmp_path: Path, capsys: pytest.CaptureFixture):
    from t3_telemetry.prices import RATES_FILENAME, get_active_catalog
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore

    def make_userdata(name: str, input_per_m: float, fetched_ms: int) -> Path:
        root = tmp_path / name
        root.mkdir(parents=True)
        conn = sqlite3.connect(root / "statev2.sqlite")
        create_schema(conn)
        conn.execute(
            """
            INSERT INTO orchestration_v2_projection_threads
            (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
             active_provider_thread_id, created_at, updated_at, archived_at, deleted_at, payload_json, provider_instance_id)
            VALUES ('th-1', 'proj-1', 'Rate Check', 'claude', 'full-access', 'default',
                    'pt-1', '2026-11-03T10:00:00Z', '2026-11-03T10:30:00Z', NULL, NULL, ?, 'claude')
            """,
            (json.dumps({"modelSelection": {"model": "claude-opus-5-5"}}),),
        )
        conn.commit()
        conn.close()
        (root / RATES_FILENAME).write_text(
            json.dumps({
                "fetchedAtMs": fetched_ms,
                "document": {
                    "claude-opus-5-5": {
                        "input_cost_per_token": input_per_m / 1_000_000.0,
                        "output_cost_per_token": 0.0,
                    }
                },
            }),
            encoding="utf-8",
        )
        return root

    dir_a = make_userdata("t3_a", 2.0, 1_794_873_600_000)  # 2026-11-17 UTC
    dir_b = make_userdata("t3_b", 10.0, 1_794_960_000_000)  # 2026-11-18 UTC

    store_path = tmp_path / "store.sqlite"
    store = TelemetryStore(store_path)
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1")])
    store.upsert_steps([
        StepRecord("claude:s1", "e1", "2026-11-03T10:00:00Z", model="claude-opus-5-5",
                   input_tokens=1_000_000, reasoning_level="medium"),
    ])
    store.replace_t3_graph([], [{"session_key": "claude:s1", "thread_id": "th-1"}])
    store.set_meta("last_sync_at", "2026-11-03T10:30:00Z")
    store.close()

    assert main(["--reasoning", "--json", "--days", "3650", "--no-store", "--store", str(store_path), "--t3-dir", str(dir_a)]) == 0
    out_a = json.loads(capsys.readouterr().out)
    assert out_a["per_step"][0]["levels"][0]["sum_cost"] == pytest.approx(2.0)

    assert main(["--reasoning", "--json", "--days", "3650", "--no-store", "--store", str(store_path), "--t3-dir", str(dir_b)]) == 0
    out_b = json.loads(capsys.readouterr().out)
    assert out_b["per_step"][0]["levels"][0]["sum_cost"] == pytest.approx(10.0)

    # Explicit DB path resolves usage-model-rates.json alongside the DB.
    assert main(["--reasoning", "--json", "--days", "3650", "--no-store", "--store", str(store_path), "--t3-dir", str(dir_b / "statev2.sqlite")]) == 0
    out_db = json.loads(capsys.readouterr().out)
    assert out_db["per_step"][0]["levels"][0]["sum_cost"] == pytest.approx(10.0)

    # Injected run_live_loop initializes the process catalog for args.t3_dir.
    args = build_parser().parse_args(["--no-store", "--store", str(store_path), "--t3-dir", str(dir_a), "--interval", "0.01"])
    buf = io.StringIO()
    assert run_live_loop(args, console=Console(file=buf, width=120, color_system=None), _max_iterations=1) == 0
    assert get_active_catalog().source_path == dir_a / RATES_FILENAME


def test_footer_reflects_fetched_at_ms_and_handles_invalid_and_missing(tmp_path: Path, capsys: pytest.CaptureFixture):
    from t3_telemetry.cli import _footer_line
    from t3_telemetry.prices import RATES_FILENAME, RateCatalog, configure_rate_catalog, step_cost
    from t3_telemetry.tui import NavigationState

    nav_usd = NavigationState(home_focus="usage", measure="usd")

    # 1. Valid fetchedAtMs + valid rates
    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    (valid_dir / RATES_FILENAME).write_text(
        json.dumps({
            "fetchedAtMs": 1_794_873_600_000,  # 2026-11-17 UTC
            "document": {"claude-opus-5-5": {"input_cost_per_token": 4e-6, "output_cost_per_token": 20e-6}},
        }),
        encoding="utf-8",
    )
    configure_rate_catalog(valid_dir)
    assert "est. at list prices checked 2026-11-17" in _footer_line(nav_usd, None, 160).plain

    # 2. Invalid fetchedAtMs + valid rates -> rates still price, footer omits invalid date
    for bad_ts in (-1, "not-a-ts", 10**20):
        bad_ts_dir = tmp_path / f"bad_ts_{type(bad_ts).__name__}"
        bad_ts_dir.mkdir(exist_ok=True)
        (bad_ts_dir / RATES_FILENAME).write_text(
            json.dumps({
                "fetchedAtMs": bad_ts,
                "document": {"claude-opus-5-5": {"input_cost_per_token": 4e-6, "output_cost_per_token": 20e-6}},
            }),
            encoding="utf-8",
        )
        configure_rate_catalog(bad_ts_dir)
        assert step_cost("claude-opus-5-5", None, 1_000_000, 0, 0, 0).total == pytest.approx(4.0)
        foot = _footer_line(nav_usd, None, 160).plain
        assert "est. at list prices" in foot
        assert "checked" not in foot

    # 3. Missing rates file -> empty catalog, unobtrusive cost-mode status, offline token browsing works
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    conn = sqlite3.connect(missing_dir / "statev2.sqlite")
    create_schema(conn)
    conn.close()
    assert isinstance(configure_rate_catalog(missing_dir), RateCatalog)
    assert "no T3 rate cache" in _footer_line(nav_usd, None, 160).plain
    assert main(["--list", "--offline", "--no-store", "--store", str(tmp_path / "s.sqlite"), "--t3-dir", str(missing_dir)]) == 0
    capsys.readouterr()


def test_main_live_mode_reads_rates_once_without_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    from t3_telemetry import cli
    from t3_telemetry.prices import RATES_FILENAME, RateCatalog, get_active_catalog
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore

    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    conn = sqlite3.connect(t3_dir / "statev2.sqlite")
    create_schema(conn)
    conn.execute(
        """
        INSERT INTO orchestration_v2_projection_threads
        (thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
         active_provider_thread_id, created_at, updated_at, archived_at, deleted_at, payload_json, provider_instance_id)
        VALUES ('th-live', 'proj-1', 'Live Rate Check', 'claude', 'full-access', 'default',
                'pt-live', '2026-11-03T10:00:00Z', '2026-11-03T10:30:00Z', NULL, NULL, ?, 'claude')
        """,
        (json.dumps({"modelSelection": {"model": "claude-opus-5-5"}}),),
    )
    conn.commit()
    conn.close()
    (t3_dir / RATES_FILENAME).write_text(
        json.dumps({
            "fetchedAtMs": 1_794_873_600_000,  # 2026-11-17 UTC
            "document": {
                "claude-opus-5-5": {
                    "input_cost_per_token": 2e-6,
                    "output_cost_per_token": 0.0,
                }
            },
        }),
        encoding="utf-8",
    )

    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    store_path = tmp_path / "store.sqlite"
    store = TelemetryStore(store_path)
    store.upsert_sessions([SessionRecord("claude:s-live", "claude", "s-live")])
    store.upsert_steps([
        StepRecord("claude:s-live", "e1", now_iso, model="claude-opus-5-5", input_tokens=1_000_000),
    ])
    store.replace_t3_graph([], [{"session_key": "claude:s-live", "thread_id": "th-live"}])
    store.set_meta("last_sync_at", now_iso)
    store.close()

    read_paths: list[Path] = []
    orig_from_file = RateCatalog.from_file

    def spy_from_file(cls, path: Path) -> RateCatalog:
        read_paths.append(path)
        return orig_from_file(path)

    monkeypatch.setattr(RateCatalog, "from_file", classmethod(spy_from_file))

    # 1. main -> run_live_loop (noninteractive fallback): single read, rate pinned.
    assert main(["--no-store", "--store", str(store_path), "--t3-dir", str(t3_dir), "--interval", "0.01"]) == 0
    out = capsys.readouterr().out
    assert read_paths == [t3_dir / RATES_FILENAME]
    assert "Live Rate Check" in out
    assert get_active_catalog().rate_for("claude-opus-5-5").input == pytest.approx(2.0)

    # 2. main -> run_live_loop (TUI iteration): single read, live price rendered, rate pinned.
    read_paths.clear()
    orig_run_live_loop = cli.run_live_loop
    capture = CaptureLive()

    class SettlingAdapter(ScriptedAdapter):
        def read_key(self, timeout_seconds: float):
            if self.actions and self.actions[0] == "WAIT":
                import time

                self.actions.pop(0)
                time.sleep(0.05)
                return None
            return super().read_key(timeout_seconds)

    def bounded_live_loop(args, **kwargs):
        kwargs["_adapter"] = SettlingAdapter(["$", "WAIT", "q"], initial_size=(40, 120))
        kwargs["_live_cls"] = lambda **kw: capture
        return orig_run_live_loop(args, **kwargs)

    monkeypatch.setattr(cli, "run_live_loop", bounded_live_loop)
    assert main(["--no-store", "--store", str(store_path), "--t3-dir", str(t3_dir), "--interval", "0.01"]) == 0
    assert read_paths == [t3_dir / RATES_FILENAME]
    assert get_active_catalog().rate_for("claude-opus-5-5").input == pytest.approx(2.0)
    tui_buf = io.StringIO()
    Console(file=tui_buf, width=120, color_system=None).print(capture.updates[-1])
    assert "$2.00" in tui_buf.getvalue()


def test_home_rolling_cards_and_drilldown_preserves_window():
    from datetime import datetime, timedelta, timezone
    from t3_telemetry.cli import _home_body
    from t3_telemetry.screen_common import _breadcrumb
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.tui import NavigationState, ScreenState
    from t3_telemetry.usage import build_store_usage_report

    now = datetime(2026, 11, 15, 14, 30, tzinfo=timezone.utc)
    store = TelemetryStore(":memory:")
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1", model="claude-sonnet-4-5")])
    store.replace_t3_graph([{"thread_id": "t1", "title": "Rolling Chat"}], [{"session_key": "claude:s1", "thread_id": "t1"}])
    store.upsert_steps([
        StepRecord("claude:s1", "e1", utc_iso(now - timedelta(hours=2)), input_tokens=400, output_tokens=100),
    ])
    report = build_store_usage_report(store, now)
    store.close()

    nav = NavigationState(home_focus="usage", window_mode="rolling", selected_period="7d")
    lines = _home_body([], report, nav, None, 30, 132, now)
    text = "\n".join(l.plain for l in lines)
    assert "Last 24h" in text and "Last 7d" in text and "Last 30d" in text and "Last 90d" in text
    assert "14:30–14:30" in text
    assert "Nov 08–Nov 15" in text

    # Breadcrumb uses nav.current_period_window.label when drilled down
    p_hist = report.period("7d", -1, "all")
    nav.period = "7d"
    nav.period_offset = -1
    nav.current_period_window = p_hist.window
    nav.stack = [ScreenState(node_id="t1", title="Rolling Chat")]
    assert p_hist.window.label in _breadcrumb(nav, 80)


# --- Live work on Overview ----------------------------------------------------

def _live_home_fixture():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.usage import TokenBreakdown, ThreadUsage

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)

    def chat(tid, title, provider, model, origin="T3"):
        return SimpleNamespace(thread_id=tid, title=title, default_provider=provider, provider=provider,
                               model=model, origin=origin, history=None)

    roots = [
        chat("t-busy", "Busy [bold]chat[/] 漢字", "claudeAgent", "claude-opus-5-5"),
        chat("t-done", "Done chat", "codex", "gpt-5-codex"),
        chat("session:codex:ext", "External run", "codex", "gpt-5-codex", origin="CLI"),
    ]
    usage = SimpleNamespace(
        external=[], chat_history=None,
        all_time={r.thread_id: ThreadUsage(r.thread_id, r.title, "idle", [], TokenBreakdown(input_tokens=10000))
                  for r in roots},
        cache_snapshots={"t-busy": ChatCacheSnapshot(
            family="Claude", model="claude-opus-5-5", context_tokens=200_000,
            last_step_ts=now - timedelta(hours=2),
        )},
    )
    return now, roots, usage


def _list_line(text: str, title: str) -> str:
    return next(line for line in text.splitlines() if title in line)


def _span_styles_at(text, index):
    return {str(span.style) for span in text.spans if span.start <= index < span.end}


def test_running_row_keeps_green_title_and_cold_badge_and_rate():
    from datetime import timedelta
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import NavigationState

    now, roots, usage = _live_home_fixture()
    live = {"t-busy": LiveActivity("running", "Bash", now - timedelta(seconds=42), 38.2, "interval", 2, 3)}
    for measure in ("tokens", "usd"):
        nav = NavigationState(measure=measure)
        nav.selected_id = "t-busy"
        for focused in (False, True):
            row = _root_list_rows(roots, nav, 5, 110, None, focused, usage=usage, now=now, live_index=live)[0]
            plain = row.plain
            # The waiting agent's own cache has gone cold while it runs a tool.
            assert "COLD $" in plain
            # The list carries only the rate; tool, subagents and age belong to the Inspector.
            assert "Bash" not in plain and "running" not in plain and "42s" not in plain
            # Interval estimates carry ≈ and the rate stays in tokens in cost mode.
            # The column header names the unit, so the cell carries only the figure.
            assert "≈38  " in plain and "tok/s" not in plain
            title_at = plain.index("Busy [bold]chat[/]")
            assert "bold bright_green" in _span_styles_at(row, title_at)
            badge_at = plain.index("COLD $")
            assert "bold bright_red" in _span_styles_at(row, badge_at)
            # Selection sits underneath the cues rather than erasing them.
            assert focused == (str(row.spans[0].style) == "bold cyan" and row.spans[0].start == 0
                               and row.spans[0].end == len(plain))


def test_running_title_stays_green_when_selected_and_warm():
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.live_activity import LiveActivity

    now, roots, usage = _live_home_fixture()
    usage.cache_snapshots = {}
    nav = NavigationState(selected_id="t-busy")
    for width in (110, 70):
        for focused in (False, True):
            row = _root_list_rows(
                roots, nav, 5, width, None, focused, usage=usage, now=now,
                live_index={"t-busy": LiveActivity("running")},
            )[0]
            assert "bold bright_green" in _span_styles_at(row, row.plain.index("Busy"))


def test_narrow_row_keeps_marker_and_total_and_inspector_holds_detail():
    from datetime import timedelta
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.ui import inspector_lines

    now, roots, usage = _live_home_fixture()
    act = LiveActivity("running", "Bash", now - timedelta(seconds=42), 38.2, "interval", 2, 3)
    nav = NavigationState()
    nav.selected_id = "t-busy"
    for width in (70, 45):
        row = _root_list_rows(roots, nav, 5, width, None, True, usage=usage, now=now, live_index={"t-busy": act})[0]
        assert row.cell_len <= width
        assert row.plain.rstrip().endswith("10.0k")
        assert "Bash" not in row.plain
        # Without the marker and source columns the rate column still fits at 45.
        assert "≈38" in row.plain

    lines = inspector_lines(
        title="Busy", status="running", model="claude-opus-5-5", family="Claude", reasoning=None,
        created_at=None, usage=None, measure="usd", width=100, height=20, now=now, live_activity=act,
    )
    text = "\n".join(line.plain for line in lines)
    assert "Bash" in text and "≈38 output tok/s" in text and "last step 42s ago" in text
    assert "● 2 running of 3 subs" in text
    # Narrow Inspectors drop the age, then subagents, then the tool; status and rate stay.
    narrow = inspector_lines(
        title="Busy", status="running", model="claude-opus-5-5", family="Claude", reasoning=None,
        created_at=None, usage=None, measure="usd", width=34, height=20, now=now, live_activity=act,
    )
    live = next(line.plain for line in narrow if "RUNNING" in line.plain)
    assert "≈38 output tok/s" in live and "last step" not in live and "…" not in live


def test_stopped_and_untimed_rows_show_no_tool_rate_or_age():
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import NavigationState

    now, roots, usage = _live_home_fixture()
    live = {
        # A stale tool name on a stopped row must not render.
        "t-busy": LiveActivity("completed", "Bash", None, 50.0, "step"),
        "t-done": LiveActivity("running", None, None, None, None),
    }
    rows = _root_list_rows(roots, NavigationState(), 5, 110, None, False, usage=usage, now=now, live_index=live)
    assert "Bash" not in rows[0].plain and "50" not in rows[0].plain
    # The title's color carries the status now that the marker column is gone.
    assert "bold bright_green" in _span_styles_at(rows[1], rows[1].plain.index("Done"))


def test_recent_external_session_reads_as_recent_not_running():
    from datetime import timedelta
    from t3_telemetry.cli import _chat_status, _home_header, _root_list_rows
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import NavigationState

    now, roots, usage = _live_home_fixture()
    live = {
        "session:codex:ext": LiveActivity("recent", None, now - timedelta(seconds=20)),
        "t-done": LiveActivity("unknown"),
    }
    assert _chat_status(None, roots[2], live_index=live) == "recent"
    assert _chat_status(None, roots[1], live_index=live) == "idle"
    row = _root_list_rows(roots, NavigationState(), 5, 110, None, False, usage=usage, now=now, live_index=live)[2]
    assert "bold bright_green" not in _span_styles_at(row, row.plain.index("External run"))
    header = _home_header(roots[:2], usage, NavigationState(), None, now, 110, live_index=live)
    assert "running" not in header.plain


def test_home_header_gives_running_count_priority_at_narrow_widths():
    from datetime import timedelta
    from t3_telemetry.cli import _home_header
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import NavigationState

    now, roots, usage = _live_home_fixture()
    live = {"t-busy": LiveActivity("running", "Bash", now - timedelta(seconds=5))}
    for width in (110, 40, 26):
        header = _home_header(roots[:2], usage, NavigationState(), None, now, width, live_index=live)
        assert header.cell_len <= width
        assert "● 1 running" in header.plain, width
        at = header.plain.index("● 1 running")
        assert "bold bright_green" in _span_styles_at(header, at)


def _live_loop_args(synthetic_t3_dir, interval="1.0"):
    return build_parser().parse_args([
        "--no-store", "--store", str(synthetic_t3_dir / "telemetry.sqlite"),
        "--t3-dir", str(synthetic_t3_dir), "--interval", interval,
    ])


def _frame_text(frame, width=110, height=61):
    buf = io.StringIO()
    Console(file=buf, width=width, height=height, color_system=None).print(frame)
    return buf.getvalue()


def test_live_loop_builds_live_index_once_per_poll_and_reuses_it_on_key_and_resize(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from datetime import datetime, timezone
    import t3_telemetry.cli as cli_mod
    from t3_telemetry.live_activity import LiveActivity

    calls = []

    def fake_index(store, snapshot, now=None):
        calls.append(now)
        return {
            "th-root-alpha": LiveActivity("running", "Bash", datetime.now(timezone.utc), 22.0, "step", 1, 2),
            "th-root-beta": LiveActivity("idle"),
        }

    monkeypatch.setattr(cli_mod, "build_live_index", fake_index)
    adapter = ScriptedAdapter(["DOWN", ((50, 100), None), "UP", "q"], initial_size=(61, 110))
    capture = CaptureLive()
    t = 0.0

    def clock():
        nonlocal t
        t += 0.01
        return t

    code = run_live_loop(_live_loop_args(synthetic_t3_dir, "10.0"), _adapter=adapter, _clock=clock,
                         _live_cls=lambda **kw: capture)
    assert code == 0
    # Poll, key, resize and key frames all reuse the one published index.
    assert len(calls) == 1 and calls[0] is not None and calls[0].tzinfo is not None
    assert len(capture.updates) >= 4
    for frame in capture.updates:
        # The list's rate follows every redraw; the selected Inspector holds the activity.
        assert any("Alpha Implementation" in line and " 22 " in line and "output tok/s" not in line
                   for line in _frame_text(frame).splitlines())
    first = _frame_text(capture.updates[0])
    assert "Bash" in first and "● 1 running of 2 subs" in first


def test_navigation_redraws_while_snapshot_and_usage_period_are_loading(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading
    from datetime import datetime

    import t3_telemetry.cli as cli
    import t3_telemetry.terminal as terminal
    from t3_telemetry.usage import PERIODS, UsageCache, UsageReport

    snapshot = cli.read_t3_state(synthetic_t3_dir)
    snapshot_started = threading.Event()
    snapshot_release = threading.Event()
    period_started = threading.Event()
    period_release = threading.Event()
    period_built = threading.Event()
    capture = CaptureLive()
    report = UsageReport(datetime.now().astimezone(), {})
    original_period = UsageReport.period
    report.periods.update({key: report.period(key) for key in PERIODS})
    first_read = True
    now = 0.0

    def read_snapshot(_):
        nonlocal first_read
        if first_read:
            first_read = False
        else:
            snapshot_started.set()
            assert snapshot_release.wait(2)
            # Preserve the fixture's published snapshot during the test.
            raise OSError("test refresh")
        return snapshot

    def read_period(self, key, offset=0, provider="all"):
        if provider != "all" and self.cached_period(key, offset, provider) is None:
            period_started.set()
            assert period_release.wait(2)
            period = original_period(self, key, offset, provider)
            period_built.set()
            return period
        return original_period(self, key, offset, provider)

    class Adapter(ScriptedAdapter):
        waiting_for_frame = 0

        def read_key(self, timeout):
            nonlocal now
            if len(self.actions) == 5:
                now = cli.IDLE_INTERVAL_SECONDS  # Start a refresh after selecting the provider.
            elif len(self.actions) == 4:
                assert snapshot_started.wait(2)
                assert len(capture.updates) == 2
                assert not period_started.is_set()  # Overview uses prebuilt totals.
            elif len(self.actions) == 1:
                assert period_started.wait(2)
                assert "Loading usage" in _frame_text(capture.updates[-1])
                period_release.set()
                assert period_built.wait(2)
                self.waiting_for_frame += 1
                assert self.waiting_for_frame <= 20
                threading.Event().wait(0.01)
                return None
            return super().read_key(timeout)

        def end(self):
            snapshot_release.set()
            period_release.set()
            super().end()

    adapter = Adapter(["2", "TAB", "ENTER", "DOWN", "q"], initial_size=(61, 110))

    # Quit after observing the completed Usage frame, while the snapshot read is blocked.
    def update(frame, refresh=False):
        capture.updates.append(frame)
        if period_built.is_set() and "Loading usage" not in _frame_text(frame):
            adapter.actions.clear()

    capture.update = update
    monkeypatch.setattr(terminal, "PosixTerminalAdapter", lambda: adapter)
    monkeypatch.setattr(cli, "read_t3_state", read_snapshot)
    monkeypatch.setattr(UsageReport, "period", read_period)
    run_live_loop(_live_loop_args(synthetic_t3_dir), _max_iterations=2, _clock=lambda: now,
                  _live_cls=lambda **kw: capture, _usage_cache=UsageCache(reader=lambda *_: report),
                  _display_asleep=lambda: False)
    assert period_built.is_set()
    assert "Loading usage" not in _frame_text(capture.updates[-1])


def test_live_loop_stop_clears_tool_and_rate_and_failed_build_keeps_last_index(
    synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from datetime import datetime, timezone
    import t3_telemetry.cli as cli_mod
    from t3_telemetry.live_activity import LiveActivity

    stamp = datetime.now(timezone.utc)
    running = {"th-root-alpha": LiveActivity("running", "Bash", stamp, 22.0, "step")}
    stopped = {"th-root-alpha": LiveActivity("completed", None, stamp)}
    script = [running, RuntimeError("store busy"), stopped]

    def fake_index(store, snapshot, now=None):
        result = script.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(cli_mod, "build_live_index", fake_index)
    capture = CaptureLive()
    t = 0.0
    texts = []

    class Watch(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal t
            t += 2.0
            if capture.updates:
                texts.append(_frame_text(capture.updates[-1]))
            return None

    run_live_loop(_live_loop_args(synthetic_t3_dir), _adapter=Watch([], initial_size=(61, 110)),
                  _clock=lambda: t, _max_iterations=3, _live_cls=lambda **kw: capture)
    final = _frame_text(capture.updates[-1])
    assert "Bash" in texts[0] and "22 output tok/s" in texts[0] and " 22 " in _list_line(texts[0], "▶ Alpha Implementation")
    # The failed second build leaves the first index on screen.
    assert "Bash" in texts[1]
    assert "Bash" not in final and "output tok/s" not in final and " 22 " not in _list_line(final, "▶ Alpha Implementation")


def test_live_loop_redraws_when_visible_age_ticks(synthetic_t3_dir: Path, monkeypatch: pytest.MonkeyPatch):
    from datetime import datetime, timedelta, timezone
    import t3_telemetry.cli as cli_mod
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.quota_report import QuotaCache
    from t3_telemetry.usage import UsageCache

    base = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    t = 0.0

    class FrameClock(datetime):
        @classmethod
        def now(cls, tz=None):
            value = base + timedelta(seconds=t)
            return value.astimezone(tz) if tz is not None else value

    live = {"th-root-alpha": LiveActivity("running", None, base, None, None)}
    monkeypatch.setattr(cli_mod, "datetime", FrameClock)
    monkeypatch.setattr(cli_mod, "build_live_index", lambda store, snapshot, now=None: dict(live))

    def clock():
        nonlocal t
        t += 1.5
        return t

    capture = CaptureLive()
    run_live_loop(_live_loop_args(synthetic_t3_dir), _adapter=ScriptedAdapter([None, None], initial_size=(61, 110)),
                  _clock=clock, _max_iterations=2, _live_cls=lambda **kw: capture,
                  _quota_cache=QuotaCache(), _usage_cache=UsageCache(reader=lambda *_: None))
    # Same index both polls; only the frame clock moved, so the age label changed and redrew.
    assert len(capture.updates) == 2
    ages = [line for line in _frame_text(capture.updates[0]).splitlines() if "last step" in line]
    later = [line for line in _frame_text(capture.updates[1]).splitlines() if "last step" in line]
    assert ages
    assert ages != later


def test_live_loop_focus_out_throttles_and_focus_in_refreshes(synthetic_t3_dir, monkeypatch):
    import t3_telemetry.cli as cli

    args = _live_loop_args(synthetic_t3_dir)
    snapshot = cli.read_t3_state(synthetic_t3_dir)
    now = 0.0
    reads = []
    focus_changes = []
    active_changes = []
    usage_checks = []

    def read_snapshot(_):
        reads.append(now)
        return snapshot

    class Poller:
        version = 0

        def result(self, *_):
            return None

        def set_focused(self, focused):
            focus_changes.append(focused)

        def set_active(self, active):
            active_changes.append(active)

        def stop(self):
            pass

    class Usage:
        def get(self, *_):
            usage_checks.append(now)
            return None

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal now
            now, action = self.actions.pop(0)
            return action

    focus_in_at = args.interval + cli.UNFOCUSED_INTERVAL_SECONDS + 2 * args.interval
    adapter = Adapter([
        (0.0, "FOCUS_OUT"),
        (args.interval, None),
        (2 * args.interval, None),
        (args.interval + cli.UNFOCUSED_INTERVAL_SECONDS, None),
        (focus_in_at, "FOCUS_IN"),
    ])
    monkeypatch.setattr(cli, "read_t3_state", read_snapshot)
    run_live_loop(args, _adapter=adapter, _clock=lambda: now, _max_iterations=4,
                  _live_cls=CaptureLive, _agy_poller=Poller(), _usage_cache=Usage())

    assert focus_changes == [False, True]
    assert reads == [0, args.interval, args.interval + cli.UNFOCUSED_INTERVAL_SECONDS, focus_in_at]
    assert len(active_changes) == len(reads)
    assert usage_checks == [0, focus_in_at]


def test_live_loop_pauses_when_display_asleep(synthetic_t3_dir, monkeypatch):
    import t3_telemetry.cli as cli

    args = _live_loop_args(synthetic_t3_dir)
    args.no_store = False
    snapshot = cli.read_t3_state(synthetic_t3_dir)
    now = 0.0
    asleep = True
    reads = []
    syncs = []

    def read_snapshot(_):
        reads.append(now)
        return snapshot

    class Collector:
        def sync(self, _):
            syncs.append(now)

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal now, asleep
            now, asleep = self.actions.pop(0)
            return None

    wake_at = args.interval + 2 * cli.ASLEEP_INTERVAL_SECONDS
    adapter = Adapter([
        (args.interval, True),
        (args.interval + cli.ASLEEP_INTERVAL_SECONDS, True),
        (wake_at, False),
    ])
    monkeypatch.setattr(cli, "read_t3_state", read_snapshot)
    run_live_loop(args, _adapter=adapter, _clock=lambda: now, _max_iterations=2,
                  _live_cls=CaptureLive, _collector=Collector(), _display_asleep=lambda: asleep)

    assert reads == [0, wake_at]
    assert syncs == [0, wake_at]


def test_live_loop_skips_unchanged_db_reads(synthetic_t3_dir, monkeypatch):
    import os

    from t3_telemetry import db_t3, live_activity
    from t3_telemetry.usage import UsageCache

    args = _live_loop_args(synthetic_t3_dir)
    db_path = synthetic_t3_dir / "statev2.sqlite"
    t3_reads = []
    live_reads = []
    connect = db_t3.connect_readonly_sqlite
    build_descendant_index = live_activity.build_descendant_index
    now = 0.0

    def connect_spy(path):
        t3_reads.append(path)
        return connect(path)

    def index_spy(*args):
        live_reads.append(now)
        return build_descendant_index(*args)

    def advance_mtime(path):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal now
            now += args.interval
            if now == 3 * args.interval:
                assert t3_reads == [db_path]
                advance_mtime(db_path)
            elif now == 4 * args.interval:
                advance_mtime(synthetic_t3_dir / "telemetry.sqlite")
            return None

    monkeypatch.setattr(db_t3, "connect_readonly_sqlite", connect_spy)
    monkeypatch.setattr(live_activity, "build_descendant_index", index_spy)

    run_live_loop(args, _adapter=Adapter([]), _clock=lambda: now, _max_iterations=5,
                  _live_cls=CaptureLive, _usage_cache=UsageCache(reader=lambda *_: None))

    assert t3_reads == [db_path, db_path]
    assert live_reads == [0, 3 * args.interval, 4 * args.interval]


def test_live_loop_rechecks_native_activity_at_expiry_without_database_writes(synthetic_t3_dir, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from t3_telemetry import cli, live_activity
    from t3_telemetry.store import SessionRecord, TurnRecord, utc_iso

    args = _live_loop_args(synthetic_t3_dir)
    now = 0.0
    started_at = datetime.now(timezone.utc) - timedelta(seconds=live_activity.STALE_RUNNING_SECONDS - 1)
    started_ts = utc_iso(started_at)
    with closing(TelemetryStore(args.store)) as store:
        store.upsert_sessions([SessionRecord("codex:unfinished", "codex", "unfinished", last_ts=started_ts)])
        store.upsert_turns([TurnRecord("codex:unfinished", "turn:1", started_at=started_ts, status="running")])

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            current = started_at + timedelta(seconds=live_activity.STALE_RUNNING_SECONDS - 1 + now)
            return current.astimezone(tz)

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal now
            now += args.interval
            return None

    active = []

    class Poller:
        version = 0

        def result(self, *_):
            return None

        def set_active(self, running):
            active.append(running)

        def stop(self):
            pass

    monkeypatch.setattr(cli, "datetime", Clock)
    run_live_loop(args, _clock=lambda: now, _max_iterations=3, _live_cls=CaptureLive,
                  _adapter=Adapter([]), _agy_poller=Poller())

    assert active == [True, True, False]


@pytest.mark.parametrize(
    "window_mode,ticks,refreshes",
    [
        ("calendar", [1, 30, 31], [0, 30]),
        ("rolling", [1, 30, 31, 90, 91], [0, 30, 90]),
    ],
)
def test_live_usage_refreshes_on_time_boundaries_without_database_writes(
    synthetic_t3_dir, monkeypatch, window_mode, ticks, refreshes,
):
    from datetime import datetime, timedelta

    from t3_telemetry import cli
    from t3_telemetry.usage import UsageCache, build_store_usage_report

    args = _live_loop_args(synthetic_t3_dir)
    now = 0.0
    started_at = datetime(2026, 11, 24, 23, 59, 30).astimezone()
    stamps = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return started_at + timedelta(seconds=now)

    class Browser(cli.TelemetryBrowser):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.navigation.window_mode = window_mode

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal now
            now = self.actions.pop(0)
            return None

    def read_usage(*_):
        stamps.append(now)
        with closing(TelemetryStore(args.store, read_only=True)) as store:
            return build_store_usage_report(store, Clock.now())

    monkeypatch.setattr(cli, "datetime", Clock)
    monkeypatch.setattr(cli, "TelemetryBrowser", Browser)
    run_live_loop(args, _clock=lambda: now, _max_iterations=len(ticks) + 1,
                  _live_cls=CaptureLive, _adapter=Adapter(ticks), _usage_cache=UsageCache(reader=read_usage))

    assert stamps == refreshes


def test_live_loop_sleeps_to_deadline_without_50ms_cap(synthetic_t3_dir, monkeypatch):
    from threading import Event

    from t3_telemetry import cli, terminal

    args = _live_loop_args(synthetic_t3_dir)
    timeouts = []
    woken = Event()
    now = 0.0

    class Adapter(ScriptedAdapter):
        def read_key(self, timeout):
            nonlocal now
            timeouts.append(timeout)
            if len(timeouts) == 1:
                now += timeout
            else:
                assert woken.wait(2)
            return None

        def wake(self):
            woken.set()

    monkeypatch.setattr(terminal, "PosixTerminalAdapter", lambda: Adapter([]))
    monkeypatch.setattr(cli, "build_live_index", lambda *_args, **_kwargs: {})
    run_live_loop(args, _clock=lambda: now, _max_iterations=2, _live_cls=CaptureLive,
                  _display_asleep=lambda: False)

    assert timeouts[0] == max(args.interval, cli.IDLE_INTERVAL_SECONDS)
    assert woken.wait(2)


def test_chat_list_header_names_columns_and_rows_drop_marker_and_source():
    from datetime import timedelta
    from t3_telemetry.cli import _root_list_rows
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import NavigationState

    now, roots, usage = _live_home_fixture()
    live = {"t-busy": LiveActivity("running", None, now - timedelta(seconds=3), 38.2, "interval")}
    for measure, total_head in (("tokens", "Tokens"), ("usd", "Cost")):
        rows = _root_list_rows(roots, NavigationState(measure=measure), 5, 110, None, False,
                               usage=usage, now=now, live_index=live, header=True)
        head = rows[0].plain
        for name in ("Chat", "Model", "tok/s", total_head):
            assert name in head
        # A generating agent's cache counts as warm, so no row has a badge and no Cache column shows.
        assert "Cache" not in head
        # Header and rows share column edges: the rate right-aligns under "tok/s".
        busy = rows[1].plain
        from rich.cells import cell_len
        end_at = lambda line, part: cell_len(line[:line.index(part) + len(part)])
        assert end_at(busy, "≈38") == end_at(head, "tok/s")
        assert head.rstrip().endswith(total_head) and rows[0].cell_len == rows[1].cell_len
        assert "T3" not in busy and "CLI" not in rows[3].plain and "✓" not in rows[2].plain
        # The header takes one of the visible rows.
        assert len(rows) == min(5, len(roots) + 1)
    # Idle, Busy's cache has gone cold, so the Cache column appears with its header.
    idle_rows = _root_list_rows(roots, NavigationState(), 5, 110, None, False, usage=usage, now=now, header=True)
    assert "Cache" in idle_rows[0].plain and "COLD $" in idle_rows[1].plain


def test_inspector_shows_current_turn():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from t3_telemetry.cli import _current_turn_summary
    from t3_telemetry.models import ProviderTurnRecord
    from t3_telemetry.ui import inspector_lines

    now = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    iso = lambda s: (now + timedelta(seconds=s)).isoformat().replace("+00:00", "Z")
    snap = SimpleNamespace(provider_turns_by_thread={"t": [
        ProviderTurnRecord("p1", "t", "pt", "claude", None, 1, "completed", iso(-600), iso(-500)),
        ProviderTurnRecord("p2", "t", "pt", "claude", None, 2, "running", iso(-84), None),
    ]})
    turn = _current_turn_summary(snap, "t")
    assert turn.number == 2 and turn.status == "running"
    text = "\n".join(l.plain for l in inspector_lines(
        title="T", status="running", model="claude-opus-5-5", family="Claude", reasoning="high",
        created_at=None, usage=None, measure="tokens", width=60, height=20, now=now, turn=turn))
    assert "turn 2 · running 1m24s" in text
    assert "Claude · reasoning: high" in text

    snap.provider_turns_by_thread["t"].pop()
    done = _current_turn_summary(snap, "t")
    line = "\n".join(l.plain for l in inspector_lines(
        title="T", status="completed", model=None, family="Claude", reasoning=None,
        created_at=None, usage=None, measure="tokens", width=60, height=20, now=now, turn=done))
    assert "turn 1 · completed in 1m40s · 8m ago" in line
    assert _current_turn_summary(None, "t") is None


def test_cli_ingest_plain_gzip_and_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    import sys
    from types import SimpleNamespace
    from t3_telemetry.sync_remote import BUNDLE_VERSION, encode_bundle

    store_path = tmp_path / "hub.sqlite"
    bundle = {
        "version": BUNDLE_VERSION,
        "source_host": "macbook",
        "exported_at": "2026-11-20T10:00:00.000000Z",
        "sessions": [{
            "session_key": "claude:s1",
            "provider": "claude",
            "native_id": "s1",
            "title": "From MacBook",
            "origin_hint": "cli",
            "host": "macbook",
        }],
        "steps": [],
        "turns": [],
        "turn_items": [],
        "t3_threads": [],
        "t3_bindings": [],
        "quota_readings": [],
    }

    # Plain JSON over stdin, even with a missing --t3-dir (must produce zero stderr noise)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(encode_bundle(bundle, compress=False))))
    rc = main(["--store", str(store_path), "--t3-dir", str(tmp_path / "missing-t3"), "--ingest"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    data = json.loads(captured.out)
    assert data["source_host"] == "macbook"
    assert data["sessions"] == 1

    # Gzipped bundle over stdin
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(encode_bundle(bundle, compress=True))))
    rc = main(["--store", str(store_path), "--t3-dir", str(tmp_path / "missing-t3"), "--ingest"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert json.loads(captured.out)["sessions"] == 1

    # Invalid payload returns exit code 2
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"not-a-bundle")))
    rc = main(["--store", str(store_path), "--ingest"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "invalid ingest bundle" in captured.err


def test_cli_sync_push_and_missing_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    import t3_telemetry.cli as cli_mod
    from t3_telemetry.sync_remote import IngestStats, PushResult

    monkeypatch.delenv("T3_TELEMETRY_PUSH_TARGET", raising=False)
    monkeypatch.delenv("T3_TELEMETRY_REMOTE_CMD", raising=False)
    monkeypatch.delenv("T3_TELEMETRY_HOST", raising=False)

    # --push-full without target returns 2
    rc = main(["--store", str(tmp_path / "s.sqlite"), "--t3-dir", str(tmp_path), "--push-full"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "requires a target" in captured.err

    calls: list[dict] = []

    def fake_push(store, target, *, source_host, remote_cmd="t3-top --ingest", full=False, **kw):
        calls.append({"target": target, "source_host": source_host, "remote_cmd": remote_cmd, "full": full})
        return PushResult(
            target=target,
            source_host=source_host,
            skipped=False,
            stats=IngestStats(source_host=source_host, sessions=2, steps=5),
        )

    monkeypatch.setattr(cli_mod, "push_to_remote", fake_push)
    rc = main([
        "--store", str(tmp_path / "s.sqlite"),
        "--t3-dir", str(tmp_path),
        "--sync",
        "--push", "mac-mini",
        "--remote-cmd", "/opt/t3-top --ingest",
        "--host", "macbook",
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert calls == [{"target": "mac-mini", "source_host": "macbook", "remote_cmd": "/opt/t3-top --ingest", "full": False}]
    assert "push target=mac-mini host=macbook sessions=2 steps=5" in captured.out

    # --json output emits valid JSON only
    rc = main([
        "--store", str(tmp_path / "s.sqlite"),
        "--t3-dir", str(tmp_path),
        "--sync",
        "--push", "mac-mini",
        "--host", "macbook",
        "--json",
    ])
    captured = capsys.readouterr()
    assert rc == 0
    parsed = json.loads(captured.out)
    assert parsed["target"] == "mac-mini"
    assert parsed["skipped"] is False
    assert parsed["stats"]["steps"] == 5

    # SSH error returns 1
    def failing_push(*a, **kw):
        raise RuntimeError("SSH push to mac-mini failed (exit 255): refused")

    monkeypatch.setattr(cli_mod, "push_to_remote", failing_push)
    rc = main(["--store", str(tmp_path / "s.sqlite"), "--t3-dir", str(tmp_path), "--no-store", "--push", "mac-mini"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "refused" in captured.err


def test_cli_print_launchd_shipper_and_hub(capsys, monkeypatch: pytest.MonkeyPatch):
    import os
    import plistlib

    monkeypatch.delenv("T3_TELEMETRY_PUSH_TARGET", raising=False)
    monkeypatch.delenv("T3_TELEMETRY_REMOTE_CMD", raising=False)
    monkeypatch.delenv("T3_TELEMETRY_HOST", raising=False)

    rc = main([
        "--print-launchd", "shipper",
        "--push", "mac-mini",
        "--remote-cmd", "/opt/bin/t3-top --ingest",
        "--host", "macbook",
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    shipper = plistlib.loads(captured.out.encode("utf-8"))
    assert shipper["Label"] == "com.t3-telemetry.shipper"
    assert shipper["StartInterval"] == 30
    assert shipper["RunAtLoad"] is True
    assert shipper["ProgramArguments"][1:] == [
        "--sync", "--push", "mac-mini", "--remote-cmd", "/opt/bin/t3-top --ingest", "--host", "macbook",
    ]

    rc = main(["--print-launchd", "hub"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    hub = plistlib.loads(captured.out.encode("utf-8"))
    assert hub["Label"] == "com.t3-telemetry.hub-quota-poll"
    assert hub["KeepAlive"] is True
    assert hub["RunAtLoad"] is True
    assert hub["ProgramArguments"][1:] == ["--headless"]
    # launchd's own PATH can't find npm's codex or the node it runs on.
    assert hub["EnvironmentVariables"]["PATH"] == os.environ["PATH"]


@pytest.mark.parametrize("width", [110, 80])
def test_hub_lists_and_opens_imported_app_threads_with_subagent_rollup(
    synthetic_t3_dir: Path, tmp_path: Path, capsys, width: int,
):
    from t3_telemetry.db_t3 import read_t3_state
    from t3_telemetry.live_activity import build_live_index
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, TurnRecord
    from t3_telemetry.sync_remote import export_bundle, ingest_bundle
    from t3_telemetry.thread_view import list_root_nodes, list_root_threads, resolve_thread_node

    hub_store_path = tmp_path / "hub.sqlite"
    spoke_store_path = tmp_path / "spoke.sqlite"

    spoke = TelemetryStore(spoke_store_path)
    spoke.upsert_sessions([
        SessionRecord(
            "claude:mb-root", "claude", "mb-root", title="MacBook Root",
            model="claude-opus-4-6", origin_hint="t3",
            first_ts="2026-11-29T10:00:00Z", last_ts="2026-11-29T10:05:00Z", host="macbook",
        ),
        SessionRecord(
            "claude:mb-child", "claude", "mb-child", title="MacBook Child",
            model="claude-sonnet-4-6", origin_hint="t3",
            first_ts="2026-11-29T10:01:00Z", last_ts="2026-11-29T10:04:00Z", host="macbook",
        ),
    ])
    spoke.upsert_turns([
        TurnRecord(
            "claude:mb-root", "t-root", started_at="2026-11-29T10:00:00Z",
            completed_at="2026-11-29T10:05:00Z", prompt="Coordinate work", reply="Done", status="completed",
        ),
        TurnRecord(
            "claude:mb-child", "t-child", started_at="2026-11-29T10:01:00Z",
            completed_at="2026-11-29T10:04:00Z", prompt="Run checks", reply="All green", status="completed",
        ),
    ])
    spoke.upsert_steps([
        StepRecord(
            "claude:mb-root", "ev-r1", "2026-11-29T10:00:30Z", model="claude-opus-4-6",
            input_tokens=1000, output_tokens=200, turn_id="t-root",
        ),
        StepRecord(
            "claude:mb-child", "ev-c1", "2026-11-29T10:02:00Z", model="claude-sonnet-4-6",
            input_tokens=400, output_tokens=100, turn_id="t-child",
        ),
    ])
    spoke.replace_t3_graph(
        [
            {
                "thread_id": "th-remote-root", "title": "Imported MacBook Thread",
                "parent_thread_id": None, "root_thread_id": "th-remote-root",
                "driver": "claude", "provider_instance_id": "claude_main",
                "created_at": "2026-11-29T10:00:00Z", "updated_at": "2026-11-29T10:05:00Z",
                "host": "macbook",
            },
            {
                "thread_id": "th-remote-child", "title": "Imported MacBook Worker",
                "parent_thread_id": "th-remote-root", "root_thread_id": "th-remote-root",
                "driver": "claude", "provider_instance_id": "claude_main",
                "created_at": "2026-11-29T10:01:00Z", "updated_at": "2026-11-29T10:04:00Z",
                "host": "macbook",
            },
        ],
        [
            {"session_key": "claude:mb-root", "thread_id": "th-remote-root", "provider_thread_id": "pt-mb-root"},
            {"session_key": "claude:mb-child", "thread_id": "th-remote-child", "provider_thread_id": "pt-mb-child"},
        ],
    )
    bundle, _ = export_bundle(spoke, "macbook", full=True)
    spoke.close()

    hub = TelemetryStore(hub_store_path)
    ingest_bundle(hub, bundle)
    snapshot = read_t3_state(synthetic_t3_dir)

    # 1. Root discovery merges local snapshot roots and imported store roots without resurrecting children.
    root_threads = list_root_threads(snapshot, hub)
    root_ids = [t.thread_id for t in root_threads]
    assert "th-remote-root" in root_ids
    assert "th-remote-child" not in root_ids
    assert "th-root-alpha" in root_ids

    # 2. Imported root node has its own steps, imported child in subagents, launch entry, and rolled-up metrics.
    remote_node = resolve_thread_node(snapshot, hub, "Imported MacBook Thread")
    assert remote_node is not None
    assert remote_node.thread_id == "th-remote-root"
    assert len(remote_node.steps) == 1
    assert [c.thread_id for c in remote_node.subagents] == ["th-remote-child"]
    assert remote_node.self_metrics.input_tokens == 1000
    assert remote_node.rollup_metrics.input_tokens == 1400
    assert remote_node.rollup_metrics.output_tokens == 300
    assert remote_node.rollup_metrics.total_subagents == 1
    assert any(l.child_thread_id == "th-remote-child" and l.child_present for l in remote_node.launches)

    # Live local thread preserves snapshot status and lineage (and overrides stale store title).
    from t3_telemetry.aggregator import snapshot_thread_status
    hub.replace_t3_graph(
        [{"thread_id": "th-root-alpha", "title": "Stale Store Title", "driver": "claude", "host": "macbook"}],
        [],
    )
    nodes_by_id = {n.thread_id: n for n in list_root_nodes(snapshot, hub, limit=50)}
    assert "th-root-alpha" in nodes_by_id and "th-remote-root" in nodes_by_id
    assert nodes_by_id["th-root-alpha"].title == snapshot.threads["th-root-alpha"].title
    assert nodes_by_id["th-root-alpha"].status == snapshot_thread_status(snapshot, "th-root-alpha")

    # Deleted live snapshot thread is NOT resurrected from store.t3_threads.
    deleted_snapshot = read_t3_state(synthetic_t3_dir)
    deleted_snapshot.threads["th-root-alpha"].deleted_at = "2026-11-29T12:00:00Z"
    assert "th-root-alpha" not in [t.thread_id for t in list_root_threads(deleted_snapshot, hub)]

    # Live index tracks imported thread descendants too.
    live_index = build_live_index(hub, snapshot)
    assert "th-remote-root" in live_index
    assert live_index["th-remote-root"].total_descendants == 1
    hub.close()

    # 3. CLI `--list --json` includes the imported app thread with its subagent rollup.
    rc = main(["--t3-dir", str(synthetic_t3_dir), "--store", str(hub_store_path), "--no-store", "--list", "--json"])
    assert rc == 0
    listed = {row["thread_id"]: row for row in json.loads(capsys.readouterr().out)}
    assert "th-remote-root" in listed
    assert listed["th-remote-root"]["rollup_metrics"]["input_tokens"] == 1400
    assert [c["thread_id"] for c in listed["th-remote-root"]["subagents"]] == ["th-remote-child"]

    # 4. Hub TUI Overview lists the imported app thread and Enter opens its Session page.
    args = _live_loop_args(synthetic_t3_dir)
    args.store = str(hub_store_path)
    args.no_store = True
    live_capture = CaptureLive()
    adapter = ScriptedAdapter(["ENTER", "3", "q"], initial_size=(61, width))
    run_live_loop(
        args,
        _adapter=adapter,
        _live_cls=lambda **kw: live_capture,
        _max_iterations=3,
    )
    def _render(frame) -> str:
        buf = io.StringIO()
        Console(file=buf, width=width, height=61, force_terminal=False).print(frame)
        return buf.getvalue()

    rendered_frames = [_render(frame) for frame in live_capture.updates]
    assert any("Imported MacBook Thread" in text for text in rendered_frames)
    assert any("Imported MacBook Thread" in text and "Imported MacBook Worker" in text for text in rendered_frames)


def test_chat_list_uniform_resting_color_and_multi_host_badges():
    from t3_telemetry.cli import _chat_list_title_style, _host_dot_style, _root_list_rows, _short_host_badge
    from t3_telemetry.live_activity import LiveActivity
    from t3_telemetry.tui import HomeChat

    assert _short_host_badge("Blairs-Macbook-Pro") == "mbp"
    assert _short_host_badge("Mac-4097") == "mini"
    assert _short_host_badge("dev-box.local") == "dev-bo"
    assert _short_host_badge(None) == ""
    assert _host_dot_style("Mac-4097") != _host_dot_style("Blairs-Macbook-Pro")
    assert _host_dot_style(None) == ""
    assert _chat_list_title_style("completed") == _chat_list_title_style("idle") == "bold bright_white"
    assert _chat_list_title_style("running") == "bold bright_green"

    nav = NavigationState(selected_id="t-1", home_focus="usage")
    roots = [
        HomeChat("t-1", "Mini Chat", "gemini-4-neon", "antigravity", "T3", "2026-11-30T08:00:00Z", host="Mac-4097"),
        HomeChat("t-2", "MacBook Chat", "claude-opus", "claude", "T3", "2026-11-30T07:59:00Z", host="Blairs-Macbook-Pro"),
    ]
    live_index = {
        "t-1": LiveActivity("idle"),
        "t-2": LiveActivity("completed"),
    }
    rows = _root_list_rows(roots, nav, 5, 100, None, focused=False, live_index=live_index, header=True)
    plain = [r.plain for r in rows]
    assert "● Mini Chat" in plain[1] and "mini" not in plain[1]
    assert "● MacBook Chat" in plain[2] and "mbp" not in plain[2]
    dot_styles = {
        idx: next(span.style for span in rows[idx].spans if rows[idx].plain[span.start:span.end] == "●")
        for idx in (1, 2)
    }
    assert dot_styles[1] == _host_dot_style("Mac-4097")
    assert dot_styles[2] == _host_dot_style("Blairs-Macbook-Pro")

    # Single-host lists omit host dots.
    single_rows = _root_list_rows([roots[0]], nav, 5, 100, None, focused=False, live_index=live_index, header=True)
    assert "▶ Mini Chat" in single_rows[1].plain
    assert "● Mini Chat" not in single_rows[1].plain


def test_run_headless_syncs_and_polls_until_stopped(tmp_path, monkeypatch):
    import threading
    from t3_telemetry import cli
    from t3_telemetry.quota_log import quota_poll_running, tracker_running
    from t3_telemetry.store import TelemetryStore

    monkeypatch.setattr(cli, "ingest_quota_files", lambda *_args: 0)
    synced = threading.Event()
    stop = threading.Event()

    class Collector:
        syncs = 0

        def sync(self, _snapshot):
            self.syncs += 1
            if self.syncs == 1:
                raise OSError("disk hiccup")
            synced.set()

    class Poller:
        on_result = None
        polls = 0

        def poll_once(self):
            assert synced.wait(2)
            self.polls += 1

    output = []
    store = TelemetryStore(tmp_path / "store.db")
    collector, poller = Collector(), Poller()
    assert cli.run_headless(store, collector, poller, tmp_path, out=output.append, stop=stop,
                            sync_seconds=0.01, idle_sync_seconds=0.01, max_quota_rounds=1) == 0
    assert stop.is_set() and poller.polls == 1 and collector.syncs >= 2
    assert tracker_running(store) and quota_poll_running(store)
    notes = [line.split(" ", 1)[1] for line in output if " recorded " not in line]
    assert notes[:2] == ["session sync failed: OSError: disk hiccup", "session sync ok"]
    store.close()


def test_run_headless_offline_only_syncs(tmp_path):
    import threading
    from t3_telemetry import cli
    from t3_telemetry.store import TelemetryStore

    stop = threading.Event()

    class Collector:
        def sync(self, _snapshot):
            stop.set()

    store = TelemetryStore(tmp_path / "store.db")
    assert cli.run_headless(store, Collector(), None, tmp_path, out=lambda _line: None, stop=stop) == 0
    from t3_telemetry.quota_log import quota_poll_running, tracker_running
    assert tracker_running(store) and not quota_poll_running(store)
    store.close()


def test_run_headless_slows_syncing_when_sessions_go_quiet(tmp_path):
    import threading
    from types import SimpleNamespace
    from t3_telemetry import cli
    from t3_telemetry.store import TelemetryStore

    waits: list[float] = []
    clock = [0.0]
    reads = iter([1, 0, 0])

    class Collector:
        def sync(self, _snapshot):
            return SimpleNamespace(files_read=next(reads), steps_written=0)

    class Stop(threading.Event):
        def wait(self, timeout=None):
            if timeout is None or timeout >= 3600:
                return super().wait(timeout)
            waits.append(timeout)
            clock[0] += 200  # New data at t=0 is older than two minutes by the next sync.
            if len(waits) == 3:
                self.set()
            return self.is_set()

    store = TelemetryStore(tmp_path / "store.db")
    assert cli.run_headless(store, Collector(), None, tmp_path, out=lambda _l: None, stop=Stop(),
                            sync_seconds=5, idle_sync_seconds=30, _clock=lambda: clock[0]) == 0
    assert waits == [5, 30, 30]
    store.close()
