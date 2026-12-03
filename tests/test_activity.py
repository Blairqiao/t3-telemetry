"""Unit tests for activity.py and --once activity table rendering."""

from __future__ import annotations

import io

from rich.console import Console

from t3_telemetry.activity import build_activity_entries, describe_tool, launch_targets
from t3_telemetry.models import ModelStep, SubagentLaunch, ThreadTelemetryNode, ToolCallDetail
from t3_telemetry.ui import build_activity_table, build_dashboard_renderable


def test_build_activity_entries_and_launch_targets() -> None:
    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-1",
        model="claude-opus-5-5",
        provider="claude",
        input_tokens=500,
        cache_read_tokens=2000,
        output_tokens=300,
        started_at="2026-11-11T10:00:00Z",
        completed_at="2026-11-11T10:00:05Z",
        duration_seconds=5.0,
    )
    launch = SubagentLaunch(
        launch_id="launch-1",
        origin="app_owned",
        status="completed",
        title="Worker task",
        child_thread_id="child-1",
        child_present=True,
        launched_at="2026-11-11T10:00:02Z",
        tool_name="delegate_task",
    )
    child = ThreadTelemetryNode(
        thread_id="child-1",
        title="Worker task",
        driver="claude",
        provider_instance_id="claudeAgent",
        model="claude-opus-5-5",
        status="completed",
    )
    node = ThreadTelemetryNode(
        thread_id="th-main",
        title="Main Thread",
        driver="claude",
        provider_instance_id="claudeAgent",
        model="claude-opus-5-5",
        status="completed",
        steps=[step],
        launches=[launch],
        subagents=[child],
    )
    entries = build_activity_entries(node, max_steps=20)
    assert len(entries) == 2
    assert any(e.is_launch and e.child_thread_id == "child-1" for e in entries)
    targets = launch_targets(entries)
    assert any(v == "child-1" for v in targets.values())


def test_describe_tool_formats_primary_field() -> None:
    detail = ToolCallDetail(name="run_command", fields={"command": "pytest -q"})
    assert "pytest -q" in describe_tool(detail)


def test_build_dashboard_renderable_and_activity_table_for_once() -> None:
    step = ModelStep(
        step_index=1,
        activity_kind="model_step",
        model="claude-opus-5-5",
        input_tokens=100,
        output_tokens=50,
    )
    node = ThreadTelemetryNode(
        thread_id="th-once",
        title="Once Snapshot",
        driver="claude",
        provider_instance_id="claudeAgent",
        model="claude-opus-5-5",
        status="idle",
        steps=[step],
    )
    entries = build_activity_entries(node, max_steps=10)
    table = build_activity_table(entries, title="Recent Steps / Turns")
    dashboard = build_dashboard_renderable(node, max_steps=10)
    buf = io.StringIO()
    Console(file=buf, width=100, color_system=None).print(table)
    Console(file=buf, width=100, color_system=None).print(dashboard)
    out = buf.getvalue()
    assert "Once Snapshot" in out
    assert "Recent Steps / Turns" in out
