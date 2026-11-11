"""Tests for activity detail rendering, unified scrolling, and action payloads."""

from __future__ import annotations

import io
from rich.console import Console

from t3_telemetry.cli import _browser_frame
from t3_telemetry.models import ModelStep, RecordedText, ThreadTelemetryNode, TurnItem
from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter


def _render_lines(node: ThreadTelemetryNode, nav: NavigationState, height: int, width: int, max_steps: int = 50) -> list[str]:
    buf = io.StringIO()
    layout = _browser_frame([node], node=node, nav=nav, height=height, width=width, max_steps=max_steps)
    Console(file=buf, width=width, height=height, color_system=None).print(layout)
    lines = buf.getvalue().splitlines()
    assert len(lines) == height
    return lines


def test_activity_detail_unified_scroll_and_enter_payload() -> None:
    # 1. Setup a step with prompt and several tool actions in its timeline
    items = [
        TurnItem(kind="run", text="uv run pytest -q", started_at="2026-11-11T10:00:00Z", duration_seconds=1.2),
        TurnItem(kind="edit", text="src/tui.py", started_at="2026-11-11T10:00:02Z", duration_seconds=0.5),
        TurnItem(kind="read", text="README.md", started_at="2026-11-11T10:00:03Z", duration_seconds=0.2),
        TurnItem(kind="run", text="git status", started_at="2026-11-11T10:00:04Z", duration_seconds=0.1),
    ]
    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-1",
        timeline=items,
        context_texts=[RecordedText(role="user", text="Fix tests and scroll smoothly\nLine 2 of prompt\nLine 3 of prompt\nLine 4 of prompt")],
    )
    node = ThreadTelemetryNode(
        thread_id="th-main",
        title="Test Session",
        driver="claude",
        provider_instance_id="p1",
        model="claude-3-5-sonnet",
        status="idle",
        steps=[step],
    )

    nav = NavigationState()
    nav.reconcile([node.thread_id])
    nav.enter()
    nav.current_screen.focus = "activity"

    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
    _render_lines(node, nav, 24, 80)

    # 2. Open activity detail
    browser.handle_key("ENTER")
    lines = _render_lines(node, nav, 24, 80)
    screen = nav.current_screen
    assert screen.detail_activity_id is not None
    assert screen.detail_scroll == 0
    assert screen.detail_item == 0
    assert screen.detail_item_count == 4
    assert not screen.action_open

    # Verify footer displays unified scrolling hints and Tab prompt hint
    assert "W/S scroll  E/Enter payload  Tab prompt" in lines[-1]

    # 3. Unified vertical scrolling: Up/Down (W/S) scrolls detail_scroll directly
    initial_scroll = screen.detail_scroll
    browser.handle_key("s")
    assert screen.detail_scroll == initial_scroll + 1
    browser.handle_key("w")
    assert screen.detail_scroll == initial_scroll

    # 4. Deriving selected action from physical rendered action positions:
    # Rich measure converts item line offsets into physical line positions stored in ScreenState.
    assert len(screen.action_positions) == 4
    assert screen.action_positions[0] >= 15  # timeline appears after tokens and card
    assert screen.action_positions == sorted(screen.action_positions)

    # When scrolling through the page, the action nearest the viewport center is selected.
    # Every timeline item can be selected, including first (0) and last (3).
    seen_items: set[int] = {screen.detail_item}
    for _ in range(screen.max_detail_scroll):
        browser.handle_key("s")
        seen_items.add(screen.detail_item)
    assert seen_items == {0, 1, 2, 3}
    # At max scroll, the last item is selected
    assert screen.detail_item == 3

    # Scroll back up to item 2 (README.md)
    while screen.detail_item > 2:
        browser.handle_key("w")
    assert screen.detail_item == 2

    # 5. Enter opens tool payload
    browser.handle_key("ENTER")
    assert screen.action_open
    payload_lines = _render_lines(node, nav, 24, 80)
    payload_text = "\n".join(payload_lines)
    assert "Action detail · 3 of 4" in payload_text
    assert "README.md" in payload_text
    assert "W/S scroll  Esc back" in payload_lines[-1]

    # Moving inside payload scrolls action payload, preserving detail item selection
    saved_scroll = screen.detail_scroll
    browser.handle_key("s")
    assert screen.detail_item == 2
    assert screen.detail_scroll == saved_scroll

    # 6. Esc preserves position
    browser.handle_key("ESC")
    assert not screen.action_open
    assert screen.detail_activity_id is not None
    assert screen.detail_item == 2
    assert screen.detail_scroll == saved_scroll

    # 7. Tab toggles prompt expansion and recomputes max_detail_scroll
    assert screen.detail_prompt_expanded is False
    prev_max = screen.max_detail_scroll
    browser.handle_key("TAB")
    assert screen.detail_prompt_expanded is True
    _render_lines(node, nav, 24, 80)
    # Recomputed after prompt changes
    assert screen.max_detail_scroll >= prev_max
    browser.handle_key("TAB")
    assert screen.detail_prompt_expanded is False
    _render_lines(node, nav, 24, 80)
    assert screen.max_detail_scroll == prev_max

    # 8. Esc from activity detail returns to activity list
    browser.handle_key("ESC")
    assert screen.detail_activity_id is None
    assert screen.focus == "activity"


def test_activity_detail_narrow_and_wide_widths_and_prompt_clamp() -> None:
    """Test actual displayed timeline/payload selection at narrow and wide widths with prompt clamping."""
    items = [
        TurnItem(kind="run", text="uv run pytest -q", started_at="2026-11-11T10:00:00Z", duration_seconds=1.2),
        TurnItem(kind="edit", text="src/tui.py", started_at="2026-11-11T10:00:02Z", duration_seconds=0.5),
        TurnItem(kind="read", text="README.md", started_at="2026-11-11T10:00:03Z", duration_seconds=0.2),
        TurnItem(kind="run", text="git status", started_at="2026-11-11T10:00:04Z", duration_seconds=0.1),
    ]
    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-1",
        timeline=items,
        context_texts=[RecordedText(role="user", text="Prompt line\n" * 25)],
    )
    node = ThreadTelemetryNode(
        thread_id="th-narrow-wide",
        title="Test Session",
        driver="claude",
        provider_instance_id="p1",
        model="claude-3-5-sonnet",
        status="idle",
        steps=[step],
    )

    nav = NavigationState()
    nav.reconcile([node.thread_id])
    nav.enter()
    nav.current_screen.focus = "activity"

    browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)

    # 1. Narrow width (32): rows wrap, physical positions differ from wide
    _render_lines(node, nav, 24, 32)
    browser.handle_key("ENTER")
    narrow_lines = _render_lines(node, nav, 24, 32)
    screen = nav.current_screen
    assert screen.detail_activity_id is not None
    narrow_positions = list(screen.action_positions)
    assert len(narrow_positions) == 4
    # All items are selectable at narrow width
    seen_narrow = set()
    for _ in range(screen.max_detail_scroll + 1):
        seen_narrow.add(screen.detail_item)
        browser.handle_key("s")
    assert seen_narrow == {0, 1, 2, 3}

    # 2. Wide width (80): recomputed after width change
    wide_lines = _render_lines(node, nav, 24, 80)
    wide_positions = list(screen.action_positions)
    assert len(wide_positions) == 4
    assert wide_positions != narrow_positions or screen.max_detail_scroll != 0

    # 3. Prompt expansion and clamping scroll before selection
    # Expand prompt to increase scroll range
    browser.handle_key("TAB")
    _render_lines(node, nav, 24, 80)
    exp_max = screen.max_detail_scroll
    # Scroll to the bottom of expanded prompt
    for _ in range(exp_max):
        browser.handle_key("s")
    assert screen.detail_scroll == exp_max

    # Collapse prompt: scroll must be clamped to the smaller max_detail_scroll
    browser.handle_key("TAB")
    _render_lines(node, nav, 24, 80)
    col_max = screen.max_detail_scroll
    assert col_max < exp_max
    assert screen.detail_scroll == col_max
    assert screen.detail_item in {0, 1, 2, 3}
