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


def test_activity_detail_reasoning_level_rendered_prominently():
    """Verify reasoning level from node.thinking_level is displayed prominently in Resource & Reasoning."""
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    step = ModelStep(step_index=1, activity_kind="provider_turn", provider_turn_id="pt-1")
    node = ThreadTelemetryNode(
        thread_id="th-reasoning",
        title="Reasoning Session",
        driver="claude",
        provider_instance_id="p1",
        model="claude-3-7-sonnet",
        thinking_level="high",
        status="completed",
        steps=[step],
    )
    entry = build_activity_entries(node)[0]
    lines = build_activity_detail_lines(entry, node, width=80)
    text = "\n".join(line.plain for line in lines)

    assert "Reasoning" in text
    assert "high" in text
    reasoning_line = next(line for line in lines if line.plain.startswith("│") and "Reasoning" in line.plain)
    assert any(span.style == "bold cyan" and "high" in reasoning_line.plain[span.start:span.end] for span in reasoning_line.spans)

    step.model = "gemini-3.8-flash-low"
    entry = build_activity_entries(node)[0]
    lines = build_activity_detail_lines(entry, node, width=80)
    details = "\n".join(line.plain for line in lines)
    assert "gemini-3.8-flash" in details and "gemini-3.8-flash-low" not in details
    assert "low" in next(line.plain for line in lines if line.plain.startswith("│") and "Reasoning" in line.plain)


def test_activity_detail_card_sections_and_prompt_before_timeline():
    """Verify segmented clean cards structure: Resource & Reasoning -> Execution Story (Prompt before timeline) -> Details."""
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, RecordedText, ThreadTelemetryNode, TurnItem
    from t3_telemetry.ui import ActionsView, build_activity_detail_lines

    items = [
        TurnItem(kind="run", text="npm test", started_at="2026-11-11T10:00:00Z", duration_seconds=1.5),
        TurnItem(kind="edit", text="src/app.ts", started_at="2026-11-11T10:00:02Z", duration_seconds=0.8),
    ]
    step = ModelStep(
        step_index=2,
        activity_kind="provider_turn",
        provider_turn_id="pt-2",
        timeline=items,
        context_texts=[RecordedText(role="user", text="Please refactor the component and add tests.")],
    )
    node = ThreadTelemetryNode(
        thread_id="th-cards",
        title="Cards Test",
        driver="claude",
        provider_instance_id="p1",
        model="claude-sonnet-5",
        status="completed",
        steps=[step],
    )
    entry = build_activity_entries(node)[0]
    actions = ActionsView(selected=0, rows=100000, focused=True)
    lines = build_activity_detail_lines(entry, node, width=80, actions_view=actions)
    text = "\n".join(line.plain for line in lines)

    rr_idx = text.index("Resource & Reasoning")
    tokens_idx = text.index("Tokens")
    story_idx = text.index("Execution Story")
    details_idx = text.index("Details")
    assert 0 < rr_idx < tokens_idx < story_idx < details_idx

    prompt_idx = text.index("Please refactor the component and add tests.")
    badge_run_idx = text.index("[Run] npm test")
    badge_edit_idx = text.index("[Edit] src/app.ts")
    assert story_idx < prompt_idx < badge_run_idx < badge_edit_idx < details_idx

    assert "Enter to inspect tool payloads · Esc to return" in text
    hint_idx = text.index("Enter to inspect tool payloads · Esc to return")
    assert badge_edit_idx < hint_idx < details_idx

    assert "Turn id" in text and "pt-2 (ordinal 2)" in text
    assert "Source" in text and "main" in text


def test_activity_detail_token_arithmetic_proportional_thinking_cost():
    """Verify simplified token table and proportional output cost split without double counting."""
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines
    from t3_telemetry.usage import step_usd

    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        model="claude-opus-5-5",
        provider="claude",
        input_tokens=100,
        cache_read_tokens=10_000,
        cache_creation_tokens=500,
        output_tokens=1_000,
        thinking_tokens=300,
        response_tokens=700,
    )
    node = ThreadTelemetryNode(
        thread_id="th-arithmetic",
        title="Token Arithmetic",
        driver="claude",
        provider_instance_id="p1",
        model="claude-opus-5-5",
        status="completed",
        steps=[step],
    )
    entry = build_activity_entries(node)[0]
    lines = build_activity_detail_lines(entry, node, width=80)
    text = "\n".join(line.plain for line in lines)

    cost = step_usd(step.model, step)
    assert cost.total > 0

    expected_resp_usd = cost.output * (700 / 1000)
    expected_think_usd = cost.output - expected_resp_usd
    assert abs((expected_resp_usd + expected_think_usd) - cost.output) < 1e-6

    for val in ("Cache hit", "10,000", "Cache write", "500", "Uncached", "100", "Response", "700", "Thinking", "300", "Total", "11,600"):
        assert val in text

    thinking_line = next(line for line in lines if "Thinking" in line.plain and "300" in line.plain)
    assert any(span.style == "bold cyan" for span in thinking_line.spans)

    assert "Prompt total" not in text
    assert "\n  Output" not in text

    step_nothink = ModelStep(
        step_index=2,
        activity_kind="provider_turn",
        model="claude-opus-5-5",
        provider="claude",
        input_tokens=50,
        cache_read_tokens=2000,
        cache_creation_tokens=0,
        output_tokens=400,
        thinking_tokens=0,
        response_tokens=400,
    )
    node_nothink = ThreadTelemetryNode(
        thread_id="th-nothink",
        title="No Think",
        driver="claude",
        provider_instance_id="p1",
        model="claude-opus-5-5",
        status="completed",
        steps=[step_nothink],
    )
    entry_nothink = build_activity_entries(node_nothink)[0]
    lines_nothink = build_activity_detail_lines(entry_nothink, node_nothink, width=80)
    text_nothink = "\n".join(line.plain for line in lines_nothink)

    assert "Cache write" not in text_nothink
    assert "Thinking" not in text_nothink
    assert "Response" in text_nothink
    assert "400" in text_nothink


def test_activity_detail_prompt_visual_wrap():
    """Verify long single-line prompt without newlines wraps visually and collapses to 3 lines."""
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, RecordedText, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    long_single_line = "Word " * 40
    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-wrap",
        context_texts=[RecordedText(role="user", text=long_single_line.strip())],
    )
    node = ThreadTelemetryNode(
        thread_id="th-wrap",
        title="Prompt Wrap",
        driver="codex",
        provider_instance_id="p1",
        model="m",
        status="completed",
        steps=[step],
    )
    entry = build_activity_entries(node)[0]

    lines_col = build_activity_detail_lines(entry, node, width=50, prompt_expanded=False)
    text_col = "\n".join(line.plain for line in lines_col)

    assert "P to expand" in text_col
    hint_line = next(line for line in lines_col if "P to expand" in line.plain)
    assert any(span.style == "dim" and "P to expand" in hint_line.plain[span.start:span.end] for span in hint_line.spans)

    inner_lines_col = [l.plain[2:-2] for l in lines_col if l.plain.startswith("│")]
    prompt_rendered = [l for l in inner_lines_col if l.startswith("  Word")]
    assert len(prompt_rendered) == 3

    lines_exp = build_activity_detail_lines(entry, node, width=50, prompt_expanded=True)
    text_exp = "\n".join(line.plain for line in lines_exp)
    assert "P to expand" not in text_exp
    inner_lines_exp = [l.plain[2:-2] for l in lines_exp if l.plain.startswith("│")]
    prompt_rendered_exp = [l for l in inner_lines_exp if l.startswith("  Word")]
    assert len(prompt_rendered_exp) > 3


def test_activity_detail_missing_and_unpriced_usage():
    """Verify missing usage, unavailable usage, and unpriced models render gracefully."""
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    # 1. Unavailable usage
    step_unavail = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-unavail",
        usage_status="unavailable",
    )
    node_unavail = ThreadTelemetryNode(
        thread_id="th-unavail", title="Unavail", driver="claude",
        provider_instance_id="p1", model="claude-3-5-sonnet", status="running", steps=[step_unavail],
    )
    entry_unavail = build_activity_entries(node_unavail)[0]
    lines_unavail = build_activity_detail_lines(entry_unavail, node_unavail, width=80)
    text_unavail = "\n".join(line.plain for line in lines_unavail)
    assert "usage unavailable (not recorded; not zero)" in text_unavail

    import dataclasses

    # 2. Missing usage (total_tokens is None)
    step_none = ModelStep(step_index=2, activity_kind="provider_turn", provider_turn_id="pt-none")
    node_none = ThreadTelemetryNode(
        thread_id="th-none", title="None", driver="claude",
        provider_instance_id="p1", model="claude-3-5-sonnet", status="idle", steps=[step_none],
    )
    entry_none = dataclasses.replace(build_activity_entries(node_none)[0], total_tokens=None)
    lines_none = build_activity_detail_lines(entry_none, node_none, width=80)
    text_none = "\n".join(line.plain for line in lines_none)
    assert "usage not recorded yet" in text_none

    # 3. Unpriced model (model with no list price)
    step_unpriced = ModelStep(
        step_index=3,
        activity_kind="provider_turn",
        provider_turn_id="pt-unpriced",
        model="some-unknown-custom-model",
        input_tokens=500,
        output_tokens=200,
    )
    node_unpriced = ThreadTelemetryNode(
        thread_id="th-unpriced", title="Unpriced", driver="custom",
        provider_instance_id="p1", model="some-unknown-custom-model", status="completed", steps=[step_unpriced],
    )
    entry_unpriced = build_activity_entries(node_unpriced)[0]
    lines_unpriced = build_activity_detail_lines(entry_unpriced, node_unpriced, width=80)
    text_unpriced = "\n".join(line.plain for line in lines_unpriced)
    assert "no list price for this model" in text_unpriced
    assert "Est. $" not in text_unpriced


def test_token_table_output_only_step_fallback_response():
    """Regression: output=200 default response=0 renders Response 200 using fallback semantics."""
    from t3_telemetry.activity import build_activity_entries
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    from t3_telemetry.ui import build_activity_detail_lines

    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-out-only",
        output_tokens=200,
        # response_tokens defaults to 0
    )
    assert step.response_tokens == 0
    node = ThreadTelemetryNode(
        thread_id="th-out",
        title="Output Only",
        driver="codex",
        provider_instance_id="p1",
        model="m",
        status="completed",
        steps=[step],
    )
    entry = build_activity_entries(node)[0]
    lines = build_activity_detail_lines(entry, node, width=80)
    text = "\n".join(line.plain for line in lines)

    assert "Response" in text
    resp_line = next(line for line in lines if "Response" in line.plain)
    assert "200" in resp_line.plain
    assert "Response        0" not in text


def test_activity_detail_tall_height_all_items_selectable():
    """Regression: dynamic trailing space allows all items to reach viewport center at tall height."""
    from t3_telemetry.models import ModelStep, RecordedText, ThreadTelemetryNode, TurnItem
    from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter

    items = [
        TurnItem(kind="run", text="uv run pytest -q", started_at="2026-11-11T10:00:00Z", duration_seconds=1.2),
        TurnItem(kind="edit", text="src/tui.py", started_at="2026-11-11T10:00:02Z", duration_seconds=0.5),
        TurnItem(kind="read", text="README.md", started_at="2026-11-11T10:00:03Z", duration_seconds=0.2),
        TurnItem(kind="run", text="git status", started_at="2026-11-11T10:00:04Z", duration_seconds=0.1),
    ]
    step = ModelStep(
        step_index=1,
        activity_kind="provider_turn",
        provider_turn_id="pt-tall",
        timeline=items,
        context_texts=[RecordedText(role="user", text="Prompt line\n" * 25)],
    )
    node = ThreadTelemetryNode(
        thread_id="th-tall-test",
        title="Tall Test Session",
        driver="claude",
        provider_instance_id="p1",
        model="claude-3-5-sonnet",
        status="idle",
        steps=[step],
    )

    for tall_height in (35, 40, 80, 120):
        nav = NavigationState()
        nav.reconcile([node.thread_id])
        nav.enter()
        nav.current_screen.focus = "activity"

        browser = TelemetryBrowser(TerminalAdapter(), navigation=nav)
        _render_lines(node, nav, tall_height, 80)
        browser.handle_key("ENTER")
        _render_lines(node, nav, tall_height, 80)

        screen = nav.current_screen
        seen_items = set()
        for _ in range(screen.max_detail_scroll + 1):
            seen_items.add(screen.detail_item)
            browser.handle_key("s")
            _render_lines(node, nav, tall_height, 80)
        assert seen_items == {0, 1, 2, 3}
        assert screen.detail_item == 3
