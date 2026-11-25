"""Tests for activity detail screens and card layouts (Task 1)."""

from rich.text import Text
from t3_telemetry.activity import ActivityEntry, build_activity_entries
from t3_telemetry.models import (
    ModelStep,
    RecordedText,
    SubagentLaunch,
    ThreadTelemetryNode,
    ToolCallDetail,
    TurnItem,
)
from t3_telemetry.ui import ActionsView, build_activity_detail_lines


def _make_node(
    step_index: int = 1,
    timeline: list[TurnItem] | None = None,
    tool_calls: list[str] | None = None,
    tool_details: list[ToolCallDetail] | None = None,
    prompt: str | None = None,
    model: str = "claude-3-7-sonnet",
    thinking_level: str | None = "high",
) -> tuple[ActivityEntry, ThreadTelemetryNode]:
    context_texts = [RecordedText(role="user", text=prompt)] if prompt else []
    step = ModelStep(
        step_index=step_index,
        activity_kind="provider_turn",
        provider_turn_id=f"pt-{step_index}",
        model=model,
        provider="claude",
        timeline=timeline,
        tool_calls=tool_calls or [],
        tool_details=tool_details or [],
        context_texts=context_texts,
        input_tokens=100,
        cache_read_tokens=500,
        cache_creation_tokens=50,
        output_tokens=200,
        status="completed",
    )
    node = ThreadTelemetryNode(
        thread_id="th-test",
        title="Test Session",
        driver="claude",
        provider_instance_id="p1",
        model=model,
        thinking_level=thinking_level,
        status="completed",
        steps=[step],
    )
    entry = build_activity_entries(node)[0]
    return entry, node


def test_activity_detail_geometry_width_80_stacked():
    """At width 80 (<110), lines are exactly width 80 and boxes stack vertically."""
    items = [
        TurnItem(kind="run", text="npm test", duration_seconds=1.2),
    ]
    entry, node = _make_node(timeline=items, prompt="Refactor the component")
    lines = build_activity_detail_lines(entry, node, width=80)

    # Every returned line has cell_len == 80
    assert len(lines) > 0
    assert all(line.cell_len == 80 for line in lines), "Every line must be exactly width 80"

    # Line 0 is step title above boxes
    assert ("Model step #1" in lines[0].plain or "Provider turn #1" in lines[0].plain)
    assert "COMPLETED" in lines[0].plain

    text = "\n".join(line.plain for line in lines)

    # Sections are stacked in order, not side by side
    rr_idx = text.index("Resource & Reasoning")
    tokens_idx = text.index("Tokens")
    story_idx = text.index("Execution Story")
    details_idx = text.index("Details")
    assert 0 < rr_idx < tokens_idx < story_idx < details_idx

    # No line contains both RR and Tokens titles
    assert not any("Resource & Reasoning" in line.plain and "Tokens" in line.plain for line in lines)


def test_activity_detail_geometry_width_120_side_by_side():
    """At width 120 (>=110), lines are exactly width 120, and RR & Tokens boxes sit side by side."""
    items = [
        TurnItem(kind="run", text="npm test", duration_seconds=1.2),
    ]
    entry, node = _make_node(timeline=items, prompt="Refactor the component")
    lines = build_activity_detail_lines(entry, node, width=120)

    # Every returned line has cell_len == 120
    assert len(lines) > 0
    assert all(line.cell_len == 120 for line in lines), "Every line must be exactly width 120"

    # Line 0 is step title above boxes
    assert ("Model step #1" in lines[0].plain or "Provider turn #1" in lines[0].plain)

    # Side-by-side: top border line contains both Resource & Reasoning and Tokens
    side_by_side_header = next(
        line for line in lines if "Resource & Reasoning" in line.plain and "Tokens" in line.plain
    )
    assert side_by_side_header.cell_len == 120

    # Split 45/55 with gap 1: avail = 119, w_rr = 54, w_tokens = 65
    # Execution Story and Details follow below at full width
    story_line = next(line for line in lines if "Execution Story" in line.plain)
    assert "Tokens" not in story_line.plain
    assert story_line.cell_len == 120


def test_activity_detail_breakpoint_110():
    """Breakpoint at width 110: stacked at 109, side-by-side at 110."""
    entry, node = _make_node(prompt="Check breakpoint")

    # Width 109: stacked
    lines_109 = build_activity_detail_lines(entry, node, width=109)
    assert all(line.cell_len == 109 for line in lines_109)
    assert not any("Resource & Reasoning" in line.plain and "Tokens" in line.plain for line in lines_109)

    # Width 110: side by side
    lines_110 = build_activity_detail_lines(entry, node, width=110)
    assert all(line.cell_len == 110 for line in lines_110)
    assert any("Resource & Reasoning" in line.plain and "Tokens" in line.plain for line in lines_110)


def test_activity_detail_actions_view_item_line_offsets():
    """ActionsView item_line_offsets and selected_line point at action labels including borders."""
    items = [
        TurnItem(kind="run", text="pytest tests/unit", duration_seconds=1.5),
        TurnItem(kind="edit", text="src/app.py", duration_seconds=0.8),
        TurnItem(kind="search", text="find usages", duration_seconds=0.3),
    ]
    entry, node = _make_node(timeline=items, prompt="Run tests and edit")
    actions = ActionsView(selected=1, rows=10, focused=True)
    lines = build_activity_detail_lines(entry, node, width=80, actions_view=actions)

    assert len(actions.item_line_offsets) == 3
    for i, offset in enumerate(actions.item_line_offsets):
        assert 0 <= offset < len(lines)
        line_plain = lines[offset].plain
        # Line must contain the tool label/text
        assert items[i].text in line_plain, f"Line {offset} ({line_plain!r}) should contain {items[i].text!r}"

    # Selected line points at the 2nd action (selected=1)
    assert actions.selected_line == actions.item_line_offsets[1]
    assert "src/app.py" in lines[actions.selected_line].plain


def test_activity_detail_400_char_prompt_wraps_inside_box():
    """A 400-char prompt wraps manually to inner width, one Text per screen row, inside box borders."""
    prompt = "This is a four-hundred character long prompt sentence that has no newlines and must wrap cleanly inside the execution story box border without overflowing or breaking layout " * 3
    assert len(prompt) >= 400

    entry, node = _make_node(prompt=prompt)
    lines = build_activity_detail_lines(entry, node, width=80, prompt_expanded=True)

    # All lines have exact width
    assert all(line.cell_len == 80 for line in lines)

    # Prompt lines are inside Execution Story box
    prompt_lines = [
        line for line in lines
        if any(frag in line.plain for frag in ["four-hundred", "wrap cleanly", "breaking layout", "sentence that has"])
    ]
    assert len(prompt_lines) >= 5, "400-char prompt should wrap into at least 5 lines at width 80"

    # Each wrapped prompt line is enclosed in box borders
    for line in prompt_lines:
        assert line.plain.startswith("│ ")
        assert line.plain.endswith(" │")
        assert line.cell_len == 80


def test_activity_detail_launch_activity_support():
    """Launch activity entries return exact width lines and preserve content."""
    launch = SubagentLaunch(
        launch_id="launch-1",
        title="run background task",
        origin="native",
        status="running",
        child_thread_id="th-child-12345678",
    )
    entry = ActivityEntry(
        entry_id="launch-1",
        title="Subagent launch",
        kind="launch",
        status="running",
        total_tokens=None,
        duration_seconds=0.0,
        accounting_scope="thread",
        launch=launch,
    )
    node = ThreadTelemetryNode(
        thread_id="th-parent",
        title="Parent Thread",
        driver="claude",
        provider_instance_id="p1",
        model="claude",
        status="running",
    )
    lines = build_activity_detail_lines(entry, node, width=80)

    assert len(lines) > 0
    assert all(line.cell_len == 80 for line in lines)
    text = "\n".join(line.plain for line in lines)
    assert "Subagent launch" in text
    assert "run background task" in text
    assert "th-child-12345678" in text


def test_activity_detail_long_action_payload_wrap_and_offsets():
    """Focused regression: long action payload wraps inside box and subsequent offsets account for multiline first action."""
    long_cmd = (
        "pytest tests/unit/test_long_runner.py "
        "--maxfail=1 --disable-warnings --capture=no --durations=20 "
        "--override-ini=junit_family=xunit2 --log-cli-level=DEBUG"
    )
    items = [
        TurnItem(kind="run", text=long_cmd, duration_seconds=3.2),
        TurnItem(kind="edit", text="src/app/core/engine.py", duration_seconds=0.7),
        TurnItem(kind="search", text="find references in workspace", duration_seconds=0.1),
    ]
    entry, node = _make_node(timeline=items, prompt="Fix the test run")

    # 1. Selected = 1 (second action). First action should wrap into multiple lines.
    actions = ActionsView(selected=1, rows=10, focused=True)
    lines = build_activity_detail_lines(entry, node, width=80, actions_view=actions)

    # All lines exact width 80
    assert all(line.cell_len == 80 for line in lines), "Every line must be exactly width 80"

    # Action 0 must span more than 1 line
    offset_0 = actions.item_line_offsets[0]
    offset_1 = actions.item_line_offsets[1]
    offset_2 = actions.item_line_offsets[2]
    first_action_line_count = offset_1 - offset_0
    assert first_action_line_count >= 2, f"Expected long command to wrap to >= 2 lines, got {first_action_line_count}"

    # Verify all parts of long command are preserved across Action 0's lines
    action_0_text = " ".join(lines[i].plain for i in range(offset_0, offset_1))
    assert "test_long_runner.py" in action_0_text
    assert "--log-cli-level=DEBUG" in action_0_text
    assert "3.2s" in lines[offset_0].plain

    # Verify offset_1 points at the second action
    assert "src/app/core/engine.py" in lines[offset_1].plain
    assert actions.selected_line == offset_1
    assert actions.selected_height == 1

    # Verify offset_2 points at the third action
    assert "find references" in lines[offset_2].plain

    # 2. Selected = 0 (multiline first action selected and focused)
    actions_sel0 = ActionsView(selected=0, rows=10, focused=True)
    lines_sel0 = build_activity_detail_lines(entry, node, width=80, actions_view=actions_sel0)
    assert actions_sel0.selected_line == actions_sel0.item_line_offsets[0]
    assert actions_sel0.selected_height == first_action_line_count


def test_activity_detail_long_tool_call_payload_and_unicode_wrap():
    """Verify model_step long tool call target and Unicode display cells wrap cleanly inside borders."""
    long_payload = "https://api.example.com/v1/telemetry/query?filter=status%3Dcompleted&sort=desc&limit=1000&apiKey=secret_key_12345"
    details = [
        ToolCallDetail(name="search", fields={"query": long_payload}),
        ToolCallDetail(name="read", fields={"path": "日本語/ドキュメント/仕様書_詳細設計.md"}),
    ]
    entry, node = _make_node(
        timeline=None,
        tool_calls=["search", "read"],
        tool_details=details,
        prompt="Inspect endpoints and docs",
    )
    # Ensure activity_kind is model_step
    entry.detail.activity_kind = "model_step"

    actions = ActionsView(selected=1, rows=10, focused=True)
    lines = build_activity_detail_lines(entry, node, width=80, actions_view=actions)

    assert all(line.cell_len == 80 for line in lines)
    offset_0 = actions.item_line_offsets[0]
    offset_1 = actions.item_line_offsets[1]
    assert offset_1 > offset_0 + 1, "Long URL should wrap to multiple lines"

    # All fragments of URL preserved
    action_0_text = " ".join(lines[i].plain for i in range(offset_0, offset_1))
    assert "https://api.example.com" in action_0_text
    assert "apiKey=secret_key_12345" in action_0_text

    # Second item with CJK Unicode fits inside width 80
    assert "仕様書_詳細設計.md" in lines[offset_1].plain
    assert lines[offset_1].cell_len == 80


def test_activity_detail_body_geometry():
    """_activity_detail_body returns exact inner_height rows of inner_width cells at 24/40 and 80/120."""
    from t3_telemetry.detail_screens import _activity_detail_body
    from t3_telemetry.tui import ScreenState

    items = [
        TurnItem(kind="run", text="pytest tests/unit", duration_seconds=1.5),
        TurnItem(kind="edit", text="src/app.py", duration_seconds=0.8),
    ]
    entry, node = _make_node(timeline=items, prompt="Fix the test run")

    for height in (24, 40):
        for width in (80, 120):
            screen = ScreenState(node_id=node.thread_id)
            body = _activity_detail_body(node, screen, entry, inner_height=height, inner_width=width)

            assert len(body) == height, f"Expected {height} rows, got {len(body)}"
            assert all(isinstance(line, Text) for line in body)
            assert all(line.cell_len == width for line in body), f"All rows must have cell_len == {width}"

            # Box top and bottom borders
            assert "Activity detail" in body[0].plain
            assert "lines " in body[0].plain
            assert body[0].plain.startswith("╭─")
            assert body[-1].plain.startswith("╰")


def test_action_detail_body_geometry():
    """_action_detail_body returns exact inner_height rows of inner_width cells at 24/40 and 80/120."""
    from t3_telemetry.detail_screens import _action_detail_body
    from t3_telemetry.tui import ScreenState

    lines = [Text(f"Action line {i}") for i in range(50)]

    for height in (24, 40):
        for width in (80, 120):
            screen = ScreenState(node_id="th-1", detail_item=2, detail_item_count=5)
            node = ThreadTelemetryNode(thread_id="th-1", title="T", driver="claude", provider_instance_id="p1", model="m")
            body = _action_detail_body(node, screen, lines, inner_height=height, inner_width=width)

            assert len(body) == height, f"Expected {height} rows, got {len(body)}"
            assert all(isinstance(line, Text) for line in body)
            assert all(line.cell_len == width for line in body), f"All rows must have cell_len == {width}"

            # Box title contains exact i of n format and note contains line range
            assert "Action detail · 3 of 5" in body[0].plain
            assert "lines " in body[0].plain
            assert body[0].plain.startswith("╭─")
            assert body[-1].plain.startswith("╰")


def test_activity_detail_scroll_clamping_and_item_follows_scroll():
    """Scroll clamping and detail_item follows scroll to view center, preserving selection across prompt expansion."""
    from t3_telemetry.detail_screens import _activity_detail_body
    from t3_telemetry.tui import ScreenState

    items = [
        TurnItem(kind="run", text=f"step {i}", duration_seconds=1.0)
        for i in range(6)
    ]
    entry, node = _make_node(timeline=items, prompt="Multi-line\nprompt\nfor\nscrolling")
    screen = ScreenState(node_id=node.thread_id)

    # 1. Clamp scroll past max
    screen.detail_scroll = 9999
    _activity_detail_body(node, screen, entry, inner_height=24, inner_width=80)
    assert screen.detail_scroll == screen.max_detail_scroll
    assert screen.detail_scroll > 0

    # 2. Clamp negative scroll
    screen.detail_scroll = -10
    _activity_detail_body(node, screen, entry, inner_height=24, inner_width=80)
    assert screen.detail_scroll == 0
    assert screen.detail_item == 0

    # 3. detail_item follows scroll: stepping through scroll covers all items to the last
    seen_items = set()
    for s in range(screen.max_detail_scroll + 1):
        screen.detail_scroll = s
        _activity_detail_body(node, screen, entry, inner_height=24, inner_width=80)
        seen_items.add(screen.detail_item)
    assert seen_items == {0, 1, 2, 3, 4, 5}
    assert screen.detail_item == 5  # at max scroll, the last item is selected

    # 4. Selection across prompt expansion
    # Select item 3
    screen.detail_item = 3
    screen.detail_scroll = screen.action_positions[3] - 10
    _activity_detail_body(node, screen, entry, inner_height=24, inner_width=80)
    saved_item = screen.detail_item

    # Expand prompt: max_detail_scroll grows, item selection preserved or clamped cleanly
    screen.detail_prompt_expanded = True
    prev_max = screen.max_detail_scroll
    _activity_detail_body(node, screen, entry, inner_height=24, inner_width=80)
    assert screen.max_detail_scroll >= prev_max
    assert 0 <= screen.detail_item < len(items)

    # Collapse prompt: detail_scroll clamped if needed
    screen.detail_prompt_expanded = False
    screen.detail_scroll = screen.max_detail_scroll + 20  # simulate overscroll
    _activity_detail_body(node, screen, entry, inner_height=24, inner_width=80)
    assert screen.detail_scroll == screen.max_detail_scroll


def test_activity_detail_four_categories_and_active_measure():
    from t3_telemetry.detail_screens import _activity_detail_body
    from t3_telemetry.tui import ScreenState

    entry, node = _make_node(prompt="Check detail")
    for measure in ("tokens", "usd"):
        lines = build_activity_detail_lines(entry, node, width=110, measure=measure)
        text = "\n".join(l.plain for l in lines)
        for label in ("Cache hit", "Cache write", "Uncached", "Output", "Total"):
            assert label in text
        assert "Response" not in text
        assert "Thinking" not in text
        # Total leads, as in every usage view; then the kinds in bar order.
        assert text.index("Total") < text.index("Cache hit") < text.index("Cache write") < text.index("Uncached") < text.index("Output")
        screen = ScreenState(node_id=node.thread_id)
        body = _activity_detail_body(node, screen, entry, inner_height=30, inner_width=106, unit=measure)
        assert len(body) == 30


def test_action_detail_note_line_range():
    """Action detail note reflects exact top–bottom lines of total, updating with scroll."""
    from t3_telemetry.detail_screens import _action_detail_body
    from t3_telemetry.tui import ScreenState

    node = ThreadTelemetryNode(thread_id="th-1", title="T", driver="claude", provider_instance_id="p1", model="m")
    lines = [Text(f"Line content {i}") for i in range(40)]

    # 1. At scroll 0 with inner_height 24 (view_height = 22)
    screen = ScreenState(node_id="th-1", detail_item=0, detail_item_count=1)
    body = _action_detail_body(node, screen, lines, inner_height=24, inner_width=80)
    assert "lines 1–22 of 40" in body[0].plain
    assert screen.max_action_scroll == 40 - 22  # 18

    # 2. At scroll 5
    screen.action_scroll = 5
    body = _action_detail_body(node, screen, lines, inner_height=24, inner_width=80)
    assert "lines 6–27 of 40" in body[0].plain

    # 3. Overscroll clamps to max_action_scroll (18)
    screen.action_scroll = 100
    body = _action_detail_body(node, screen, lines, inner_height=24, inner_width=80)
    assert screen.action_scroll == 18
    assert "lines 19–40 of 40" in body[0].plain
