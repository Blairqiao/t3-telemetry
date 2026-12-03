from datetime import datetime, timezone

from t3_telemetry.models import ModelStep, ThreadTelemetryNode
from t3_telemetry.session_screens import session_frame
from t3_telemetry.tui import NavigationState, ScreenState, TelemetryBrowser, TerminalAdapter


def node(title="Session", subagents=None):
    return ThreadTelemetryNode(
        thread_id=title, title=title, driver="codex", provider_instance_id=None,
        model="model", subagents=subagents or [],
    )


def test_session_frame_header_and_tabs():
    child = node("Child")
    parent = node("Parent", [child])
    nav = NavigationState(stack=[ScreenState("Parent", title="Parent")])
    header, panel = session_frame(parent, nav, 40, 120, now=datetime(2026, 11, 15, tzinfo=timezone.utc))
    # Inset one column so it lines up with the tab bar below.
    assert header.plain.startswith(" t3-top") and header.cell_len == 120
    assert "Parent" in header.plain
    assert panel.title.plain == " 1 ● Overview │ 2 Subagents 1 "
    assert "Activity" not in panel.title.plain
    assert panel.title_align == "left"

    nav.stack[-1].focus = "subagents"
    _, panel_sub = session_frame(parent, nav, 40, 120)
    assert panel_sub.title.plain == " 1 Overview │ 2 ● Subagents 1 "
    assert "Activity" not in panel_sub.title.plain

    # Without subagents: only Overview, never Activity or Subagents
    nav_leaf = NavigationState(stack=[ScreenState("Child", title="Child")])
    _, panel_leaf = session_frame(child, nav_leaf, 40, 120)
    assert "Overview" in panel_leaf.title.plain
    assert "Subagents" not in panel_leaf.title.plain
    assert "Activity" not in panel_leaf.title.plain


def test_session_keys_and_top_level_provider_and_tab_keys():
    screen = ScreenState("parent", child_ids=["child"])
    nav = NavigationState(stack=[screen])
    browser = TelemetryBrowser(TerminalAdapter(), nav)
    browser.handle_key("2")
    assert screen.focus == "subagents" and screen.selected_child_id == "child"
    browser.handle_key("I")
    assert not nav.inspector
    browser.handle_key("i")
    assert nav.inspector
    browser.handle_key("1")
    assert screen.focus == "overview"
    browser.handle_key("TAB")
    assert screen.focus == "subagents"
    browser.handle_key("TAB")
    assert screen.focus == "overview"

    # Without children, 2 and Tab stay on overview
    screen.child_ids.clear()
    browser.handle_key("2")
    assert screen.focus == "overview"
    browser.handle_key("TAB")
    assert screen.focus == "overview"

    # On top-level tabs, 1/2/3 switch tabs and f/F cycle provider
    nav.stack.clear()
    browser.handle_key("2")
    assert nav.tab == "usage"
    browser.handle_key("3")
    assert nav.tab == "quota"
    browser.handle_key("1")
    assert nav.tab == "overview"
    browser.handle_key("f")
    assert nav.home_provider == "claude"
    browser.handle_key("F")
    assert nav.home_provider == "all"
    browser.handle_key("I")
    assert not nav.inspector


def test_overview_geometry_and_graph_growth():
    from t3_telemetry.session_screens import _overview_body

    thread = node()
    thread.status = "running"
    thread.updated_at = "2026-11-19T15:20:00Z"
    thread.thinking_level = "high"
    nav = NavigationState(stack=[ScreenState(thread.thread_id)])
    for width in (56, 75, 76, 106, 116):
        graph_heights = []
        for height in (20, 30, 40, 57):
            lines = _overview_body(thread, nav, nav.stack[-1], [], height, width, width + 4)
            assert len(lines) == height
            assert all(line.cell_len == width for line in lines)
            text = [line.plain for line in lines]
            usage_heading = next(line for line in text if "Usage" in line)
            assert any("Context" in line for line in text)
            assert any("Providers & models" in line for line in text)
            assert any("About" in line for line in text)
            assert ("About" in usage_heading) == (width >= 76)
            # About says how long ago the agent was active, never a raw ISO timestamp.
            assert any("active " in line for line in text)
            assert not any(thread.updated_at in line for line in text)
            graph_start = next(i for i, line in enumerate(text) if "Context" in line and line.startswith("╭"))
            provider_start = next(i for i, line in enumerate(text) if "Providers & models" in line)
            graph_heights.append(provider_start - graph_start)
        assert all(a < b for a, b in zip(graph_heights, graph_heights[1:]))


def test_about_uses_provider_and_reasoning_colors():
    from rich.console import Console

    from t3_telemetry.session_screens import _about_lines
    from t3_telemetry.ui import CHART_AQUA, CHART_ORANGE, PROVIDER_STYLES

    thread = node()
    console = Console()
    for provider, family, reasoning, color in (
        ("antigravity", "Antigravity", "low", CHART_AQUA),
        ("claude", "Claude", "high", CHART_ORANGE),
        ("codex", "Codex", None, None),
    ):
        thread.provider = provider
        thread.driver = provider
        thread.thinking_level = reasoning
        identity, level, *_ = _about_lines(thread, 40)
        expected = console.get_style(PROVIDER_STYLES[family]).color
        assert identity.get_style_at_offset(console, identity.plain.index("model")).color == expected
        assert identity.get_style_at_offset(console, identity.plain.index(family)).color == expected
        assert level.get_style_at_offset(console, 0).dim
        value_style = level.get_style_at_offset(console, level.plain.index(reasoning or "unknown"))
        if color:
            assert value_style.color == console.get_style(color).color and not value_style.dim
        else:
            assert value_style.dim


def test_subagents_tab_geometry_selection_and_inspector():
    from t3_telemetry.session_screens import _subagents_tab_body

    children = [node("First child"), node("Second child")]
    thread = node("Parent", children)
    screen = ScreenState(thread.thread_id, child_ids=[c.thread_id for c in children], selected_child_id=children[0].thread_id)
    nav = NavigationState(stack=[screen])
    for width in (80, 106, 110, 120):
        for inspector in (False, True):
            nav.inspector = inspector
            lines = _subagents_tab_body(thread, nav, screen, 20, width)
            assert len(lines) == 20
            assert all(line.cell_len == width for line in lines)
            text = "\n".join(line.plain for line in lines)
            assert ("Inspector" in text) == inspector
            if inspector:
                assert ("Inspector" in text.splitlines()[0]) == (width >= 110)

    nav.inspector = True
    for child in children:
        screen.selected_child_id = child.thread_id
        lines = _subagents_tab_body(thread, nav, screen, 20, 120)
        assert child.title in "\n".join(line.plain[73:] for line in lines)


def test_subagents_tab_empty_state():
    from t3_telemetry.session_screens import _subagents_tab_body

    thread = node()
    screen = ScreenState(thread.thread_id)
    nav = NavigationState(stack=[screen])
    subagents = _subagents_tab_body(thread, nav, screen, 12, 80)
    assert "No subagents." in "\n".join(line.plain for line in subagents)


def test_session_screens_cache_warmth_and_rewrites():
    import io
    from datetime import timedelta
    from rich.console import Console
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.session_screens import _about_lines

    now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    t = node("ClaudeOpusChat")
    t.provider = "claude"
    t.driver = "claude"
    t.model = "claude-opus-5-5"
    t.steps = [
        ModelStep(
            step_index=1,
            input_tokens=10_000,
            cache_read_tokens=50_000,
            output_tokens=100,
            completed_at=(now - timedelta(minutes=5)).isoformat(),
        )
    ]
    t.combined_steps = t.steps

    # 1. Warm recent step
    warm_lines = _about_lines(t, 60, now=now)
    warm_text = "\n".join(line.plain for line in warm_lines)
    assert "Cache warm" in warm_text
    assert "next" in warm_text

    # Assert cache contents via actual session_frame panel rendered with Console
    nav = NavigationState(stack=[ScreenState(t.thread_id, title="ClaudeOpusChat")])
    _, panel = session_frame(t, nav, 30, 80, now=now)
    buf = io.StringIO()
    Console(file=buf, width=80, height=30, color_system=None).print(panel)
    panel_rendered = buf.getvalue()
    assert "Cache warm" in panel_rendered
    assert "next $0.01" in panel_rendered
    assert "(cold ~$0.30)" in panel_rendered

    # 2. Cold after >60m idle
    t_cold = node("ClaudeOpusChatCold")
    t_cold.provider = "claude"
    t_cold.driver = "claude"
    t_cold.model = "claude-opus-5-5"
    t_cold.steps = [
        ModelStep(
            step_index=1,
            input_tokens=10_000,
            cache_read_tokens=50_000,
            output_tokens=100,
            completed_at=(now - timedelta(minutes=75)).isoformat(),
        )
    ]
    t_cold.combined_steps = t_cold.steps
    cold_lines = _about_lines(t_cold, 60, now=now)
    cold_text = "\n".join(line.plain for line in cold_lines)
    assert "Cache COLD" in cold_text
    assert "idle 1h" in cold_text

    _, cold_panel = session_frame(t_cold, nav, 30, 80, now=now)
    buf_cold = io.StringIO()
    Console(file=buf_cold, width=80, height=30, color_system=None).print(cold_panel)
    cold_panel_rendered = buf_cold.getvalue()
    assert "Cache COLD" in cold_panel_rendered

    # 3. Cold rewrites present when cache_history has cold_events > 0
    hist_with_events = ChatCacheSnapshot(
        family="Claude",
        model="claude-opus-5-5",
        context_tokens=60_000,
        last_step_ts=now - timedelta(minutes=5),
        cold_events=2,
        cold_penalty_usd=0.85,
    )
    hist_lines = _about_lines(t, 60, now=now, cache_history=hist_with_events)
    hist_text = "\n".join(line.plain for line in hist_lines)
    assert "Cold rewrites 2" in hist_text
    assert "−$0.85 penalty" in hist_text or "-$0.85 penalty" in hist_text

    _, hist_panel = session_frame(t, nav, 30, 80, now=now, cache_history=hist_with_events)
    buf_hist = io.StringIO()
    Console(file=buf_hist, width=80, height=30, color_system=None).print(hist_panel)
    hist_panel_rendered = buf_hist.getvalue()
    assert "Cold rewrites 2" in hist_panel_rendered
    assert "$0.85" in hist_panel_rendered
    assert "penalty" in hist_panel_rendered

    # 4. No cold rewrites line when cache_history is None
    assert "Cold rewrites" not in warm_text
    assert "Cold rewrites" not in panel_rendered

    # 5. Field order: empty and unpriced nodes have Steps before Context; priced has cache after Context
    empty_node = node("EmptyNode")
    empty_lines = [line.plain for line in _about_lines(empty_node, 60, now=now)]
    assert next(i for i, l in enumerate(empty_lines) if "steps" in l) < next(i for i, l in enumerate(empty_lines) if "Context" in l)
    assert not any("Cache" in l for l in empty_lines)

    unpriced_node = node("UnpricedNode")
    unpriced_node.model = "unknown-model"
    unpriced_node.driver = "other"
    unpriced_node.steps = [ModelStep(step_index=1, input_tokens=100, completed_at=now.isoformat())]
    unpriced_node.combined_steps = unpriced_node.steps
    unpriced_lines = [line.plain for line in _about_lines(unpriced_node, 60, now=now)]
    assert next(i for i, l in enumerate(unpriced_lines) if "steps" in l) < next(i for i, l in enumerate(unpriced_lines) if "Context" in l)
    assert not any("Cache" in l for l in unpriced_lines)

    priced_lines = [line.plain for line in warm_lines]
    steps_idx = next(i for i, l in enumerate(priced_lines) if "steps" in l)
    ctx_idx = next(i for i, l in enumerate(priced_lines) if "Context" in l)
    cache_idx = next(i for i, l in enumerate(priced_lines) if "Cache warm" in l)
    assert steps_idx < ctx_idx < cache_idx


def test_session_frame_cache_geometry_invariants():
    import io
    from datetime import timedelta
    from rich.console import Console
    from t3_telemetry.cache_cost import ChatCacheSnapshot
    from t3_telemetry.session_screens import _overview_body

    now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    t = node("OpusChat")
    t.provider = "claude"
    t.driver = "claude"
    t.model = "claude-opus-5-5"
    t.status = "idle"
    t.steps = [
        ModelStep(
            step_index=1,
            input_tokens=20_000,
            cache_read_tokens=80_000,
            output_tokens=500,
            completed_at=(now - timedelta(minutes=10)).isoformat(),
        )
    ]
    t.combined_steps = t.steps
    hist = ChatCacheSnapshot(
        family="Claude",
        model="claude-opus-5-5",
        context_tokens=100_000,
        last_step_ts=now - timedelta(minutes=10),
        cold_events=1,
        cold_penalty_usd=0.45,
    )

    nav = NavigationState(stack=[ScreenState(t.thread_id, title="OpusChat")])
    for width in (56, 75, 76, 106, 116):
        for height in (20, 30, 45):
            lines = _overview_body(
                t, nav, nav.stack[-1], [], height, width, width + 4,
                now=now, cache_history=hist,
            )
            assert len(lines) == height
            assert all(line.cell_len == width for line in lines)
            header, panel = session_frame(
                t, nav, height, width, now=now, cache_history=hist
            )
            assert header.cell_len == width

            buf = io.StringIO()
            Console(file=buf, width=width, height=height, color_system=None).print(panel)
            rendered = buf.getvalue()
            assert "Cache" in rendered


def _priced_agent(title, tokens, status="completed", subagents=()):
    from t3_telemetry.models import TokenMetricsSummary
    from t3_telemetry.thread_view import _finalize_rollup

    agent = ThreadTelemetryNode(
        thread_id=title, title=title, driver="claude", provider_instance_id=None,
        provider="claude", model="claude-opus-5-5", status=status, subagents=list(subagents),
    )
    agent.steps = [ModelStep(step_index=1, input_tokens=tokens, model="claude-opus-5-5", turn_key=f"{title}:1",
                             started_at="2026-11-15T10:00:00Z")]
    agent.self_metrics = TokenMetricsSummary(input_tokens=tokens, step_count=1)
    _finalize_rollup(agent)
    return agent


def _agent_tree():
    grandchild = _priced_agent("Grandchild", 1_500, status="running")
    child_a = _priced_agent("Child A", 500, status="running", subagents=[grandchild])
    child_b = _priced_agent("Child B", 3_000)
    parent = _priced_agent("Parent", 1_000, status="running", subagents=[child_a, child_b])
    return parent, child_a


def _open(agent, focus="subagents"):
    screen = ScreenState(agent.thread_id, title=agent.title, focus=focus,
                         child_ids=[c.thread_id for c in agent.subagents])
    screen.selected_child_id = agent.subagents[0].thread_id if agent.subagents else None
    nav = NavigationState(stack=[screen], inspector=False)
    return nav


def _frame_lines(agent, nav, height=61, width=110):
    import io
    from rich.console import Console

    header, panel = session_frame(agent, nav, height, width, now=datetime(2026, 11, 15, 12, tzinfo=timezone.utc))
    buf = io.StringIO()
    Console(file=buf, width=width, color_system=None).print(panel)
    return header, panel, buf.getvalue().splitlines()


def test_subagents_tab_pins_own_usage_that_reconciles_with_rollup_header():
    from t3_telemetry.usage import node_cost, stats_for_node

    parent, _ = _agent_tree()
    for measure in ("tokens", "usd"):
        nav = _open(parent)
        nav.measure = measure
        header, panel, lines = _frame_lines(parent, nav)
        self_row = next(line for line in lines if "This agent" in line)
        rows = [line for line in lines if "Child A" in line or "Child B" in line]
        assert len(rows) == 2 and "Grandchild" not in "\n".join(lines)
        if measure == "tokens":
            assert "1.0k" in self_row and "2.0k" in rows[0] and "3.0k" in rows[1]
            assert "6.0k" in header.plain and "(rollup)" in header.plain
        else:
            own = node_cost(parent, rollup=False).total
            parts = own + sum(stats_for_node(child).cost.total for child in parent.subagents)
            assert abs(parts - stats_for_node(parent).cost.total) < 1e-12
            assert "(rollup)" in header.plain and "$" in self_row
        # Header labels: Mix leads the selected-unit breakdown.
        head = next(line for line in lines if "Steps" in line)
        assert head.index("Mix") < head.index("Total") < head.index("Hit %")
        # Running is a distinct count; direct vs recursive counts are labeled.
        assert "Subagents 2 direct · 3 total · 2 running" in panel.title.plain
        assert "● 1 running" in rows[0] and "(+1 sub)" in rows[0]


def test_subagents_selection_skips_pinned_row_and_opening_child_shows_its_own_share():
    parent, child_a = _agent_tree()
    nav = _open(parent)
    browser = TelemetryBrowser(TerminalAdapter(), nav)
    _frame_lines(parent, nav)
    assert nav.current_screen.selected_child_id == "Child A"
    browser.handle_key("UP")
    assert nav.current_screen.selected_child_id == "Child A"
    browser.handle_key("DOWN")
    browser.handle_key("UP")
    browser.handle_key("ENTER")
    assert nav.current_screen.node_id == "Child A"

    nav.current_screen.focus = "subagents"
    nav.current_screen.child_ids = ["Grandchild"]
    header, panel, lines = _frame_lines(child_a, nav)
    assert "2.0k" in header.plain and "6.0k" not in header.plain
    self_row = next(line for line in lines if "This agent" in line)
    assert "500" in self_row
    assert any("Grandchild" in line and "1.5k" in line for line in lines)
    assert "Subagents 1 · 1 running" in panel.title.plain


def test_subagents_table_narrow_keeps_total_and_drops_detail_as_a_group():
    parent, _ = _agent_tree()
    for width, expect_mix, expect_detail in ((110, True, True), (80, True, False), (50, False, False)):
        nav = _open(parent)
        _, _, lines = _frame_lines(parent, nav, height=40, width=width)
        head = next(line for line in lines if "Steps" in line)
        assert ("Mix" in head) == expect_mix
        assert ("Uncached" in head) == expect_detail
        assert "Total" in head
        assert all(len(line) <= width for line in lines)


def test_subagents_tab_selection_highlight_and_model_pills():
    from t3_telemetry.session_screens import _subagents_tab_body

    agy_child = ThreadTelemetryNode(
        thread_id="c-agy", title="Agy Child", driver="antigravity", provider="antigravity",
        provider_instance_id=None, model="gemini-4-neon", status="completed",
    )
    codex_child = ThreadTelemetryNode(
        thread_id="c-codex", title="Codex Child", driver="codex", provider="codex",
        provider_instance_id=None, model="gpt-6.1-sol", status="idle",
    )
    parent = ThreadTelemetryNode(
        thread_id="p-claude", title="Claude Parent", driver="claude", provider="claude",
        provider_instance_id=None, model="claude-opus-5-5", status="idle",
        subagents=[agy_child, codex_child],
    )
    screen = ScreenState(
        parent.thread_id, title=parent.title, focus="subagents",
        child_ids=["c-agy", "c-codex"], selected_child_id="c-agy",
    )
    nav = NavigationState(stack=[screen], inspector=False)
    lines = _subagents_tab_body(parent, nav, screen, 20, 120)
    full = "\n".join(l.plain for l in lines)
    assert "▶ Agy Child" in full
    assert "● neon-4" in full
    assert "● sol-6.1" in full
    assert "● opus-5.5" in full
    selected_line = next(l for l in lines if "▶ Agy Child" in l.plain)
    assert any("bold cyan" in str(s.style) for s in selected_line.spans)
