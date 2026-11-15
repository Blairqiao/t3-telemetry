"""Session screen tabs, components, and frame moved from cli.py."""

from __future__ import annotations

from datetime import datetime

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.activity import build_activity_entries, launch_targets
from t3_telemetry.detail_screens import _action_detail_body, _activity_detail_body
from t3_telemetry.limits import LimitRow
from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.screen_common import _agent_total, _fit
from t3_telemetry.thread_view import SESSION_PREFIX
from t3_telemetry.tui import (
    NavigationState,
    ScreenState,
    Viewport,
    table_geometry,
    window_start,
)
from t3_telemetry.ui import (
    SELECTED_ROW_STYLE,
    activity_range_label,
    breakdown_lines,
    boxed,
    hstack,
    renderable_lines,
    model_pill,
    format_tokens,
    build_action_detail_lines,
    build_activity_table,
    build_provider_model_table,
    build_scopes_summary,
    build_subagents_table,
    context_graph_lines,
    context_graph_min_height,
    format_duration,
    get_status_style,
    magnitude_text,
    provider_model_row_count,
    render_context_graph,
    section_rule,
    session_header,
    tab_title,
)
from t3_telemetry.usage import PERIOD_LABELS, stats_for_node


def _identity_line(node: ThreadTelemetryNode, width: int, measure: str = "tokens") -> Text:
    """Selected agent: title in status color, then textual status, total spend, driver and model."""
    style = get_status_style(node.status)
    tail = Text()
    tail.append("  ")
    tail.append(node.status.upper(), style=style or "bold")
    ident = node.native_id if node.thread_id.startswith(SESSION_PREFIX) and node.native_id else node.thread_id
    title = Text(f"{node.title} ({ident[:8]})", style=style or "bold")
    total = _agent_total(node, measure)
    unit = (" est." if total.startswith("$") else "") if measure == "usd" else " tokens"
    total_text = f"  ·  Total {total}{unit}"
    meta = [node.driver, node.model or "unknown"] if width >= 76 + len(total_text) else [node.model or "unknown"]
    if getattr(node, "thinking_level", None) and width >= 76:
        meta.append(f"reasoning: {node.thinking_level}")
    meta_text = "".join(f"  ·  {m}" for m in meta)
    # The total is shown only when the title still fits whole (or keeps 24 cells).
    show_total = width - tail.cell_len - len(meta_text) - len(total_text) >= min(title.cell_len, 24)
    if show_total:
        tail.append("  ·  ", style="dim")
        tail.append("Total ", style="dim")
        tail.append(total, style="bold")
        tail.append(unit, style="dim")
    for m in meta:
        tail.append("  ·  ", style="dim")
        if m.startswith("reasoning: "):
            tail.append("reasoning: ", style="dim")
            tail.append(m.removeprefix("reasoning: "), style="bold cyan")
        elif m == node.driver:
            tail.append(m, style="dim")
        else:
            tail.append(m, style="bold")
    _fit(title, max(12, width - tail.cell_len))
    title.append_text(tail)
    return _fit(title, width)


def _child_table(node: ThreadTelemetryNode, screen: ScreenState, window: list, show_header: bool, focused: bool, width: int, range_label: str, measure: str = "tokens") -> Table:
    # The section rule above carries the name, range and focus; the header names columns only.
    table = Table(box=None, expand=True, padding=(0, 1), show_header=show_header, pad_edge=False, show_edge=False, header_style="dim")
    table.add_column("", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Steps", justify="right", no_wrap=True)
    table.add_column("Cost" if measure == "usd" else "Tokens", justify="right", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)
    for child in window:
        is_sel = child.thread_id == screen.selected_child_id
        highlighted = is_sel and focused
        # On the highlight background the row style supplies bright text.
        title = Text()
        title.append("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
        title.append(child.title, style="" if highlighted else (get_status_style(child.status) or "bold"))
        m = child.rollup_metrics
        table.add_row(
            title,
            child.model or "unknown",
            str(m.step_count),
            magnitude_text(_agent_total(child, measure)),
            format_duration(m.duration_seconds),
            style=SELECTED_ROW_STYLE if highlighted else "",
        )
    return table


def _tab_strip(screen: ScreenState, activity_count: int, width: int, subagent_count: int = 0) -> Text:
    """Tab strip for an agent screen: Overview, Activity (N), and optionally Subagents (N)."""
    strip = Text()
    if subagent_count <= 0:
        if screen.focus == "activity":
            strip.append(" Overview", style="dim")
            strip.append("  ")
            strip.append(f"▌ Activity ({activity_count}) ", style="bold cyan")
        else:
            strip.append("▌ Overview", style="bold cyan")
            strip.append("   ")
            strip.append(f"Activity ({activity_count}) ", style="dim")
        return _fit(strip, width)

    if screen.focus == "activity":
        strip.append(" Overview", style="dim")
        strip.append("  ")
        strip.append(f"▌ Activity ({activity_count}) ", style="bold cyan")
        strip.append("  ")
        strip.append(f"Subagents ({subagent_count}) ", style="dim")
    elif screen.focus == "subagents":
        strip.append(" Overview", style="dim")
        strip.append("   ")
        strip.append(f"Activity ({activity_count})", style="dim")
        strip.append("  ")
        strip.append(f"▌ Subagents ({subagent_count}) ", style="bold cyan")
    else:
        strip.append("▌ Overview", style="bold cyan")
        strip.append("   ")
        strip.append(f"Activity ({activity_count})", style="dim")
        strip.append("   ")
        strip.append(f"Subagents ({subagent_count}) ", style="dim")
    return _fit(strip, width)


def _activity_tab_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    entries: list,
    inner_height: int,
    inner_width: int,
) -> list:
    """Full-height activity tab for an agent screen."""
    identity = _identity_line(node, inner_width, nav.measure)
    tab_strip = _tab_strip(screen, len(entries), inner_width, subagent_count=len(node.subagents))
    lines = max(0, inner_height - 3)

    entry_ids = [e.entry_id for e in entries]
    act_total = len(entries)
    act_sel = entry_ids.index(screen.selected_activity_id) if screen.selected_activity_id in entry_ids else max(0, act_total - 1)

    if not entries:
        note = "0 of 0"
        table = build_activity_table(
            [],
            interactive=True,
            focused=True,
            range_label=note,
            measure=nav.measure,
            detailed=True,
            width=inner_width,
        )
        return [
            identity,
            tab_strip,
            section_rule("Activity", inner_width, note=note, focused=True),
            Viewport(table, height=lines, width=inner_width),
        ]

    header_lines, rows = table_geometry(lines)
    start = window_start(act_total, act_sel, screen.activity_offset, rows)
    screen.activity_offset = start
    window = entries[start : start + rows]
    note = activity_range_label(start, len(window), act_total)
    table = build_activity_table(
        window,
        selected_id=entry_ids[act_sel],
        focused=True,
        interactive=True,
        show_header=header_lines > 0,
        range_label=note,
        measure=nav.measure,
        model=node.model,
        syncing=node.store_state == "syncing",
        detailed=True,
        width=inner_width,
    )
    return [
        identity,
        tab_strip,
        section_rule("Activity", inner_width, note=note, focused=True),
        Viewport(table, height=lines, width=inner_width),
    ]


def _subagents_tab_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    inner_height: int,
    inner_width: int,
    entries: list | None = None,
) -> list:
    """Full-height subagents tab for an agent screen."""
    identity = _identity_line(node, inner_width, nav.measure)
    children = list(node.subagents)
    act_count = len(entries) if entries is not None else len(build_activity_entries(node, 20))
    tab_strip = _tab_strip(screen, act_count, inner_width, subagent_count=len(children))
    lines = max(0, inner_height - 3)

    child_ids = [c.thread_id for c in children]
    sub_total = len(children)
    child_sel = child_ids.index(screen.selected_child_id) if screen.selected_child_id in child_ids else 0

    if not children:
        note = "0 of 0"
        table = build_subagents_table(
            [],
            selected_id=None,
            focused=True,
            width=inner_width,
            measure=nav.measure,
            show_header=True,
        )
        return [
            identity,
            tab_strip,
            section_rule("Subagents", inner_width, note=note, focused=True),
            Viewport(table, height=lines, width=inner_width),
        ]

    header_lines, rows = table_geometry(lines)
    start = window_start(sub_total, child_sel, screen.child_scroll, rows)
    screen.child_scroll = start
    window = children[start : start + rows]
    note = activity_range_label(start, len(window), sub_total)
    table = build_subagents_table(
        window,
        selected_id=screen.selected_child_id,
        focused=True,
        width=inner_width,
        measure=nav.measure,
        show_header=header_lines > 0,
    )
    return [
        identity,
        tab_strip,
        section_rule("Subagents", inner_width, note=note, focused=True),
        Viewport(table, height=lines, width=inner_width),
    ]


def _overview_budget(inner_height: int, stats, legend_lines: int, graph_min: int,
                     graph_full: int, graph_natural: int, children: int = 0,
                     has_samples: bool = False, syncing: bool = False, expanded: bool = False,
                     graph_max: int | None = None) -> dict:
    """Allocate overview lines in display priority order."""
    providers = sum(1 for tokens in stats.provider_tokens.values() if tokens.total > 0)
    pm_rows = 0 if syncing else provider_model_row_count(stats, max_rows=max(1, providers))
    # Syncing replaces the table with a single status line.
    # Three box borders, scope grid, and (unless syncing) the kind bar.
    fixed = 6 + 3 + (0 if syncing else 1)
    fixed += 1 if syncing else 1 + pm_rows
    sub_rows = 0
    graph = graph_min
    spare = inner_height - fixed - graph
    if spare < 0:
        graph = max(1, graph + spare)
        spare = max(0, inner_height - fixed - graph)
    headline = False
    legend = False
    if not syncing and spare >= 1:
        headline = True
        spare -= 1
    if not syncing and spare >= legend_lines:
        legend = True
        spare -= legend_lines
    if not syncing:
        full_rows = provider_model_row_count(stats, max_rows=10**6, expanded=expanded)
        # A model group may need multiple rows before any additional rows appear.
        for limit in range(pm_rows + 1, full_rows + 1):
            count = provider_model_row_count(stats, max_rows=limit, expanded=expanded)
            if count - pm_rows <= spare:
                spare -= count - pm_rows
                pm_rows = count
    limit = graph_max if graph_max is not None else graph + spare
    def grow_graph(amount):
        nonlocal graph, spare
        allowed = max(0, limit - graph)
        added = min(max(0, amount), spare, allowed)
        graph += added
        spare -= added
    grow_graph(graph_full - graph)
    grow_graph(graph_natural - graph)
    grow_graph(limit - graph)
    return dict(graph=graph, pm_rows=pm_rows, sub_rows=0,
                headline=headline, legend=legend, spare=spare)


def _overview_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    entries: list,
    inner_height: int,
    inner_width: int,
    width: int,
) -> list:
    stats = stats_for_node(node)
    syncing = node.store_state == "syncing"
    wide = inner_width >= 110
    usage_width = round((inner_width - 1) * 0.6) if wide else inner_width
    content_width = max(1, usage_width - 4)
    graph_width = max(1, inner_width - 4)
    graph_min = context_graph_min_height(node, graph_width, 3)
    graph_full = max(graph_min, len(context_graph_lines(node, graph_width, 3)))
    legend_count = len(breakdown_lines(stats, nav.measure, content_width, scope="this chat's", headline_on=False, legend="compact")) - 1
    alloc = _overview_budget(inner_height, stats, legend_count, graph_min, graph_full,
                             graph_full, len(node.subagents), bool(node.context_samples), syncing,
                             expanded=nav.models_expanded)
    usage = build_scopes_summary(node, width=content_width, measure=nav.measure)
    if not syncing:
        usage += breakdown_lines(stats, nav.measure, content_width, scope="this chat's",
                                 headline_on=alloc["headline"],
                                 legend="compact" if alloc["legend"] else "none")
    if wide:
        about_width = inner_width - usage_width - 1
        model = model_pill(node.model, node.provider)
        model.append(f" · {node.thinking_level or 'unknown'} · {node.driver}", style="dim")
        status = Text(node.status.upper(), style=get_status_style(node.status))
        status.append(f" · updated {node.updated_at or 'unknown'}", style="dim")
        limit = node.context_limit or node.context_max_tokens
        context = f"Context {format_tokens(node.context_used_tokens)} / {format_tokens(limit)} ({node.context_pct:.0f}%)" if limit else f"Context {format_tokens(node.context_used_tokens)} / unknown"
        about = [model, status, Text(f"Steps {node.rollup_metrics.step_count} · est. {_agent_total(node, 'usd')}"), Text(context)]
        usage_height = max(len(usage), len(about)) + 2
        top = hstack([boxed(usage, usage_width, title="Usage", height=usage_height),
                      boxed(about, about_width, title="About", height=usage_height)],
                     [usage_width, about_width])
    else:
        top = boxed(usage, usage_width, title="Usage")
    if syncing:
        providers = [Text("syncing…", style="dim")]
    else:
        table = build_provider_model_table(stats, nav.measure, graph_width, max_rows=alloc["pm_rows"],
                                           show_header=True, expanded=nav.models_expanded)
        providers = renderable_lines(table, graph_width)[:1 + alloc["pm_rows"]]
    provider_box = boxed(providers, inner_width, title="Providers & models",
                         note="est. $" if nav.measure == "usd" else "tokens")
    graph_height = max(0, inner_height - len(top) - len(provider_box) - 2)
    graph = context_graph_lines(node, graph_width, height=graph_height, min_plot_rows=3) if graph_height else []
    body = top + boxed(graph, inner_width, title="Context", height=graph_height + 2) + provider_box
    body = body[:inner_height]
    body += [Text(" " * inner_width, no_wrap=True) for _ in range(inner_height - len(body))]
    return body



def session_frame(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    height: int,
    width: int,
    max_steps: int = 20,
    *,
    limits: list[LimitRow] | None = None,
    now: datetime | None = None,
) -> tuple[Text, Panel]:
    """Header line and body panel for any screen with nav.stack non-empty (tabs, activity detail, action detail)."""
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()

    screen = nav.current_screen or ScreenState(node_id=node.thread_id)
    entries = build_activity_entries(node, max_steps)
    if nav.current_screen is screen:
        nav.sync_activities([e.entry_id for e in entries], launch_targets(entries))
    detail_entry = next((e for e in entries if e.entry_id == screen.detail_activity_id), None) if screen.detail_activity_id else None
    action_lines = None
    if detail_entry is not None and screen.action_open:
        action_lines = build_action_detail_lines(detail_entry.detail, screen.detail_item, inner_width)
        if action_lines is None:
            screen.close_action()
            nav.notice = "Action is no longer available"
    if action_lines is not None:
        body = _action_detail_body(node, screen, action_lines, inner_height, inner_width, nav.measure)
    elif detail_entry is not None:
        body = _activity_detail_body(node, screen, detail_entry, inner_height, inner_width, nav.measure)
    elif screen.focus == "activity":
        body = _activity_tab_body(node, nav, screen, entries, inner_height, inner_width)
    elif screen.focus == "subagents":
        body = _subagents_tab_body(node, nav, screen, inner_height, inner_width, entries=entries)
    else:
        body = _overview_body(node, nav, screen, entries, inner_height, inner_width, width)
    tabs = [("overview", "Overview"), ("activity", f"Activity {len(entries)}")]
    if node.subagents:
        tabs.append(("subagents", f"Subagents {len(node.subagents)}"))
    active = "activity" if screen.detail_activity_id else screen.focus
    body_panel = Panel(Group(*body), title=tab_title(tabs, active), title_align="left", box=box.ROUNDED, expand=True)
    crumbs = [s.title or s.node_id[:8] for s in nav.stack]
    if nav.period:
        crumbs.insert(0, PERIOD_LABELS[nav.period])
    header = session_header(node, crumbs, nav.measure, width, today)
    return header, body_panel
