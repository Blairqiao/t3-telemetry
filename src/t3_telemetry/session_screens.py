"""Session screen tabs, components, and frame moved from cli.py."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.activity import build_activity_entries, launch_targets
from t3_telemetry.cache_cost import (
    ChatCacheSnapshot,
    ProviderTTLProfile,
    estimate_cache,
    format_session_cache_lines,
    node_cache_snapshot,
)
from t3_telemetry.detail_screens import _action_detail_body, _activity_detail_body
from t3_telemetry.limits import LimitRow
from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.providers import family_label, provider_key
from t3_telemetry.reasoning import display_reasoning_level, split_model_reasoning
from t3_telemetry.screen_common import _agent_total, _fit, inspector_layout
from t3_telemetry.thread_view import SESSION_PREFIX
from t3_telemetry.tui import (
    NavigationState,
    ScreenState,
    table_geometry,
    window_start,
)
from t3_telemetry.ui import (
    SELECTED_ROW_STYLE,
    _kind_values_of,
    _period_metric_cells,
    USAGE_METRICS,
    fit_usage_columns,
    subagent_count,
    kind_bar_line,
    activity_range_label,
    activity_preview_lines,
    subagent_inspector_lines,
    breakdown_lines,
    boxed,
    hstack,
    renderable_lines,
    model_pill,
    model_provider_line,
    reasoning_line,
    format_tokens,
    format_ago,
    CHART_AQUA,
    build_action_detail_lines,
    build_activity_table,
    build_provider_model_table,
    build_scopes_summary,
    context_graph_lines,
    context_graph_min_height,
    format_duration,
    get_status_style,
    magnitude_text,
    provider_model_row_count,
    session_header,
    tab_title,
)
from t3_telemetry.usage import PERIOD_LABELS, TokenBreakdown, node_cost, stats_for_node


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
    scope = "rollup" if (node.subagents or node.rollup_metrics.total_subagents > 0) else "this agent"
    total_text = f"  ·  Total {total}{unit} ({scope})"
    model = split_model_reasoning(node.model)[0] or "unknown"
    meta = [node.driver, model] if width >= 76 + len(total_text) else [model]
    level = display_reasoning_level(node.model, node.thinking_level)
    if level != "unknown" and width >= 76:
        meta.append(f"reasoning: {level}")
    meta_text = "".join(f"  ·  {m}" for m in meta)
    # The total is shown only when the title still fits whole (or keeps 24 cells).
    show_total = width - tail.cell_len - len(meta_text) - len(total_text) >= min(title.cell_len, 24)
    if show_total:
        tail.append("  ·  ", style="dim")
        tail.append("Total ", style="dim")
        tail.append(total, style="bold")
        tail.append(f"{unit} ({scope})", style="dim")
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


_CHILD_NAME_MIN = 24
_CHILD_NAME_MAX = 36


def _unit_note(measure: str) -> str:
    """Box-note suffix naming the unit of every usage column, as the Chats list does."""
    return " · est. $" if measure == "usd" else " · tokens"


def _row_pill(node: ThreadTelemetryNode) -> Text:
    return model_pill(node.model, family_label(node.provider or provider_key(node.driver, node.provider_instance_id)))


def _unit_usage(metrics, cost) -> tuple[TokenBreakdown, Any]:
    """Token breakdown of one Subagents row (an agent alone, or a child's subtree)."""
    tokens = TokenBreakdown(
        metrics.input_tokens,
        metrics.cache_read_tokens,
        metrics.cache_creation_tokens,
        metrics.output_tokens,
    )
    return tokens, cost


def _child_table(node: ThreadTelemetryNode, screen: ScreenState, window: list, show_header: bool, focused: bool, width: int, range_label: str, measure: str = "tokens") -> Table:
    """This agent's own usage, pinned, above one row per immediate child's subtree.

    Every row uses the selected unit, so the pinned row plus all child rows add up
    to the session header's rollup total. Only child rows are selectable. Usage
    columns follow the same cascade as the Usage page and Activity tables.
    """
    table = Table(box=None, expand=True, padding=(0, 1), show_header=show_header,
                  pad_edge=False, show_edge=False, header_style="dim")

    selected_id = screen.selected_child_id
    if selected_id not in [child.thread_id for child in node.subagents] and node.subagents:
        selected_id = node.subagents[0].thread_id

    # (title, model, tokens, cost, metrics, row style) for the pinned row, then each child.
    self_title = Text("  ")
    self_title.append("This agent", style="bold")
    self_title.append(" (own)", style="dim")
    tokens, cost = _unit_usage(node.self_metrics, node_cost(node, rollup=False))
    rows = [(self_title, _row_pill(node), tokens, cost, node.self_metrics,
             "dim" if not node.self_metrics.total_tokens else "")]
    for child in window:
        selected = child.thread_id == selected_id
        highlighted = selected and focused
        title = Text()
        title.append("▶ " if selected else "  ", style="bold" if highlighted else "bold cyan")
        title.append(child.title or child.thread_id, style="" if highlighted else (get_status_style(child.status) or "bold"))
        # Recursive counts of the child's own descendants; running is distinct from the total.
        running = child.rollup_metrics.active_subagents
        total = child.rollup_metrics.total_subagents
        if running > 0:
            title.append(f" ● {running} running", style="bold bright_green")
        if total > 0:
            title.append(f" (+{subagent_count(total)})", style="dim")
        tokens, cost = _unit_usage(child.rollup_metrics, node_cost(child, rollup=True))
        rows.append((title, _row_pill(child), tokens, cost, child.rollup_metrics,
                     SELECTED_ROW_STYLE if highlighted else ""))

    cells = [_period_metric_cells(tokens, cost, measure) for _, _, tokens, cost, _, _ in rows]
    steps = [str(metrics.step_count) for *_, metrics, _ in rows]
    times = [format_duration(metrics.duration_seconds) for *_, metrics, _ in rows]
    tail_w = max(len("Steps"), *(len(v) for v in steps)) + 2 + max(len("Time"), *(len(v) for v in times)) + 2
    # Names keep room for their running/descendant counts before detail columns appear.
    name_min = max(_CHILD_NAME_MIN, min(_CHILD_NAME_MAX, max(title.cell_len for title, *_ in rows)))
    available = width - name_min - 2 - tail_w
    pills = [pill for _, pill, *_ in rows]
    model_w = max(pill.cell_len for pill in pills) + 2
    mix_width, labels, metrics = fit_usage_columns(available - model_w, cells)
    show_model = len(metrics) == len(USAGE_METRICS)
    if not show_model:
        mix_width, labels, metrics = fit_usage_columns(available, cells)

    table.add_column("", ratio=2, min_width=name_min, no_wrap=True, overflow="ellipsis")
    if show_model:
        table.add_column("Model", no_wrap=True, overflow="ellipsis")
    if mix_width:
        table.add_column("Mix", width=mix_width, no_wrap=True)
    for label in metrics:
        table.add_column(labels.get(label, label), justify="right", no_wrap=True)
    table.add_column("Steps", justify="right", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)

    for (title, _, tokens, cost, _, style), row_cells, pill, step, time in zip(rows, cells, pills, steps, times):
        values: list[Any] = [title]
        if show_model:
            values.append(pill)
        if mix_width:
            values.append(kind_bar_line(_kind_values_of(tokens, cost, measure), mix_width))
        values.extend(row_cells[label] for label in metrics)
        values.extend([step, time])
        table.add_row(*values, style=style)
    return table


def _activity_tab_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    entries: list,
    inner_height: int,
    inner_width: int,
) -> list:
    """Render the windowed activity list and its optional preview."""
    if inner_height <= 0:
        return []
    list_w, list_h, preview_w, preview_h = inspector_layout(inner_width, inner_height, nav.inspector)
    table_w = max(1, list_w - 4)
    header, rows = table_geometry(max(0, list_h - 2))
    ids = [entry.entry_id for entry in entries]
    selected = ids.index(screen.selected_activity_id) if screen.selected_activity_id in ids else max(0, len(entries) - 1)
    start = window_start(len(entries), selected, screen.activity_offset, rows)
    screen.activity_offset = start
    window = entries[start:start + rows]
    note = activity_range_label(start, len(window), len(entries)) + _unit_note(nav.measure)
    if entries:
        table = build_activity_table(
            window, selected_id=ids[selected], focused=True, interactive=True,
            show_header=header > 0, measure=nav.measure, model=node.model,
            syncing=node.store_state == "syncing", detailed=True, width=table_w,
        )
        content = renderable_lines(table, table_w)
    else:
        content = [Text("No recorded activity for this agent.", style="dim italic")]
    listing = boxed(content, list_w, title="Activity", note=note, focused=True, height=list_h)[:list_h]
    if not preview_h:
        return listing
    preview = activity_preview_lines(
        entries[selected] if entries else None, nav.measure, preview_w, preview_h,
        model=node.model, family=family_label(node.provider or provider_key(node.driver, node.provider_instance_id)),
    )
    if list_h < inner_height:
        return listing + preview
    return hstack([listing, preview], [list_w, preview_w], gap=1)


def _subagents_tab_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    inner_height: int,
    inner_width: int,
    entries: list | None = None,
) -> list:
    """Render the windowed subagent list and its optional inspector."""
    if inner_height <= 0:
        return []
    children = list(node.subagents)
    list_w, list_h, inspector_w, inspector_h = inspector_layout(inner_width, inner_height, nav.inspector)
    table_w = max(1, list_w - 4)
    header, rows = table_geometry(max(0, list_h - 2))
    # Reserve 1 row for the pinned "This agent" exclusive usage row above child rows.
    child_rows = max(1, rows - 1) if children else rows
    ids = [child.thread_id for child in children]
    selected = ids.index(screen.selected_child_id) if screen.selected_child_id in ids else 0
    start = window_start(len(children), selected, screen.child_scroll, child_rows)
    screen.child_scroll = start
    window = children[start:start + child_rows]
    note = activity_range_label(start, len(window), len(children)) + _unit_note(nav.measure)
    if children:
        # Use the effective selection for both the highlight and inspector.
        table = _child_table(node, screen, window, header > 0, True, table_w, note, nav.measure)
        content = renderable_lines(table, table_w)
    else:
        content = [Text("No subagents.", style="dim italic")]
    direct_count = len(children)
    total_desc = node.rollup_metrics.total_subagents
    running_desc = node.rollup_metrics.active_subagents
    box_title = Text("Subagents", style="bold cyan")
    if total_desc > 0 and direct_count != total_desc:
        box_title.append(f" ({direct_count} direct · {total_desc} total)", style="dim")
    if running_desc > 0:
        box_title.append(" · ", style="dim")
        box_title.append(f"● {running_desc} running", style="bold bright_green")
    listing = boxed(content, list_w, title=box_title, note=note, focused=True, height=list_h)[:list_h]
    if not inspector_h:
        return listing
    details = subagent_inspector_lines(children[selected] if children else None, nav.measure, inspector_w, inspector_h)
    if list_h < inner_height:
        return listing + details
    return hstack([listing, details], [list_w, inspector_w], gap=1)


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


def _about_lines(
    node: ThreadTelemetryNode,
    width: int,
    *,
    now: datetime | None = None,
    cache_history: ChatCacheSnapshot | None = None,
    ttl_profiles: Mapping[str, ProviderTTLProfile] | None = None,
) -> list[Text]:
    family = family_label(node.provider or provider_key(node.driver, node.provider_instance_id))
    model = model_provider_line(node.model, family, node.driver if family == "Other" else None)
    level = reasoning_line(node.model, node.thinking_level)
    status = Text()
    status.append(node.status.upper(), style=get_status_style(node.status))
    running = node.status == "running"
    updated = _parse_iso(node.updated_at)
    ago = "now" if running else (format_ago(updated, now or datetime.now(timezone.utc)) if updated else "unknown")
    status.append(" · ", style="dim")
    status.append(f"active {ago}", style=CHART_AQUA if running else "dim")
    limit = node.context_limit or node.context_max_tokens
    used = format_tokens(node.context_used_tokens)
    context = f"Context {used} / {format_tokens(limit)} tok ({node.context_pct:.0f}%)" if limit else f"Context {used} tok / unknown"
    steps = Text(f"steps {node.rollup_metrics.step_count} · est. {_agent_total(node, 'usd')}", style="dim")
    fields = [model, level, status, steps, Text(context)]
    snap = node_cache_snapshot(node, cache_history)
    if snap is not None:
        effective_now = now or datetime.now(timezone.utc)
        est = estimate_cache(snap, effective_now, running=(node.status == "running"), ttl_profiles=ttl_profiles)
        fields.extend(format_session_cache_lines(est, width))
    console = Console(width=width)
    return [line for field in fields for line in field.wrap(console, width)]


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _overview_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    entries: list,
    inner_height: int,
    inner_width: int,
    width: int,
    *,
    now: datetime | None = None,
    cache_history: ChatCacheSnapshot | None = None,
    ttl_profiles: Mapping[str, ProviderTTLProfile] | None = None,
) -> list:
    stats = stats_for_node(node)
    syncing = node.store_state == "syncing"
    side_by_side = inner_width >= 76
    usage_width = round((inner_width - 1) * 0.58) if side_by_side else inner_width
    about_width = inner_width - usage_width - 1 if side_by_side else inner_width
    content_width = max(1, usage_width - 4)
    about = _about_lines(node, max(1, about_width - 4), now=now, cache_history=cache_history, ttl_profiles=ttl_profiles)
    usage = build_scopes_summary(node, width=content_width, measure=nav.measure)
    if side_by_side:
        # About only needs extra rows when it exceeds the compact Usage panel.
        about_extra = max(0, len(about) - len(usage) - int(not syncing))
    else:
        about_extra = len(about) + 2
    graph_width = max(1, inner_width - 4)
    graph_min = context_graph_min_height(node, graph_width, 3)
    graph_full = max(graph_min, len(context_graph_lines(node, graph_width, 3)))
    legend_count = len(breakdown_lines(stats, nav.measure, content_width, scope="this chat's", headline_on=False, legend="compact")) - 1
    alloc = _overview_budget(inner_height - about_extra, stats, legend_count, graph_min, graph_full,
                             graph_full, len(node.subagents), bool(node.context_samples), syncing,
                             expanded=nav.models_expanded)
    if not syncing:
        usage += breakdown_lines(stats, nav.measure, content_width, scope="this chat's",
                                 headline_on=alloc["headline"],
                                 legend="compact" if alloc["legend"] else "none")
    if side_by_side:
        usage_height = max(len(usage), len(about)) + 2
        top = hstack([boxed(usage, usage_width, title="Usage", height=usage_height),
                      boxed(about, about_width, title="About", height=usage_height)],
                     [usage_width, about_width])
    else:
        top = boxed(usage, usage_width, title="Usage") + boxed(about, about_width, title="About")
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
    cache_history: ChatCacheSnapshot | None = None,
    ttl_profiles: Mapping[str, ProviderTTLProfile] | None = None,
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
        body = _overview_body(
            node, nav, screen, entries, inner_height, inner_width, width,
            now=today, cache_history=cache_history, ttl_profiles=ttl_profiles,
        )
    tabs = [("overview", "Overview"), ("activity", f"Activity {len(entries)}")]
    if node.subagents:
        direct_count = len(node.subagents)
        total_desc = node.rollup_metrics.total_subagents
        running_desc = node.rollup_metrics.active_subagents
        if total_desc > 0 and direct_count != total_desc:
            sub_label = f"Subagents {direct_count} direct · {total_desc} total"
        else:
            sub_label = f"Subagents {direct_count}"
        if running_desc > 0:
            sub_label += f" · {running_desc} running"
        tabs.append(("subagents", sub_label))
    active = "activity" if screen.detail_activity_id else screen.focus
    body_panel = Panel(Group(*body), title=tab_title(tabs, active), title_align="left", box=box.ROUNDED, expand=True)
    crumbs = [s.title or s.node_id[:8] for s in nav.stack]
    if nav.stack and not nav.stack[-1].title:
        crumbs[-1] = node.title
    if nav.period:
        crumbs.insert(0, PERIOD_LABELS[nav.period])
    header = session_header(node, crumbs, nav.measure, width, today)
    return header, body_panel
