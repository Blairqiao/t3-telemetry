"""Period screen body and frame moved from cli.py."""

from __future__ import annotations

from datetime import datetime, timedelta

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from t3_telemetry.limits import LimitRow
from t3_telemetry.quota_report import QuotaReport
from t3_telemetry.quota_screen import quota_summary_lines
from t3_telemetry.reasoning_report import ReasoningReport
from t3_telemetry.insights import kind_values
from t3_telemetry.screen_common import _fit, _usage_label, provider_tabs_title
from t3_telemetry.tui import NavigationState, window_start
from t3_telemetry.ui import (
    PROVIDER_STYLES,
    SELECTED_ROW_STYLE,
    _period_cost_text,
    _provider_model_rows,
    activity_range_label,
    boxed,
    build_period_model_table,
    format_measure,
    format_tokens,
    get_status_style,
    kind_bar_line,
    limits_strip,
    magnitude_text,
    period_model_rows,
    period_summary_lines,
    renderable_lines,
    usage_graph_lines,
)
from t3_telemetry.usage import PERIOD_LABELS, UsageReport

SCOPE_PHRASE = {"today": "today's", "week": "this week's", "month": "this month's"}


def effort_cells(report: ReasoningReport | None, unit: str, measure: str) -> dict[tuple[str, str], Text]:
    """Each model's largest multiplier over its baseline effort, or its only level."""
    if report is None:
        return {}

    def ratio_cell(top: float) -> Text:
        style = "green" if top < 0.95 else "red" if top >= 1.5 else "yellow" if top > 1.05 else "dim"
        return Text(f"{top:.2f}×", style=style)

    cells = {}
    provider_top: dict[str, float] = {}
    for entry in report.per_turn if unit == "turn" else report.per_step:
        ratios = [ratio for level in entry.levels if level.level != entry.baseline_level
                  and (ratio := level.cost_ratio if measure == "usd" else level.total_ratio) is not None]
        if ratios:
            top = max(ratios)
            provider_top[entry.provider] = max(top, provider_top.get(entry.provider, top))
            cell = ratio_cell(top)
        elif entry.levels:
            cell = Text(entry.levels[0].level if len(entry.levels) == 1 else "no base", style="dim")
        else:
            continue
        cells[entry.provider, entry.model] = cell
    # A collapsed provider row shows the largest multiplier among its models.
    for provider, top in provider_top.items():
        cells[provider, None] = ratio_cell(top)
    return cells


def _period_body(usage, nav, inner_height, inner_width, now, quota=None, effort=None) -> list[Text]:
    def finish(lines):
        result = list(lines[:inner_height])
        result.extend(Text() for _ in range(max(0, inner_height - len(result))))
        for line in result:
            _fit(line, inner_width)
            line.pad_right(max(0, inner_width - line.cell_len))
        return result

    if usage is None:
        return finish([Text("Loading usage…", style="italic")])
    p = usage.period(nav.period, nav.period_offset, nav.home_provider)
    content_width = max(1, inner_width - 4)
    breakdown = period_summary_lines(p.stats, nav.measure, content_width)
    expanded_rows = period_model_rows(p.stats, expanded=True)
    nav.sync_period_models([row.key for row in expanded_rows if row.key is not None], p.window)
    models_focused = nav.period_focus == "models"
    collapsed_rows = period_model_rows(p.stats, expanded=False)
    # Reserve the Top threads list even when Models is focused.
    remaining = inner_height - 8 - len(breakdown) - 3
    if remaining >= 2:
        breakdown.append(kind_bar_line(kind_values(p.stats, nav.measure), content_width))
        remaining -= 1
    # Quota takes what is left after a three-row graph and the collapsed model table,
    # leaving Top threads at least five rows.
    quota_lines = quota_summary_lines(quota, nav.home_provider, content_width, now)
    quota_room = remaining - 2 - (3 + len(collapsed_rows) + 1) - 2
    quota_lines = quota_lines[:quota_room] if quota_room >= 1 else []
    if quota_lines:
        remaining -= len(quota_lines) + 2

    if models_focused:
        selected = next(i for i, row in enumerate(expanded_rows) if row.key == nav.period_model_key)
        table_room = max(1, remaining - 1)
        show_header = table_room >= 2
        row_budget = table_room - int(show_header)
        start = window_start(len(expanded_rows), selected, nav.period_model_scroll, row_budget)
        nav.period_model_scroll = start
        rows = expanded_rows[start:start + row_budget]
    else:
        graph_min = min(3, max(1, remaining - len(collapsed_rows)))
        table_room = max(0, remaining - graph_min)
        show_header = table_room > len(collapsed_rows)
        row_budget = max(0, table_room - int(show_header))
        rows = _provider_model_rows(p.stats, row_budget, expanded=nav.models_expanded) if row_budget else []
    graph_budget = remaining - len(rows) - int(show_header)
    plot_rows = min(8, max(1, graph_budget - 2))
    graph = usage_graph_lines(p, content_width, plot_rows, now, split=nav.graph_split, measure=nav.measure)
    if graph_budget < 3:
        graph = graph[1:1 + max(0, graph_budget)]
    table = build_period_model_table(rows, nav.measure, content_width, show_header=show_header,
                                     selected=nav.period_model_key if models_focused else None,
                                     effort=effort_cells(effort, nav.reasoning_unit, nav.measure))
    table_lines = renderable_lines(table, content_width) if rows else []

    if not nav.period_model_keys and not any(row.usage for row in expanded_rows):
        table_lines = [Text("No model usage recorded", style="dim italic")]
    top_height = max(2, inner_height - (len(breakdown) + len(graph) + len(table_lines) + 6)
                     - (len(quota_lines) + 2 if quota_lines else 0))
    rows = max(0, top_height - 2)
    threads = p.top(nav.measure)
    ids = [t.thread_id for t in threads]
    selected = ids.index(nav.selected_top_id) if nav.selected_top_id in ids else 0
    start_idx = window_start(len(threads), selected, nav.top_scroll, max(1, rows))
    if not models_focused:
        nav.top_scroll = start_idx
    window = threads[start_idx:start_idx + rows]
    token_labels = [_usage_label(t, nav.measure) for t in window]
    token_w = max((len(x) for x in token_labels), default=0)
    provider_w = min(max((len("+".join(t.providers)) for t in window), default=0), max(0, (content_width - 2) // 3))
    title_w = max(1, content_width - 2 - (2 + provider_w if provider_w else 0) - (2 + token_w))
    thread_lines = []
    for thread, tokens in zip(window, token_labels):
        is_selected = thread.thread_id == nav.selected_top_id
        line = Text("▶ " if is_selected else "  ", style="bold cyan")
        title = _fit(Text(thread.title, style="" if is_selected else get_status_style(thread.status)), title_w)
        title.pad_right(max(0, title_w - title.cell_len))
        line.append_text(title)
        if provider_w:
            providers = Text()
            for i, provider in enumerate(thread.providers):
                if i:
                    providers.append("+", style="dim")
                providers.append(provider, style=PROVIDER_STYLES.get(provider, "dim"))
            _fit(providers, provider_w)
            providers.pad_right(max(0, provider_w - providers.cell_len))
            line.append("  ")
            line.append_text(providers)
        line.append(" " * max(0, content_width - token_w - line.cell_len))
        line.append(" " * (token_w - len(tokens)))
        line.append_text(magnitude_text(tokens))
        if is_selected:
            line.stylize(SELECTED_ROW_STYLE)
        thread_lines.append(line)
    if not threads:
        thread_lines.append(Text("No usage recorded", style="italic"))
    result = []
    note = "tokens" if nav.measure == "tokens" else "est. $"
    if p.stats.cost.unpriced_tokens:
        note += f" · {format_tokens(p.stats.cost.unpriced_tokens)} tokens unpriced"
    result.extend(boxed(breakdown, inner_width, title="Breakdown", note=note))
    result.extend(boxed(graph, inner_width, title="Usage over time", note=nav.graph_split))
    result.extend(boxed(table_lines, inner_width, title="Providers & models", focused=models_focused))
    if quota_lines:
        result.extend(boxed(quota_lines, inner_width, title="Quota", note="live · 5h · week"))
    result.extend(boxed(thread_lines, inner_width, title="Top threads", note=activity_range_label(start_idx, len(window), len(threads)), focused=not models_focused, height=top_height))
    return finish(result)


def period_frame(
    usage: UsageReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    *,
    limits: list[LimitRow] | None = None,
    now: datetime | None = None,
    quota: QuotaReport | None = None,
    effort: ReasoningReport | None = None,
) -> tuple[Text, Panel]:
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()
    p = usage.period(nav.period, nav.period_offset, nav.home_provider) if usage is not None else None
    window_label = p.window.label if p is not None else PERIOD_LABELS[nav.period]
    panel_title = provider_tabs_title(nav)
    if panel_title.cell_len + len(window_label) + 3 <= width - 6:
        panel_title.append("· ", style="dim")
        panel_title.append(window_label, style="bold cyan")
        panel_title.append(" ")
    body_panel = Panel(
        Group(*_period_body(usage, nav, inner_height, inner_width, today, quota, effort)),
        title=panel_title,
        title_align="left",
        box=box.ROUNDED,
        expand=True,
    )
    suffix = f"{today:%a} {today.day} {today:%b}"
    if usage is None and limits is not None:
        return limits_strip(limits, today, width, suffix=suffix), body_panel
    parts = [Text("t3-top", style="bold cyan"), Text(window_label, style="bold")]
    if p is not None:
        start, end = p.window.start, p.window.end - timedelta(days=1)
        date = lambda d: f"{d:%a} {d.day} {d:%b}"
        label = date(start) if nav.period == "today" else f"{start:%B %Y}" if nav.period == "month" else f"{date(start)} – {date(end)}"
        total = Text("Total ", style="dim")
        amount = _period_cost_text(p.stats.cost) if nav.measure == "usd" else magnitude_text(format_measure(p.total_value(nav.measure), nav.measure))
        total.append_text(amount)
        parts.extend([Text(label), total])
    while True:
        header = Text(no_wrap=True)
        for i, part in enumerate(parts):
            if i:
                header.append("  ·  ", style="dim")
            header.append_text(part)
        if header.cell_len + 2 + len(suffix) <= width or len(parts) <= 1:
            break
        parts.pop()
    if header.cell_len + 2 + len(suffix) <= width:
        header.append(" " * (width - header.cell_len - len(suffix)))
        header.append(suffix, style="dim")
    else:
        header.truncate(width, overflow="ellipsis")
        header.pad_right(max(0, width - header.cell_len))
    return header, body_panel
