"""Period screen body and frame moved from cli.py."""

from __future__ import annotations

from datetime import datetime, timedelta

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from t3_telemetry.limits import LimitRow
from t3_telemetry.screen_common import _fit, _usage_label, provider_tabs_title, scope_phrase
from t3_telemetry.tui import NavigationState, window_start
from t3_telemetry.ui import (
    PROVIDER_STYLES,
    SELECTED_ROW_STYLE,
    activity_range_label,
    boxed,
    breakdown_lines,
    build_provider_model_table,
    format_measure,
    format_tokens,
    get_status_style,
    limits_strip,
    magnitude_text,
    provider_model_row_count,
    renderable_lines,
    usage_graph_lines,
)
from t3_telemetry.usage import PERIOD_LABELS, PROVIDER_ORDER, UsageReport

SCOPE_PHRASE = {"today": "today's", "week": "this week's", "month": "this month's"}


def _period_body(usage, nav, inner_height, inner_width, now) -> list[Text]:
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
    variants = (
        dict(headline_on=True, legend="detailed", kpis_on=True),
        dict(headline_on=True, legend="compact", kpis_on=True),
        dict(headline_on=True, legend="compact", kpis_on=False),
        dict(headline_on=False, legend="compact", kpis_on=False),
        dict(headline_on=False, legend="none", kpis_on=False),
    )
    expanded = nav.models_expanded
    min_pm = max(1, provider_model_row_count(p.stats, len(p.by_provider), expanded))
    # Four pairs of borders, a five-line graph, provider rows, and three thread rows.
    reserve = 8 + 5 + min_pm + 3
    breakdown = []
    for variant in variants:
        lines = breakdown_lines(p.stats, nav.measure, content_width, scope=scope_phrase(nav.period, nav.period_offset), **variant)
        breakdown = lines
        if len(lines) + reserve <= inner_height:
            break

    remaining = max(0, inner_height - 8 - len(breakdown) - 3)
    plot_rows = min(8, max(1, remaining - min_pm - 2))
    graph = usage_graph_lines(p, content_width, plot_rows, now, split=nav.graph_split, measure=nav.measure)
    available_pm = max(0, remaining - len(graph))
    show_header = available_pm > min_pm
    pm_cap = max(0, available_pm - int(show_header))
    pm_rows = provider_model_row_count(p.stats, pm_cap, expanded)
    table = build_provider_model_table(p.stats, nav.measure, content_width, max_rows=pm_rows, show_header=show_header, expanded=expanded)
    table_lines = renderable_lines(table, content_width) if pm_rows or show_header else []

    thinking_footer = Text()
    if p.stats.thinking_tokens > 0:
        entries = [f"Thinking {format_tokens(p.stats.thinking_tokens)} (included in output)"]
        for prov in [*PROVIDER_ORDER, *(provider for provider in p.stats.provider_thinking if provider not in PROVIDER_ORDER)]:
            n = p.stats.provider_thinking.get(prov, 0)
            if n > 0:
                entries.append(f"{prov} {format_tokens(n)}")
        thinking_footer = Text(" · ".join(entries), style="dim")

    top_height = max(2, inner_height - (len(breakdown) + len(graph) + len(table_lines) + 6))
    rows = max(0, top_height - 2)
    threads = p.top(nav.measure)
    ids = [t.thread_id for t in threads]
    selected = ids.index(nav.selected_top_id) if nav.selected_top_id in ids else 0
    start_idx = window_start(len(threads), selected, nav.top_scroll, max(1, rows))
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
        line.append_text(magnitude_text(tokens, is_total=True))
        if is_selected:
            line.stylize(SELECTED_ROW_STYLE)
        thread_lines.append(line)
    if not threads:
        thread_lines.append(Text("No usage recorded", style="italic"))
    result = []
    result.extend(boxed(breakdown, inner_width, title="Breakdown", note="tokens" if nav.measure == "tokens" else "est. $"))
    result.extend(boxed(graph, inner_width, title="Usage over time", note=nav.graph_split))
    result.extend(boxed(table_lines, inner_width, title="Providers & models", footer=thinking_footer))
    result.extend(boxed(thread_lines, inner_width, title="Top threads", note=activity_range_label(start_idx, len(window), len(threads)), focused=True, height=top_height))
    return finish(result)


def period_frame(
    usage: UsageReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    *,
    limits: list[LimitRow] | None = None,
    now: datetime | None = None,
) -> tuple[Text, Panel]:
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()
    p = usage.period(nav.period, nav.period_offset, nav.home_provider) if usage is not None else None
    window_label = p.window.label if p is not None else PERIOD_LABELS[nav.period]
    panel_title = provider_tabs_title(nav)
    panel_title.append("· ", style="dim")
    panel_title.append(window_label, style="bold cyan")
    panel_title.append(" ")
    body_panel = Panel(
        Group(*_period_body(usage, nav, inner_height, inner_width, today)),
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
        total = Text("Total ", style="bold")
        total.append_text(magnitude_text(format_measure(p.total_value(nav.measure), nav.measure), is_total=True))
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
