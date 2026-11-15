"""Period screen body and frame moved from cli.py."""

from __future__ import annotations

from datetime import datetime, timedelta

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from t3_telemetry.limits import LimitRow
from t3_telemetry.screen_common import _fit, _usage_label
from t3_telemetry.tui import NavigationState, window_start
from t3_telemetry.ui import (
    SELECTED_ROW_STYLE,
    activity_range_label,
    breakdown_lines,
    build_provider_model_table,
    format_measure,
    format_tokens,
    get_status_style,
    limits_strip,
    magnitude_text,
    provider_model_row_count,
    section_rule,
    usage_graph_lines,
)
from t3_telemetry.usage import PERIOD_LABELS, PROVIDER_ORDER, UsageReport

SCOPE_PHRASE = {"today": "today's", "week": "this week's", "month": "this month's"}


def _period_body(usage, nav, inner_height, inner_width, now) -> list:
    if usage is None:
        return [Text("Loading usage…", style="italic")]
    p = usage.periods[nav.period]
    start = p.window.start
    end = p.window.end - timedelta(days=1)
    date = lambda d: f"{d:%a} {d.day} {d:%b}"
    label = (date(start) if nav.period == "today" else f"{start:%B %Y}" if nav.period == "month" else f"{date(start)} – {date(end)}")
    header = Text()
    header.append(label, style="bold")
    header.append("  ·  ", style="dim")
    header.append("Total ", style="dim")
    header.append(format_measure(p.total_value(nav.measure), nav.measure), style="bold")
    if nav.measure == "usd":
        header.append(" est.", style="dim")
    block = []
    variants = (
        dict(headline_on=True, legend="detailed", kpis_on=True),
        dict(headline_on=True, legend="compact", kpis_on=True),
        dict(headline_on=True, legend="compact", kpis_on=False),
        dict(headline_on=False, legend="compact", kpis_on=False),
        dict(headline_on=False, legend="none", kpis_on=False),
    )
    min_pm_rows = provider_model_row_count(p.stats, len(p.by_provider)) or 1
    thinking_lines = int(p.stats.thinking_tokens > 0)
    rest_min = 12 + min_pm_rows + thinking_lines
    for variant in variants:
        lines = breakdown_lines(p.stats, nav.measure, inner_width, scope=SCOPE_PHRASE[nav.period], **variant)
        if 1 + len(lines) + rest_min <= inner_height:
            block = [section_rule("Breakdown", inner_width, note="tokens" if nav.measure == "tokens" else "est. $"), *lines]
            break
    inner_height_rest = inner_height - len(block)
    plot_rows = 4 if inner_height_rest <= 24 else (6 if inner_height_rest <= 34 else 8)
    graph = usage_graph_lines(p, inner_width, plot_rows, now, split=nav.graph_split, measure=nav.measure)
    if 1 + 1 + len(graph) + 1 + 1 + thinking_lines + min_pm_rows + 4 > inner_height_rest:
        plot_rows = 3
        graph = usage_graph_lines(p, inner_width, plot_rows, now, split=nav.graph_split, measure=nav.measure)
    show_header = 1 + 1 + len(graph) + 1 + 1 + thinking_lines + min_pm_rows + 4 <= inner_height_rest
    fixed_lines = 1 + 1 + 1 + int(show_header) + thinking_lines + 1
    expanded = nav.models_expanded
    pm_rows = max(min_pm_rows, min(provider_model_row_count(p.stats, 10**6, expanded), inner_height_rest - len(graph) - fixed_lines - 3))
    pm_rows = provider_model_row_count(p.stats, pm_rows, expanded)  # rows actually drawn; a collapsed group can leave the cap unused
    table = build_provider_model_table(p.stats, nav.measure, inner_width, max_rows=pm_rows, show_header=show_header, expanded=expanded)
    thinking_line = None
    if p.stats.thinking_tokens > 0:
        entries = [f"Thinking {format_tokens(p.stats.thinking_tokens)} (included in output)"]
        for prov in PROVIDER_ORDER:
            n = p.stats.provider_thinking.get(prov, 0)
            if n > 0:
                entries.append(f"{prov} {format_tokens(n)}")
        for prov, n in p.stats.provider_thinking.items():
            if prov not in PROVIDER_ORDER and n > 0:
                entries.append(f"{prov} {format_tokens(n)}")
        thinking_line = _fit(Text(" · ".join(entries), style="dim"), inner_width)
    threads = p.top(nav.measure)
    rows = max(1, inner_height_rest - (len(graph) + fixed_lines + pm_rows))
    ids = [t.thread_id for t in threads]
    selected = ids.index(nav.selected_top_id) if nav.selected_top_id in ids else 0
    start_idx = window_start(len(threads), selected, nav.top_scroll, rows)
    nav.top_scroll = start_idx
    window = threads[start_idx:start_idx + rows]
    result = [header, *block, section_rule("Usage over time", inner_width), *graph, section_rule("Providers & models", inner_width), table]
    if thinking_line is not None:
        result.append(thinking_line)
    result.append(section_rule("Top threads", inner_width, note=activity_range_label(start_idx, len(window), len(threads)), focused=True))
    # Fixed provider and token columns so titles all end at the same place.
    provider_labels = ["+".join(t.providers) for t in window]
    token_labels = [_usage_label(t, nav.measure) for t in window]
    token_w = max((len(x) for x in token_labels), default=0)
    provider_w = min(max((len(x) for x in provider_labels), default=0), max(0, (inner_width - 2) // 3))
    title_w = max(1, inner_width - 2 - (2 + provider_w) - (2 + token_w))
    for thread, providers, tokens in zip(window, provider_labels, token_labels):
        is_selected = thread.thread_id == nav.selected_top_id
        line = Text("▶ " if is_selected else "  ", style="bold cyan")
        title = _fit(Text(thread.title, style="" if is_selected else get_status_style(thread.status)), title_w)
        line.append_text(title)
        line.append(" " * (title_w - title.cell_len))
        line.append_text(_fit(Text("  " + providers, style="" if is_selected else "dim"), 2 + provider_w) if provider_w else Text())
        line.append(" " * max(0, inner_width - token_w - line.cell_len))
        line.append(" " * (token_w - len(tokens)))
        line.append_text(magnitude_text(tokens))
        if is_selected:
            line.stylize(SELECTED_ROW_STYLE)
        result.append(_fit(line, inner_width))
    if not threads:
        result.append(Text("No usage recorded", style="italic"))
    return result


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
    body_panel = Panel(
        Group(*_period_body(usage, nav, inner_height, inner_width, today)),
        title=Text(PERIOD_LABELS[nav.period], style="bold cyan"),
        box=box.ROUNDED,
        expand=True,
    )
    # "%-d" (no zero padding) is not portable, so the day goes in separately.
    header = limits_strip(limits, today, width, suffix=f"{today:%a} {today.day} {today:%b}")
    return header, body_panel
