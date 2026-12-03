"""Usage page renderer: Breakdown, Usage over time, Providers & models, and Activity heatmap | Highlights."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from t3_telemetry.insights import _usd as format_usd, kind_values
from t3_telemetry.providers import family_label
from t3_telemetry.ui import (
    CHART_AQUA,
    CHART_BLUE,
    CHART_NEUTRAL,
    CHART_VIOLET,
    CHART_YELLOW,
    HEADER_SEP,
    PROVIDER_SHAPES,
    PROVIDER_STYLES,
    _period_cost_text,
    boxed,
    build_period_model_table,
    format_measure,
    format_tokens,
    header_right_badge,
    hstack,
    kind_bar_line,
    magnitude_text,
    period_model_rows,
    period_speed_lines,
    period_summary_lines,
    provider_shape,
    renderable_lines,
    usage_graph_lines,
)
from t3_telemetry.usage import (
    PERIOD_LABELS,
    ROLLING_PERIODS,
    HeatmapData,
    PaceHighlights,
    PeriodUsage,
    UsageReport,
)

if TYPE_CHECKING:
    from t3_telemetry.tui import NavigationState

TOKEN_STYLE = f"bold {CHART_AQUA}"
COST_STYLE = f"bold {CHART_YELLOW}"
MUTED_STYLE = CHART_NEUTRAL
DIM_STYLE = "#6c6c6c"
RULE_STYLE = "#4e4e4e"

HEATMAP_SHADES: tuple[str, ...] = (
    "#2a2f33",
    "#1e4d3b",
    "#2d7a5b",
    "#43b581",
    "#5fd7af",
)
FUTURE_CELL_STYLE = "#4e4e4e"
WEEKDAY_LABELS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _fit(line: Text, width: int) -> Text:
    """Return a copy of ``line`` truncated/padded to exact ``width`` with ``no_wrap=True``."""
    out = line.copy()
    out.no_wrap = True
    if width <= 0:
        return Text("", no_wrap=True)
    if out.cell_len > width:
        out.truncate(width, overflow="ellipsis")
    if out.cell_len < width:
        out.pad_right(width - out.cell_len)
    return out


def _lr_line(left: Text, right: Text, width: int, min_gap: int = 1) -> Text:
    """Place ``left`` and ``right`` on one line of exact ``width``, truncating ``left`` if needed."""
    out = Text(no_wrap=True)
    if width <= 0:
        return out
    r = right.copy()
    if r.cell_len > width:
        r.truncate(width, overflow="ellipsis")
        return _fit(r, width)
    avail_left = width - r.cell_len - min_gap
    if avail_left <= 0:
        return _fit(r, width)
    l = left.copy()
    if l.cell_len > avail_left:
        l.truncate(avail_left, overflow="ellipsis")
    gap = max(min_gap, width - l.cell_len - r.cell_len)
    out.append_text(l)
    out.append(" " * gap)
    out.append_text(r)
    return _fit(out, width)


def _half_cell_bar(pct: float, width: int, fill_style: str) -> Text:
    """Render a sleek half-cell progress bar using ``━``, ``╸``, and ``─``."""
    if width <= 0:
        return Text("")
    clamped = max(0.0, min(100.0, pct))
    halves = round(clamped / 100.0 * width * 2)
    full = halves // 2
    half = halves % 2
    empty = max(0, width - full - half)
    bar = Text()
    if full:
        bar.append("━" * full, style=fill_style)
    if half:
        bar.append("╸", style=fill_style)
    if empty:
        bar.append("─" * empty, style=RULE_STYLE)
    return bar


def _section_rule(title: str, width: int) -> Text:
    out = Text(no_wrap=True)
    out.append(title, style="bold")
    rem = width - out.cell_len - 1
    if rem > 0:
        out.append(" ")
        out.append("─" * rem, style=RULE_STYLE)
    return _fit(out, width)


def _heatmap_shade(tokens: int, thresholds: tuple[int, ...]) -> str:
    if tokens <= 0 or len(thresholds) < 3:
        return HEATMAP_SHADES[0]
    if tokens <= thresholds[0]:
        return HEATMAP_SHADES[1]
    if tokens <= thresholds[1]:
        return HEATMAP_SHADES[2]
    if tokens <= thresholds[2]:
        return HEATMAP_SHADES[3]
    return HEATMAP_SHADES[4]


def _heatmap_body(hm: HeatmapData, iw: int, min_rows: int = 0) -> list[Text]:
    end_date = hm.end_date
    week_end = end_date + timedelta(days=(6 - end_date.weekday()))
    hm_start = end_date - timedelta(days=max(1, hm.days) - 1)
    first_monday = hm_start - timedelta(days=hm_start.weekday())
    needed_weeks = ((week_end - first_monday).days // 7) + 1
    num_weeks = min(needed_weeks, max(4, (iw - 4) // 2))
    grid_start = week_end - timedelta(days=num_weeks * 7 - 1)

    totals_by_date = dict(hm.daily_totals)

    # Month header aligned over first Monday of each month.
    month_starts: list[tuple[int, str]] = []
    for col in range(num_weeks):
        mon = grid_start + timedelta(days=col * 7)
        if col == 0 or mon.month != (grid_start + timedelta(days=(col - 1) * 7)).month:
            month_starts.append((col, f"{mon:%b}"))
    if len(month_starts) >= 2 and month_starts[0][0] == 0 and month_starts[1][0] == 1:
        month_starts = month_starts[1:]

    grid_chars = [" "] * (num_weeks * 2)
    last_end = -1
    for col, label in month_starts:
        pos = col * 2
        if pos <= last_end:
            continue
        if pos + len(label) <= len(grid_chars):
            for j, ch in enumerate(label):
                grid_chars[pos + j] = ch
            last_end = pos + len(label)
    header_line = Text("    " + "".join(grid_chars), style=MUTED_STYLE, no_wrap=True)

    rows: list[Text] = [_fit(header_line, iw)]
    for wd in range(7):
        line = Text(no_wrap=True)
        line.append(f"{WEEKDAY_LABELS[wd]} ", style=MUTED_STYLE)
        for col in range(num_weeks):
            d = grid_start + timedelta(days=col * 7 + wd)
            if d > end_date:
                line.append("□ ", style=FUTURE_CELL_STYLE)
            else:
                tok = totals_by_date.get(d, 0)
                line.append("■ ", style=_heatmap_shade(tok, hm.thresholds))
        rows.append(_fit(line, iw))

    footer: Text | None = None
    if hm.longest_streak > 0:
        left_f = Text(no_wrap=True)
        left_f.append(f"{hm.current_streak}d", style=TOKEN_STYLE if hm.current_streak > 0 else MUTED_STYLE)
        left_f.append(f" streak (best {hm.longest_streak}d)", style=MUTED_STYLE)
        right_f = Text(no_wrap=True)
        if hm.busiest_weekday is not None:
            right_f.append("busiest ", style=MUTED_STYLE)
            right_f.append(WEEKDAY_LABELS[hm.busiest_weekday], style="bold")
        footer = _lr_line(left_f, right_f, iw)

    # Pin footer to bottom if extra vertical space is available.
    if footer is not None:
        target = max(min_rows, len(rows) + 2)
        while len(rows) < target - 1:
            rows.append(_fit(Text(""), iw))
        rows.append(footer)
    return rows


def _highlights_body(pace: PaceHighlights, iw: int) -> list[Text]:
    label_w = 13
    heading_label = pace.window_label or f"{pace.window_days} days"
    lines: list[Text] = [_section_rule(f"Pace ({heading_label})", iw)]

    def _kv(label: str, value: Text) -> Text:
        row = Text(no_wrap=True)
        row.append(f"{label:<{label_w}}", style=MUTED_STYLE)
        row.append_text(value)
        return _fit(row, iw)

    # Daily avg
    if pace.active_days > 0:
        avg_val = Text(no_wrap=True)
        avg_val.append(format_tokens(pace.daily_avg_tokens), style=TOKEN_STYLE)
        if pace.daily_avg_usd > 0.0:
            avg_val.append(f"  ~{format_usd(pace.daily_avg_usd)}", style=COST_STYLE)
        avg_val.append("  per active day", style=MUTED_STYLE)
    else:
        avg_val = Text("—", style=DIM_STYLE)
    lines.append(_kv("Daily avg", avg_val))

    # Cost per 1M
    if pace.cost_per_1m_usd is not None:
        cpm_val = Text(f"~{format_usd(pace.cost_per_1m_usd)}", style=COST_STYLE)
    else:
        cpm_val = Text("—", style=DIM_STYLE)
    lines.append(_kv("Cost per 1M", cpm_val))

    # Busiest day
    if pace.busiest_date is not None and pace.busiest_tokens > 0:
        b_val = Text(no_wrap=True)
        b_val.append(format_tokens(pace.busiest_tokens), style=TOKEN_STYLE)
        if pace.busiest_usd > 0.0:
            b_val.append(f"  ~{format_usd(pace.busiest_usd)}", style=COST_STYLE)
        bd = pace.busiest_date
        b_val.append(f"  {bd:%a} {bd.day} {bd:%b}", style=MUTED_STYLE)
    else:
        b_val = Text("—", style=DIM_STYLE)
    lines.append(_kv("Busiest", b_val))

    # Active days
    act_pct = round(pace.active_days / pace.window_days * 100) if pace.window_days > 0 else 0
    act_val = Text(no_wrap=True)
    act_val.append(f"{pace.active_days}/{pace.window_days}", style="bold")
    act_val.append(f"  {act_pct}% of days", style=MUTED_STYLE)
    lines.append(_kv("Active days", act_val))

    # Spacer + Mix section
    lines.append(_fit(Text(""), iw))
    lines.append(_section_rule("Mix", iw))

    bar_w = max(8, min(20, iw - label_w - 7))
    for label, pct, style in (
        ("Cache hit", pace.cache_hit_pct, CHART_AQUA),
        ("Subagents", pace.subagent_share_pct, CHART_VIOLET),
    ):
        if pct is None:
            lines.append(_kv(label, Text("—", style=DIM_STYLE)))
        else:
            val = Text(no_wrap=True)
            val.append(f"{round(pct):>3d}%  ", style=style)
            val.append_text(_half_cell_bar(pct, bar_w, style))
            lines.append(_kv(label, val))

    return lines


def _render_bottom_row(heatmap: HeatmapData, pace: PaceHighlights, width: int) -> list[Text]:
    right_w = (width - 1) // 2
    left_w = width - 1 - right_w
    side_by_side = width >= 90 and ((left_w - 4 - 4) // 2) >= 12

    if side_by_side:
        hi_body = _highlights_body(pace, max(1, right_w - 4))
        hm_body = _heatmap_body(heatmap, max(1, left_w - 4), min_rows=len(hi_body))
        card_h = max(len(hm_body), len(hi_body)) + 2
        hm_box = boxed(hm_body, left_w, title="Activity heatmap", focused=False, height=card_h)
        hi_box = boxed(hi_body, right_w, title="Highlights", focused=False, height=card_h)
        return hstack([hm_box, hi_box], [left_w, right_w], gap=1)

    iw = max(1, width - 4)
    hm_box = boxed(_heatmap_body(heatmap, iw), width, title="Activity heatmap", focused=False)
    hi_box = boxed(_highlights_body(pace, iw), width, title="Highlights", focused=False)
    return [*hm_box, *hi_box]


def _period_range_label(period_key: str, p: PeriodUsage) -> str:
    date_fmt = lambda d: f"{d:%a} {d.day} {d:%b}"
    dt_fmt = lambda d: f"{d:%a} {d.day} {d:%b} {d:%H:%M}"
    if period_key == "lifetime":
        return "all time"
    if period_key == "today":
        return date_fmt(p.window.start)
    if period_key == "month":
        return f"{p.window.start:%B %Y}"
    if period_key == "24h":
        return f"{dt_fmt(p.window.start)} – {dt_fmt(p.window.end)}"
    if period_key in ROLLING_PERIODS:
        return f"{date_fmt(p.window.start)} – {date_fmt(p.window.end)}"
    return f"{date_fmt(p.window.start)} – {date_fmt(p.window.end - timedelta(days=1))}"


def usage_page_lines(
    period: PeriodUsage,
    heatmap: HeatmapData,
    pace: PaceHighlights,
    nav: NavigationState,
    inner_height: int,
    inner_width: int,
    now: datetime,
) -> list[Text]:
    """Build the 4 Usage sections: Breakdown, Usage over time, Providers & models, Heatmap | Highlights."""
    if inner_width <= 0:
        return []
    content_width = max(1, inner_width - 4)

    # 1. Breakdown box
    breakdown_content: list[Text] = [
        kind_bar_line(kind_values(period.stats, nav.measure), content_width),
        *period_summary_lines(period.stats, nav.measure, content_width),
        *period_speed_lines(period.stats, nav.measure, content_width),
    ]
    b_note = "tokens" if nav.measure == "tokens" else "est. $"
    if period.stats.cost.unpriced_tokens:
        b_note += f" · {format_tokens(period.stats.cost.unpriced_tokens)} tokens unpriced"
    breakdown_box = boxed(breakdown_content, inner_width, title="Breakdown", note=b_note, focused=False)

    # 3. Providers & models box
    rows = period_model_rows(period.stats, expanded=nav.models_expanded, measure=nav.measure)
    if not any(r.usage for r in rows):
        table_lines = [Text("No usage recorded", style="dim italic")]
    else:
        table = build_period_model_table(rows, nav.measure, content_width, show_header=True)
        table_lines = renderable_lines(table, content_width)
    pm_note = "est. $" if nav.measure == "usd" else "tokens"
    models_box = boxed(table_lines, inner_width, title="Providers & models", note=pm_note, focused=False)

    # 4. Activity heatmap | Highlights row
    bottom_row = _render_bottom_row(heatmap, pace, inner_width)

    # 2. Usage over time stacked bar chart, sized so all 4 sections fit at 110x61 without scroll
    other_lines = len(breakdown_box) + len(models_box) + len(bottom_row)
    avail_for_graph = inner_height - other_lines - 4  # 2 box borders + 1 legend + 1 x-axis
    plot_rows = max(4, min(10, avail_for_graph))
    graph_content = usage_graph_lines(
        period,
        content_width,
        plot_rows,
        now,
        split=nav.graph_split,
        measure=nav.measure,
    )
    graph_box = boxed(graph_content, inner_width, title="Usage over time", note=nav.graph_split, focused=False)

    all_lines = [*breakdown_box, *graph_box, *models_box, *bottom_row]
    return [_fit(line, inner_width) for line in all_lines]


def render_usage_body(
    usage: UsageReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    now: datetime,
) -> tuple[list[Text], int]:
    """Slice and pad the Usage page to ``height x width``, returning ``(lines, max_scroll)``."""
    if height <= 0 or width <= 0:
        return ([], 0)
    if usage is None:
        all_lines = [
            _fit(line, width)
            for line in boxed([Text("Loading usage…", style=MUTED_STYLE)], width, title="Usage", focused=False)
        ]
    else:
        period = usage.period(nav.selected_period, nav.period_offset, nav.home_provider)
        heatmap = usage.activity_heatmap(nav.home_provider, now)
        pace = usage.pace_highlights(period, now)
        all_lines = usage_page_lines(period, heatmap, pace, nav, height, width, now)

    max_scroll = max(0, len(all_lines) - height)
    clamped_scroll = max(0, min(nav.usage_scroll, max_scroll))
    visible = all_lines[clamped_scroll : clamped_scroll + height]
    result = [_fit(line, width) for line in visible]
    while len(result) < height:
        result.append(Text(" " * width, no_wrap=True))
    return result, max_scroll


def usage_frame(
    usage: UsageReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    *,
    now: datetime | None = None,
) -> tuple[Text, Panel]:
    """Render the top-level Usage screen header and bordered dashboard panel."""
    inner_height = max(1, height - 5)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()

    lines, max_scroll = render_usage_body(usage, nav, inner_height, inner_width, today)
    nav.usage_max_scroll = max_scroll
    nav.usage_scroll = max(0, min(nav.usage_scroll, max_scroll))

    period_key = nav.selected_period
    mode_label = "Rolling" if nav.window_mode == "rolling" else "Calendar"
    p = usage.period(period_key, nav.period_offset, nav.home_provider) if usage is not None else None
    window_label = p.window.label if p is not None else PERIOD_LABELS.get(period_key, period_key)

    parts = [
        Text("t3-top", style="bold cyan"),
        Text(mode_label, style="dim"),
        Text(window_label, style="bold"),
    ]
    if p is not None:
        parts.append(Text(_period_range_label(period_key, p), style="bold"))
        total = Text("Total ", style="bold")
        amount = (
            _period_cost_text(p.stats.cost, p.stats.tokens)
            if nav.measure == "usd"
            else magnitude_text(format_measure(p.total_value(nav.measure), nav.measure))
        )
        total.append_text(amount)
        parts.append(total)
    if nav.home_provider != "all":
        fam = family_label(nav.home_provider)
        parts.append(Text(f"{provider_shape(fam)} {fam}", style=PROVIDER_STYLES.get(fam, "cyan")))

    right = header_right_badge(today, nav.flash_message)
    while True:
        header = Text(no_wrap=True)
        for i, part in enumerate(parts):
            if i:
                header.append(HEADER_SEP, style="dim")
            header.append_text(part)
        if header.cell_len + 2 + right.cell_len <= width or len(parts) <= 1:
            break
        parts.pop()
    if header.cell_len + 2 + right.cell_len <= width:
        header.append(" " * (width - header.cell_len - right.cell_len))
        header.append_text(right)
    else:
        header.truncate(width, overflow="ellipsis")
        header.pad_right(max(0, width - header.cell_len))

    body_panel = Panel(
        Group(*lines),
        border_style="dim",
        box=box.ROUNDED,
        expand=True,
    )
    return header, body_panel
