"""3-row multi-provider Usage dashboard renderer."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Sequence

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from t3_telemetry.insights import _usd as format_usd
from t3_telemetry.providers import family_label
from t3_telemetry.ui import (
    CHART_AQUA,
    CHART_BLUE,
    CHART_NEUTRAL,
    CHART_ORANGE,
    CHART_VIOLET,
    CHART_YELLOW,
    HEADER_SEP,
    PROVIDER_STYLES,
    boxed,
    format_tokens,
    header_right_badge,
    hstack,
    short_model,
)
from t3_telemetry.usage import (
    HeatmapData,
    ModelDashboardRow,
    PaceHighlights,
    SpanUsageRow,
    UsageDashboardData,
    UsageReport,
    WindowSummary,
)

if TYPE_CHECKING:
    from t3_telemetry.tui import NavigationState

PROVIDER_GLYPHS: dict[str, str] = {
    "Antigravity": "◆",
    "Claude": "●",
    "Codex": "▲",
    "Other": "○",
}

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

_MAX_MODEL_ROWS = 10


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


def _cost_text(
    usd: float,
    pricing_state: str,
    total_tokens: int,
    *,
    zero_dash: bool = True,
    bold: bool = True,
) -> Text:
    if total_tokens <= 0 and zero_dash:
        return Text("—", style=DIM_STYLE)
    if pricing_state == "all_unpriced":
        return Text("unpriced", style=DIM_STYLE)
    label = f"~{format_usd(usd)}"
    if pricing_state == "partial":
        label += "+"
    return Text(label, style=COST_STYLE if bold else CHART_YELLOW)


def _format_span_dates(start: date, end: date) -> str:
    if start == end:
        return f"{start.day} {start:%b}"
    if start.month == end.month and start.year == end.year:
        return f"{start.day}–{end.day} {end:%b}"
    return f"{start.day} {start:%b}–{end.day} {end:%b}"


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


def _cache_hit_line(pct: float | None, width: int) -> Text:
    out = Text(no_wrap=True)
    if pct is None or pct <= 0.0:
        out.append("○ no cache", style=MUTED_STYLE)
    else:
        style = CHART_AQUA if pct >= 50.0 else CHART_BLUE
        out.append("● ", style=style)
        out.append(f"{round(pct)}% cache hit", style=style)
    return _fit(out, width)


def _render_kpi_row(data: UsageDashboardData, width: int) -> list[Text]:
    items: tuple[tuple[str, WindowSummary], ...] = (
        ("Today", data.today),
        ("Last 7d", data.last_7d),
        ("Last 30d", data.last_30d),
    )
    if width < 74:
        iw = max(1, width - 4)
        rows: list[Text] = []
        for label, summary in items:
            left = Text(no_wrap=True)
            left.append(f"{label:<8} ", style=MUTED_STYLE)
            tok_style = TOKEN_STYLE if summary.total_tokens > 0 else DIM_STYLE
            left.append(format_tokens(summary.total_tokens), style=tok_style)
            right = _cost_text(summary.cost_usd, summary.pricing_state, summary.total_tokens)
            if iw >= 42 and summary.cache_hit_pct is not None and summary.cache_hit_pct > 0:
                hit_style = CHART_AQUA if summary.cache_hit_pct >= 50.0 else CHART_BLUE
                right_with_hit = Text(no_wrap=True)
                right_with_hit.append(f"{round(summary.cache_hit_pct)}% hit  ", style=hit_style)
                right_with_hit.append_text(right)
                right = right_with_hit
            rows.append(_lr_line(left, right, iw))
        return boxed(rows, width, title="Summary", focused=False)

    avail = width - 2
    base, rem = divmod(avail, 3)
    widths = [base + (1 if i < rem else 0) for i in range(3)]
    min_inner = min(widths) - 4

    in_out_texts = [
        f"{format_tokens(s.prompt_tokens)} in · {format_tokens(s.output_tokens)} out"
        for _, s in items
    ]
    split_in_out = any(len(txt) > min_inner for txt in in_out_texts)
    card_height = 6 if split_in_out else 5

    cards: list[list[Text]] = []
    for (title, summary), card_w, io_text in zip(items, widths, in_out_texts):
        iw = max(1, card_w - 4)
        tok_text = Text(
            format_tokens(summary.total_tokens),
            style=TOKEN_STYLE if summary.total_tokens > 0 else DIM_STYLE,
        )
        cost_t = _cost_text(summary.cost_usd, summary.pricing_state, summary.total_tokens)
        line1 = _lr_line(tok_text, cost_t, iw)
        body: list[Text] = [line1]
        if split_in_out:
            body.append(_fit(Text(f"{format_tokens(summary.prompt_tokens)} in", style=MUTED_STYLE), iw))
            body.append(_fit(Text(f"{format_tokens(summary.output_tokens)} out", style=MUTED_STYLE), iw))
        else:
            body.append(_fit(Text(io_text, style=MUTED_STYLE), iw))
        body.append(_cache_hit_line(summary.cache_hit_pct, iw))
        cards.append(boxed(body, card_w, title=title, focused=False, height=card_height))
    return hstack(cards, widths, gap=1)


def _format_share(share_pct: float) -> str:
    if share_pct <= 0.0:
        return "0%"
    if share_pct < 1.0:
        return "<1%"
    return f"{round(share_pct)}%"


def _models_body(models: Sequence[ModelDashboardRow], iw: int) -> list[Text]:
    total_w = 7
    share_w = 6
    cost_w = 9 if iw >= 42 else 8
    fixed = total_w + share_w + cost_w + 3  # 3 single-space separators
    name_w = max(8, iw - fixed)

    def _row_line(
        left: Text,
        tot: Text,
        share: Text,
        cost: Text,
    ) -> Text:
        out = Text(no_wrap=True)
        l = left.copy()
        if l.cell_len > name_w:
            l.truncate(name_w, overflow="ellipsis")
        if l.cell_len < name_w:
            l.pad_right(name_w - l.cell_len)
        out.append_text(l)
        for col_t, col_w in ((tot, total_w), (share, share_w), (cost, cost_w)):
            out.append(" ")
            c = col_t.copy()
            if c.cell_len > col_w:
                c.truncate(col_w, overflow="ellipsis")
            if c.cell_len < col_w:
                out.append(" " * (col_w - c.cell_len))
            out.append_text(c)
        return _fit(out, iw)

    header = _row_line(
        Text("Model", style=MUTED_STYLE),
        Text("Total", style=MUTED_STYLE),
        Text("Share", style=MUTED_STYLE),
        Text("Cost", style=MUTED_STYLE),
    )
    rule = Text("─" * iw, style=RULE_STYLE, no_wrap=True)
    lines: list[Text] = [header, rule]

    if not models:
        lines.append(_fit(Text("No model usage in this window.", style=DIM_STYLE), iw))
    else:
        shown = models[:_MAX_MODEL_ROWS] if len(models) <= _MAX_MODEL_ROWS else models[: _MAX_MODEL_ROWS - 1]
        for row in shown:
            glyph = PROVIDER_GLYPHS.get(row.family, "○")
            label = short_model(row.model)
            if row.active:
                left = Text(no_wrap=True)
                left.append(glyph, style=PROVIDER_STYLES.get(row.family, CHART_NEUTRAL))
                left.append(f" {label}")
                tot_t = Text(format_tokens(row.total_tokens), style=TOKEN_STYLE)
                share_t = Text(_format_share(row.share_pct), style=MUTED_STYLE)
                cost_t = _cost_text(row.cost_usd, row.pricing_state, row.total_tokens)
            else:
                left = Text(f"{glyph} {label}", style=DIM_STYLE, no_wrap=True)
                tot_t = Text("—", style=DIM_STYLE)
                share_t = Text("—", style=DIM_STYLE)
                cost_t = Text("—", style=DIM_STYLE)
            lines.append(_row_line(left, tot_t, share_t, cost_t))

        if len(models) > _MAX_MODEL_ROWS:
            extra = len(models) - len(shown)
            lines.append(_fit(Text(f"+{extra} more", style=MUTED_STYLE), iw))

    # Totals footer
    active_rows = [r for r in models if r.active]
    sum_tokens = sum(r.total_tokens for r in active_rows)
    sum_usd = sum(r.cost_usd for r in active_rows)
    if sum_tokens == 0:
        tot_state = "known"
    elif all(r.pricing_state == "all_unpriced" for r in active_rows):
        tot_state = "all_unpriced"
    elif any(r.pricing_state in ("partial", "all_unpriced") for r in active_rows):
        tot_state = "partial"
    else:
        tot_state = "known"

    lines.append(rule.copy())
    lines.append(
        _row_line(
            Text("Total", style="bold"),
            Text(format_tokens(sum_tokens), style=TOKEN_STYLE if sum_tokens > 0 else DIM_STYLE),
            Text("100%" if sum_tokens > 0 else "—", style="bold" if sum_tokens > 0 else DIM_STYLE),
            _cost_text(sum_usd, tot_state, sum_tokens),
        )
    )
    return lines


def _breakdown_body(spans: Sequence[SpanUsageRow], iw: int) -> list[Text]:
    show_io = iw >= 44
    total_w = 7
    io_w = 7
    cost_w = 9 if iw >= 42 else 8

    if show_io:
        fixed = total_w + io_w + io_w + cost_w + 4
        date_w = max(8, iw - fixed)
    else:
        fixed = total_w + cost_w + 2
        date_w = max(10, iw - fixed)

    def _row_line(
        date_t: Text,
        tot: Text,
        inp: Text | None,
        out_t: Text | None,
        cost: Text,
    ) -> Text:
        out = Text(no_wrap=True)
        d = date_t.copy()
        if d.cell_len > date_w:
            d.truncate(date_w, overflow="ellipsis")
        if d.cell_len < date_w:
            d.pad_right(date_w - d.cell_len)
        out.append_text(d)
        cols: list[tuple[Text, int]] = [(tot, total_w)]
        if show_io and inp is not None and out_t is not None:
            cols.extend([(inp, io_w), (out_t, io_w)])
        cols.append((cost, cost_w))
        for col_t, col_w in cols:
            out.append(" ")
            c = col_t.copy()
            if c.cell_len > col_w:
                c.truncate(col_w, overflow="ellipsis")
            if c.cell_len < col_w:
                out.append(" " * (col_w - c.cell_len))
            out.append_text(c)
        return _fit(out, iw)

    header = _row_line(
        Text("Dates", style=MUTED_STYLE),
        Text("Total", style=MUTED_STYLE),
        Text("In", style=MUTED_STYLE) if show_io else None,
        Text("Out", style=MUTED_STYLE) if show_io else None,
        Text("Cost", style=MUTED_STYLE),
    )
    rule = Text("─" * iw, style=RULE_STYLE, no_wrap=True)
    lines: list[Text] = [header, rule]

    for row in spans:
        label = _format_span_dates(row.start_date, row.end_date)
        if row.total_tokens <= 0:
            lines.append(
                _row_line(
                    Text(label, style=DIM_STYLE),
                    Text("—", style=DIM_STYLE),
                    Text("—", style=DIM_STYLE) if show_io else None,
                    Text("—", style=DIM_STYLE) if show_io else None,
                    Text("—", style=DIM_STYLE),
                )
            )
        else:
            lines.append(
                _row_line(
                    Text(label),
                    Text(format_tokens(row.total_tokens), style=TOKEN_STYLE),
                    Text(format_tokens(row.prompt_tokens), style=MUTED_STYLE) if show_io else None,
                    Text(format_tokens(row.output_tokens), style=MUTED_STYLE) if show_io else None,
                    _cost_text(row.cost_usd, row.pricing_state, row.total_tokens),
                )
            )
    return lines


def _render_middle_row(data: UsageDashboardData, width: int) -> list[Text]:
    models_title = f"Models ({data.days} days)"
    breakdown_title = f"Usage breakdown ({data.days} days)"

    if width >= 96:
        right_w = (width - 1) // 2
        left_w = width - 1 - right_w
        left_body = _models_body(data.models, max(1, left_w - 4))
        right_body = _breakdown_body(data.spans, max(1, right_w - 4))
        card_h = max(len(left_body), len(right_body)) + 2
        left_box = boxed(left_body, left_w, title=models_title, focused=False, height=card_h)
        right_box = boxed(right_body, right_w, title=breakdown_title, focused=False, height=card_h)
        return hstack([left_box, right_box], [left_w, right_w], gap=1)

    iw = max(1, width - 4)
    left_box = boxed(_models_body(data.models, iw), width, title=models_title, focused=False)
    right_box = boxed(_breakdown_body(data.spans, iw), width, title=breakdown_title, focused=False)
    return [*left_box, *right_box]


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
    lines: list[Text] = [_section_rule(f"Pace ({pace.window_days} days)", iw)]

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


def _render_bottom_row(data: UsageDashboardData, width: int) -> list[Text]:
    right_w = (width - 1) // 2
    left_w = width - 1 - right_w
    side_by_side = width >= 96 and ((left_w - 4 - 4) // 2) >= 12

    if side_by_side:
        hi_body = _highlights_body(data.pace, max(1, right_w - 4))
        hm_body = _heatmap_body(data.heatmap, max(1, left_w - 4), min_rows=len(hi_body))
        card_h = max(len(hm_body), len(hi_body)) + 2
        hm_box = boxed(hm_body, left_w, title="Activity heatmap", focused=False, height=card_h)
        hi_box = boxed(hi_body, right_w, title="Highlights", focused=False, height=card_h)
        return hstack([hm_box, hi_box], [left_w, right_w], gap=1)

    iw = max(1, width - 4)
    hm_box = boxed(_heatmap_body(data.heatmap, iw), width, title="Activity heatmap", focused=False)
    hi_box = boxed(_highlights_body(data.pace, iw), width, title="Highlights", focused=False)
    return [*hm_box, *hi_box]


def usage_dashboard_lines(
    data: UsageDashboardData | None,
    width: int,
    *,
    loading: bool = False,
) -> list[Text]:
    """Render the complete 3-row Usage dashboard as exact-width Rich Text lines."""
    if width <= 0:
        return []
    if loading or data is None:
        return [
            _fit(line, width)
            for line in boxed([Text("Loading usage…", style=MUTED_STYLE)], width, title="Usage", focused=False)
        ]

    lines: list[Text] = []
    lines.extend(_render_kpi_row(data, width))
    if not data.has_any_usage:
        lines.extend(
            boxed(
                [Text("No usage recorded for this provider yet.", style=MUTED_STYLE)],
                width,
                title="Usage",
                focused=False,
            )
        )
        return [_fit(line, width) for line in lines]

    lines.extend(_render_middle_row(data, width))
    lines.extend(_render_bottom_row(data, width))
    return [_fit(line, width) for line in lines]


def render_usage_body(
    data: UsageDashboardData | None,
    height: int,
    width: int,
    *,
    scroll: int = 0,
    loading: bool = False,
) -> tuple[list[Text], int]:
    """Slice and pad the Usage dashboard to ``height x width``, returning ``(lines, max_scroll)``."""
    if height <= 0 or width <= 0:
        return ([], 0)
    all_lines = usage_dashboard_lines(data, width, loading=loading)
    max_scroll = max(0, len(all_lines) - height)
    clamped_scroll = max(0, min(scroll, max_scroll))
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

    data = usage.dashboard(days=nav.usage_days, provider=nav.home_provider, now=today) if usage is not None else None
    lines, max_scroll = render_usage_body(
        data,
        inner_height,
        inner_width,
        scroll=nav.usage_scroll,
        loading=usage is None,
    )
    nav.usage_max_scroll = max_scroll
    nav.usage_scroll = max(0, min(nav.usage_scroll, max_scroll))

    parts = [
        Text("t3-top", style="bold cyan"),
        Text("Usage", style="bold"),
        Text(f"Last {nav.usage_days}d", style="cyan"),
    ]
    if nav.home_provider != "all":
        fam = family_label(nav.home_provider)
        parts.append(Text(fam, style=PROVIDER_STYLES.get(fam, "cyan")))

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
