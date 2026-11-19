"""Tab 6 (Reasoning) screen body and frame."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.providers import family_label
from t3_telemetry.reasoning_report import (
    LOW_SAMPLE_THRESHOLD,
    LevelStats,
    ModelReasoningComparison,
    ReasoningReport,
)
from t3_telemetry.screen_common import _fit, provider_tabs_title
from t3_telemetry.tui import NavigationState, table_geometry, window_start
from t3_telemetry.ui import (
    PROVIDER_STYLES,
    SELECTED_ROW_STYLE,
    activity_range_label,
    boxed,
    format_tokens,
    format_usd,
    magnitude_text,
    renderable_lines,
    section_rule,
)

ModelKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ReasoningModelEntry:
    key: ModelKey
    family: str
    provider: str
    model: str
    baseline_level: str
    has_baseline: bool
    levels: tuple[LevelStats, ...]
    total_samples: int
    total_steps: int
    total_thinking: int
    total_output: int
    total_tokens: int
    total_cost: float
    max_ratio: float | None = None
    total_thinking_cost: float = 0.0
    total_output_cost: float = 0.0


def _format_cost(cost: float) -> str:
    if cost <= 0:
        return "$0.00"
    if cost < 0.01:
        return f"${cost:.2g}"
    return format_usd(cost)


def reasoning_model_entries(
    report: ReasoningReport | None,
    unit: str = "turn",
    provider_filter: str = "all",
    measure: str = "tokens",
) -> list[ReasoningModelEntry]:
    """Extract model entries from a ReasoningReport for the active unit and provider filter."""
    if report is None:
        return []
    models = report.per_turn if unit == "turn" else report.per_step
    if provider_filter != "all":
        models = [
            m for m in models
            if m.provider.lower() == provider_filter.lower()
            or m.family.lower() == provider_filter.lower()
        ]
    entries: list[ReasoningModelEntry] = []
    for m in models:
        total_samples = sum(lvl.samples for lvl in m.levels)
        total_steps = sum(lvl.total_steps for lvl in m.levels)
        total_thinking = sum(lvl.sum_thinking for lvl in m.levels)
        total_output = sum(lvl.sum_output for lvl in m.levels)
        total_tokens = sum(lvl.sum_total for lvl in m.levels)
        total_cost = sum(lvl.sum_cost for lvl in m.levels)
        total_thinking_cost = sum(getattr(lvl, "sum_thinking_cost", 0.0) for lvl in m.levels)
        total_output_cost = sum(getattr(lvl, "sum_output_cost", 0.0) for lvl in m.levels)
        if measure == "usd":
            ratios = [
                lvl.cost_ratio for lvl in m.levels
                if lvl.cost_ratio is not None and lvl.level != m.baseline_level
            ]
        else:
            ratios = [
                lvl.total_ratio for lvl in m.levels
                if lvl.total_ratio is not None and lvl.level != m.baseline_level
            ]
        max_ratio = max(ratios) if ratios else None
        entries.append(ReasoningModelEntry(
            key=(m.family, m.model),
            family=m.family,
            provider=m.provider,
            model=m.model,
            baseline_level=m.baseline_level,
            has_baseline=m.has_baseline,
            levels=m.levels,
            total_samples=total_samples,
            total_steps=total_steps,
            total_thinking=total_thinking,
            total_output=total_output,
            total_tokens=total_tokens,
            total_cost=total_cost,
            max_ratio=max_ratio,
            total_thinking_cost=total_thinking_cost,
            total_output_cost=total_output_cost,
        ))
    return entries


def _build_models_table(
    entries: list[ReasoningModelEntry],
    selected_key: ModelKey | None,
    focused: bool,
    show_header: bool,
    width: int,
    unit: str = "turn",
    measure: str = "tokens",
) -> Table:
    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        show_header=show_header,
        pad_edge=False,
        show_edge=False,
    )
    show_think = width >= 74
    show_max = width >= 66
    count_header = "Turns" if unit == "turn" else "Steps"

    tot_hdr_style = "bold bright_white" if measure == "tokens" else "dim"
    cost_hdr_style = "bold bright_white" if measure == "usd" else "dim"

    table.add_column("", no_wrap=True)
    table.add_column(Text(count_header, style="dim"), justify="right", no_wrap=True)
    if show_think:
        table.add_column(Text("Think", style="dim"), justify="right", no_wrap=True)
    table.add_column(Text("Output", style="dim"), justify="right", no_wrap=True)
    table.add_column(Text("Total", style=tot_hdr_style), justify="right", no_wrap=True)
    table.add_column(Text("Est. $", style=cost_hdr_style), justify="right", no_wrap=True)
    if show_max:
        table.add_column(Text("Max ×", style="dim"), justify="right", no_wrap=True)

    for entry in entries:
        is_sel = entry.key == selected_key
        highlighted = is_sel and focused
        fam = entry.family
        fam_style = PROVIDER_STYLES.get(fam, "dim")
        dot_style = "" if highlighted else fam_style

        name = Text(no_wrap=True)
        name.append("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
        name.append("● ", style=dot_style)
        name.append(entry.model, style="" if highlighted else "bold")

        count_cell = Text(f"{entry.total_samples:,}", style="" if highlighted else "dim")
        if any(lvl.samples < LOW_SAMPLE_THRESHOLD for lvl in entry.levels):
            count_cell.append("*", style="" if highlighted else "dim")

        # Think & Output (grayed out)
        think_cell = Text(format_tokens(entry.total_thinking), style="" if highlighted else "dim")
        out_cell = Text(format_tokens(entry.total_output), style="" if highlighted else "dim")

        # Highlight either Total or Est. $ depending on active measure
        if highlighted:
            tot_val_style = ""
            cost_val_style = ""
        elif measure == "usd":
            tot_val_style = "dim"
            cost_val_style = "bold bright_white"
        else:
            tot_val_style = "bold bright_white"
            cost_val_style = "dim"

        total_cell = Text(format_tokens(entry.total_tokens), style=tot_val_style)
        cost_cell = Text(format_usd(entry.total_cost), style=cost_val_style)

        cells: list[Text] = [name, count_cell]
        if show_think:
            cells.append(think_cell)
        cells.extend([out_cell, total_cell, cost_cell])
        if show_max:
            if entry.max_ratio is not None:
                style = ""
                if not highlighted:
                    if entry.max_ratio < 0.95:
                        style = "green"
                    elif entry.max_ratio >= 1.5:
                        style = "red"
                    elif entry.max_ratio > 1.05:
                        style = "yellow"
                cells.append(Text(f"{entry.max_ratio:.2f}×", style=style))
            else:
                cells.append(Text("—", style="" if highlighted else "dim"))

        table.add_row(*cells, style=SELECTED_ROW_STYLE if highlighted else "")
    return table


def _model_detail_lines(
    entry: ReasoningModelEntry | ModelReasoningComparison,
    width: int = 80,
    expanded: bool = False,
    unit: str = "turn",
    measure: str = "tokens",
) -> list[Text]:
    lines: list[Text] = []
    if not entry.has_baseline:
        lines.append(Text(
            f"Note: Baseline level '{entry.baseline_level}' has no samples for this model (multipliers unavailable). Press B to change baseline.",
            style="dim italic",
        ))

    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        show_header=True,
        pad_edge=False,
        show_edge=False,
    )
    count_header = "Turns" if unit == "turn" else "Steps"
    mult_header = "Multiplier" if width >= 80 else "Mult"
    pct_header = "Change" if width >= 80 else "%"
    show_think = width >= 74

    tot_hdr_style = "bold bright_white" if measure == "tokens" else "dim"
    cost_hdr_style = "bold bright_white" if measure == "usd" else "dim"

    table.add_column(Text("Level", style="dim"), no_wrap=True)
    table.add_column(Text(count_header, style="dim"), justify="right", no_wrap=True)
    if show_think:
        table.add_column(Text("Think", style="dim"), justify="right", no_wrap=True)
    table.add_column(Text("Output", style="dim"), justify="right", no_wrap=True)
    table.add_column(Text("Total", style=tot_hdr_style), justify="right", no_wrap=True)
    table.add_column(Text("Est. $", style=cost_hdr_style), justify="right", no_wrap=True)
    table.add_column(Text(mult_header, style="dim"), justify="right", no_wrap=True)
    table.add_column(Text(pct_header, style="dim"), justify="right", no_wrap=True)

    tot_val_style = "bold bright_white" if measure == "tokens" else "dim"
    cost_val_style = "bold bright_white" if measure == "usd" else "dim"

    for level in entry.levels:
        baseline = level.level == entry.baseline_level
        level_name = Text(level.level, style="bold cyan" if baseline else "bold")
        if baseline:
            level_name.append(" (base)", style="dim")
        count_cell = Text(f"{level.samples:,}", style="dim")
        if level.samples < LOW_SAMPLE_THRESHOLD:
            count_cell.append("*", style="dim")

        # Think & Output (grayed out)
        think_cell = Text(format_tokens(level.mean_thinking), style="dim")
        out_cell = Text(format_tokens(level.mean_output), style="dim")

        # Highlight either Total or Est. $ depending on active measure
        total_cell = Text(format_tokens(level.mean_total), style=tot_val_style)
        cost_cell = Text(_format_cost(level.mean_cost), style=cost_val_style)

        # Flip multiplier calculation based on measure ($)
        if measure == "usd":
            ratio = level.cost_ratio if level.cost_ratio is not None else level.total_ratio
        else:
            ratio = level.total_ratio if level.total_ratio is not None else level.output_ratio

        # Dedicated Multiplier & Percentage columns
        if baseline:
            mult_cell = Text("1.00×", style="dim")
            pct_cell = Text("base", style="dim")
        elif ratio is not None:
            if ratio < 0.95:
                style = "green"
            elif ratio >= 2.0:
                style = "bold yellow"
            elif ratio > 1.05:
                style = "yellow"
            else:
                style = "dim"
            mult_cell = Text(f"{ratio:.2f}×", style=style)
            delta = round((ratio - 1.0) * 100)
            sign = "+" if delta > 0 else ""
            pct_cell = Text(f"{sign}{delta}%", style=style)
        else:
            mult_cell = Text("—", style="dim")
            pct_cell = Text("—", style="dim")

        cells = [level_name, count_cell]
        if show_think:
            cells.append(think_cell)
        cells.extend([out_cell, total_cell, cost_cell, mult_cell, pct_cell])
        table.add_row(*cells)

    lines.extend(renderable_lines(table, width))

    tot_think = getattr(entry, "total_thinking", sum(l.sum_thinking for l in entry.levels))
    tot_out = getattr(entry, "total_output", sum(l.sum_output for l in entry.levels))
    tot_tok = getattr(entry, "total_tokens", sum(l.sum_total for l in entry.levels))
    tot_cost = getattr(entry, "total_cost", sum(l.sum_cost for l in entry.levels))
    tot_steps = getattr(entry, "total_steps", sum(l.total_steps for l in entry.levels))
    tot_samples = getattr(entry, "total_samples", sum(l.samples for l in entry.levels))

    summary = Text()
    summary.append("Totals: ", style="bold")
    summary.append(f"Think {format_tokens(tot_think)}  ·  Output {format_tokens(tot_out)}  ·  ", style="dim")
    summary.append("Total ", style="bold" if measure == "tokens" else "dim")
    summary.append(format_tokens(tot_tok), style="bold bright_white" if measure == "tokens" else "dim")
    summary.append("  ·  Cost ", style="bold" if measure == "usd" else "dim")
    summary.append(format_usd(tot_cost), style="bold bright_white" if measure == "usd" else "dim")
    summary.append(f"  ({tot_steps} steps in {tot_samples} {unit}s)", style="dim")
    lines.append(summary)

    if expanded:
        lines.append(section_rule("Extended Statistics", width))
        for lvl in entry.levels:
            row = Text(f"  {lvl.level:<10} ", style="bold")
            row.append(f"med.think: {format_tokens(lvl.median_thinking):<6}  ", style="dim")
            row.append(f"med.output: {format_tokens(lvl.median_output):<6}  ", style="dim")
            row.append("med.total: ", style="dim")
            row.append(f"{format_tokens(lvl.median_total):<6}  ", style="bold bright_white")
            row.append("med.cost: ", style="dim")
            row.append(f"{_format_cost(lvl.median_cost):<6}  ", style="bold bright_white")
            row.append(f"sum: {format_usd(lvl.sum_cost)}", style="dim")
            lines.append(_fit(row, width))

    if any(lvl.samples < LOW_SAMPLE_THRESHOLD for lvl in entry.levels):
        lines.append(Text(f"* fewer than {LOW_SAMPLE_THRESHOLD} samples (noisy)", style="dim"))

    return lines


def _reasoning_body(
    report: ReasoningReport | None,
    nav: NavigationState,
    inner_height: int,
    inner_width: int,
    now: datetime,
    *,
    refreshing: bool = False,
) -> list[Text]:
    def finish(lines: list[Text]) -> list[Text]:
        result = list(lines[:inner_height])
        result.extend(Text() for _ in range(max(0, inner_height - len(result))))
        for line in result:
            _fit(line, inner_width)
            line.pad_right(max(0, inner_width - line.cell_len))
        return result

    if report is None:
        loading = [
            Text("Building reasoning efficiency report…", style="italic"),
            Text("Aggregating observed tokens and API costs across reasoning levels.", style="dim"),
        ]
        return finish(boxed(loading, inner_width, title="Reasoning", focused=True, height=inner_height))

    entries = reasoning_model_entries(
        report, unit=nav.reasoning_unit, provider_filter=nav.reasoning_provider, measure=nav.measure
    )
    if not entries:
        all_entries = reasoning_model_entries(
            report, unit=nav.reasoning_unit, provider_filter="all", measure=nav.measure
        )
        if all_entries and nav.reasoning_provider != "all":
            msg = [
                Text(f"No reasoning steps recorded for provider '{nav.reasoning_provider}'.", style="italic"),
                Text("Press P to cycle provider filter back to all.", style="dim"),
            ]
            nav.sync_reasoning_models([])
            return finish(boxed(msg, inner_width, title="Models", note=nav.reasoning_provider, focused=True, height=inner_height))
        empty = [
            Text("No labeled reasoning steps recorded yet.", style="italic"),
            Text("Steps without recorded effort levels cannot be compared.", style="dim"),
        ]
        if report.unlabeled_steps:
            empty.append(Text(f"{report.unlabeled_steps:,} unlabeled steps were excluded.", style="dim"))
        nav.sync_reasoning_models([])
        return finish(boxed(empty, inner_width, title="Reasoning", focused=True, height=inner_height))

    nav.sync_reasoning_models([e.key for e in entries])
    keys = [e.key for e in entries]
    sel_idx = keys.index(nav.reasoning_model_key) if nav.reasoning_model_key in keys else 0
    selected_entry = entries[sel_idx]

    models_target = min(max(5, len(entries) + 3), max(6, inner_height * 3 // 5))
    models_height = min(models_target, max(5, inner_height - 10))
    detail_height = max(2, inner_height - models_height)

    models_inner_w = max(1, inner_width - 4)
    header_rows, data_rows = table_geometry(max(0, models_height - 2))
    start = window_start(len(entries), sel_idx, nav.reasoning_model_scroll, max(1, data_rows))
    nav.reasoning_model_scroll = start
    window = entries[start : start + data_rows]

    models_focused = nav.reasoning_focus == "models"
    table = _build_models_table(
        window,
        selected_entry.key,
        models_focused,
        header_rows > 0,
        models_inner_w,
        unit=nav.reasoning_unit,
        measure=nav.measure,
    )
    models_lines = renderable_lines(table, models_inner_w)

    mult_note = "cost mult" if nav.measure == "usd" else "token mult"
    range_note = activity_range_label(start, len(window), len(entries))
    days_note = "all time" if nav.reasoning_days is None else f"last {nav.reasoning_days}d"
    models_note = f"{range_note} · {nav.reasoning_unit} · {mult_note} · base: {nav.reasoning_baseline} · {days_note}"
    if nav.reasoning_provider != "all":
        models_note += f" · {family_label(nav.reasoning_provider)}"
    if refreshing:
        models_note += " · refreshing…"

    models_footer = f"{len(entries)} models"
    if report.unlabeled_steps:
        models_footer += f" · {report.unlabeled_steps:,} unlabeled"
    if nav.reasoning_unit == "turn" and report.ungrouped_turn_steps:
        models_footer += f" · {report.ungrouped_turn_steps:,} ungrouped"

    top_box = boxed(
        models_lines,
        inner_width,
        title="Models",
        note=models_note,
        footer=models_footer,
        focused=models_focused,
        height=models_height,
    )

    detail_inner_w = max(1, inner_width - 4)
    detail_body_h = max(0, detail_height - 2)
    detail_all = _model_detail_lines(
        selected_entry, detail_inner_w, nav.reasoning_expanded, unit=nav.reasoning_unit, measure=nav.measure
    )
    max_scroll = max(0, len(detail_all) - detail_body_h)
    nav.reasoning_max_detail_scroll = max_scroll
    scroll = min(nav.reasoning_detail_scroll, max_scroll)
    nav.reasoning_detail_scroll = scroll
    visible_detail = detail_all[scroll : scroll + detail_body_h]

    detail_title = f"{selected_entry.family} · {selected_entry.model}"
    detail_note = f"baseline: {selected_entry.baseline_level} = 1.00× · {nav.reasoning_unit} · {mult_note}"

    detail_footer = ""
    if max_scroll > 0:
        detail_footer = f"lines {scroll + 1}–{scroll + len(visible_detail)} of {len(detail_all)}"
    elif nav.reasoning_expanded:
        detail_footer = "expanded · M compact"
    else:
        detail_footer = "M details"

    bot_box = boxed(
        visible_detail,
        inner_width,
        title=detail_title,
        note=detail_note,
        footer=detail_footer,
        focused=not models_focused,
        height=detail_height,
    )

    return finish([*top_box, *bot_box])


def reasoning_frame(
    report: ReasoningReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    *,
    now: datetime | None = None,
    refreshing: bool = False,
) -> tuple[Text, Panel]:
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()

    body_panel = Panel(
        Group(*_reasoning_body(report, nav, inner_height, inner_width, today, refreshing=refreshing)),
        title=provider_tabs_title(nav),
        title_align="left",
        box=box.ROUNDED,
        expand=True,
    )

    suffix = f"{today:%a} {today.day} {today:%b}"
    parts: list[Text] = [Text("t3-top", style="bold cyan"), Text("Reasoning", style="bold")]
    if report is not None:
        window_str = "all time" if report.days is None else f"{report.days}d lookback"
        parts.append(Text(window_str, style="dim"))
        parts.append(Text(f"base: {report.baseline_level}", style="dim"))
        parts.append(Text(f"unit: {nav.reasoning_unit}", style="dim"))
        if report.provider_filter != "all":
            parts.append(Text(family_label(report.provider_filter), style="dim"))
        models_count = len(report.per_turn if nav.reasoning_unit == "turn" else report.per_step)
        parts.append(Text(f"{models_count} models"))
        if report.unlabeled_steps:
            parts.append(Text(f"{report.unlabeled_steps:,} unlabeled", style="dim"))
        parts.append(Text(f"as of {report.generated_at.astimezone(today.tzinfo):%H:%M:%S}", style="dim"))
    elif refreshing:
        parts.append(Text("building…", style="dim italic"))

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
