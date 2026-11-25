"""Calendar effort comparison for a selected period model."""

from __future__ import annotations

from datetime import datetime, timedelta

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.providers import family_label
from t3_telemetry.reasoning_report import LOW_SAMPLE_THRESHOLD, ModelReasoningComparison, ReasoningReport
from t3_telemetry.screen_common import _fit
from t3_telemetry.tui import NavigationState
from t3_telemetry.ui import boxed, format_tokens, format_usd, renderable_lines, section_rule, wrap_cells


def _format_cost(cost: float) -> str:
    if cost <= 0:
        return "$0.00"
    if cost < 0.01:
        return f"${cost:.2g}"
    return format_usd(cost)


def _cost_str(cost: float, *, priced_samples: int, unpriced_samples: int, subtotal: bool = False) -> str:
    if unpriced_samples > 0 and priced_samples == 0 and not (subtotal and cost > 0):
        return "unpriced"
    text = _format_cost(cost)
    return f"{text}+" if unpriced_samples > 0 else text


def _wrap_text(text: Text, width: int) -> list[Text]:
    """Wrap styled text to ``width`` cells, keeping its styles."""
    return list(text.wrap(Console(width=max(1, width)), max(1, width)))


def _model_detail_lines(
    entry: ModelReasoningComparison,
    width: int = 80,
    expanded: bool = False,
    unit: str = "turn",
    measure: str = "tokens",
) -> list[Text]:
    lines: list[Text] = []
    if not entry.has_baseline:
        message = f"No {entry.baseline_level} baseline samples. Press B to change baseline."
        lines.extend(Text(part, style="dim italic") for part in wrap_cells(message, width))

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
    total_header = "Est. $" if measure == "usd" else "Total tok"

    table.add_column(Text("Level", style="dim"), no_wrap=True)
    table.add_column(Text(count_header, style="dim"), justify="right", no_wrap=True)
    table.add_column(Text("Output", style="dim"), justify="right", no_wrap=True)
    table.add_column(Text(total_header, style="bold bright_white"), justify="right", no_wrap=True)
    table.add_column(Text(mult_header, style="dim"), justify="right", no_wrap=True)
    if width >= 64:
        table.add_column(Text(pct_header, style="dim"), justify="right", no_wrap=True)

    for level in entry.levels:
        baseline = level.level == entry.baseline_level
        level_name = Text(level.level, style="bold cyan" if baseline else "bold")
        if baseline:
            level_name.append(" (base)", style="dim")
        count_cell = Text(f"{level.samples:,}", style="dim")
        if level.samples < LOW_SAMPLE_THRESHOLD:
            count_cell.append("*", style="dim")

        if measure == "usd":
            out_str = _cost_str(level.mean_output_cost, priced_samples=level.priced_samples, unpriced_samples=level.unpriced_samples)
            tot_str = _cost_str(level.mean_cost, priced_samples=level.priced_samples, unpriced_samples=level.unpriced_samples)
            ratio = level.cost_ratio
        else:
            out_str = format_tokens(level.mean_output)
            tot_str = format_tokens(level.mean_total)
            ratio = level.total_ratio

        out_cell = Text(out_str, style="dim")
        total_cell = Text(tot_str, style="dim" if tot_str == "unpriced" else "bold bright_white")

        # Dedicated Multiplier & Percentage columns
        if baseline and ratio is not None:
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

        cells = [level_name, count_cell, out_cell, total_cell, mult_cell]
        if width >= 64:
            cells.append(pct_cell)
        table.add_row(*cells)

    lines.extend(renderable_lines(table, width))

    summary = Text()
    summary.append("Totals: ", style="bold")
    if measure == "usd":
        tot_priced = sum(level.priced_samples for level in entry.levels)
        tot_unpriced = sum(level.unpriced_samples for level in entry.levels)
        tot_out_cost = sum(level.sum_output_cost for level in entry.levels)
        tot_cost = sum(level.sum_cost for level in entry.levels)
        out_sum_str = _cost_str(tot_out_cost, priced_samples=tot_priced, unpriced_samples=tot_unpriced, subtotal=True)
        tot_sum_str = _cost_str(tot_cost, priced_samples=tot_priced, unpriced_samples=tot_unpriced, subtotal=True)
        summary.append(f"Output {out_sum_str}  ·  ", style="dim")
        summary.append("Total ", style="bold")
        summary.append(tot_sum_str, style="dim" if tot_sum_str == "unpriced" else "bold bright_white")
    else:
        tot_out = sum(level.sum_output for level in entry.levels)
        tot_tok = sum(level.sum_total for level in entry.levels)
        summary.append(f"Output {format_tokens(tot_out)}  ·  ", style="dim")
        summary.append("Total ", style="bold")
        summary.append(format_tokens(tot_tok), style="bold bright_white")
    lines.extend(_wrap_text(summary, width))
    tot_steps = sum(level.total_steps for level in entry.levels)
    tot_samples = sum(level.samples for level in entry.levels)
    if unit == "turn":
        lines.append(Text(f"{tot_steps:,} steps in {tot_samples:,} turns", style="dim"))

    if expanded:
        lines.append(section_rule("Extended Statistics", width))
        for level in entry.levels:
            lines.append(Text(level.level, style="bold"))
            rows_data = (
                ("Median", level.median_output_cost, level.median_cost),
                ("Sum", level.sum_output_cost, level.sum_cost),
            ) if measure == "usd" else (
                ("Median", level.median_output, level.median_total),
                ("Sum", level.sum_output, level.sum_total),
            )
            for label, output, total in rows_data:
                if measure == "usd":
                    is_sum = label == "Sum"
                    out_s = _cost_str(output, priced_samples=level.priced_samples, unpriced_samples=level.unpriced_samples, subtotal=is_sum)
                    tot_s = _cost_str(total, priced_samples=level.priced_samples, unpriced_samples=level.unpriced_samples, subtotal=is_sum)
                else:
                    out_s = format_tokens(output)
                    tot_s = f"{format_tokens(total)} tok"
                line = Text(f"{label}  Out {out_s}  ·  ")
                line.append(tot_s, style="dim" if tot_s == "unpriced" else "bold bright_white")
                lines.append(_fit(line, width))

    if any(lvl.samples < LOW_SAMPLE_THRESHOLD for lvl in entry.levels):
        lines.append(Text(f"* fewer than {LOW_SAMPLE_THRESHOLD} samples (noisy)", style="dim"))

    return lines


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
    content_width = inner_width - 4
    scope = nav.reasoning_scope
    model = f"{family_label(scope.provider)} · {scope.model}" if scope else "Model"
    title = f" {nav.reasoning_window_label or 'Period'} › Models › Effort "
    header = _fit(Text(f"t3-top · Effort · {model}", style="bold cyan"), width)
    lines = []
    if scope:
        last = scope.end - timedelta(days=1)
        lines.extend(Text(part, style="dim") for part in wrap_cells(
            f"{scope.start:%b %d, %Y} – {last:%b %d, %Y} · {nav.reasoning_unit} · base {nav.reasoning_baseline}",
            content_width,
        ))
    if report is None:
        lines.append(Text("Building reasoning efficiency report…" if refreshing else "Effort report unavailable", style="italic"))
    else:
        lines.append(Text(f"{report.labeled_steps:,} labeled · {report.unlabeled_steps:,} unlabeled excluded"))
        if nav.reasoning_unit == "turn" and report.ungrouped_turn_steps:
            note = f"{report.ungrouped_turn_steps:,} steps without an end-user turn excluded"
            lines.extend(Text(part, style="dim") for part in wrap_cells(note, content_width))
        comparisons = report.per_turn if nav.reasoning_unit == "turn" else report.per_step
        entry = next((entry for entry in comparisons if scope is None or
                      (entry.family.lower(), entry.model) == (scope.provider, scope.model)), None)
        if entry is None:
            lines.append(Text("No labeled samples for this model and unit", style="italic"))
        else:
            lines.append(Text(f"Per-{nav.reasoning_unit} means", style="bold"))
            lines.extend(_model_detail_lines(entry, content_width, nav.reasoning_expanded,
                                             unit=nav.reasoning_unit, measure=nav.measure))

    rows = max(1, inner_height - 2)
    nav.reasoning_max_detail_scroll = max(0, len(lines) - rows)
    nav.reasoning_detail_scroll = min(nav.reasoning_detail_scroll, nav.reasoning_max_detail_scroll)
    start = nav.reasoning_detail_scroll
    footer = f"{start + 1}–{min(start + rows, len(lines))} of {len(lines)}" if nav.reasoning_max_detail_scroll else ""
    body = boxed(lines[start:start + rows], inner_width, title="Effort", note="refreshing…" if refreshing else "",
                 focused=True, footer=footer, height=inner_height)
    return header, Panel(Group(*body), title=Text(title, style="bold cyan"),
                         title_align="left", box=box.ROUNDED, expand=True)
