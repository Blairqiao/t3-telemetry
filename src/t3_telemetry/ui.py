"""Rich Terminal UI Renderer for T3 Code Telemetry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import ceil, floor
import re
from typing import Any, Mapping

from rich import box
from rich.cells import cell_len
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.reasoning import display_reasoning_level, split_model_reasoning

from t3_telemetry.activity import (
    DETAIL_FIELD_LABELS,
    PRIMARY_FIELDS,
    TOOL_VERBS,
    ActivityEntry,
    build_activity_entries,
    neutralize,
)
from t3_telemetry.insights import Kpi, _usd as format_usd, headline, kind_values, kpis, share_label
from t3_telemetry.limits import FETCHING_NOTE, WINDOW, LimitRow
from t3_telemetry.models import ModelStep, ThreadTelemetryNode, TokenMetricsSummary, ToolCallDetail, TurnItem
from t3_telemetry.prices import KINDS, CostBreakdown
from t3_telemetry.providers import family_label, provider_key
from t3_telemetry.tui import window_start
from t3_telemetry.usage import PROVIDER_ORDER, SCOPE_ORDER, ModelUsage, PeriodUsage, TokenBreakdown, UsageStats, cache_hit_pct, node_cost, stats_for_node, step_usd, turn_cost


# Focused selection: bright text on a solid background; the ▶ marker carries it without color.
SELECTED_ROW_STYLE = "bold bright_yellow"


def get_status_style(status: str | None) -> str:
    s = (status or "").lower()
    if s == "running":
        return "bold bright_green"
    elif s == "failed":
        return "bold bright_red"
    elif s == "cancelled":
        return "bold bright_yellow"
    elif s == "completed":
        return "bold bright_blue"
    elif s == "idle":
        return "bold bright_white"
    return ""


def format_tokens(value: int | float | None) -> str:
    """Compact token count whose width grows with magnitude.

    Decimals drop as the value grows, so a millions label is never narrower
    than a thousands one: 850, 12.4k, 146k, 3.12M, 41.8M, 231.1M, 1.25B.
    """
    if value is None or value <= 0:
        return "0"
    if value < 1000:
        return f"{int(value)}"
    if value < 99_950:
        return f"{value / 1000:.1f}k"
    if value < 999_500:
        return f"{value / 1000:.0f}k"
    if value < 9_995_000:
        return f"{value / 1_000_000:.2f}M"
    if value < 999_950_000:
        return f"{value / 1_000_000:.1f}M"
    if value < 9_995_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    return f"{value / 1_000_000_000:.1f}B"


# Chart colors: categorical hues validated on a dark terminal surface (lightness band,
# chroma floor, colorblind separation). Glyph textures stay as a second cue.
# Bright, saturated hues for dark terminals. Each sits on an xterm-256 cube point,
# so terminals or multiplexers that fall back to 256 colors show the same color
# instead of a muddier nearest match.
CHART_BLUE = "#5fafff"
CHART_ORANGE = "#ff875f"
CHART_AQUA = "#5fd7af"
CHART_YELLOW = "#ffd75f"
CHART_MAGENTA = "#ff5faf"
CHART_VIOLET = "#af87ff"
CHART_NEUTRAL = "#a8a8a8"

PROVIDER_STYLES = {"Claude": CHART_ORANGE, "Codex": CHART_AQUA, "Antigravity": CHART_VIOLET, "Other": CHART_NEUTRAL}
_REASONING_STYLES = {
    "minimal": CHART_BLUE,
    "low": CHART_AQUA,
    "medium": CHART_YELLOW,
    "high": CHART_ORANGE,
    "xhigh": CHART_MAGENTA,
    "max": "bright_red",
    "tiered": CHART_VIOLET,
}

# Millions and billions are bold so they stand out when scanning a column.
TOKEN_MILLIONS_STYLE = "bold"
UNIT_MILLIONS_STYLE = f"bold {CHART_YELLOW}"

MODEL_DOT = "●"


def short_model(model: str | None) -> str:
    """Compact model label for pills, tables, and headers."""
    if not model:
        return "unknown"
    s = model.strip()
    if not s or s.startswith("<"):
        return "unknown"

    # Rule 2: Lowercase and strip, replace whitespace/underscores with -, drop trailing -\d{8} date
    s = s.lower()
    s = re.sub(r"[\s_]+", "-", s)
    s = re.sub(r"-\d{8}$", "", s)

    # Rule 3: Strip one leading vendor prefix from ("claude-", "gemini-", "gpt-")
    for prefix in ("claude-", "gemini-", "gpt-"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break

    # Rule 4: If the rest matches ^(\d+(?:[.-]\d+)?)-([a-z][a-z0-9-]*)$ (version first), swap it to name-version
    m4 = re.match(r"^(\d+(?:[.-]\d+)?)-([a-z][a-z0-9-]*)$", s)
    if m4:
        s = f"{m4.group(2)}-{m4.group(1)}"

    # Rule 5: If it matches ^([a-z][a-z-]*?)-(\d+)-(\d+)$ (name then two numeric parts), rewrite it to name-N.M
    m5 = re.match(r"^([a-z][a-z-]*?)-(\d+)-(\d+)$", s)
    if m5:
        s = f"{m5.group(1)}-{m5.group(2)}.{m5.group(3)}"

    # Rule 6: Normalize any - between two digits inside the version to .
    s = re.sub(r"(?<=\d)-(?=\d)", ".", s)

    return s


def model_pill(model: str | None, family: str | None = None) -> Text:
    """Formatted model badge with provider dot and short model name."""
    style = PROVIDER_STYLES.get(family, CHART_NEUTRAL)
    return Text(f"{MODEL_DOT} {short_model(split_model_reasoning(model)[0])}", style=style)


def model_provider_line(model: str | None, family: str | None, provider_label: str | None = None) -> Text:
    line = model_pill(model, family)
    label = provider_label or family
    if label:
        line.append(" · ", style="dim")
        line.append(label)
    return line


def reasoning_line(model: str | None, reasoning: str | None) -> Text:
    level = display_reasoning_level(model, reasoning)
    return Text.assemble(("reasoning: ", "dim"), (level, _REASONING_STYLES.get(level, "dim")))


def magnitude_text(label: str) -> Text:
    """Style a formatted token label by its unit, for table and list cells.

    Millions and billions carry bold digits with a colored unit letter
    (UNIT_MILLIONS_STYLE), thousands have plain digits with a dim unit
    letter, and counts under 1,000 are dim throughout. Anything else
    ($ amounts, "syncing…", "—", "unpriced") is returned unstyled.
    A trailing "~" (approximate) is kept unstyled.
    """
    core, mark = (label[:-1], "~") if label.endswith("~") else (label, "")
    text = Text()
    if core.endswith(("M", "B")) and core[:-1].replace(".", "", 1).isdigit():
        text.append(core[:-1], style="bold")
        text.append(core[-1], style=UNIT_MILLIONS_STYLE)
    elif core.endswith("k") and core[:-1].replace(".", "", 1).isdigit():
        text.append(core[:-1])
        text.append(core[-1], style="dim")
    elif core.isdigit():
        text.append(core, style="dim")
    else:
        text.append(core)
    text.append(mark)
    return text


def token_text(value: int | float | None) -> Text:
    """format_tokens, styled by magnitude (see magnitude_text)."""
    return magnitude_text(format_tokens(value))


def format_measure(value: int | float | None, measure: str) -> str:
    """Token count or estimated dollars, following the active $ toggle."""
    if measure == "usd":
        return format_usd(value or 0.0)
    return format_tokens(value)


def format_duration(seconds: float | None) -> str:
    """Format duration in seconds to compact human-readable string."""
    if seconds is None or seconds <= 0:
        return "0.0s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds >= 3600:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h{m:02d}m"
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m}m{s:02d}s"


def render_context_bar(used: int, max_tokens: int | None, width: int = 20) -> str:
    """Render visual context window gauge with Rich color tags."""
    if max_tokens is None:
        empty = width
        bar = "░" * empty
        return f"[dim][{bar}][/] {format_tokens(used)} / ? (limit unknown)"

    if max_tokens <= 0:
        pct = 0.0
        filled = 0
    else:
        pct = (used / max_tokens) * 100.0
        clamped_pct = max(0.0, min(100.0, pct))
        filled = int(round(width * (clamped_pct / 100.0)))
        filled = max(0, min(width, filled))

    empty = width - filled
    bar = "█" * filled + "░" * empty

    if pct < 60.0:
        color = "green"
    elif pct <= 85.0:
        color = "yellow"
    else:
        color = "red"

    return f"[{color}][{bar}][/] {format_tokens(used)} / {format_tokens(max_tokens)} ({pct:.1f}%)"


def build_scopes_table(
    node: ThreadTelemetryNode,
    width: int = 120,
    title: str | None = "Summary Metrics",
    box_style: box.Box = box.ROUNDED,
) -> Table:
    """Build summary table rendering the 3 scopes: Turn, Whole chat, and Chat + subagents."""
    table = Table(title=title, expand=True, box=box_style, padding=(0, 1))

    if width >= 80:
        table.add_column("Scope", style="bold cyan", min_width=25, no_wrap=True)
        table.add_column("Uncached In", justify="right")
        table.add_column("Cache Read", justify="right")
        table.add_column("Cache Hit %", justify="right")
        table.add_column("Thinking", justify="right")
        table.add_column("Response", justify="right")
        table.add_column("Total Out", justify="right")
        table.add_column("Steps/Turns", justify="right")
        table.add_column("Duration", justify="right")
    else:
        table.add_column("Scope", style="bold cyan", min_width=25, no_wrap=True)
        table.add_column("In", justify="right")
        table.add_column("Cache", justify="right")
        table.add_column("Think", justify="right")
        table.add_column("Out", justify="right")
        table.add_column("Steps/Turns", justify="right")
        table.add_column("Duration", justify="right")

    # Scope 1: Current turn (running) or Latest completed turn (idle/completed)
    if node.status == "running":
        turn_label = "Current turn (running)"
    elif node.status == "idle":
        turn_label = "Latest completed turn (idle)"
    else:
        turn_label = "Latest completed turn"
    turn = node.current_turn_metrics
    avail = node.turn_metrics_availability if node.turn_metrics_availability else (turn.availability if turn else "unavailable")

    if avail == "available" and turn is not None:
        step_disp = f"turn #{turn.ordinal}" if turn.ordinal else "1 turn"
        if width >= 80:
            table.add_row(
                turn_label,
                format_tokens(turn.input_tokens),
                format_tokens(turn.cache_read_tokens),
                f"{turn.cache_hit_pct:.1f}%",
                format_tokens(turn.thinking_tokens),
                format_tokens(turn.response_tokens),
                format_tokens(turn.output_tokens),
                step_disp,
                format_duration(turn.duration_seconds),
            )
        else:
            table.add_row(
                turn_label,
                format_tokens(turn.input_tokens),
                format_tokens(turn.cache_read_tokens),
                format_tokens(turn.thinking_tokens),
                format_tokens(turn.output_tokens),
                step_disp,
                format_duration(turn.duration_seconds),
            )
    elif avail == "partial" and turn is not None:
        step_disp = f"turn #{turn.ordinal} (partial)" if turn.ordinal else "[yellow]partial[/]"
        in_str = format_tokens(turn.input_tokens) if turn.input_tokens else "[yellow]partial[/]"
        cr_str = format_tokens(turn.cache_read_tokens) if turn.cache_read_tokens else "[yellow]partial[/]"
        hit_str = f"{turn.cache_hit_pct:.1f}%" if (turn.input_tokens or turn.cache_read_tokens) else "[yellow]partial[/]"
        th_str = format_tokens(turn.thinking_tokens) if turn.thinking_tokens else "[yellow]partial[/]"
        resp_str = format_tokens(turn.response_tokens) if turn.response_tokens else "[yellow]partial[/]"
        out_str = format_tokens(turn.output_tokens) if turn.output_tokens else "[yellow]partial[/]"
        if width >= 80:
            table.add_row(
                turn_label,
                in_str,
                cr_str,
                hit_str,
                th_str,
                resp_str,
                out_str,
                step_disp,
                format_duration(turn.duration_seconds),
            )
        else:
            table.add_row(
                turn_label,
                in_str,
                cr_str,
                th_str,
                out_str,
                step_disp,
                format_duration(turn.duration_seconds),
            )
    else:
        # Unavailable
        step_disp = f"[dim]unavailable ({node.latest_step_label})[/]" if node.latest_step_label else "[dim]unavailable[/]"
        if width >= 80:
            table.add_row(
                turn_label,
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                step_disp,
                "[dim]unavailable[/]",
            )
        else:
            table.add_row(
                turn_label,
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                "[dim]unavailable[/]",
                step_disp,
                "[dim]unavailable[/]",
            )

    # Scope 2: Whole chat · this agent
    if width >= 80:
        table.add_row(
            "Whole chat · this agent",
            format_tokens(node.self_metrics.input_tokens),
            format_tokens(node.self_metrics.cache_read_tokens),
            f"{node.self_metrics.cache_hit_pct:.1f}%",
            format_tokens(node.self_metrics.thinking_tokens),
            format_tokens(node.self_metrics.response_tokens),
            format_tokens(node.self_metrics.output_tokens),
            node.self_metrics.steps_display,
            format_duration(node.self_metrics.duration_seconds),
        )
    else:
        table.add_row(
            "Whole chat · this agent",
            format_tokens(node.self_metrics.input_tokens),
            format_tokens(node.self_metrics.cache_read_tokens),
            format_tokens(node.self_metrics.thinking_tokens),
            format_tokens(node.self_metrics.output_tokens),
            node.self_metrics.steps_display,
            format_duration(node.self_metrics.duration_seconds),
        )

    # Scope 3: Chat + subagents
    if width >= 80:
        table.add_row(
            "Chat + subagents",
            format_tokens(node.rollup_metrics.input_tokens),
            format_tokens(node.rollup_metrics.cache_read_tokens),
            f"{node.rollup_metrics.cache_hit_pct:.1f}%",
            format_tokens(node.rollup_metrics.thinking_tokens),
            format_tokens(node.rollup_metrics.response_tokens),
            format_tokens(node.rollup_metrics.output_tokens),
            node.rollup_metrics.steps_display,
            format_duration(node.rollup_metrics.duration_seconds),
        )
    else:
        table.add_row(
            "Chat + subagents",
            format_tokens(node.rollup_metrics.input_tokens),
            format_tokens(node.rollup_metrics.cache_read_tokens),
            format_tokens(node.rollup_metrics.thinking_tokens),
            format_tokens(node.rollup_metrics.output_tokens),
            node.rollup_metrics.steps_display,
            format_duration(node.rollup_metrics.duration_seconds),
        )

    return table


def format_clock(ts: str | None) -> str:
    """Extract compact HH:MM:SS from ISO timestamp."""
    if not ts:
        return ""
    if "T" in ts:
        part = ts.split("T")[1]
        part = part.rstrip("Z").split("+")[0]
        return part[:8]
    return ts[:8]


BLOCKS = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"]
RANGE_CHAR = "░"


def nice_ceiling(value: float) -> int:
    """Smallest 1, 2, or 5 × 10^n at or above value; 1k for zero or negative data."""
    if value <= 0:
        return 1000
    magnitude = 1
    while magnitude / 10 >= value and magnitude > 0.01:
        magnitude /= 10
    while True:
        for step in (1, 2, 5):
            if step * magnitude >= value:
                return step * magnitude
        magnitude *= 10


def format_axis_usd(value: float) -> str:
    """Short dollar axis label such as $0, $0.5, $20, $1.5k."""
    if value >= 1000:
        return f"${value / 1000:g}k"
    return f"${value:g}"


def format_axis(value: float, measure: str) -> str:
    return format_axis_usd(value) if measure == "usd" else format_axis_tokens(value)


def format_axis_tokens(value: float) -> str:
    """Short axis label such as 0, 500, 2.5k, 100k, 1M, 1B."""
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:g}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"



KIND_LABELS = {"cache_read": "Cache hit", "cache_write": "Cache write", "input": "Uncached", "output": "Output"}
KIND_STYLES = {"cache_read": CHART_BLUE, "cache_write": CHART_ORANGE, "output": CHART_AQUA, "input": CHART_YELLOW}
# One solid glyph so every bar segment shows exactly its kind's text color.
KIND_GLYPHS = dict.fromkeys(("cache_read", "cache_write", "output", "input"), "█")
KIND_MEANINGS = {
    "cache_read": "context re-read from cache",
    "cache_write": "new context written to cache",
    "output": "what the model wrote, incl. thinking",
    "input": "uncached input",
}


TOKEN_ROW_MEANINGS = {"cache_read": "re-read from cache, cheap", "cache_write": "stored for reuse, premium", "input": "cache miss, full input price", "response": "reply text and tool calls", "thinking": "reasoning, billed as output"}


def allocate_cells(values: dict[str, float], width: int, order: Sequence[str]) -> dict[str, int]:
    """Allocate bar cells by largest remainder, preserving small positive segments when possible."""
    cells = dict.fromkeys(order, 0)
    total = sum(values.get(key, 0) for key in order)
    if width <= 0 or total <= 0:
        return cells
    exact = {key: values.get(key, 0) / total * width for key in order}
    cells = {key: floor(exact[key]) for key in order}
    ranked = sorted(order, key=lambda key: exact[key] - cells[key], reverse=True)
    for key in ranked[:width - sum(cells.values())]:
        cells[key] += 1
    for key in order:
        if values.get(key, 0) > 0 and cells[key] == 0:
            donor = max(order, key=lambda other: cells[other])
            if cells[donor] >= 2:
                cells[donor] -= 1
                cells[key] += 1
    return cells



def _kind_values_of(tokens: TokenBreakdown, cost: CostBreakdown, measure: str) -> dict[str, float]:
    if measure == "usd":
        return {kind: getattr(cost, kind) for kind in KINDS}
    return {"cache_read": tokens.cache_read_tokens, "cache_write": tokens.cache_creation_tokens,
            "input": tokens.input_tokens, "output": tokens.output_tokens}


@dataclass(frozen=True, slots=True)
class PeriodModelRow:
    label: str
    style: str
    usage: ModelUsage | None
    key: tuple[str, str] | None = None
    provider: str | None = None  # lowercase provider key on provider and model rows


def period_model_rows(stats: UsageStats, *, expanded: bool) -> list[PeriodModelRow]:
    """Return the full period row sequence with keys for individual models."""
    return _provider_model_rows(stats, None, expanded)


def _provider_model_rows(stats: UsageStats, max_rows: int | None, expanded: bool = False) -> list[PeriodModelRow]:
    """Group rows by provider, expanding each group that fits the row budget.

    An expanded provider has a label-only row above its individual model totals.
    """
    providers = [p for p in PROVIDER_ORDER if p in stats.provider_tokens and stats.provider_tokens[p].total > 0]
    if not providers:
        return [PeriodModelRow("No usage recorded", "dim", None)]
    if max_rows is None:
        max_rows = len(providers) + sum(len(stats.provider_models.get(p, {})) for p in providers)
    if max_rows <= 0:
        return []

    def provider_usage(p: str) -> ModelUsage:
        return ModelUsage(stats.provider_tokens[p], stats.provider_cost.get(p, CostBreakdown()),
                          thinking_tokens=stats.provider_thinking.get(p, 0))

    def model_key(provider: str, name: str) -> tuple[str, str] | None:
        return (provider.lower(), name) if name != "unknown" else None

    if len(providers) > max_rows:
        visible = providers[:max_rows - 1]
        return [
            PeriodModelRow(p, f"bold {PROVIDER_STYLES[p]}", provider_usage(p), provider=p.lower()) for p in visible
        ] + [PeriodModelRow(f"+{len(providers) - len(visible)} more providers", "dim", None)]
    remaining = max_rows - len(providers)
    rows: list[PeriodModelRow] = []
    for p in providers:
        models = stats.provider_models.get(p, {})
        usage = provider_usage(p)
        style = f"bold {PROVIDER_STYLES[p]}"
        if len(models) == 1:
            name = next(iter(models))
            rows.append(PeriodModelRow(f"{p} · {name}", style, usage, model_key(p, name), p.lower()))
        elif expanded and len(models) >= 2 and len(models) <= remaining:
            rows.append(PeriodModelRow(f"▾ {p} · {len(models)} models", style, None))
            ordered = sorted(models.items(), key=lambda item: item[1].tokens.total, reverse=True)
            for i, (name, model) in enumerate(ordered):
                rows.append(PeriodModelRow(f"  {'└' if i == len(ordered) - 1 else '├'} {name}",
                                           "", model, model_key(p, name), p.lower()))
            remaining -= len(models)
        elif len(models) >= 2:
            rows.append(PeriodModelRow(f"▸ {p} · {len(models)} models", style, usage, provider=p.lower()))
        else:
            rows.append(PeriodModelRow(p, style, usage, provider=p.lower()))
    return rows


def provider_model_row_count(stats: UsageStats, max_rows: int, expanded: bool = False) -> int:
    return len(_provider_model_rows(stats, max_rows, expanded))


def build_provider_model_table(stats: UsageStats, measure: str, width: int, *, max_rows: int, show_header: bool = True, expanded: bool = False) -> Table:
    table = Table(box=None, expand=True, padding=(0, 1), pad_edge=False, show_edge=False, header_style="dim", show_header=show_header)
    # Kind columns follow KINDS, the same order as the Mix bar.
    kind_columns = [KIND_LABELS[kind] for kind in KINDS]
    if width < 100:
        kind_columns.remove(KIND_LABELS["cache_write"])
    show_thinking = width >= 76
    if width >= 100:
        columns = ["Name", "Mix", *kind_columns, "Thinking", "Total", "Hit %"] if show_thinking else ["Name", "Mix", *kind_columns, "Total", "Hit %"]
    elif width >= 70:
        columns = ["Name", "Mix", *kind_columns, "Thinking", "Total"] if show_thinking else ["Name", "Mix", *kind_columns, "Total"]
    else:
        columns = ["Name", "Mix", "Total", "Hit %"]
    for column in columns:
        table.add_column(column, no_wrap=True, overflow="ellipsis", justify="left" if column in ("Name", "Mix") else "right", ratio=1 if column == "Name" else None)
    for row in _provider_model_rows(stats, max_rows, expanded):
        label, style, usage = row.label, row.style, row.usage
        if usage is None:
            table.add_row(Text(label, style=style))
            continue
        values = _kind_values_of(usage.tokens, usage.cost, measure)
        fmt = format_usd if measure == "usd" else format_tokens
        total = "unpriced" if measure == "usd" and usage.cost.total <= 0 and usage.cost.unpriced_tokens else fmt(usage.cost.total if measure == "usd" else usage.tokens.total)
        hit = cache_hit_pct(usage.tokens)
        cell = magnitude_text if measure == "tokens" else Text
        th = usage.thinking_tokens if usage else 0
        th_cell = magnitude_text(format_tokens(th)) if th > 0 else Text("-", style="dim")
        cells = {"Name": Text(label, style=style), "Mix": kind_bar_line(values, 10 if width >= 100 else 6),
                 **{KIND_LABELS[kind]: cell(fmt(values[kind])) for kind in KINDS},
                 "Thinking": th_cell,
                 "Total": cell(total),
                 "Hit %": f"{hit:.0f}%" if hit is not None else "—"}
        table.add_row(*(cells[column] for column in columns))
    return table


_PERIOD_TOTAL_STYLE = "bold bright_white"
_PERIOD_COST_STYLE = "bold bright_green"
_PERIOD_HIT_STYLE = "bold bright_cyan"


def _period_cost_text(cost: CostBreakdown) -> Text:
    total = getattr(cost, "total", None)
    if total is None:
        total = sum(getattr(cost, kind, 0.0) for kind in KINDS)
    amount = "unpriced" if getattr(cost, "unpriced_tokens", 0) and not total else format_usd(total)
    return Text(amount, style=_PERIOD_COST_STYLE)


def _period_metric_cells(tokens: TokenBreakdown, cost: CostBreakdown, measure: str) -> dict[str, Text]:
    values = _kind_values_of(tokens, cost, measure)
    hit = cache_hit_pct(tokens)
    return {
        "Total": _period_cost_text(cost) if measure == "usd" else Text(format_tokens(tokens.total), style=_PERIOD_TOTAL_STYLE),
        **{KIND_LABELS[kind]: Text(format_measure(values[kind], measure), style=KIND_STYLES[kind]) for kind in KINDS},
        "Hit %": Text(f"{hit:.0f}%" if hit is not None else "—", style=_PERIOD_HIT_STYLE),
    }


_SHORT_KIND_LABELS = {"cache_read": "Read", "cache_write": "Write", "input": "Uncached", "output": "Out"}
# (kind labels, total style, separator), richest first. Kind labels: full, short or none.
_SUMMARY_LEVELS = (
    ("full", "full", " · "),
    ("full", "short", " · "),
    ("full", "short", "  "),
    ("short", "short", "  "),
    ("short", "bare", "  "),
    ("none", "bare", "  "),
    ("none", "bare", " "),
    ("none", "compact", " "),
)


def period_summary_lines(stats: UsageStats, measure: str, width: int) -> list[Text]:
    """One line: total and cost, each token kind in its bar color, then hit %.

    Labels, separators and extras shrink until the line fits; it never wraps.
    """
    values = _kind_values_of(stats.tokens, stats.cost, measure)
    hit = cache_hit_pct(stats.tokens)
    cost_is_known = not stats.cost.unpriced_tokens or stats.cost.total > 0
    tokens_text = Text(format_tokens(stats.tokens.total), style=_PERIOD_TOTAL_STYLE)
    cost_text = _period_cost_text(stats.cost)
    tokens_text.stylize("reverse")
    cost_text.stylize("reverse")

    def build(labels: str, total_style: str, sep: str) -> Text:
        first, second = (tokens_text, cost_text) if measure == "tokens" else (cost_text, tokens_text)
        if total_style == "compact":
            prefix = "Total "
        else:
            prefix = "Total tokens " if measure == "tokens" else "Total cost "
        total = Text.assemble((prefix, "dim"))
        total.append_text(first)
        if total_style == "full":
            if measure == "tokens":
                total.append(" / est. " if cost_is_known else " / ", style="dim")
                total.append_text(second)
            else:
                total.append(" est. / " if cost_is_known else " / ", style="dim")
                total.append_text(second)
                total.append(" tokens", style="dim")
        elif total_style == "short":
            total.append(" / ", style="dim")
            total.append_text(second)
        items = [total]
        for kind in KINDS:
            item = Text("■ ", style=KIND_STYLES[kind])
            if labels != "none":
                item.append((KIND_LABELS if labels == "full" else _SHORT_KIND_LABELS)[kind] + " ", style="dim")
            item.append(format_measure(values[kind], measure), style=KIND_STYLES[kind])
            items.append(item)
        items.append(Text.assemble(("Hit % " if labels == "full" else "Hit ", "dim"),
                                   (f"{hit:.0f}%" if hit is not None else "—", _PERIOD_HIT_STYLE)))
        line = Text(no_wrap=True)
        for i, item in enumerate(items):
            if i:
                line.append(sep, style="dim")
            line.append_text(item)
        return line

    for level in _SUMMARY_LEVELS:
        line = build(*level)
        if line.cell_len <= width:
            return [line]
    line.truncate(max(0, width), overflow="ellipsis")
    return [line]


def build_period_model_table(
    rows: Sequence[PeriodModelRow], measure: str, width: int, *,
    show_header: bool = True, selected: tuple[str, str] | None = None,
    effort: Mapping[tuple[str, str], Text] | None = None,
) -> Table:
    """Period rows; ``effort`` adds a column with each model's top effort multiplier.

    ``effort`` is keyed by (provider, model); a (provider, None) key covers a collapsed provider row.
    """
    table = Table(box=None, expand=True, padding=(0, 1), pad_edge=False,
                  show_edge=False, header_style="dim", show_header=show_header)

    def effort_key(row: PeriodModelRow):
        return row.key if row.key is not None else (row.provider, None)

    effort = {effort_key(row): effort[effort_key(row)] for row in rows
              if row.usage is not None and effort and effort_key(row) in effort}
    effort_width = max((cell.cell_len for cell in effort.values()), default=0)
    effort_width = max(effort_width, 5) + 2 if effort else 0
    kind_labels = [KIND_LABELS[kind] for kind in KINDS]
    full_metrics = ["Total", *kind_labels, "Hit %"]
    short_labels = dict(zip(kind_labels, ("Read", "Write", "Input", "Out")))
    entries = [_period_metric_cells(row.usage.tokens, row.usage.cost, measure) if row.usage else {} for row in rows]
    marker_width = 2 if selected is not None else 0
    name_width = min(20, max((cell_len(row.label) + marker_width for row in rows), default=4))
    value_widths = {
        label: max((cells[label].cell_len for cells in entries if cells), default=0)
        for label in full_metrics
    }

    def metrics_width(labels: dict[str, str], metrics: Sequence[str] = full_metrics) -> int:
        return sum(max(value_widths[label], len(labels.get(label, label))) + 2 for label in metrics)

    metrics = full_metrics
    labels: dict[str, str] = {}
    full_width = name_width + effort_width + metrics_width(labels)
    show_mix = full_width + 12 <= width
    if full_width > width:
        labels = short_labels
        if name_width + effort_width + metrics_width(labels) > width:
            metrics = ["Total", "Hit %"]
    show_effort = bool(effort) and name_width + effort_width + metrics_width(labels, metrics) <= width

    table.add_column("Name", ratio=1, no_wrap=True, overflow="ellipsis")
    if show_mix:
        table.add_column("Mix", width=10, no_wrap=True)
    for label in metrics:
        table.add_column(labels.get(label, label), justify="right", no_wrap=True)
    if show_effort:
        table.add_column("Max ×", justify="right", no_wrap=True)

    for row, cells in zip(rows, entries):
        is_selected = selected is not None and row.key == selected
        name = Text(row.label, style=row.style)
        if selected is not None:
            name = Text.assemble(("▶ " if is_selected else "  ", "bold cyan"), name)
        if row.usage is None:
            table.add_row(name)
            continue
        values = [name]
        if show_mix:
            values.append(kind_bar_line(_kind_values_of(row.usage.tokens, row.usage.cost, measure), 10))
        values.extend(cells[label] for label in metrics)
        if show_effort:
            values.append(effort.get(effort_key(row), Text("—", style="dim")))
        table.add_row(*values, style=SELECTED_ROW_STYLE if is_selected else None)
    return table


def kind_bar_line(values: dict[str, float], width: int) -> Text:
    if sum(values.get(key, 0) for key in KINDS) <= 0:
        return Text("░" * width, style="dim")
    cells = allocate_cells(values, width, KINDS)
    line = Text()
    for key in KINDS:
        line.append(KIND_GLYPHS[key] * cells[key], style=KIND_STYLES[key])
    return line


def kind_legend_lines(stats: UsageStats, measure: str, width: int, detailed: bool) -> list[Text]:
    """Legend for token breakdown by kind in compact or detailed format."""
    return _kind_legend_lines(kind_values(stats, measure), measure, width, detailed)


def _kind_legend_lines(values: dict[str, float], measure: str, width: int, detailed: bool) -> list[Text]:
    if detailed and width < 88:
        detailed = False
    total = sum(values.values())

    if detailed:
        # Grid: one column per kind in bar order, then Total; rows for amount and share.
        label_w = 8
        cw = (width - label_w) // (len(KINDS) + 1)
        if cw < 8:
            return []
        head, amounts, shares = Text(" " * label_w), Text("Est. $".ljust(label_w) if measure == "usd" else "Tokens".ljust(label_w), style="dim"), Text("Share".ljust(label_w), style="dim")
        for kind in KINDS:
            v = values.get(kind, 0.0)
            cell = Text(KIND_GLYPHS[kind], style=KIND_STYLES[kind])
            cell.append(f" {KIND_LABELS[kind]}", style="bold")
            cell.truncate(cw, overflow="ellipsis")
            head.append(" " * (cw - cell.cell_len))
            head.append_text(cell)
            label = format_usd(v) if measure == "usd" else format_tokens(v)
            amounts.append(" " * (cw - len(label)))
            amounts.append_text(magnitude_text(label))
            shares.append(share_label(v, total).rjust(cw))
        head.append("Total".rjust(cw), style="bold")
        amounts.append((format_usd(total) if measure == "usd" else format_tokens(total)).rjust(cw), style="bold")
        lines = [head, amounts, shares]
        for line in lines:
            line.no_wrap = True
            line.truncate(width, overflow="ellipsis")
        return lines

    # Compact
    items: list[Text] = []
    for kind in KINDS:
        v = values.get(kind, 0.0)
        if v == 0:
            continue
        amount = format_usd(v) if measure == "usd" else format_tokens(v)
        pct = share_label(v, total)
        label = KIND_LABELS[kind]
        item = Text()
        item.append(KIND_GLYPHS[kind], style=KIND_STYLES[kind])
        item.append(f" {label} {pct} {amount}")
        items.append(item)

    if not items:
        return []

    lines: list[Text] = []
    line = Text()
    for item in items:
        if line.plain and line.cell_len + 3 + item.cell_len > width:
            lines.append(line)
            line = Text()
        if line.plain:
            line.append("   ")
        line.append_text(item)
    if line.plain:
        lines.append(line)

    for l in lines:
        l.no_wrap = True
        l.truncate(width, overflow="ellipsis")
    return lines


def kpi_lines(items: list[Kpi], width: int) -> list[Text]:
    """KPIs as an aligned grid: name, value, and (when wide) what the value means."""
    if not items or width <= 0:
        return []
    detailed = width >= 88
    per_row = 2 if detailed else 3
    cw = width // per_row
    name_w = max(len(item.name or "") for item in items) + 2
    value_w = max(len(item.value) for item in items) + 2
    if name_w + value_w > cw:
        return []
    lines: list[Text] = []
    for i in range(0, len(items), per_row):
        line = Text()
        for item in items[i:i + per_row]:
            cell = Text((item.name or "").ljust(name_w), style="dim")
            cell.append(item.value.ljust(value_w), style="bold")
            if detailed:
                cell.append(item.label, style="dim")
            cell.truncate(cw - 1, overflow="ellipsis")
            cell.append(" " * (cw - cell.cell_len))
            line.append_text(cell)
        line.rstrip()
        line.no_wrap = True
        lines.append(line)
    return lines


def breakdown_lines(
    stats: UsageStats,
    measure: str,
    width: int,
    scope: str,
    *,
    headline_on: bool = True,
    legend: str = "compact",
    kpis_on: bool = False,
) -> list[Text]:
    """Render headline, stacked kind bar, legend, and KPI tiles."""
    lines: list[Text] = []
    if headline_on:
        hl = Text(headline(stats, measure, scope), style="bold")
        hl.no_wrap = True
        hl.truncate(width, overflow="ellipsis")
        lines.append(hl)

    lines.append(kind_bar_line(kind_values(stats, measure), width))

    if legend in ("detailed", "compact"):
        detailed = (legend == "detailed") and (width >= 88)
        key = kind_legend_lines(stats, measure, width, detailed=detailed)
        if key:
            # A gap keeps the color key from reading as part of the bar.
            lines.append(Text(""))
            lines.extend(key)

    if kpis_on:
        lines.extend(kpi_lines(kpis(stats, measure), width))

    return lines


PROVIDER_GLYPHS = {"Claude": "█", "Codex": "▓", "Antigravity": "▒", "Other": "░"}

def provider_lines(stats: UsageStats, measure: str, width: int) -> list[Text]:
    """Render a provider split when multiple providers contribute."""
    breakdown = stats.provider_cost if measure == "usd" else stats.provider_tokens
    values = {provider: breakdown[provider].total for provider in PROVIDER_ORDER if provider in breakdown}
    active = [provider for provider in PROVIDER_ORDER if values.get(provider, 0) > 0]
    if len(active) <= 1:
        return []
    cells = allocate_cells(values, width, PROVIDER_ORDER)
    bar, legend = Text(), Text(no_wrap=True)
    for provider in active:
        bar.append(PROVIDER_GLYPHS[provider] * cells[provider], style=PROVIDER_STYLES[provider])
        if legend:
            legend.append(" · ")
        legend.append(PROVIDER_GLYPHS[provider], style=PROVIDER_STYLES[provider])
        legend.append(f" {provider} {format_measure(values[provider], measure)}")
    legend.truncate(max(0, width), overflow="ellipsis")
    return [bar, legend]

SCOPE_STYLES = {"Main": CHART_BLUE, "Subagents": CHART_MAGENTA}
SCOPE_GLYPHS = {"Main": "█", "Subagents": "▓"}


def merge_buckets(buckets: list[dict[str, int]], starts: list[datetime], max_columns: int) -> list[tuple[datetime, dict[str, int]]]:
    """Combine adjacent buckets, retaining the first start and provider sums."""
    if not buckets or max_columns <= 0:
        return []
    size = (len(buckets) + max_columns - 1) // max_columns
    result = []
    for i in range(0, len(buckets), size):
        totals: dict[str, int] = {}
        for bucket in buckets[i:i + size]:
            for provider, value in bucket.items():
                totals[provider] = totals.get(provider, 0) + value
        result.append((starts[i], totals))
    return result


def stack_column(
    values: dict[str, int], ceiling: int, rows: int, order: Sequence[str] = PROVIDER_ORDER
) -> list[str | None]:
    """Assign each row, bottom first, to the provider covering its midpoint."""
    result: list[str | None] = [None] * rows
    if ceiling <= 0 or rows <= 0:
        return result
    low = 0.0
    for provider in order:
        high = low + values.get(provider, 0) / ceiling * rows
        for row in range(rows):
            if low <= row + 0.5 < high:
                result[row] = provider
        low = high
    if values and sum(values.values()) > 0 and not any(result):
        result[0] = max(order, key=lambda provider: values.get(provider, 0))
    return result


def usage_graph_lines(
    period: PeriodUsage, width: int, plot_rows: int, now: datetime, split: str = "provider",
    measure: str = "tokens",
) -> list[Text]:
    """Render a legend, stacked usage plot, and time labels."""
    legend = Text()
    if split == "scope":
        order = SCOPE_ORDER
        buckets = period.series("scope", measure)
        styles = SCOPE_STYLES
        glyphs = SCOPE_GLYPHS
        if measure == "usd":
            totals = {"Main": period.stats.cost.total - period.stats.subagent_cost.total, "Subagents": period.stats.subagent_cost.total}
        else:
            totals = {
                "Main": period.stats.tokens.total - period.stats.subagent_tokens.total,
                "Subagents": period.stats.subagent_tokens.total,
            }
        for item in order:
            total = totals.get(item, 0)
            if total > 0:
                if legend:
                    legend.append("   ")
                legend.append("■", style=styles[item])
                legend.append(f" {item} {format_measure(total, measure)}")
    else:
        order = PROVIDER_ORDER
        buckets = period.series("provider", measure)
        styles = PROVIDER_STYLES
        glyphs = PROVIDER_GLYPHS
        for provider in PROVIDER_ORDER:
            if provider in period.by_provider:
                if legend:
                    legend.append("   ")
                legend.append("■", style=styles[provider])
                value = period.cost_by_provider[provider].total if measure == "usd" and provider in period.cost_by_provider else period.by_provider[provider].total
                legend.append(f" {provider} {format_measure(value, measure)}")
    if not legend:
        legend.append("No usage recorded")
    legend.truncate(width, overflow="ellipsis")
    merged = merge_buckets(buckets, period.window.bucket_starts, max(1, (width - 6) // 2))
    ceiling = nice_ceiling(max((sum(values.values()) for _, values in merged), default=0))
    n = len(merged)
    bar_w = min(3, max(1, (width - 6) // n - 1)) if n else 1
    columns = [stack_column(values, ceiling, plot_rows, order=order) for _, values in merged]
    lines = [legend]
    for row in range(plot_rows - 1, -1, -1):
        labels = {0: format_axis(0, measure), plot_rows - 1: format_axis(ceiling, measure)}
        if plot_rows >= 5:
            labels[plot_rows // 2] = format_axis(ceiling / 2, measure)
        label = labels.get(row)
        line = Text((label or "")[-5:].rjust(5), style="bold")
        line.append("┤" if label is not None else "│", style="bold")
        for (start, _), column in zip(merged, columns):
            provider = column[row]
            if start >= now:
                line.append("·" * bar_w if row == 0 else " " * bar_w, style="dim")
            elif provider:
                line.append(glyphs[provider] * bar_w, style=styles[provider])
            else:
                line.append(" " * bar_w)
            line.append(" ")
        line.truncate(width)
        lines.append(line)
    def axis_label(start: datetime) -> str:
        if period.window.bucket == "hour":
            return str(start.hour) if start.hour in (0, 6, 12, 18) else ""
        if period.window.key == "week":
            return start.strftime("%a")
        if period.window.key == "lifetime":
            span_days = len(period.window.bucket_starts)
            if span_days > 60:
                return start.strftime("%b")
            return f"{start:%b} {start.day}"
        return str(start.day)

    # One fixed stride for every label, wide enough for the longest label plus a
    # space, so labels stay evenly spaced and each sits under its own bar.
    col_w = bar_w + 1
    longest = max((len(axis_label(start)) for start, _ in merged), default=1)
    stride = 1 if period.window.bucket == "hour" else max(1, -(-(longest + 1) // col_w))
    labels_line = Text(" " * 6)
    for i, (start, _) in enumerate(merged):
        offset = 6 + i * col_w
        label = axis_label(start)
        if label and i % stride == 0 and offset >= labels_line.cell_len + (labels_line.cell_len > 6) and offset + len(label) <= width:
            labels_line.append(" " * (offset - labels_line.cell_len) + label)
    lines.append(labels_line)
    return lines


@dataclass(frozen=True, slots=True)
class ContextBucket:
    """A chronological run of samples drawn as one bar column."""

    first_index: int
    count: int
    low: int
    high: int
    latest: int
    provenances: frozenset[str]
    latest_provenance: str
    has_drop: bool
    provenance_boundary: bool


def bucket_context_samples(samples: Sequence[Any], capacity: int) -> list[ContextBucket]:
    """Split samples into at most `capacity` contiguous chronological buckets.

    Bucket i covers samples [i*n//B, (i+1)*n//B). Each keeps its min/max range,
    its most recent value, whether it contains a drop (including the step from
    the previous bucket), and whether provenance changes inside it or at its start.
    """
    n = len(samples)
    if n == 0 or capacity <= 0:
        return []
    count = min(n, capacity)
    buckets: list[ContextBucket] = []
    for b in range(count):
        start = b * n // count
        end = (b + 1) * n // count
        chunk = samples[start:end]
        values = [s.used_tokens for s in chunk]
        provs = [s.provenance for s in chunk]
        drop = any(samples[i].used_tokens < samples[i - 1].used_tokens for i in range(max(1, start), end))
        boundary = any(samples[i].provenance != samples[i - 1].provenance for i in range(max(1, start), end))
        buckets.append(
            ContextBucket(
                first_index=start,
                count=end - start,
                low=min(values),
                high=max(values),
                latest=values[-1],
                provenances=frozenset(provs),
                latest_provenance=provs[-1],
                has_drop=drop,
                provenance_boundary=boundary,
            )
        )
    return buckets


def _bar_cell(bucket: ContextBucket, row: int, rows: int, ceiling: int) -> tuple[str, str]:
    """Glyph and style for one plot cell (row 0 is the bottom).

    The latest value is drawn with full and eighth blocks. The range above it,
    up to the bucket max, is drawn with RANGE_CHAR only in cells the max covers
    at least halfway, so a peak is never overstated by more than half a row.
    """
    cell = ceiling / rows
    y_low = row * cell
    style = CHART_BLUE if bucket.latest_provenance == "measured" else CHART_YELLOW
    latest = bucket.latest
    if latest > y_low:
        if latest >= y_low + cell:
            return "█", style
        # Partial cell; any nonzero value shows at least one eighth.
        return BLOCKS[min(8, max(1, int((latest - y_low) / cell * 8)))], style
    if bucket.high > latest and bucket.high >= y_low + cell / 2:
        return RANGE_CHAR, style
    return " ", ""


def _sample_time(s: Any) -> str:
    return format_clock(s.timestamp or getattr(s, "observed_at", None))


def _graph_parts(node: ThreadTelemetryNode, width: int, plot_rows: int) -> dict[str, Any]:
    """Build the graph's line groups for one width and row count.

    Keys: header (lines), plot (lines), marker (line or None), marker_required
    (drop/switch present), time (line or None), scale (str or None), extras (legend items).
    """
    plot_rows = max(1, plot_rows)
    samples = list(node.context_samples)
    current_val = node.context_used_tokens or 0
    peak_val = node.observed_peak_tokens or 0
    limit_val = node.context_limit

    has_drop = any(samples[i].used_tokens < samples[i - 1].used_tokens for i in range(1, len(samples)))
    if not has_drop and samples and current_val < peak_val:
        has_drop = True

    if node.context_provenance == "measured":
        prov_style = "yellow" if node.context_uncertainty else "bold cyan"
        prov_label = "Measured (uncertain recency)" if node.context_uncertainty else "Measured"
    elif node.context_provenance == "estimated":
        prov_style = "yellow"
        prov_label = "Estimated"
    else:
        prov_style = "bold"
        prov_label = "Unknown"

    def _limit_parts(with_drop: bool = True) -> list[tuple[str, str]]:
        parts = [("Limit: ", "dim")]
        if limit_val is not None and limit_val > 0:
            parts.append((format_tokens(limit_val), "bold"))
        else:
            parts.append(("unknown", "bold yellow"))
        if has_drop and with_drop:
            parts += [("  ·  ", "dim"), ("Context drop", "yellow")]
        return parts

    head = [
        (prov_label, prov_style),
        ("  ·  ", "dim"),
        ("Current: ", "dim"),
        (format_tokens(current_val), "bold"),
    ]
    peak = [("Peak: ", "dim"), (format_tokens(peak_val), "bold")]
    head += [("  ·  ", "dim")] + peak
    def _header(with_drop: bool) -> list[Text]:
        limit = _limit_parts(with_drop)
        if width >= 75:
            return [Text.assemble(*head, ("  ·  ", "dim"), *limit)]
        first = Text.assemble(*head)
        if first.cell_len <= width:
            return [first, Text.assemble(*limit)]
        return [Text.assemble(*head[:4]), Text.assemble(*peak, ("  ·  ", "dim"), *limit)]

    header = _header(with_drop=True)

    parts: dict[str, Any] = {
        "header": header,
        # Same lines without the optional "Context drop" tail, so a tight
        # budget can trade that tail for the scale and keep the limit.
        "header_lean": _header(with_drop=False),
        "plot": [],
        "marker": None,
        "marker_required": False,
        "time": None,
        "scale": None,
        "extras": [],
    }
    if not samples:
        parts["plot"] = [Text("No context history recorded.", style="bold")]
        return parts

    ceiling = nice_ceiling(max([current_val] + [s.used_tokens for s in samples]))
    # Top row always carries the ceiling; with one row there is no room for 0.
    labels = {0: "0"}
    labels[plot_rows - 1] = format_axis_tokens(ceiling)
    if plot_rows >= 3 and plot_rows % 2 == 1:
        labels[plot_rows // 2] = format_axis_tokens(ceiling / 2)
    axis_w = max(len(v) for v in labels.values()) + 1
    if width - axis_w < 1:
        # Too narrow for labels: keep only the plot.
        labels, axis_w = {}, 0
    plot_w = max(1, width - axis_w)

    buckets = bucket_context_samples(samples, plot_w)
    col_w = max(1, min(3, plot_w // len(buckets)))
    bucketed = any(b.count > 1 for b in buckets)

    def _pad(glyph: str) -> str:
        if col_w == 1:
            return glyph
        if col_w == 2:
            return glyph + " "
        return " " + glyph + " "

    for row in range(plot_rows - 1, -1, -1):
        line = Text()
        if axis_w:
            line.append(labels.get(row, "").rjust(axis_w - 1), style="bold")
            line.append("┤" if row in labels else "│", style="bold")
        for b in buckets:
            glyph, style = _bar_cell(b, row, plot_rows, ceiling)
            line.append(_pad(glyph), style=style)
        parts["plot"].append(line)

    # Marker row: drops, provenance switches, estimated columns.
    # With 3-cell columns a source switch sits in the gap before the column,
    # so it stays visible alongside a drop; narrower columns show one marker.
    markers: list[tuple[str, str, str]] = []
    for b in buckets:
        gap = "┊" if (col_w == 3 and b.provenance_boundary) else " "
        if b.has_drop:
            markers.append((gap, "↓", "bold yellow"))
        elif b.provenance_boundary:
            markers.append((" ", "┊", "bold"))
        elif "estimated" in b.provenances:
            markers.append((gap, "~", "yellow"))
        else:
            markers.append((gap, " ", ""))
    glyphs = {m[0] for m in markers} | {m[1] for m in markers}
    if glyphs - {" "}:
        line = Text(" " * axis_w)
        for gap, glyph, style in markers:
            cell = (gap + glyph + " ") if col_w == 3 else _pad(glyph)
            line.append(cell, style=style)
        parts["marker"] = line
        parts["marker_required"] = bool(glyphs & {"↓", "┊"})

    # Time / order axis; the latest label ends under the last bar.
    used_w = len(buckets) * col_w
    end_col = axis_w + used_w
    first_t, last_t = _sample_time(samples[0]), _sample_time(samples[-1])
    right = ""
    if len(samples) == 1:
        left = f"at {first_t}" if first_t else "sample 1"
    elif not (first_t or last_t):
        left = f"#1 … #{len(samples)} (no times)"
    else:
        left = first_t or "sample 1"
        right = last_t or f"sample {len(samples)}"
    time_line = Text(" " * axis_w)
    if not right:
        time_line.append(left, style="bold")
    elif len(left) + 1 + len(right) <= used_w:
        time_line.append(left, style="bold")
        time_line.append(" " * (used_w - len(left) - len(right)))
        time_line.append(right, style="bold")
    else:
        # Few columns: end the latest label under the last bar, shifting the
        # oldest label left into the axis gutter; overflow only if both cannot fit.
        start = max(len(left) + 1, end_col - len(right))
        left_start = max(0, min(axis_w, start - len(left) - 1))
        time_line = Text(" " * left_start)
        time_line.append(left, style="bold")
        time_line.append(" " * (start - left_start - len(left)))
        time_line.append(right, style="bold")
    parts["time"] = time_line

    parts["scale"] = f"auto axis 0–{format_axis_tokens(ceiling)}, not limit"
    extras: list[str] = []
    if len(samples) == 1:
        extras.append("single reading")
    if bucketed:
        per = -(-len(samples) // len(buckets))
        extras.append(f"█ latest ░ col peak, ≤{per}/col")
    extras += [label for glyph, label in (("↓", "↓ drop"), ("┊", "┊ source switch"), ("~", "~ estimated")) if glyph in glyphs]
    parts["extras"] = extras
    return parts


def _pack_legend(items: list[str], width: int) -> list[Text]:
    """Pack legend items into as few width-bounded lines as possible."""
    if not items:
        return []
    lines: list[Text] = []
    legend = Text(style="bold")
    for item in items:
        if legend.plain and len(legend.plain) + 4 + len(item) > width:
            lines.append(legend)
            legend = Text(style="bold")
        legend.append(("  · " if legend.plain else "") + item)
    lines.append(legend)
    return lines


def _assemble(parts: dict[str, Any], width: int, level: int) -> list[Text]:
    """Join parts, dropping optional lines up to `level`.

    Level 1 drops an optional marker row (no drop/switch), 2 the time line,
    3 extra legend items, 4 merges the scale onto the last header line.
    """
    header = [h.copy() for h in parts["header"]]
    merge = level >= 4 and bool(parts["scale"])
    if merge:
        # Merge the scale onto a header line with room. Failing that, drop the
        # optional "Context drop" tail to make room, keeping the limit; as a
        # last resort the scale replaces the last header line.
        def _try_merge(candidates: list[Text]) -> bool:
            for i in range(len(candidates) - 1, -1, -1):
                merged = candidates[i].copy()
                merged.append("  · " + parts["scale"], style="bold")
                if merged.cell_len <= width:
                    header[i] = merged
                    return True
            return False

        if not _try_merge(header) and not _try_merge(parts["header_lean"]):
            header[-1] = Text(parts["scale"], style="bold")
    lines = header + list(parts["plot"])
    if parts["marker"] is not None and not (level >= 1 and not parts["marker_required"]):
        lines.append(parts["marker"])
    if parts["time"] is not None and level < 2:
        lines.append(parts["time"])
    if not merge:
        items = ([parts["scale"]] if parts["scale"] else []) + (parts["extras"] if level < 3 else [])
        lines += _pack_legend(items, width)
    for line in lines:
        line.no_wrap = True
        line.truncate(width, overflow="ellipsis")
    return lines


def context_graph_min_height(node: ThreadTelemetryNode, width: int, plot_rows: int = 3) -> int:
    """Fewest lines that keep the graph header and `plot_rows` labeled rows (legend merged)."""
    parts = _graph_parts(node, max(1, width), plot_rows)
    return len(_assemble(parts, max(1, width), 4))


def context_graph_lines(
    node: ThreadTelemetryNode,
    width: int,
    plot_rows: int = 3,
    height: int | None = None,
    min_plot_rows: int = 1,
) -> list[Text]:
    """Lines of the context graph, each at most `width` cells.

    With `height`, returns exactly that many lines: plot rows absorb the space,
    and optional lines are dropped (see `_assemble`) before rows go below
    `min_plot_rows` (then below 1).
    """
    width = max(1, width)
    if height is None:
        return _assemble(_graph_parts(node, width, plot_rows), width, 0)
    height = max(1, height)
    best: list[Text] | None = None
    for level in range(5):
        # Axis width (and so buckets and markers) can depend on the row count,
        # so build each candidate for real rather than estimating overhead.
        for rows in range(height, 0, -1):
            if rows < min_plot_rows and level < 4:
                break
            lines = _assemble(_graph_parts(node, width, rows), width, level)
            if len(lines) == height:
                return lines
            if len(lines) < height and best is None:
                best = lines
            if len(lines) < height:
                break
        if best is not None:
            break
    if best is None:
        best = _assemble(_graph_parts(node, width, 1), width, 4)
    return best[:height] + [Text("") for _ in range(height - len(best))]


class _ContextGraphBody:
    """Renders context graph lines at the narrower of `width` and the console width."""

    def __init__(self, node: ThreadTelemetryNode, width: int, plot_rows: int, height: int | None, min_plot_rows: int = 1) -> None:
        self.min_plot_rows = min_plot_rows
        self.node = node
        self.width = width
        self.plot_rows = plot_rows
        self.height = height

    def lines(self, width: int) -> list[Text]:
        return context_graph_lines(self.node, width, self.plot_rows, self.height, self.min_plot_rows)

    def __rich_console__(self, console: Any, options: Any) -> Any:
        yield from self.lines(min(self.width, options.max_width))


def render_context_graph(
    node: ThreadTelemetryNode,
    width: int = 60,
    compact: bool = False,
    as_panel: bool = True,
    height: int | None = None,
    plot_rows: int | None = None,
    min_plot_rows: int = 1,
    max_height: int | None = None,
) -> Panel | Group:
    """Render context occupancy as bars on an automatic token axis.

    `width` caps the line width; `height`, when given, is the exact number of
    lines to produce (plot rows absorb the remainder). `max_height`, when given,
    caps the maximum lines produced. Otherwise `plot_rows` applies, defaulting
    to 3 when compact and 5 otherwise.
    """
    rows = plot_rows if plot_rows is not None else (3 if compact else 5)
    eff_height = height
    if eff_height is not None and max_height is not None:
        eff_height = min(eff_height, max_height)
    elif eff_height is None and max_height is not None:
        eff_height = max_height
    body = _ContextGraphBody(node, width - 4 if as_panel else width, rows, eff_height, min_plot_rows)
    if as_panel:
        return Panel(Group(body), title="[bold]Context History[/]", box=box.ROUNDED, expand=True)
    return Group(body)


def activity_range_label(start: int, shown: int, total: int) -> str:
    """Visible range such as '4–6 of 12' (1-based, inclusive)."""
    if total <= 0 or shown <= 0:
        return f"0 of {total}"
    return f"{start + 1}–{start + shown} of {total}"


def activity_tokens_cell(entry: ActivityEntry, measure: str = "tokens", model: str | None = None, syncing: bool = False) -> str:
    if syncing:
        return "syncing…"
    if entry.total_tokens is None:
        return "—"
    approx = entry.usage_provenance == "cumulative_fallback" or entry.usage_status == "partial"
    if measure == "usd":
        if entry.detail is None:
            return "—"
        cost = step_usd((entry.detail.model or model) if entry.detail else model, entry.detail)
        if cost.total <= 0 and cost.unpriced_tokens:
            return "unpriced"
        return format_usd(cost.total) + ("~" if approx else "")
    return format_tokens(entry.total_tokens) + ("~" if approx else "")


def build_activity_table(
    entries: list[ActivityEntry],
    *,
    selected_id: str | None = None,
    focused: bool = False,
    interactive: bool = False,
    show_header: bool = True,
    title: str | None = None,
    box_style: box.Box = box.SIMPLE_HEAD,
    range_label: str | None = None,
    measure: str = "tokens",
    model: str | None = None,
    syncing: bool = False,
    detailed: bool = False,
    width: int = 80,
) -> Table:
    """Compact activity feed: descriptive title, total tokens, duration.

    Shared by the live browser (``interactive`` adds the selection marker and
    highlight) and the one-shot snapshot.
    """
    is_detailed = detailed and interactive
    if is_detailed and width >= 100:
        mode = "wide"
    elif is_detailed and 70 <= width < 100:
        mode = "medium"
    else:
        mode = "compact"

    if interactive:
        # The section rule above carries the name, range and focus; the header names columns only.
        table = Table(box=None, expand=True, padding=(0, 1), show_header=show_header, pad_edge=False, show_edge=False, header_style="dim")
    else:
        table = Table(title=title, box=box_style, expand=True, show_header=show_header)

    header = "" if interactive else "Activity"
    tokens_col = "Cost" if measure == "usd" else "Tokens"

    if mode == "wide":
        distinct_models = {
            entry.detail.model or model
            for entry in entries
            if not entry.is_launch and entry.detail is not None
        }
        show_model = len(distinct_models) >= 2

        table.add_column(header, ratio=1, no_wrap=True, overflow="ellipsis")
        if show_model:
            table.add_column("Model", no_wrap=True)
        table.add_column("Mix", justify="left", no_wrap=True)
        table.add_column("Cache hit", justify="right", no_wrap=True)
        table.add_column("New in", justify="right", no_wrap=True)
        table.add_column("Out", justify="right", no_wrap=True)
        table.add_column(tokens_col, justify="right", no_wrap=True)
        table.add_column("Time", justify="right", no_wrap=True)
    elif mode == "medium":
        table.add_column(header, ratio=1, no_wrap=True, overflow="ellipsis")
        table.add_column("Mix", justify="left", no_wrap=True)
        table.add_column(tokens_col, justify="right", no_wrap=True)
        table.add_column("Time", justify="right", no_wrap=True)
    else:
        table.add_column(header, ratio=1, no_wrap=True, overflow="ellipsis")
        table.add_column(tokens_col, justify="right", no_wrap=True)
        table.add_column("Time", justify="right", no_wrap=True)

    for entry in entries:
        duration = "—" if entry.is_launch else format_duration(entry.duration_seconds)
        tokens_str = magnitude_text(activity_tokens_cell(entry, measure, model, syncing))

        is_sel = entry.entry_id == selected_id
        highlighted = is_sel and focused
        if interactive:
            title_text = Text()
            title_text.append("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
            title_text.append(entry.title)
        else:
            title_text = Text(entry.title)

        th = getattr(entry.detail, "thinking_tokens", 0) if (not entry.is_launch and entry.detail is not None) else 0
        if th > 0:
            title_text.append(f" [th {format_tokens(th)}]", style="" if highlighted else "dim")

        if mode == "wide":
            if entry.is_launch or entry.detail is None:
                model_cell = ""
                mix_cell = ""
                cache_hit_cell = ""
                new_in_cell = ""
                out_cell = ""
            else:
                step = entry.detail
                step_model = step.model or model
                model_cell = split_model_reasoning(step_model)[0] or ""
                step_tokens = TokenBreakdown()
                step_tokens.add_step(step)
                step_cost = step_usd(step_model, step)
                values = _kind_values_of(step_tokens, step_cost, measure)
                fmt = format_usd if measure == "usd" else format_tokens
                mix_cell = kind_bar_line(values, 8)
                cache_hit_cell = magnitude_text(fmt(values["cache_read"]))
                new_in_cell = magnitude_text(fmt(values["input"] + values["cache_write"]))
                out_cell = magnitude_text(fmt(values["output"]))

            row_cells = [title_text]
            if show_model:
                row_cells.append(model_cell)
            row_cells.extend([mix_cell, cache_hit_cell, new_in_cell, out_cell, tokens_str, duration])
            table.add_row(*row_cells, style=SELECTED_ROW_STYLE if highlighted else "")
        elif mode == "medium":
            if entry.is_launch or entry.detail is None:
                mix_cell = ""
            else:
                step = entry.detail
                step_model = step.model or model
                step_tokens = TokenBreakdown()
                step_tokens.add_step(step)
                step_cost = step_usd(step_model, step)
                values = _kind_values_of(step_tokens, step_cost, measure)
                mix_cell = kind_bar_line(values, 6)
            table.add_row(title_text, mix_cell, tokens_str, duration, style=SELECTED_ROW_STYLE if highlighted else "")
        else:
            cells: list[Any] = [title_text, tokens_str, duration]
            if interactive:
                table.add_row(*cells, style=SELECTED_ROW_STYLE if highlighted else "")
            else:
                table.add_row(*cells)

    if interactive and not entries:
        table.add_row("No recorded activity for this agent.", *([""] * (len(table.columns) - 1)))
    return table


def build_subagents_table(
    children: Sequence[ThreadTelemetryNode] | list,
    selected_id: str | None = None,
    focused: bool = False,
    width: int = 80,
    measure: str = "tokens",
    show_header: bool = True,
) -> Table:
    """Dedicated interactive table for child subagents."""
    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        show_header=show_header,
        pad_edge=False,
        show_edge=False,
        header_style="dim",
    )
    tokens_col = "Cost" if measure == "usd" else "Tokens"
    show_thinking_response = width >= 76

    table.add_column("", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Steps", justify="right", no_wrap=True)
    if show_thinking_response:
        table.add_column("Thinking", justify="right", no_wrap=True)
        table.add_column("Response", justify="right", no_wrap=True)
    table.add_column(tokens_col, justify="right", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)

    for child in children:
        is_sel = child.thread_id == selected_id
        highlighted = is_sel and focused
        title = Text()
        title.append("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
        title.append(child.title or child.thread_id, style="" if highlighted else (get_status_style(child.status) or "bold"))

        m = child.rollup_metrics or TokenMetricsSummary()
        step_count = str(getattr(m, "step_count", 0))

        th = getattr(m, "thinking_tokens", 0) or 0
        if th > 0:
            thinking_cell = magnitude_text(format_tokens(th))
        else:
            thinking_cell = Text("-", style="dim")

        resp = getattr(m, "response_tokens", 0) or 0
        response_cell = magnitude_text(format_tokens(resp))

        if measure == "usd":
            cost = node_cost(child)
            if cost.total <= 0 and cost.unpriced_tokens:
                cost_str = "unpriced"
            else:
                cost_str = format_usd(cost.total)
        else:
            cost_str = format_tokens(getattr(m, "total_tokens", 0))
        cost_cell = magnitude_text(cost_str)

        duration_cell = format_duration(getattr(m, "duration_seconds", 0.0))

        row_cells = [
            title,
            child.model or "unknown",
            step_count,
        ]
        if show_thinking_response:
            row_cells.extend([thinking_cell, response_cell])
        row_cells.extend([cost_cell, duration_cell])

        table.add_row(*row_cells, style=SELECTED_ROW_STYLE if highlighted else "")
    return table


def section_rule(title: str, width: int, *, note: str = "", focused: bool = False) -> Text:
    """The one section separator used across the live TUI: ``─ Title · note ─────``.

    A focused section (the one W/S acts on) starts with ``▌`` and is drawn in
    bold cyan; every other rule is dim. The rule always fills ``width``.
    """
    rule = Text()
    if focused:
        rule.append("▌", style="bold cyan")
        rule.append(f" {title}", style="bold cyan")
        if note:
            rule.append(f" · {note}", style="cyan")
        rule.append(" ")
        dashes = max(3, width - rule.cell_len)
        rule.append("─" * dashes, style="dim cyan")
    else:
        rule.append("─", style="dim")
        rule.append(f" {title}", style="bold")
        if note:
            rule.append(f" · {note}", style="dim")
        rule.append(" ")
        dashes = max(3, width - rule.cell_len)
        rule.append("─" * dashes, style="dim")
    rule.no_wrap = True
    rule.truncate(max(1, width), overflow="ellipsis")
    return rule


def _section_rule(title: str, width: int) -> Text:
    return section_rule(title, width)


BOX_FOCUSED_STYLE = "bold cyan"
BOX_DIM_STYLE = "dim"
SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def boxed(
    lines: Sequence[str | Text],
    width: int,
    *,
    title: str | Text = "",
    note: str | Text = "",
    footer: str | Text = "",
    focused: bool = False,
    height: int | None = None,
) -> list[Text]:
    """Rounded box with exact width and optional title, note, footer, and height.

    Every returned line has cell_len == width and no_wrap=True.
    """
    target_height = max(2, height) if height is not None else len(lines) + 2
    if width < 6:
        return [Text(" " * max(0, width), no_wrap=True) for _ in range(target_height)]

    border_style = BOX_FOCUSED_STYLE if focused else BOX_DIM_STYLE

    # Parse title
    has_title = False
    title_t = Text()
    if title:
        if isinstance(title, Text):
            if title.plain:
                has_title = True
                title_t = title.copy()
        else:
            title_str = str(title)
            if title_str:
                has_title = True
                title_t = Text(title_str, style="bold cyan" if focused else "bold")

    # Parse note
    has_note = False
    note_t = Text()
    if note:
        if isinstance(note, Text):
            if note.plain:
                has_note = True
                note_t = note.copy()
        else:
            note_str = str(note)
            if note_str:
                has_note = True
                note_t = Text(note_str, style="dim")

    # Fit title and note
    if has_title and has_note:
        if width < title_t.cell_len + note_t.cell_len + 9:
            avail_note = width - 9 - title_t.cell_len
            if avail_note >= 4:
                note_t.truncate(avail_note, overflow="ellipsis")
            else:
                has_note = False

    if has_title and not has_note:
        if width < title_t.cell_len + 6:
            avail_title = width - 6
            if avail_title >= 1:
                title_t.truncate(avail_title, overflow="ellipsis")
            else:
                has_title = False

    if not has_title and has_note:
        if width < note_t.cell_len + 6:
            avail_note = width - 6
            if avail_note >= 4:
                note_t.truncate(avail_note, overflow="ellipsis")
            else:
                has_note = False

    # Top line
    top = Text(no_wrap=True)
    if has_title and has_note:
        fill = width - (title_t.cell_len + note_t.cell_len + 8)
        top.append("╭─", style=border_style)
        top.append(" ")
        top.append_text(title_t)
        top.append(" ")
        top.append("─" * fill, style=border_style)
        top.append(" ")
        top.append_text(note_t)
        top.append(" ")
        top.append("─╮", style=border_style)
    elif has_title:
        fill = width - (title_t.cell_len + 5)
        top.append("╭─", style=border_style)
        top.append(" ")
        top.append_text(title_t)
        top.append(" ")
        top.append("─" * fill, style=border_style)
        top.append("╮", style=border_style)
    elif has_note:
        fill = width - (note_t.cell_len + 5)
        top.append("╭", style=border_style)
        top.append("─" * fill, style=border_style)
        top.append(" ")
        top.append_text(note_t)
        top.append(" ")
        top.append("─╮", style=border_style)
    else:
        top.append("╭" + "─" * (width - 2) + "╮", style=border_style)

    # Footer
    has_footer = False
    footer_t = Text()
    if footer:
        if isinstance(footer, Text):
            if footer.plain:
                has_footer = True
                footer_t = footer.copy()
        else:
            footer_str = str(footer)
            if footer_str:
                has_footer = True
                footer_t = Text(footer_str, style="dim")

    if has_footer:
        if width < footer_t.cell_len + 6:
            avail_footer = width - 6
            if avail_footer >= 4:
                footer_t.truncate(avail_footer, overflow="ellipsis")
            else:
                has_footer = False

    # Bottom line
    bot = Text(no_wrap=True)
    if has_footer:
        fill = width - (footer_t.cell_len + 5)
        bot.append("╰", style=border_style)
        bot.append("─" * fill, style=border_style)
        bot.append(" ")
        bot.append_text(footer_t)
        bot.append(" ")
        bot.append("─╯", style=border_style)
    else:
        bot.append("╰" + "─" * (width - 2) + "╯", style=border_style)

    # Content lines
    content_count = target_height - 2
    inner_width = width - 4
    lines_to_show = list(lines[:content_count])
    while len(lines_to_show) < content_count:
        lines_to_show.append("")

    content_rows = []
    for line in lines_to_show:
        if isinstance(line, Text):
            c = line.copy()
        elif line is not None:
            c = Text(str(line))
        else:
            c = Text()
        if c.cell_len > inner_width:
            c.truncate(inner_width, overflow="ellipsis")
        if c.cell_len < inner_width:
            c.pad_right(inner_width - c.cell_len)
        row = Text(no_wrap=True)
        row.append("│", style=border_style)
        row.append(" ")
        row.append_text(c)
        row.append(" ")
        row.append("│", style=border_style)
        content_rows.append(row)

    return [top, *content_rows, bot]


def hstack(
    columns: Sequence[Sequence[str | Text]],
    widths: Sequence[int],
    gap: int = 1,
) -> list[Text]:
    """Horizontal stack of columns joined left to right.

    A shorter column is padded with blank lines of widths[i].
    Each piece is padded or truncated to its width.
    Result length is the max column length.
    """
    n = len(columns)
    if n == 0:
        return []
    max_len = max((len(c) for c in columns), default=0)
    if max_len == 0:
        return []

    result = []
    for k in range(max_len):
        row = Text(no_wrap=True)
        for i in range(n):
            if i > 0 and gap > 0:
                row.append(" " * gap)
            w = widths[i] if i < len(widths) else 0
            if k < len(columns[i]):
                piece = columns[i][k]
                cell = piece.copy() if isinstance(piece, Text) else Text(str(piece))
            else:
                cell = Text()
            if w <= 0:
                cell = Text()
            else:
                if cell.cell_len > w:
                    cell.truncate(w, overflow="ellipsis")
                if cell.cell_len < w:
                    cell.pad_right(w - cell.cell_len)
            row.append_text(cell)
        result.append(row)
    return result


def tab_title(tabs: Sequence[tuple[str, str]], active: str) -> Text:
    """Border tabs. tabs = [(key, label)]; renders ' 1 ● Overview │ 2 Activity 23 │ 3 Subagents 3 '.

    Digit = 1-based position. Active: '{n} ● {label}' bold cyan; others '{n} {label}' dim; ' │ ' dim separators;
    one leading and one trailing space. Same look as cli._provider_tabs_title.
    """
    if not tabs:
        return Text("")
    title = Text()
    title.append(" ")
    for i, (key, label) in enumerate(tabs, 1):
        if i > 1:
            title.append(" │ ", style="dim")
        is_active = key == active
        if is_active:
            title.append(f"{i} ● {label}", style="bold cyan")
        else:
            title.append(f"{i} {label}", style="dim")
    title.append(" ")
    return title


def renderable_lines(renderable: Any, width: int) -> list[Text]:
    """Render any Rich renderable at `width` into styled Text lines, each padded/truncated to exactly width, no_wrap=True."""
    console = Console(width=width, force_terminal=True, color_system="truecolor", record=False)
    lines = console.render_lines(renderable, console.options.update(width=width, height=None), pad=True)
    out: list[Text] = []
    for line in lines:
        t = Text(no_wrap=True)
        for seg in line:
            t.append(seg.text, style=seg.style)
        if t.cell_len < width:
            t.pad_right(width - t.cell_len)
        elif t.cell_len > width:
            t.truncate(width)
        t.no_wrap = True
        out.append(t)
    return out


def sparkline(
    values: Sequence[float | int | None],
    width: int,
    style: str = CHART_BLUE,
) -> Text:
    """Sparkline rendered in exactly width cells."""
    if width <= 0:
        return Text("", no_wrap=True)
    n = len(values)
    if n > width:
        items = []
        for i in range(width):
            start = floor(i * n / width)
            end = floor((i + 1) * n / width)
            group = values[start:end]
            non_none = [x for x in group if x is not None]
            if not non_none:
                items.append(None)
            else:
                items.append(sum(non_none))
        pad = 0
    else:
        # Stretch a short series across the full width, so a 7-day week fills its card.
        items = [values[floor(i * n / width)] for i in range(width)] if n else []
        pad = width - len(items)

    non_none_items = [x for x in items if x is not None]
    vmax = max(non_none_items) if non_none_items else 0

    res = Text(no_wrap=True)
    if pad > 0:
        res.append(" " * pad)

    for v in items:
        if v is None:
            res.append(" ")
        elif vmax <= 0 or v <= 0:
            res.append("▁", style="dim")
        else:
            idx = min(7, max(0, ceil(v / vmax * 8) - 1))
            res.append(SPARK_BLOCKS[idx], style=style)

    return res


def format_ago(ts: datetime | None, now: datetime) -> str:
    """Relative time helper: 'now', '5m ago', '3h ago', '2d ago', or 'Nov 14'."""
    if ts is None:
        return "—"
    if ts.tzinfo is None and now.tzinfo is not None:
        ts = ts.replace(tzinfo=now.tzinfo)
    elif ts.tzinfo is not None and now.tzinfo is None:
        now = now.replace(tzinfo=ts.tzinfo)
    s = max(0.0, (now - ts).total_seconds())
    if s < 60:
        return "now"
    if s < 3600:
        m = int(s // 60)
        return f"{m}m ago"
    if s < 86400:
        h = int(s // 3600)
        return f"{h}h ago"
    if s < 30 * 86400:
        d = int(s // 86400)
        return f"{d}d ago"
    return f"{ts.astimezone(now.tzinfo):%b %d}"


def usage_card_lines(
    stats: UsageStats | None,
    measure: str,
    width: int,
    *,
    title: str,
    date_label: str,
    spark: Sequence[float | None],
    focused: bool,
    selected: bool,
) -> list[Text]:
    """Usage card for period summaries (6 lines, boxed)."""
    iw = max(0, width - 4)

    title_str = f"▶ {title}" if selected else title
    if selected and focused:
        title_style = "bold cyan"
    elif selected:
        title_style = "bold"
    else:
        title_style = "dim"
    box_title = Text(title_str, style=title_style)

    if stats is not None:
        cost_obj = getattr(stats, "cost", None)
        tokens_obj = getattr(stats, "tokens", None)
        cost_total = getattr(cost_obj, "total", 0.0) if cost_obj else 0.0
        tokens_total = getattr(tokens_obj, "total", 0) if tokens_obj else 0
        val = cost_total if measure == "usd" else tokens_total
        total_str = format_measure(val, measure)
        line1 = magnitude_text(total_str)
        thinking = getattr(stats, "thinking_tokens", 0) or 0
        if thinking > 0:
            think_str = f"think {format_tokens(thinking)}"
            if line1.cell_len + 1 + len(think_str) <= iw:
                pad = iw - line1.cell_len - len(think_str)
                line1.append(" " * pad)
                line1.append(think_str, style="dim")
    else:
        line1 = magnitude_text("…")

    if stats is not None:
        tokens_obj = getattr(stats, "tokens", None)
        cost_obj = getattr(stats, "cost", None)
        values = _kind_values_of(tokens_obj, cost_obj, measure)
        line2 = kind_bar_line(values, iw)
    else:
        line2 = Text("░" * iw, style="dim")

    line3 = sparkline(spark, iw)

    # A blank row between the mix bar and the sparkline keeps the two bars from touching.
    return boxed(
        [line1, line2, Text(""), line3],
        width=width,
        title=box_title,
        note=date_label,
        focused=selected and focused,
        height=6,
    )


DATE_LABEL_WIDTH = 13  # "Nov 09–Nov 15"


def usage_row_line(
    label: str,
    date_label: str,
    stats: UsageStats | None,
    measure: str,
    width: int,
    *,
    pointed: bool,
    focused: bool,
) -> Text:
    """Compact usage row for narrow layouts."""
    line = Text()
    pointer_style = "bold cyan" if focused else "dim"
    line.append("▶ " if pointed else "  ", style=pointer_style)
    line.append(label.ljust(11))

    if stats is not None:
        cost_obj = getattr(stats, "cost", None)
        tokens_obj = getattr(stats, "tokens", None)
        cost_total = getattr(cost_obj, "total", 0.0) if cost_obj else 0.0
        tokens_total = getattr(tokens_obj, "total", 0) if tokens_obj else 0
        val = cost_total if measure == "usd" else tokens_total
        total_str = format_measure(val, measure)
    else:
        total_str = "…"
    total_text = magnitude_text(total_str)

    if date_label and (line.cell_len + len(date_label) + total_text.cell_len + 2 <= width):
        # Pad to the widest label ("Nov 09–Nov 15") so every row's bar starts in the same column.
        padded = date_label.ljust(DATE_LABEL_WIDTH)
        if line.cell_len + len(padded) + total_text.cell_len + 2 > width:
            padded = date_label
        line.append(padded, style="dim")

    left_len = line.cell_len
    gap = width - left_len - total_text.cell_len

    if gap >= 6:
        bar_w = gap - 2
        tokens_obj = getattr(stats, "tokens", None)
        cost_obj = getattr(stats, "cost", None)
        values = _kind_values_of(tokens_obj, cost_obj, measure) if stats is not None else {}
        bar = kind_bar_line(values, bar_w)
        line.append(" ")
        line.append_text(bar)
        line.append(" ")
    else:
        line.append(" " * max(0, gap))

    line.append_text(total_text)

    if line.cell_len > width:
        line.truncate(width, overflow="ellipsis")
    elif line.cell_len < width:
        line.append(" " * (width - line.cell_len))
    line.no_wrap = True

    if pointed and focused:
        line.stylize(SELECTED_ROW_STYLE)

    return line


def kind_rows(tokens: TokenBreakdown | None, cost: CostBreakdown | None, measure: str, width: int, thinking_tokens: int = 0) -> list[Text]:
    """Render token kinds and total in exactly width cells."""
    iw = max(0, width)
    content: list[Text] = []
    bw = max(4, iw - 12 - 10)
    tokens_obj = tokens
    tokens_total = getattr(tokens_obj, "total", 0) if tokens_obj else 0
    if tokens_obj and not hasattr(tokens_obj, "total"):
        tokens_total = (
            getattr(tokens_obj, "input_tokens", 0)
            + getattr(tokens_obj, "cache_read_tokens", 0)
            + getattr(tokens_obj, "cache_creation_tokens", 0)
            + getattr(tokens_obj, "output_tokens", 0)
        )

    cost_obj = cost
    kind_tokens_map = {
        "cache_read": getattr(tokens_obj, "cache_read_tokens", 0) if tokens_obj else 0,
        "cache_write": getattr(tokens_obj, "cache_creation_tokens", 0) if tokens_obj else 0,
        "input": getattr(tokens_obj, "input_tokens", 0) if tokens_obj else 0,
        "output": getattr(tokens_obj, "output_tokens", 0) if tokens_obj else 0,
    }

    kinds_order = ("cache_read", "cache_write", "input", "output")
    for k in kinds_order:
        k_tok = kind_tokens_map[k]
        share = k_tok / tokens_total if tokens_total > 0 else 0.0
        filled = min(bw, max(0, round(share * bw)))

        if measure == "usd":
            k_cost = getattr(cost_obj, k, 0.0) if cost_obj else 0.0
            val_text = Text(format_usd(k_cost))
        else:
            val_text = magnitude_text(format_tokens(k_tok))

        row = Text()
        row.append(KIND_LABELS[k].ljust(12))
        row.append(KIND_GLYPHS[k] * filled, style=KIND_STYLES[k])
        row.append("░" * (bw - filled), style="dim")
        pad = max(1, iw - 12 - bw - val_text.cell_len)
        row.append(" " * pad)
        row.append_text(val_text)
        row.no_wrap = True
        content.append(row)

    # Optional thinking is already included in output tokens.
    thinking = thinking_tokens or 0
    if thinking > 0:
        th_val = format_tokens(thinking)
        th_row = Text()
        th_row.append("  of which thinking", style="dim")
        pad = max(1, iw - 19 - len(th_val))
        th_row.append(" " * pad)
        th_row.append(th_val, style="dim")
        th_row.no_wrap = True
        content.append(th_row)

    # Total remains a token count in both measures.
    tot_row = Text()
    tot_row.append("Total", style="bold")
    tot_val = magnitude_text(format_tokens(tokens_total))
    pad = max(1, iw - 5 - tot_val.cell_len)
    tot_row.append(" " * pad)
    tot_row.append_text(tot_val)
    tot_row.no_wrap = True
    content.append(tot_row)

    for row in content:
        row.truncate(iw, overflow="ellipsis")
        row.pad_right(max(0, iw - row.cell_len))
    return content


def _inspector_breakdown_lines(tokens, cost, measure: str, width: int, thinking: int) -> list[Text]:
    values = _kind_values_of(tokens, cost, measure)
    if measure == "usd":
        prefix = "Total cost "
        amount = _period_cost_text(cost)
    else:
        prefix = "Total tokens "
        amount = Text(format_tokens(getattr(tokens, "total", sum(values.values()))), style=_PERIOD_TOTAL_STYLE)
    amount.stylize("reverse")
    total = Text.assemble((prefix, "dim"), amount)
    lines = [total, kind_bar_line(values, width), *_kind_legend_lines(values, measure, width, detailed=False)]
    if thinking:
        lines.append(Text(f"Output includes {format_tokens(thinking)} thinking tokens", style="dim"))
    return lines


def session_header(node: ThreadTelemetryNode, crumbs: Sequence[str], measure: str, width: int, now: datetime) -> Text:
    """Render the session identity strip with its date at the right edge."""
    width = max(0, width)
    date = Text(f"{now.strftime('%a')} {now.day} {now.strftime('%b')}", style="dim")
    crumb = Text(" › ".join(crumbs))
    status = Text((node.status or "").upper(), style=get_status_style(node.status) or "bold")
    total = Text("Total ")
    if measure == "usd":
        cost = node_cost(node)
        # Spend with no list price reads 'unpriced', not $0 (same rule as screen_common._agent_total).
        total_label = "unpriced" if cost.total <= 0 and cost.unpriced_tokens else format_measure(cost.total, measure)
    else:
        total_label = format_measure(node.rollup_metrics.total_tokens, measure)
    total.append_text(magnitude_text(total_label))
    pill = model_pill(node.model, family_label(provider_key(node.driver)))
    prefix = Text("t3-top", style="bold cyan")
    optional = [status, total, pill]
    def size() -> int:
        parts = [prefix] + ([crumb] if crumb.plain else []) + [part for part in optional if part.plain] + [date]
        return sum(part.cell_len for part in parts) + max(0, len(parts) - 1) * 3
    while size() > width and optional:
        optional.pop()
    if size() > width and crumb.plain:
        available = max(0, width - (size() - crumb.cell_len))
        if available < 2:
            crumb = Text("")
        else:
            from rich.cells import cell_len
            tail = crumb.plain
            while tail and cell_len("… " + tail) > available:
                tail = tail[1:]
            crumb = Text("… " + tail)
    parts = [prefix] + ([crumb] if crumb.plain else []) + [part for part in optional if part.plain]
    result = Text(no_wrap=True)
    for part in parts:
        if result.plain:
            result.append(" · ", style="dim")
        result.append_text(part)
    if result.cell_len + date.cell_len + 1 <= width:
        result.append(" " * (width - result.cell_len - date.cell_len))
        result.append_text(date)
    result.truncate(width, overflow="crop")
    result.pad_right(max(0, width - result.cell_len))
    return result


def activity_preview_lines(entry: ActivityEntry | None, measure: str, width: int, height: int) -> list[Text]:
    """Render the selected activity's usage and tool calls."""
    iw = max(0, width - 4)
    if entry is None:
        return boxed([Text("Nothing selected", style="dim italic")], width, title="Preview", height=height)
    title = Text(entry.title, style="bold", no_wrap=True)
    title.truncate(iw, overflow="ellipsis")
    info = Text(entry.kind + " · ")
    info.append(entry.status, style=get_status_style(entry.status))
    info.append(" · " + format_duration(entry.duration_seconds), style="dim")
    content = [title, info, Text("")]
    step = entry.detail
    if step is None:
        content.append(Text("No token usage", style="dim"))
    else:
        tokens = TokenBreakdown(step.input_tokens, step.cache_read_tokens, step.cache_creation_tokens, step.output_tokens)
        content.extend(kind_rows(tokens, step_usd(step.model, step), measure, iw, step.thinking_tokens))
    content.append(Text(""))
    tools = step.tool_calls if step else []
    remaining = max(0, height - 2 - len(content))
    shown = min(len(tools), remaining)
    if len(tools) > remaining and remaining:
        shown = remaining - 1
    content.extend(Text("• " + name) for name in tools[:shown])
    if len(tools) > shown and remaining:
        content.append(Text(f"+{len(tools) - shown} more", style="dim"))
    return boxed(content, width, title="Preview", height=height)


def subagent_inspector_lines(child: ThreadTelemetryNode | None, measure: str, width: int, height: int) -> list[Text]:
    """Render rollup usage for a selected subagent."""
    if child is None:
        return boxed([Text("Nothing selected", style="dim italic")], width, title="Inspector", note="rollup", height=height)
    iw = max(0, width - 4)
    title = Text(child.title, style="bold", no_wrap=True)
    title.truncate(iw, overflow="ellipsis")
    family = family_label(child.provider or provider_key(child.driver, child.provider_instance_id))
    model = model_provider_line(child.model, family)
    info = Text(child.status or "", style=get_status_style(child.status))
    info.append(f" · steps {child.rollup_metrics.step_count} · {format_duration(child.rollup_metrics.duration_seconds)}", style="dim")
    stats = stats_for_node(child)
    content = [title, model, info, reasoning_line(child.model, child.thinking_level), Text("")]
    content.extend(_inspector_breakdown_lines(stats.tokens, stats.cost, measure, iw, stats.thinking_tokens))
    return boxed(content, width, title="Inspector", note="rollup", height=height)


def model_history_lines(history, model: str | None, family: str | None, width: int) -> list[Text]:
    lines = [Text("Model history", style="bold")]
    if history and history.providers:
        for provider in history.providers:
            models = dict.fromkeys(split_model_reasoning(name)[0] or name
                                   for name in history.models_by_provider.get(provider, ()))
            label = f"{family_label(provider)}: " + (", ".join(models) if models else "unknown model")
            lines.extend(Text(part) for part in wrap_cells(label, width))
    else:
        model = split_model_reasoning(model)[0]
        label = f"Current: {model or family}" if model or family else "No model history recorded"
        lines.extend(Text(part, style="dim") for part in wrap_cells(label, width))
    return lines


def inspector_lines(
    *,
    title: str,
    status: str | None,
    model: str | None,
    family: str | None,
    reasoning: str | None,
    created_at: str | None,
    usage: Any | None,
    measure: str,
    width: int,
    height: int,
    now: datetime,
    history=None,
    show_history: bool = False,
) -> list[Text]:
    """Thread usage inspector card (boxed to height lines)."""
    iw = max(0, width - 4)
    content: list[Text] = []

    # 1. title, bold, truncated
    line1 = Text(title, style="bold")
    line1.no_wrap = True
    line1.truncate(iw, overflow="ellipsis")
    content.append(line1)

    # 2. Model, provider family, and reasoning level.
    line2 = model_provider_line(model, family)
    line2.no_wrap = True
    content.append(line2)
    content.append(reasoning_line(model, reasoning))

    # 3. Status word styled with get_status_style(status) + dim " · created {created}"
    #    (from created_at ISO: datetime.fromisoformat(created_at.replace("Z","+00:00")) formatted %b %d;
    #     skipped when missing or unparseable) + dim " · active {format_ago(usage.last_ts, now)}" when usage has last_ts.
    line3 = Text()
    if status:
        line3.append(status, style=get_status_style(status))
    if created_at:
        try:
            dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            created_str = dt.strftime("%b %d")
            sep = " · " if line3.plain else ""
            line3.append(f"{sep}created {created_str}", style="dim")
        except (ValueError, TypeError):
            pass
    last_ts = getattr(usage, "last_ts", None) if usage is not None else None
    if last_ts is not None:
        ago_str = format_ago(last_ts, now)
        sep = " · " if line3.plain else ""
        line3.append(f"{sep}active {ago_str}", style="dim")
    line3.no_wrap = True
    content.append(line3)

    # 4. A blank line
    content.append(Text(""))

    if usage is None:
        content.append(Text("No usage recorded", style="italic dim"))
    else:
        tokens = getattr(usage, "tokens", None) or TokenBreakdown()
        cost = getattr(usage, "cost", None) or CostBreakdown()
        content.extend(_inspector_breakdown_lines(tokens, cost, measure, iw, getattr(usage, "thinking_tokens", 0)))

        if measure != "usd":
            cost_amount = _period_cost_text(cost)
            content.append(Text.assemble("Est. cost", " " * max(1, iw - 9 - cost_amount.cell_len), cost_amount))

        steps = getattr(usage, "steps", 0) or 0
        steps_str = f"{steps:,}"
        steps_row = Text()
        steps_row.append("Steps")
        pad = max(1, iw - 5 - len(steps_str))
        steps_row.append(" " * pad)
        steps_row.append(steps_str)
        steps_row.no_wrap = True
        content.append(steps_row)

        # 8. A blank line, then "Last 14 days " dim + sparkline(usage.recent_days, iw - 13) when usage.recent_days is non-empty.
        recent_days = getattr(usage, "recent_days", None)
        if recent_days:
            content.append(Text(""))
            spark_row = Text()
            spark_row.append("Last 14 days ", style="dim")
            spark_row.append_text(sparkline(recent_days, max(0, iw - 13)))
            spark_row.no_wrap = True
            content.append(spark_row)

    if history is not None or show_history:
        history_lines = model_history_lines(history, model, family, iw)
        budget = max(0, height - 2 - len(content))
        if len(history_lines) > budget and budget:
            history_lines = [*history_lines[:budget - 1], Text("…", style="dim")]
        content.extend(history_lines[:budget])

    return boxed(content, width, title="Inspector", note="lifetime", focused=False, height=height)


ORDERED_TIMELINE_KINDS = [
    ("run", "command", "commands"),
    ("edit", "edit", "edits"),
    ("tool", "tool", "tools"),
    ("search", "search", "searches"),
    ("subagent", "subagent", "subagents"),
    ("think", "thinking", "thinking"),
    ("error", "error", "errors"),
    ("compact", "compaction", "compactions"),
]


TIMELINE_DURATION_GAP = 4
# Durations right-align in a fixed column ("59m59s"), so every row's text stops at the same place.
TIMELINE_DURATION_COL = 6

TIMELINE_BADGES: dict[str, tuple[str, str]] = {
    "run": ("Run", "bold green"),
    "edit": ("Edit", "bold magenta"),
    "read": ("Read", "bold blue"),
    "think": ("Think", "bold cyan"),
    "search": ("Search", "bold yellow"),
    "tool": ("Tool", "bold"),
    "subagent": ("Task", "bold cyan"),
    "error": ("Error", "bold red"),
    "compact": ("Compact", "bold dim"),
}

TOOL_CALL_BADGES: dict[str, tuple[str, str]] = {
    "run_command": ("Run", "bold green"),
    "view_file": ("Read", "bold blue"),
    "read_file": ("Read", "bold blue"),
    "write_to_file": ("Edit", "bold magenta"),
    "write_file": ("Edit", "bold magenta"),
    "replace_file_content": ("Edit", "bold magenta"),
    "multi_replace_file_content": ("Edit", "bold magenta"),
    "edit_file": ("Edit", "bold magenta"),
    "list_dir": ("Read", "bold blue"),
    "grep_search": ("Search", "bold yellow"),
    "find_by_name": ("Search", "bold yellow"),
    "search_web": ("Search", "bold yellow"),
    "invoke_subagent": ("Task", "bold cyan"),
    "send_message": ("Task", "bold cyan"),
    "manage_task": ("Task", "bold cyan"),
}


def wrap_cells(text: str, width: int) -> list[str]:
    """Hard-wrap text into lines of at most ``width`` display cells, keeping newlines."""
    width = max(1, width)
    out: list[str] = []
    for para in text.splitlines() or [""]:
        if not para:
            out.append("")
            continue
        if cell_len(para) <= width:
            out.append(para)
            continue
        leading_ws = len(para) - len(para.lstrip(" "))
        indent = para[:leading_ws]
        body = para[leading_ws:]
        words = body.split(" ")
        cur_line = indent
        cur_len = cell_len(indent)
        for w in words:
            w_len = cell_len(w)
            if w_len > width:
                if cur_line.strip():
                    out.append(cur_line)
                    cur_line = ""
                    cur_len = 0
                chunk = ""
                chunk_len = 0
                for ch in w:
                    ch_len = cell_len(ch)
                    if chunk_len + ch_len > width:
                        if chunk:
                            out.append(chunk)
                        chunk = ch
                        chunk_len = ch_len
                    else:
                        chunk += ch
                        chunk_len += ch_len
                if chunk:
                    cur_line = chunk
                    cur_len = chunk_len
                continue

            if not cur_line or not cur_line.strip():
                cur_line += w
                cur_len += w_len
            elif cur_len + 1 + w_len <= width:
                cur_line += " " + w
                cur_len += 1 + w_len
            else:
                out.append(cur_line)
                cur_line = w
                cur_len = w_len
        if cur_line:
            out.append(cur_line)
    return out


def _wrap_plain(text: str, width: int) -> list[str]:
    """Hard-wrap recorded text (newlines kept) into lines of at most ``width`` cells."""
    return wrap_cells(text, width)


def _timeline_item_line(item: TurnItem, width: int, wrap: bool = False) -> Text | list[Text]:
    clean = lambda value: neutralize(str(value), single_line=True)
    kind = item.kind.lower()
    badge, badge_style = TIMELINE_BADGES.get(kind, (clean(item.kind).capitalize(), "bold"))

    if item.kind == "think":
        text = clean(item.text) if item.text else ""
    else:
        text = clean(item.text) if item.text else ""
        if item.truncated and not text.endswith("…"):
            text += "…"

    dur_str = ""
    if item.duration_seconds is not None and item.duration_seconds > 0:
        dur_str = format_duration(item.duration_seconds)
    dur_len = len(dur_str)

    is_running = item.status == "running"
    running_tag = " (running)" if is_running else ""
    running_len = len(running_tag)

    badge_str = f"[{badge}]"
    prefix = f"{badge_str} " if (text or is_running or dur_len > 0) else badge_str
    prefix_len = cell_len(prefix)

    min_gap = TIMELINE_DURATION_GAP if dur_len > 0 else 0
    avail_width = width - max(dur_len, TIMELINE_DURATION_COL) - min_gap if dur_len > 0 else width
    max_text_len = max(0, avail_width - prefix_len - running_len)

    if not wrap:
        fitted_text = Text(text)
        fitted_text.truncate(max_text_len, overflow="ellipsis")
        text = fitted_text.plain

        current_left_len = prefix_len + fitted_text.cell_len + running_len
        line = Text(badge_str, style=badge_style)
        if text or is_running or dur_len > 0:
            line.append(" ")
        if text:
            line.append(text)
        if is_running:
            line.append(running_tag, style="yellow")
        if dur_len > 0:
            pad_len = max(min_gap, width - current_left_len - dur_len)
            line.append(" " * pad_len)
            line.append(dur_str)
        return line

    if cell_len(text) <= max_text_len:
        current_left_len = prefix_len + cell_len(text) + running_len
        line = Text(badge_str, style=badge_style)
        if text or is_running or dur_len > 0:
            line.append(" ")
        if text:
            line.append(text)
        if is_running:
            line.append(running_tag, style="yellow")
        if dur_len > 0:
            pad_len = max(min_gap, width - current_left_len - dur_len)
            line.append(" " * pad_len)
            line.append(dur_str)
        return [line]

    words = text.split(" ")
    chunk0 = ""
    cur_len = 0
    rem_words = []
    for idx, w in enumerate(words):
        w_len = cell_len(w)
        if not chunk0:
            if w_len > max_text_len:
                for ch in w:
                    if cell_len(chunk0) + cell_len(ch) <= max_text_len:
                        chunk0 += ch
                    else:
                        break
                rem_w = w[len(chunk0) :]
                rem_words = [rem_w] + words[idx + 1 :]
                break
            else:
                chunk0 = w
                cur_len = w_len
        elif cur_len + 1 + w_len <= max_text_len:
            chunk0 += " " + w
            cur_len += 1 + w_len
        else:
            rem_words = words[idx:]
            break

    line1 = Text(badge_str, style=badge_style)
    if chunk0 or is_running or dur_len > 0:
        line1.append(" ")
    if chunk0:
        line1.append(chunk0)
    if is_running:
        line1.append(running_tag, style="yellow")
    if dur_len > 0:
        cur_left = prefix_len + cell_len(chunk0) + running_len
        pad_len = max(min_gap, width - cur_left - dur_len)
        line1.append(" " * pad_len)
        line1.append(dur_str)

    res = [line1]
    rem_text = " ".join(rem_words).strip()
    if rem_text:
        avail_cont = max(1, width - 2)
        for chunk in wrap_cells(rem_text, avail_cont):
            cont_line = Text("  ")
            cont_line.append(chunk)
            res.append(cont_line)
    return res


TIMELINE_TEXT_LABELS = {
    "run": "Command",
    "edit": "Edit",
    "tool": "Tool call",
    "search": "Search",
    "subagent": "Task",
    "think": "Thinking",
    "error": "Error",
    "compact": "Compaction",
}


def _full_text_lines(text: str, truncated: bool) -> list[Text]:
    """Recorded text in full, newlines kept; Rich wraps long lines to the page width."""
    lines = [Text(line) for line in neutralize(text).rstrip().splitlines()] or [Text("")]
    if truncated:
        lines.append(Text("… recorded text was cut at the retention limit", style="dim"))
    return lines


def _timeline_item_detail(item: TurnItem, width: int) -> list[Text]:
    clean = lambda value: neutralize(str(value), single_line=True)
    header = f"{clean(item.kind)} · {clean(item.status)}"
    if item.duration_seconds:
        header += f" · {format_duration(item.duration_seconds)}"
    if item.started_at:
        span = clean(format_clock(item.started_at))
        if item.completed_at:
            span += f"–{clean(format_clock(item.completed_at))}"
        header += f" · {span}"
    lines = [Text(header, style="bold")]
    lines.append(section_rule(TIMELINE_TEXT_LABELS.get(item.kind, "Recorded text"), width))
    if item.text and item.kind != "think":
        lines.extend(_full_text_lines(item.text, item.truncated))
    else:
        lines.append(Text("No text recorded for this action.", style="dim"))
    return lines


def _tool_detail_page(detail: ToolCallDetail | None, text: str, width: int) -> list[Text]:
    if detail is None:  # the thinking summary line of a model step
        return [Text("Thinking", style="bold"), section_rule("Recorded", width), Text(text)]
    lines = [Text(neutralize(TOOL_VERBS.get(detail.name, detail.name), single_line=True), style="bold")]
    recorded = [(key, label) for key, label in DETAIL_FIELD_LABELS if detail.fields.get(key)]
    if not recorded:
        lines.append(section_rule("Recorded", width))
        lines.append(Text("details unavailable (no fields recorded)", style="dim"))
    for key, label in recorded:
        lines.append(section_rule(label, width))
        lines.extend(_full_text_lines(detail.fields[key], key in detail.truncated))
    lines.append(section_rule("Details", width))
    lines.append(Text(f"Tool: {neutralize(detail.name, single_line=True)}", style="dim"))
    return lines


@dataclass
class ActionsView:
    """Selection state for the 'What it did' execution timeline.

    Contract for Task 1 and Task 2:
    Inputs:
      - ``selected``: index of the currently selected action item.
      - ``scroll``: first visible item index for windowed views (defaults to 0).
      - ``rows``: item budget (if >= count, all items are displayed without windowing).
      - ``focused``: whether the selection highlight should be rendered with SELECTED_ROW_STYLE.
    Outputs populated during rendering:
      - ``count``: total number of action items in this turn.
      - ``selected``: clamped selection index.
      - ``selected_line``: line offset of the selected action within the rendered lines.
      - ``selected_height``: number of rendered lines occupied by the selected action.
      - ``range_label``: range text (e.g. "1–8 of 35") or "" when all items are shown.
      - ``item_line_offsets``: line offsets in rendered lines where each action item begins.
    """

    selected: int = 0
    scroll: int = 0
    rows: int = 10
    focused: bool = True
    count: int = 0
    selected_line: int | None = None
    selected_height: int = 0
    range_label: str = ""
    item_line_offsets: list[int] = field(default_factory=list)


def _action_items(step: ModelStep, width: int, wrap: bool = False) -> tuple[str | None, list[tuple[Any, Any]]]:
    """Counts summary plus (one-line row or list of rows, full-detail page builder) per action item."""
    if step.timeline:
        kind_counts: dict[str, int] = {}
        for item in step.timeline:
            kind_counts[item.kind] = kind_counts.get(item.kind, 0) + 1
        counts_parts: list[str] = []
        for kind, singular, plural in ORDERED_TIMELINE_KINDS:
            c = kind_counts.get(kind, 0)
            if c > 0:
                counts_parts.append(f"{c} {singular if c == 1 else plural}")
        known = {k for k, _, _ in ORDERED_TIMELINE_KINDS}
        counts_parts.extend(f"{c} {kind}" for kind, c in kind_counts.items() if kind not in known and c > 0)
        items = [
            (_timeline_item_line(item, width, wrap=wrap), (lambda w, it=item: _timeline_item_detail(it, w)))
            for item in step.timeline
        ]
        return (" · ".join(counts_parts) or None), items

    if step.activity_kind == "model_step" and (step.tool_details or step.tool_calls or step.thinking_tokens > 0):
        tool_names = [d.name for d in step.tool_details] if step.tool_details else list(step.tool_calls)
        counts: dict[str, int] = {}
        for name in tool_names:
            counts[name] = counts.get(name, 0) + 1
        entries: list[tuple[ToolCallDetail | None, str, str, str]] = []  # detail, badge, badge_style, target
        if step.thinking_tokens > 0:
            entries.append((None, "Think", "bold cyan", f"{step.thinking_tokens:,} thinking tokens"))
        details = step.tool_details or [ToolCallDetail(name=name) for name in step.tool_calls]
        for d in details:
            b_name, b_style = TOOL_CALL_BADGES.get(
                d.name, (neutralize(TOOL_VERBS.get(d.name, d.name), single_line=True), "bold")
            )
            target = ""
            for key in PRIMARY_FIELDS:
                val = d.fields.get(key)
                if val:
                    suffix = "…" if key in d.truncated else ""
                    target = f"{neutralize(val, single_line=True)}{suffix}"
                    break
            if not target:
                target = "details unavailable"
            entries.append((d, b_name, b_style, target))

        def collapsed(b_name: str, b_style: str, target: str) -> Text | list[Text]:
            if not wrap:
                line = Text(f"[{b_name}]", style=b_style)
                line.append(f" {target}")
                line.truncate(width, overflow="ellipsis")
                return line

            badge_str = f"[{b_name}]"
            prefix = f"{badge_str} "
            prefix_len = cell_len(prefix)
            avail_1 = max(0, width - prefix_len)

            if cell_len(target) <= avail_1:
                line = Text(badge_str, style=b_style)
                line.append(f" {target}")
                return [line]

            words = target.split(" ")
            chunk0 = ""
            cur_len = 0
            rem_words = []
            for idx, w in enumerate(words):
                w_len = cell_len(w)
                if not chunk0:
                    if w_len > avail_1:
                        for ch in w:
                            if cell_len(chunk0) + cell_len(ch) <= avail_1:
                                chunk0 += ch
                            else:
                                break
                        rem_w = w[len(chunk0) :]
                        rem_words = [rem_w] + words[idx + 1 :]
                        break
                    else:
                        chunk0 = w
                        cur_len = w_len
                elif cur_len + 1 + w_len <= avail_1:
                    chunk0 += " " + w
                    cur_len += 1 + w_len
                else:
                    rem_words = words[idx:]
                    break

            line1 = Text(badge_str, style=b_style)
            line1.append(" ")
            line1.append(chunk0)
            res = [line1]

            rem_text = " ".join(rem_words).strip()
            if rem_text:
                avail_cont = max(1, width - 2)
                for chunk in wrap_cells(rem_text, avail_cont):
                    cont_line = Text("  ")
                    cont_line.append(chunk)
                    res.append(cont_line)
            return res

        items = [
            (
                collapsed(b_name, b_style, target),
                (lambda w, d=d, b=b_name, t=target: _tool_detail_page(d, f"{b} · {t}", w)),
            )
            for d, b_name, b_style, target in entries
        ]
        summary = " · ".join(f"{count} {TOOL_VERBS.get(name, name)}" for name, count in counts.items())
        return (summary or None), items

    return None, []


def build_action_detail_lines(step: ModelStep | None, index: int, width: int = 80) -> list[Text] | None:
    """Full page for one 'What it did' item, or None when that item no longer exists."""
    if step is None:
        return None
    _, items = _action_items(step, width)
    if not 0 <= index < len(items):
        return None
    return items[index][1](width)


def _actions_lines(
    step: ModelStep,
    width: int = 80,
    view: ActionsView | None = None,
    wrap: bool = False,
) -> list[Text]:
    """Render tool timeline for an activity step: styled badges per item."""
    if view is not None:
        item_w = max(1, width - 2)  # room for the "▶ " marker column
    else:
        item_w = max(1, width)
    summary, items = _action_items(step, item_w, wrap=wrap)
    if not items:
        if view is not None:
            view.count = 0
            view.selected_line = None
            view.selected_height = 0
            view.item_line_offsets = []
        return [Text("No actions recorded for this turn.", style="dim")]

    summary = neutralize(summary, single_line=True) if summary else ""
    if view is None:
        if wrap:
            summary_lines = [Text(h, style="dim") for h in _wrap_plain(summary, width)] if summary else []
            out = list(summary_lines)
            for item_data, _ in items:
                if isinstance(item_data, list):
                    out.extend(item_data)
                else:
                    out.append(item_data)
            return out
        return ([Text(summary, style="dim")] if summary else []) + [collapsed for collapsed, _ in items]

    count = len(items)
    view.count = count
    sel = max(0, min(count - 1, view.selected))
    view.selected = sel
    rows = max(1, view.rows)
    start = window_start(count, sel, view.scroll, rows)
    view.scroll = start
    shown = items[start : start + rows]

    if wrap:
        head = _wrap_plain(summary, width) if summary else []
    else:
        head = _wrap_plain(summary, width + 2) if summary else []
        if len(head) > 2:
            head = head[:2]
            head[1] = head[1][: max(0, width + 1)] + "…"
    lines = [Text(h, style="dim") for h in head]

    if count <= len(shown):
        view.range_label = ""
    elif len(shown) == 1:
        view.range_label = f"{start + 1} of {count}"
    else:
        view.range_label = f"{start + 1}–{start + len(shown)} of {count}"

    item_offsets: list[int] = []
    for offset, (item_data, _) in enumerate(shown):
        is_sel = start + offset == sel
        highlighted = is_sel and view.focused
        item_lines = item_data if isinstance(item_data, list) else [item_data]

        first_line = Text("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
        first_line.append_text(item_lines[0])

        rows_for_item = [first_line]
        for cont in item_lines[1:]:
            cont_row = Text("  ", style="bold" if highlighted else "bold cyan")
            cont_row.append_text(cont)
            rows_for_item.append(cont_row)

        if highlighted:
            for r in rows_for_item:
                r.stylize(SELECTED_ROW_STYLE)

        item_offsets.append(len(lines))
        if is_sel:
            view.selected_line = len(lines)
            view.selected_height = len(rows_for_item)
        lines.extend(rows_for_item)

    view.item_line_offsets = item_offsets
    return lines


def build_activity_detail_lines(
    entry: ActivityEntry, node: ThreadTelemetryNode | None = None, *,
    width: int = 80, prompt_expanded: bool = False, actions_view: ActionsView | None = None,
) -> list[Text]:
    """Full detail for one activity entry organized into clean segmented cards."""
    step = entry.detail
    lines: list[Text] = []

    if entry.launch is not None:
        launch_lines: list[Text] = []

        def launch_field(label: str, value: str) -> None:
            line = Text()
            line.append(f"{label}: ", style="bold cyan")
            line.append(value)
            launch_lines.append(line)

        _launch_detail_lines(entry, node, launch_field, launch_lines)
        out: list[Text] = []
        for line in launch_lines:
            t = line.copy() if isinstance(line, Text) else Text(str(line))
            if t.cell_len < width:
                t.pad_right(width - t.cell_len)
            elif t.cell_len > width:
                t.truncate(width, overflow="ellipsis")
            t.no_wrap = True
            out.append(t)
        return out

    clean = lambda value: neutralize(str(value), single_line=True)

    # 1. Step title above boxes:
    title = Text(clean(step.row_label if step is not None else entry.title), style="bold")
    title.append(f"  {clean(entry.status)}", style=get_status_style(entry.status) or "dim")
    if title.cell_len < width:
        title.pad_right(width - title.cell_len)
    elif title.cell_len > width:
        title.truncate(width, overflow="ellipsis")
    title.no_wrap = True
    lines.append(title)

    # 2. Resource & Reasoning Card content:
    model = (step.model if step is not None else None) or (node.model if node is not None else None)
    cost = step_usd(model, step) if step is not None else CostBreakdown()
    provider = (step.provider if step is not None else None) or (provider_key(node.driver, node.provider_instance_id) if node is not None else None)
    when = format_duration(entry.duration_seconds)
    if step is not None and step.started_at and step.completed_at:
        when = f"{clean(format_clock(step.started_at))}–{clean(format_clock(step.completed_at))} · {when}"

    summary: list[tuple[str, str | Text]] = [
        ("Model", clean(split_model_reasoning(model)[0] or "unknown")),
        ("Provider", clean(family_label(provider))),
        ("Duration", when),
    ]
    if model is not None:
        level = step.reasoning_level if step is not None else None
        if level is None and (step is None or step.model is None):
            level = getattr(node, "thinking_level", None)
        label = clean(display_reasoning_level(model, level))
        summary.append(("Reasoning", Text(label, style="dim" if label == "unknown" else "bold cyan")))
    if cost.total > 0:
        summary.append(("Est. cost", f"{format_usd(cost.total)} at API list prices"))
    elif cost.unpriced_tokens > 0:
        summary.append(("Est. cost", "unpriced (no list price for model)"))
    rr_content = _key_value_lines(summary)

    # 3. Tokens Card content:
    is_wide = width >= 110
    if is_wide:
        gap = 1
        avail = width - gap
        w_rr = round(avail * 0.45)
        w_tokens = avail - w_rr
    else:
        w_rr = width
        w_tokens = width

    tokens_content: list[Text] = []
    if step is not None and entry.usage_status == "unavailable":
        tokens_content.append(Text("usage unavailable (not recorded; not zero)"))
    elif entry.total_tokens is None or step is None:
        tokens_content.append(Text("usage not recorded yet"))
    else:
        if entry.usage_provenance == "cumulative_fallback":
            us_line = Text("Usage source: ", style="bold cyan")
            us_line.append("cumulative thread usage fallback; may include earlier turns")
            tokens_content.append(us_line)
        elif entry.usage_status == "partial":
            us_line = Text("Usage source: ", style="bold cyan")
            us_line.append("partial usage recorded")
            tokens_content.append(us_line)
        total_input = step.input_tokens + step.cache_read_tokens + step.cache_creation_tokens
        values = {"cache_read": step.cache_read_tokens, "cache_write": step.cache_creation_tokens, "input": step.input_tokens, "output": step.output_tokens}
        inner_tokens_w = max(1, w_tokens - 4)
        tokens_content.append(kind_bar_line(values, inner_tokens_w))
        tokens_content.append(Text(""))
        tokens_content.extend(_token_table_lines(step, cost, total_input, inner_tokens_w))

    if is_wide:
        h = max(len(rr_content), len(tokens_content)) + 2
        box_rr = boxed(rr_content, width=w_rr, title="Resource & Reasoning", height=h)
        box_tokens = boxed(tokens_content, width=w_tokens, title="Tokens", height=h)
        lines.extend(hstack([box_rr, box_tokens], [w_rr, w_tokens], gap=1))
    else:
        box_rr = boxed(rr_content, width=w_rr, title="Resource & Reasoning")
        box_tokens = boxed(tokens_content, width=w_tokens, title="Tokens")
        lines.extend(box_rr)
        lines.extend(box_tokens)

    # 4. Execution Story Card:
    if step is not None:
        story_content: list[Text] = []
        story_inner_w = max(1, width - 4)

        user_rec = next((r for r in step.context_texts if r.role == "user"), None) if step.context_texts else None
        if user_rec is not None and user_rec.text:
            clean_prompt = neutralize(user_rec.text)
            avail_w = max(1, story_inner_w - 2)
            wrapped_prompt = _wrap_plain(clean_prompt, avail_w)
            if wrapped_prompt:
                if not prompt_expanded and len(wrapped_prompt) > 3:
                    for text_line in wrapped_prompt[:3]:
                        story_content.append(Text(f"  {text_line}"))
                    remaining = len(wrapped_prompt) - 3
                    story_content.append(Text(f"  … {remaining} more lines · P to expand", style="dim"))
                else:
                    for text_line in wrapped_prompt:
                        story_content.append(Text(f"  {text_line}"))
                    if user_rec.truncated:
                        story_content.append(Text("  … (truncated)", style="dim"))
                story_content.append(Text(""))

        actions_start_in_story = len(story_content)
        actions_lines = _actions_lines(step, story_inner_w, actions_view, wrap=True)
        story_content.extend(actions_lines)

        if actions_view is not None:
            has_actions = actions_view.count > 0
            range_label = actions_view.range_label
        else:
            _, items = _action_items(step, story_inner_w, wrap=True)
            has_actions = bool(items)
            range_label = ""

        if has_actions:
            story_content.append(Text("  Enter to inspect tool payloads · Esc to return", style="dim"))

        story_focused = actions_view is not None and actions_view.focused and has_actions
        box_story = boxed(story_content, width=width, title="Execution Story", note=range_label, focused=story_focused)
        story_box_start = len(lines)
        lines.extend(box_story)

        if actions_view is not None:
            action_base = story_box_start + 1 + actions_start_in_story
            if actions_view.selected_line is not None:
                actions_view.selected_line = action_base + actions_view.selected_line
            actions_view.item_line_offsets = [
                action_base + offset for offset in actions_view.item_line_offsets
            ]

    # 5. Details Card:
    details_content: list[Text] = []
    if step is not None:
        details = []
        if step.provider_turn_id:
            details.append(("Turn id", f"{clean(step.provider_turn_id)} (ordinal {step.step_index})"))
        else:
            details.append(("Step index", str(step.step_index)))
        details.append(("Source", clean(step.source)))
        details_content.extend(_key_value_lines(details, dim=True))
    box_details = boxed(details_content, width=width, title="Details")
    lines.extend(box_details)

    return lines


def _key_value_lines(pairs: list[tuple[str, str | Text]], dim: bool = False) -> list[Text]:
    """Aligned two-column rows: a dim name column, then the value."""
    name_w = max((len(name) for name, _ in pairs), default=0) + 2
    lines = []
    for name, value in pairs:
        line = Text(name.ljust(name_w), style="dim")
        if isinstance(value, Text):
            line.append_text(value)
        else:
            line.append(value, style="dim" if dim else "")
        lines.append(line)
    return lines


def _token_table_lines(step: ModelStep, cost: CostBreakdown, total_input: int, width: int) -> list[Text]:
    """Simplified per-kind token table: Cache hit, optional Cache write, Uncached, Response, optional Thinking, Total.

    Thinking is a subset of output; cost is split proportionally between
    Response and Thinking so that their sum equals cost.output without double counting.
    """
    priced = cost.total > 0

    def share(value: int) -> str:
        return f"{value / total_input * 100:.1f}%" if total_input else "—"

    output = step.output_tokens or 0
    thinking = step.thinking_tokens or 0
    response = step.response_tokens or max(0, output - thinking)

    if priced and output > 0:
        if thinking > 0:
            thinking_cost = cost.output * (thinking / output)
            response_cost = cost.output - thinking_cost
        else:
            thinking_cost = 0.0
            response_cost = cost.output
    else:
        thinking_cost = 0.0
        response_cost = 0.0

    rows: list[tuple[str, str, str, str, str, str, str]] = []

    # 1. Cache hit
    rows.append((
        "cache_read", "Cache hit", f"{step.cache_read_tokens:,}",
        share(step.cache_read_tokens), format_usd(cost.cache_read), "", ""
    ))

    # 2. Cache write (only if > 0)
    if step.cache_creation_tokens > 0:
        rows.append((
            "cache_write", "Cache write", f"{step.cache_creation_tokens:,}",
            share(step.cache_creation_tokens), format_usd(cost.cache_write), "", ""
        ))

    # 3. Uncached
    rows.append((
        "input", "Uncached", f"{step.input_tokens:,}",
        share(step.input_tokens), format_usd(cost.input), "", ""
    ))

    # 4. Response
    rows.append((
        "output", "Response", f"{response:,}",
        "", format_usd(response_cost) if priced else "", "", ""
    ))

    # 5. Thinking (only if > 0, highlighted in bold cyan)
    if thinking > 0:
        rows.append((
            "output", "Thinking", f"{thinking:,}",
            "", format_usd(thinking_cost) if priced else "", "", "bold cyan"
        ))

    # 6. Total
    total_note = "" if priced else ("no list price for this model" if cost.unpriced_tokens else "")
    rows.append((
        "", "Total", f"{step.total_tokens:,}",
        "", format_usd(cost.total) if priced else "", total_note, "bold"
    ))

    label_w = max(len(r[1]) for r in rows) + 2
    tok_w = max(len("Tokens"), *(len(r[2]) for r in rows))
    share_w = max(len("Share"), *(len(r[3]) for r in rows))
    usd_w = max(len("Est. $"), *(len(r[4]) for r in rows)) if priced else 0
    fixed = 2 + label_w + tok_w + 2 + share_w + (2 + usd_w if priced else 0)

    def row_line(glyph_kind: str, label: str, tokens: str, pct: str, usd: str, note: str = "", style: str = "") -> Text:
        line = Text("  ")
        line.append(KIND_GLYPHS[glyph_kind] if glyph_kind else " ", style=KIND_STYLES.get(glyph_kind, ""))
        line.append(" " + label.ljust(label_w), style=style)
        line.append(tokens.rjust(tok_w), style=style)
        line.append("  " + pct.rjust(share_w), style="dim" if style != "dim" else style)
        if priced:
            line.append("  " + usd.rjust(usd_w), style=style)
        if note:
            line.append("   " + note, style="dim")
        line.no_wrap = True
        return line

    out = [row_line("", "Kind", "Tokens", "Share", "Est. $", "", style="dim")]
    for kind, label, tokens, pct, usd, note, style in rows:
        if label == "Total":
            out.append(Text("  " + "─" * max(1, min(width - 2, fixed - 2)), style="dim"))
        out.append(row_line(kind, label, tokens, pct, usd, note, style))
    return out


ORIGIN_LABELS = {"app_owned": "app-owned", "native": "native", "lineage": "thread lineage"}


def _launch_detail_lines(entry: ActivityEntry, node: ThreadTelemetryNode | None, field: Any, lines: list[Text]) -> list[Text]:
    launch = entry.launch
    assert launch is not None
    lines.append(Text("Subagent launch", style="bold"))
    lines.append(Text(""))
    if node is not None:
        field("Parent agent", f"{neutralize(node.title, single_line=True)} ({node.thread_id[:8]})")
    field("Task", neutralize(launch.title) if launch.title else "not recorded")
    field("Child thread", neutralize(launch.child_thread_id, single_line=True) if launch.child_thread_id else "not recorded")
    if launch.child_native_id and launch.child_native_id != launch.child_thread_id:
        field("Child conversation", neutralize(launch.child_native_id, single_line=True))
    field("Origin", ORIGIN_LABELS.get(launch.origin, neutralize(launch.origin, single_line=True)))
    field("Status", neutralize(launch.status, single_line=True))
    if launch.launched_at and launch.launch_time_source == "child thread created":
        # Lineage only knows when the child thread was created, not when it was launched.
        field("Child created", f"{neutralize(launch.launched_at, single_line=True)} (launch time not recorded)")
    elif launch.launched_at:
        field("Launched", f"{neutralize(launch.launched_at, single_line=True)} ({launch.launch_time_source})")
    else:
        field("Launched", "launch time not recorded")
    if launch.parent_step_index is not None:
        tool = neutralize(launch.tool_name or "tool", single_line=True)
        field("Recorded in", f"Model step #{launch.parent_step_index} ({tool})")
    field("Discovered via", ", ".join(f"Source {src}" for src in launch.sources) or "unknown")
    lines.append(Text(""))
    field("Unit of accounting", entry.accounting_scope)
    lines.append(Text(entry.scope_note, style="dim"))
    field("Tokens", "not applicable (launch marker)")
    lines.append(Text(""))
    if entry.child_thread_id:
        hint = Text()
        hint.append("Enter: ", style="bold cyan")
        hint.append("Open subagent (full overview)", style="bold")
        lines.append(hint)
    else:
        lines.append(Text("Child telemetry not found; this launch can be inspected but not opened.", style="dim"))
    return lines


def build_scopes_summary(node: ThreadTelemetryNode, width: int = 80, measure: str = "tokens",
                         *, thinking_min_width: int = 76) -> list[Text]:
    """Usage grid for an agent: its own work and its work plus subagents."""
    usd = measure == "usd"

    def amount(tokens: int, cost) -> str:
        if not usd:
            return format_tokens(tokens)
        if cost is None:
            return "n/a"
        if cost.total <= 0 and cost.unpriced_tokens:
            return "unpriced"
        return format_usd(cost.total)

    n_sub = node.rollup_metrics.total_subagents
    show_thinking = width >= thinking_min_width
    th_self = getattr(node.self_metrics, "thinking_tokens", 0)
    th_self = th_self if isinstance(th_self, (int, float)) else 0
    th_roll = getattr(node.rollup_metrics, "thinking_tokens", 0)
    th_roll = th_roll if isinstance(th_roll, (int, float)) else 0
    th_self_str = format_tokens(th_self) if th_self > 0 else "-"
    th_roll_str = format_tokens(th_roll) if th_roll > 0 else "-"

    if show_thinking:
        rows = [
            ("Whole chat · this agent",
             th_self_str,
             amount(node.self_metrics.total_tokens, node_cost(node, rollup=False) if usd else None),
             format_duration(node.self_metrics.duration_seconds)),
            (f"Chat + subagents (+{n_sub} subs)" if n_sub > 0 else "Chat + subagents",
             th_roll_str,
             amount(node.rollup_metrics.total_tokens, node_cost(node) if usd else None),
             format_duration(node.rollup_metrics.duration_seconds)),
        ]
        if node.store_state == "syncing":
            rows = [(label, "", "syncing…", "") for label, *_ in rows]
        header = ("Scope", "Thinking", "Est. $" if usd else "Tokens", "Time")
        th_w = max(len(r[1]) for r in [header, *rows])
        amt_w = max(len(r[2]) for r in [header, *rows])
        time_w = max(len(r[3]) for r in [header, *rows])
        label_w = max(len(r[0]) for r in rows)
        label_w = max(8, min(label_w, width - th_w - amt_w - time_w - 6))
        lines: list[Text] = []
        for i, (label, th, amt, tm) in enumerate([header, *rows]):
            line = Text()
            line.append(label[:label_w - 1] + "…" if len(label) > label_w else label.ljust(label_w), style="dim" if i == 0 else "bold")
            line.append("  ")
            if i == 0:
                line.append(th.rjust(th_w), style="dim")
            elif th == "-":
                line.append("-".rjust(th_w), style="dim")
            else:
                line.append(" " * (th_w - len(th)))
                line.append_text(magnitude_text(th))
            line.append("  ")
            if i == 0:
                line.append(amt.rjust(amt_w), style="dim")
            else:
                line.append(" " * (amt_w - len(amt)))
                line.append_text(magnitude_text(amt))
            line.append("  ")
            line.append(tm.rjust(time_w), style="dim")
            line.no_wrap = True
            lines.append(line)
        return lines
    else:
        rows = [
            ("Whole chat · this agent",
             amount(node.self_metrics.total_tokens, node_cost(node, rollup=False) if usd else None),
             format_duration(node.self_metrics.duration_seconds)),
            (f"Chat + subagents (+{n_sub} subs)" if n_sub > 0 else "Chat + subagents",
             amount(node.rollup_metrics.total_tokens, node_cost(node) if usd else None),
             format_duration(node.rollup_metrics.duration_seconds)),
        ]
        if node.store_state == "syncing":
            rows = [(label, "syncing…", "") for label, *_ in rows]

        header = ("Scope", "Est. $" if usd else "Tokens", "Time")
        amt_w = max(len(r[1]) for r in [header, *rows])
        time_w = max(len(r[2]) for r in [header, *rows])
        label_w = max(len(r[0]) for r in rows)
        label_w = max(8, min(label_w, width - amt_w - time_w - 4))
        lines: list[Text] = []
        for i, (label, amt, tm) in enumerate([header, *rows]):
            line = Text()
            line.append(label[:label_w - 1] + "…" if len(label) > label_w else label.ljust(label_w), style="dim" if i == 0 else "bold")
            line.append("  ")
            if i == 0:
                line.append(amt.rjust(amt_w), style="dim")
            else:
                line.append(" " * (amt_w - len(amt)))
                line.append_text(magnitude_text(amt))
            line.append("  ")
            line.append(tm.rjust(time_w), style="dim")
            line.no_wrap = True
            lines.append(line)
        return lines


def build_dashboard_renderable(node: ThreadTelemetryNode, max_steps: int = 20) -> Group:
    """Build Rich renderable Group with Header, Metrics, Subagents, and Steps."""
    status_str = f"[{get_status_style(node.status) or 'bold'}]{node.status.upper()}[/]"
    model = escape(split_model_reasoning(node.model)[0] or "unknown")
    level = escape(display_reasoning_level(node.model, node.thinking_level))
    model_str = f"[bold yellow]{model}[/]  ·  [dim]reasoning: {level}[/]"
    driver_str = f"[bold magenta]{node.driver}[/]"

    eff_limit = node.context_limit if (node.context_limit is not None and node.context_limit > 0) else (node.context_max_tokens if getattr(node, "context_limit_provenance", "") == "measured" else None)
    context_bar = render_context_bar(node.context_used_tokens, eff_limit, width=20)

    header_lines = [
        f"[bold]{node.title}[/]  [dim]({node.thread_id[:8]})[/]",
        f"Driver: {driver_str}  Model: {model_str}  Status: {status_str}",
        f"Context: {context_bar}",
    ]
    header_panel = Panel(chr(10).join(header_lines), title="[bold]T3 Code Telemetry[/]", expand=True, box=box.ROUNDED)

    # 2. Summary Metrics Strip (3 scopes)
    summary_table = build_scopes_table(node, width=120, title="Summary Metrics", box_style=box.ROUNDED)

    # 3. Context History & Occupancy Chart
    context_chart = render_context_graph(node, width=120, as_panel=True)

    renderables: list[object] = [header_panel, summary_table, context_chart]

    # 3. Subagents & Delegation Rollup Table (if present) - Immediate children only
    if node.subagents:
        subagent_table = Table(title="Subagents & Delegated Runs", expand=True, box=box.ROUNDED, padding=(0, 1))
        subagent_table.add_column("Subagent / Role", ratio=2, no_wrap=True, overflow="ellipsis")
        subagent_table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
        subagent_table.add_column("Steps", justify="right", no_wrap=True)
        subagent_table.add_column("In", justify="right", no_wrap=True)
        subagent_table.add_column("Cache", justify="right", no_wrap=True)
        subagent_table.add_column("Think", justify="right", no_wrap=True)
        subagent_table.add_column("Out", justify="right", no_wrap=True)
        subagent_table.add_column("Time", justify="right", no_wrap=True)

        for idx, child in enumerate(node.subagents):
            tag = f"sub-{idx + 1}"
            child_style = get_status_style(child.status)
            label = Text()
            label.append(f"{tag} ", style="cyan")
            label.append(child.title, style=child_style)
            subagent_table.add_row(
                label,
                child.model or "unknown",
                str(child.rollup_metrics.step_count),
                format_tokens(child.rollup_metrics.input_tokens),
                format_tokens(child.rollup_metrics.cache_read_tokens),
                format_tokens(child.rollup_metrics.thinking_tokens),
                format_tokens(child.rollup_metrics.output_tokens),
                format_duration(child.rollup_metrics.duration_seconds),
            )

        renderables.append(subagent_table)

    # 4. Activity feed - Node's own entries only (never combined_steps)
    stream_table = build_activity_table(
        build_activity_entries(node, max_steps),
        title="Recent Steps / Turns",
        box_style=box.ROUNDED,
        syncing=node.store_state == "syncing",
    )

    renderables.append(stream_table)
    return Group(*renderables)


def build_threads_list_table(nodes: list[ThreadTelemetryNode]) -> Table:
    """Build Rich table summarizing recent threads for --list mode."""
    table = Table(title="Recent T3 Code App Threads", expand=True, box=box.ROUNDED, padding=(0, 1))
    table.add_column("ID", style="bold cyan", min_width=8, no_wrap=True)
    table.add_column("Title", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Driver / Model", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Context", justify="right", no_wrap=True)
    table.add_column("Sub", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("In", justify="right")
    table.add_column("Cache", justify="right")
    table.add_column("Hit%", justify="right")
    table.add_column("Think", justify="right")
    table.add_column("Out", justify="right")

    for node in nodes:
        if node.context_limit is not None and node.context_limit > 0:
            context_str = f"{format_tokens(node.context_used_tokens)} ({node.context_pct:.0f}%)"
        elif getattr(node, "context_limit_provenance", "") == "measured":
            context_str = f"{format_tokens(node.context_used_tokens)} ({node.context_pct:.0f}%)"
        else:
            context_str = f"{format_tokens(node.context_used_tokens)} (?)"
        status_style = get_status_style(node.status)
        title_text = Text(node.title, style=status_style) if status_style else Text(node.title)
        table.add_row(
            node.thread_id[:8],
            title_text,
            f"{node.driver} / {node.model}",
            context_str,
            str(node.rollup_metrics.total_subagents),
            str(node.rollup_metrics.step_count),
            format_tokens(node.rollup_metrics.input_tokens),
            format_tokens(node.rollup_metrics.cache_read_tokens),
            f"{node.rollup_metrics.cache_hit_pct:.1f}%",
            format_tokens(node.rollup_metrics.thinking_tokens),
            format_tokens(node.rollup_metrics.output_tokens),
        )
    return table


def _format_local_ts(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return value


def build_sessions_table(rows: list[dict]) -> Table:
    """Build Rich table summarizing recent telemetry sessions for --sessions mode."""
    table = Table(title="Recent Sessions", expand=True, box=box.ROUNDED, padding=(0, 1))
    table.add_column("Origin", style="bold cyan", min_width=6, no_wrap=True)
    table.add_column("Providers", no_wrap=True)
    table.add_column("Title", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Last active", no_wrap=True)
    table.add_column("Subagents", justify="right")
    table.add_column("Tokens", justify="right")

    for row in rows:
        status_style = get_status_style(row.get("status"))
        title = row.get("title") or ""
        title_text = Text(title, style=status_style) if status_style else Text(title)
        table.add_row(
            str(row.get("origin") or ""),
            str(row.get("provider") or ""),
            title_text,
            str(row.get("model") or ""),
            _format_local_ts(row.get("last_active")),
            str(row.get("subagents", 0)),
            format_tokens(row.get("tokens", 0)),
        )
    return table


def format_countdown(seconds: float) -> str:
    """``4d 03h`` / ``2h 05m`` / ``42m`` / ``<1m`` until a window resets."""
    minutes = int(max(0.0, seconds) // 60)
    if minutes < 1:
        return "<1m"
    hours, minutes = divmod(minutes, 60)
    if hours >= 24:
        days, hours = divmod(hours, 24)
        return f"{days}d {hours:02d}h"
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def _limit_color(used: float) -> str:
    return "green" if used < 0.6 else "yellow" if used <= 0.85 else "red"


def _session_pace(row: LimitRow, now: datetime, *, weekly: bool = False) -> Text:
    """Compare quota consumed with elapsed time in its session or weekly window."""
    current = row.weekly_current(now) if weekly else row.is_current(now)
    if not current:
        return Text("  ")
    resets_at = row.weekly_resets_at if weekly else row.resets_at
    used = row.weekly_used if weekly else row.used
    duration = timedelta(days=7) if weekly else WINDOW
    elapsed = max(0.0, min(1.0, 1 - (resets_at - now) / duration))
    delta = used - elapsed
    if abs(delta) < 0.005:
        return Text(" →", style="dim")
    return Text(" ↑" if delta > 0 else " ↓", style="red" if delta > 0 else "green")


def limit_bar(used: float, width: int = 10) -> Text:
    filled = max(0, min(width, round(used * width)))
    bar = Text("█" * filled, style=_limit_color(used))
    bar.append("░" * (width - filled), style="dim")
    return bar


# (5h tail variant, weekly variant) pairs, richest first; None drops that part.
_LIMIT_LEVELS = ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (2, 3), (2, None))


def _five_hour_tail(row: Any, now: datetime, variant: int) -> tuple[str, str]:
    """(text, style) after the 5h bar."""
    state = row.state(now)
    if state == "current":
        reset = row.resets_at.astimezone(now.tzinfo)
        left = format_countdown((row.resets_at - now).total_seconds())
        return (f"  resets {reset:%H:%M} · in {left}", f"  resets in {left}", f"  {left}")[variant], "dim"
    if state in ("reset", "no_data"):
        return ("  reset time unknown", "  unknown", "  unknown")[variant], "dim"
    return "", ""


def _weekly_tail(row: Any, now: datetime, variant: int | None) -> Text:
    """The weekly window after the 5h part: ``│ week 20% ██░░░░  Sat 13:59 · in 4d 10h``."""
    tail = Text()
    if variant is None or row.weekly_used is None or row.state(now) == "unavailable":
        return tail
    tail.append("  │", style="dim")
    tag = " week " if variant < 2 else " wk "
    if not row.weekly_current(now):
        tail.append(f"{tag}--%", style="dim")
        return tail
    used = row.weekly_used
    tail.append(tag, style="dim")
    tail.append(f"{round(used * 100):>3d}%", style=_limit_color(used))
    tail.append_text(_session_pace(row, now, weekly=True))
    left = format_countdown((row.weekly_resets_at - now).total_seconds())
    if variant < 2:
        tail.append(" ")
        tail.append_text(limit_bar(used, 6))
        reset = row.weekly_resets_at.astimezone(now.tzinfo)
        tail.append(f"  {reset:%a %H:%M} · in {left}" if variant == 0 else f"  in {left}", style="dim")
    elif variant == 2:
        tail.append(f" {left}", style="dim")
    return tail


def limit_lines(rows: Sequence[Any], now: datetime, width: int) -> list[Text]:
    """One line per provider account: used share of the 5-hour window and when it resets,
    then the weekly window when the provider reports one. Every row uses the same layout
    so the weekly column lines up; detail is dropped until the widest row fits."""
    if not rows:
        return [Text("No providers found", style="dim")]
    label_w = min(20, max(len(r.label) for r in rows)) + 2

    def head(row: Any) -> Text:
        line = Text(row.label[: label_w - 2].ljust(label_w), style="bold")
        state = row.state(now)
        if state == "current":
            used = row.used if row.used is not None else 0.0
            line.append(f"{round(used * 100):>3d}% ", style=_limit_color(used))
            line.append_text(limit_bar(used))
            line.append_text(_session_pace(row, now))
        elif state in ("reset", "no_data"):
            # No reading for the live window (offline, or the CLI couldn't be asked).
            # Server-side windows run on their own clock, so don't guess a time or a 0%.
            line.append(" --% ", style="dim")
            line.append_text(limit_bar(0.0))
            line.append("  ")
        else:
            line.append(row.note or "unavailable", style="dim")
        return line

    def build(level: tuple[int, int | None]) -> list[Text]:
        five_variant, week_variant = level
        tails = [_five_hour_tail(row, now, five_variant) for row in rows]
        weeklies = [_weekly_tail(row, now, week_variant) for row in rows]
        col = max(len(text) for text, _ in tails) if any(w.cell_len for w in weeklies) else 0
        out = []
        for row, (text, style), weekly in zip(rows, tails, weeklies):
            line = head(row)
            if weekly.cell_len:
                line.append(text.ljust(col), style=style)
                line.append_text(weekly)
            else:
                line.append(text, style=style)
            out.append(line)
        return out

    lines = None
    for level in _LIMIT_LEVELS:
        candidate = build(level)
        if all(line.cell_len <= width for line in candidate):
            lines = candidate
            break
    if lines is None:
        lines = build(_LIMIT_LEVELS[-1])
    for row, line in zip(rows, lines):
        if row.state(now) == "current":
            stamp = f"  as of {row.observed_at.astimezone(now.tzinfo):%H:%M}"
            if (now - row.observed_at).total_seconds() >= 120 and line.cell_len + len(stamp) <= width:
                line.append(stamp, style="dim")
        line.no_wrap = True
        line.truncate(max(1, width), overflow="ellipsis")
    return lines


def limits_strip(
    rows: Sequence[LimitRow] | None,
    now: datetime,
    width: int,
    suffix: str = "",
) -> Text:
    """Compact single-line limits strip for the header across screens."""
    if width <= 0:
        return Text("", no_wrap=True)

    if rows is None:
        line = Text("t3-top", style="bold cyan")
        line.append(" · ", style="dim")
        line.append("reading limits…", style="dim")
    elif not rows:
        line = Text("t3-top", style="bold cyan")
        line.append(" · ", style="dim")
        line.append("no providers found", style="dim")
    else:
        def _segment(row: LimitRow, with_countdown: bool, with_weekly: bool) -> Text:
            state = row.state(now)
            if state == "current":
                seg = Text()
                seg.append(f"{row.label} ", style="bold")
                used = row.used if row.used is not None else 0.0
                seg.append(f"{round(used * 100)}%", style=_limit_color(used))
                seg.append_text(_session_pace(row, now))
                if with_countdown and row.resets_at is not None:
                    left = format_countdown((row.resets_at - now).total_seconds())
                    seg.append(f" {left.replace(' ', '')}", style="dim")
            elif state in ("reset", "no_data"):
                seg = Text(f"{row.label} --%", style="dim")
            elif state == "unavailable":
                tail = "\u2026" if row.note == FETCHING_NOTE else "?"
                return Text(f"{row.label} {tail}", style="dim")
            else:
                return Text(f"{row.label} ?", style="dim")
            if with_weekly and row.weekly_used is not None:
                if row.weekly_current(now):
                    seg.append(" (wk ", style="dim")
                    seg.append(f"{round(row.weekly_used * 100)}%", style=_limit_color(row.weekly_used))
                    seg.append_text(_session_pace(row, now, weekly=True))
                    seg.append(")", style="dim")
                else:
                    seg.append(" (wk --%)", style="dim")
            return seg

        def _assemble(with_countdown: bool, with_weekly: bool = True) -> Text:
            strip = Text()
            for i, row in enumerate(rows):
                if i > 0:
                    strip.append("  ·  ", style="dim")
                strip.append_text(_segment(row, with_countdown, with_weekly))
            return strip

        # Drop the 5h countdown first, then the weekly share.
        for with_countdown, with_weekly in ((True, True), (False, True), (False, False)):
            line = _assemble(with_countdown, with_weekly)
            if line.cell_len <= width:
                break

    line.no_wrap = True
    if line.cell_len > width:
        line.truncate(width, overflow="ellipsis")

    suffix_len = Text(suffix).cell_len if suffix else 0
    if suffix_len > 0 and line.cell_len + 2 + suffix_len <= width:
        pad = width - line.cell_len - suffix_len
        line.append(" " * pad)
        line.append(suffix, style="dim")

    return line
