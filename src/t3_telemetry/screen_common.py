"""Shared screen helpers, pinned tab bar, and centered help modal."""

from __future__ import annotations

from rich.text import Text

from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.providers import family_label
from t3_telemetry.tui import TOP_TABS, NavigationState
from t3_telemetry.ui import PROVIDER_STYLES, boxed, format_measure, hstack, provider_shape
from t3_telemetry.usage import node_cost, pricing_state

_TAB_INACTIVE_STYLE = "#8a8a8a"
TAB_RULE_STYLE = "#444444"
_SCRIM_STYLE = "#585858"


def inspector_layout(width: int, height: int, enabled: bool) -> tuple[int, int, int, int]:
    """Return list width and height followed by inspector width and height."""
    if not enabled:
        return width, height, 0, 0
    if width >= 110:
        list_width = round(width * 0.6)
        return list_width, height, width - list_width - 1, height
    if height >= 14:
        inspector_height = min(11, height - 5)
        return width, height - inspector_height, width, inspector_height
    return width, height, 0, 0


def _usage_label(row, measure: str) -> str:
    """A thread's total in the active measure; spend with no list price reads 'unpriced', not $0."""
    if measure == "usd":
        state = pricing_state(row.tokens.total, row.cost.unpriced_tokens)
        if state == "all_unpriced":
            return "unpriced"
        text = format_measure(row.cost.total, measure)
        return f"{text}+" if state == "partial" else text
    return format_measure(row.value(measure), measure)


def _fit(text: Text, width: int) -> Text:
    text.no_wrap = True
    text.truncate(max(1, width), overflow="ellipsis")
    return text


def _breadcrumb(nav: NavigationState, width: int) -> str:
    """Path above the selected overview, trimmed from the left so the current agent stays visible."""
    names = [s.title or s.node_id[:8] for s in nav.stack]
    if len(names) <= 1:
        return "Overview"
    crumb = " › ".join(names)
    if len(crumb) > width:
        crumb = "… " + crumb[-(width - 2):]
    return crumb


def _agent_total(node: ThreadTelemetryNode, measure: str) -> str:
    """Spend of this agent plus every subagent below it, in the active measure."""
    if measure == "usd":
        cost = node_cost(node)
        state = pricing_state(node.rollup_metrics.total_tokens, cost.unpriced_tokens)
        if state == "all_unpriced":
            return "unpriced"
        text = format_measure(cost.total, measure)
        return f"{text}+" if state == "partial" else text
    return format_measure(node.rollup_metrics.total_tokens, measure)


def _provider_chip(provider: str, *, short: bool = False) -> Text:
    chip = Text(no_wrap=True)
    if not short:
        chip.append("Provider: ", style="dim")
    if provider == "all":
        chip.append("All", style="dim")
    else:
        fam = family_label(provider)
        chip.append(f"{provider_shape(fam)} {fam}", style=f"bold {PROVIDER_STYLES.get(fam, 'cyan')}")
    chip.append(" (f)", style="dim")
    return chip


def tab_bar_line(
    nav: NavigationState,
    width: int,
    *,
    session_subagents: int = 0,
    session_focus: str = "overview",
) -> Text:
    """Render the pinned 1-line top-level tab bar with right-aligned provider chip / help cue."""
    if width <= 0:
        return Text("", no_wrap=True)

    active = nav.active_tab
    left = Text(" ", no_wrap=True)
    for i, (tab_id, label, key) in enumerate(TOP_TABS):
        if i > 0:
            left.append("   ")
        if tab_id == active:
            left.append(f"{key} ● {label}", style="bold cyan")
        else:
            left.append(f"{key} {label}", style=_TAB_INACTIVE_STYLE)

    help_cue = Text("? Help", style="dim", no_wrap=True)
    candidates: list[Text] = []

    if nav.route == "session":
        if session_subagents > 0:
            sub_full = Text(no_wrap=True)
            sub_full.append("Tab: ", style="dim")
            sub_full.append("Overview", style="bold cyan" if session_focus != "subagents" else _TAB_INACTIVE_STYLE)
            sub_full.append(" │ ", style="dim")
            sub_full.append(
                f"Subagents {session_subagents}",
                style="bold cyan" if session_focus == "subagents" else _TAB_INACTIVE_STYLE,
            )
            with_help = sub_full.copy()
            with_help.append("  ")
            with_help.append_text(help_cue)
            candidates.append(with_help)
            candidates.append(sub_full)
        candidates.append(help_cue)
    else:
        full_chip = _provider_chip(nav.home_provider, short=False)
        short_chip = _provider_chip(nav.home_provider, short=True)
        full_with_help = full_chip.copy()
        full_with_help.append("  ")
        full_with_help.append_text(help_cue)
        short_with_help = short_chip.copy()
        short_with_help.append("  ")
        short_with_help.append_text(help_cue)
        if width >= 72:
            candidates.extend([full_with_help, short_with_help, short_chip, help_cue])
        else:
            candidates.extend([short_with_help, short_chip, help_cue])

    right = Text("", no_wrap=True)
    for cand in candidates:
        # Leave 1 trailing space on right edge and at least 2 spaces between left and right.
        if left.cell_len + 2 + cand.cell_len + 1 <= width:
            right = cand
            break

    # A dim rule fills the gap so the tab bar reads as the divider between
    # the status header above and the page body below.
    out = Text(no_wrap=True)
    out.append_text(left)
    trailing = right.cell_len + 1 if right.cell_len > 0 else 0
    gap = width - left.cell_len - trailing
    if gap >= 3:
        out.append(" ")
        out.append("─" * (gap - 2), style=TAB_RULE_STYLE)
        out.append(" ")
    elif right.cell_len > 0:
        out.append(" " * max(1, gap))
    if right.cell_len > 0:
        out.append_text(right)
        out.append(" ")
    if out.cell_len > width:
        out.truncate(width, overflow="ellipsis")
    if out.cell_len < width:
        out.pad_right(width - out.cell_len)
    return out


_HELP_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Navigation",
        (
            ("1 / 2 / 3", "Switch main tabs"),
            ("Tab  ←/→", "Cycle top-level tabs"),
            ("f / F", "Filter provider"),
            ("?", "Toggle this help"),
            ("Esc", "Back / Overview"),
            ("q / Ctrl+C", "Quit"),
        ),
    ),
    (
        "Overview & Session",
        (
            ("↑↓ / j k", "Move row selection"),
            ("Enter / e", "Open chat / subagent"),
            ("t", "Toggle T3 / All"),
            ("v", "Calendar / Rolling"),
            ("i", "Toggle Inspector"),
            ("Tab / 1 2", "Overview / Subagents"),
            ("m", "Expand model rows"),
            ("$ / c", "Toggle tokens / cost"),
        ),
    ),
    (
        "Usage",
        (
            ("a / d", "Cycle period"),
            ("v", "Calendar / Rolling"),
            ("[ / ]", "Shift dates"),
            ("t", "Reset to now"),
            ("g", "Provider / scope graph"),
            ("m", "Expand model rows"),
            ("$ / c", "Toggle tokens / cost"),
            ("↑↓ / j k", "Scroll page"),
            ("r", "Refresh usage data"),
        ),
    ),
    (
        "Quota",
        (
            ("↑↓ / j k", "Select model / scroll"),
            ("Enter / e", "Toggle effort levels"),
            ("v / V", "Window (all / 5h / wk)"),
            ("u / b", "Effort unit / baseline"),
            ("m", "All / confident fits"),
            ("$ / c", "Toggle tokens / cost"),
            ("r", "Refresh quota data"),
        ),
    ),
)


def _help_group_lines(title: str, rows: tuple[tuple[str, str], ...], width: int, key_w: int) -> list[Text]:
    lines: list[Text] = []
    heading = Text(title, style="bold cyan", no_wrap=True)
    rem = width - heading.cell_len - 1
    if rem > 0:
        heading.append(" ")
        heading.append("─" * rem, style="#4e4e4e")
    heading.truncate(max(1, width), overflow="ellipsis")
    heading.pad_right(max(0, width - heading.cell_len))
    lines.append(heading)
    for key, desc in rows:
        row = Text(no_wrap=True)
        row.append(key.ljust(key_w), style="bold")
        row.append(" ")
        row.append(desc, style="#c6c6c6")
        row.truncate(max(1, width), overflow="ellipsis")
        row.pad_right(max(0, width - row.cell_len))
        lines.append(row)
    return lines


def _slice_plain_cells(text: str, start: int, end: int) -> str:
    """Slice plain string by display width cells [start, end)."""
    from rich.cells import cell_len

    out: list[str] = []
    col = 0
    for ch in text:
        w = cell_len(ch)
        if col + w > start and col < end:
            if col < start or col + w > end:
                out.append(" ")
            else:
                out.append(ch)
        col += w
        if col >= end:
            break
    rendered = "".join(out)
    pad = max(0, (end - start) - cell_len(rendered))
    return rendered + (" " * pad)


def help_modal_overlay(base_lines: list[Text], width: int, height: int) -> list[Text]:
    """Render a centered rounded Keyboard Shortcuts box over a dimmed scrim of ``base_lines``."""
    if height <= 0 or width <= 0:
        return []

    scrim_plain: list[str] = []
    for i in range(height):
        raw = base_lines[i].plain if i < len(base_lines) else ""
        t = Text(raw, no_wrap=True)
        if t.cell_len > width:
            t.truncate(width, overflow="crop")
        if t.cell_len < width:
            t.pad_right(width - t.cell_len)
        scrim_plain.append(t.plain)

    box_w = min(max(24, width - 2), 72)
    box_w = min(box_w, width)
    inner_w = max(1, box_w - 4)

    if inner_w >= 60:
        col_gap = 3
        left_w = (inner_w - col_gap) // 2
        right_w = inner_w - col_gap - left_w
        left_col = [
            *_help_group_lines(_HELP_GROUPS[0][0], _HELP_GROUPS[0][1], left_w, key_w=10),
            Text(" " * left_w, no_wrap=True),
            *_help_group_lines(_HELP_GROUPS[1][0], _HELP_GROUPS[1][1], left_w, key_w=10),
        ]
        right_col = [
            *_help_group_lines(_HELP_GROUPS[2][0], _HELP_GROUPS[2][1], right_w, key_w=9),
            Text(" " * right_w, no_wrap=True),
            *_help_group_lines(_HELP_GROUPS[3][0], _HELP_GROUPS[3][1], right_w, key_w=9),
        ]
        content = hstack([left_col, right_col], [left_w, right_w], gap=col_gap)
    else:
        content = []
        for idx, (title, rows) in enumerate(_HELP_GROUPS):
            if idx > 0:
                content.append(Text(" " * inner_w, no_wrap=True))
            content.extend(_help_group_lines(title, rows, inner_w, key_w=10))

    max_modal_h = max(3, height)
    modal_h = min(max_modal_h, len(content) + 2)
    modal_lines = boxed(
        content,
        box_w,
        title="Keyboard Shortcuts",
        footer="Esc / ? close",
        focused=True,
        height=modal_h,
    )

    top_row = max(0, (height - len(modal_lines)) // 2)
    left_col_x = max(0, (width - box_w) // 2)

    result: list[Text] = []
    for row_idx in range(height):
        base = scrim_plain[row_idx]
        m_idx = row_idx - top_row
        if 0 <= m_idx < len(modal_lines):
            line = Text(no_wrap=True)
            if left_col_x > 0:
                line.append(_slice_plain_cells(base, 0, left_col_x), style=_SCRIM_STYLE)
            line.append_text(modal_lines[m_idx])
            right_start = left_col_x + modal_lines[m_idx].cell_len
            if right_start < width:
                line.append(_slice_plain_cells(base, right_start, width), style=_SCRIM_STYLE)
            if line.cell_len > width:
                line.truncate(width, overflow="crop")
            if line.cell_len < width:
                line.pad_right(width - line.cell_len)
            result.append(line)
        else:
            scrim_line = Text(base, style=_SCRIM_STYLE, no_wrap=True)
            if scrim_line.cell_len > width:
                scrim_line.truncate(width, overflow="crop")
            if scrim_line.cell_len < width:
                scrim_line.pad_right(width - scrim_line.cell_len)
            result.append(scrim_line)
    return result
