"""Detail screens for actions and activities moved from cli.py."""

from __future__ import annotations

import math

from rich.console import Console, Group
from rich.segment import Segment
from rich.text import Text

from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.tui import ScreenState, Viewport
from t3_telemetry.ui import ActionsView, build_activity_detail_lines, section_rule


def _action_detail_body(
    node: ThreadTelemetryNode,
    screen: ScreenState,
    lines: list,
    inner_height: int,
    inner_width: int,
    unit: str = "tokens",
) -> list:
    """Scrollable full text of one 'What it did' item."""
    from t3_telemetry.session_screens import _identity_line

    measuring = Console(width=inner_width, force_terminal=True, color_system=None)
    opts = measuring.options.update(width=inner_width, height=None)
    group = Group(*lines)
    total_lines = len(list(Segment.split_lines(measuring.render(group, opts))))
    view_height = max(1, inner_height - 2)
    screen.max_action_scroll = max(0, total_lines - view_height)
    screen.action_scroll = max(0, min(screen.action_scroll, screen.max_action_scroll))
    top = screen.action_scroll + 1
    bottom = min(total_lines, screen.action_scroll + view_height)
    note = f"{screen.detail_item + 1} of {screen.detail_item_count} · lines {top}–{bottom} of {total_lines}"
    return [
        _identity_line(node, inner_width, unit),
        section_rule("Action detail", inner_width, note=note, focused=True),
        Viewport(group, height=view_height, scroll=screen.action_scroll, width=inner_width),
    ]


def _activity_detail_body(
    node: ThreadTelemetryNode,
    screen: ScreenState,
    entry,
    inner_height: int,
    inner_width: int,
    unit: str = "tokens",
) -> list:
    """Scrollable full detail for one activity; shows everything the one-line row elides."""
    from t3_telemetry.session_screens import _identity_line

    measuring = Console(width=inner_width, force_terminal=True, color_system=None)
    opts = measuring.options.update(width=inner_width, height=None)

    view_height = max(1, inner_height - 2)
    screen.view_height = view_height

    actions = ActionsView(
        selected=screen.detail_item,
        scroll=0,
        rows=100_000,
        focused=True,
    )
    detail_lines = build_activity_detail_lines(
        entry, node, width=inner_width, prompt_expanded=screen.detail_prompt_expanded, actions_view=actions
    )
    screen.detail_item_count = actions.count

    line_heights = [len(list(Segment.split_lines(measuring.render(line, opts)))) for line in detail_lines]
    prefix = [0]
    for h in line_heights:
        prefix.append(prefix[-1] + h)
    total_lines = prefix[-1]
    screen.action_positions = [prefix[offset] for offset in actions.item_line_offsets]

    if screen.action_positions:
        last_pos = screen.action_positions[-1]
        target_scroll = max(0, int(math.ceil(last_pos - min(screen.action_positions[0], view_height / 2))))
        needed_total = target_scroll + view_height
        extra_lines = max(0, needed_total - total_lines)
    else:
        extra_lines = 0

    total_lines += extra_lines

    screen.max_detail_scroll = max(0, total_lines - view_height)
    screen.detail_scroll = max(0, min(screen.detail_scroll, screen.max_detail_scroll))

    if screen.action_positions:
        center = screen.detail_scroll + min(screen.action_positions[0], view_height / 2)
        selected_item = min(
            range(len(screen.action_positions)),
            key=lambda i: (abs(screen.action_positions[i] - center), i),
        )
    else:
        selected_item = 0

    if selected_item != screen.detail_item:
        screen.detail_item = selected_item
        actions.selected = selected_item
        detail_lines = build_activity_detail_lines(
            entry, node, width=inner_width, prompt_expanded=screen.detail_prompt_expanded, actions_view=actions
        )

    if extra_lines > 0:
        detail_lines.extend([Text("")] * extra_lines)

    screen.detail_item_scroll = 0
    detail_group = Group(*detail_lines)
    top = screen.detail_scroll + 1
    bottom = min(total_lines, screen.detail_scroll + view_height)
    head = section_rule(
        "Activity detail", inner_width, note=f"lines {top}–{bottom} of {total_lines}",
        focused=True,
    )
    return [
        _identity_line(node, inner_width, unit),
        head,
        Viewport(detail_group, height=view_height, scroll=screen.detail_scroll, width=inner_width),
    ]
