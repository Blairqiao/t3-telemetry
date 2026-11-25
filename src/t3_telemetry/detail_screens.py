"""Detail screens for actions and activities moved from cli.py."""

from __future__ import annotations

import math

from rich.console import Group
from rich.text import Text

from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.tui import ScreenState
from t3_telemetry.ui import ActionsView, boxed, build_activity_detail_lines, renderable_lines


def _action_detail_body(
    node: ThreadTelemetryNode,
    screen: ScreenState,
    lines: list,
    inner_height: int,
    inner_width: int,
    unit: str = "tokens",
) -> list[Text]:
    """Scrollable full text of one 'What it did' item."""
    if inner_height <= 0:
        return []
    if inner_height == 1:
        return [Text(" " * max(0, inner_width), no_wrap=True)]

    card_width = max(1, inner_width - 4)
    content_lines = renderable_lines(Group(*lines), card_width)
    total_lines = len(content_lines)

    view_height = max(1, inner_height - 2)
    screen.max_action_scroll = max(0, total_lines - view_height)
    screen.action_scroll = max(0, min(screen.action_scroll, screen.max_action_scroll))

    top = screen.action_scroll + 1 if total_lines > 0 else 0
    bottom = min(total_lines, screen.action_scroll + view_height)
    note = f"lines {top}–{bottom} of {total_lines}"

    if screen.detail_item_count:
        title = f"Action detail · {screen.detail_item + 1} of {screen.detail_item_count}"
    else:
        title = "Action detail"

    content_slice = content_lines[screen.action_scroll : screen.action_scroll + view_height]
    return boxed(
        content_slice,
        width=inner_width,
        title=title,
        note=note,
        focused=True,
        height=inner_height,
    )


def _activity_detail_body(
    node: ThreadTelemetryNode,
    screen: ScreenState,
    entry,
    inner_height: int,
    inner_width: int,
    unit: str = "tokens",
) -> list[Text]:
    """Scrollable full detail for one activity; shows everything the one-line row elides."""
    if inner_height <= 0:
        return []
    if inner_height == 1:
        return [Text(" " * max(0, inner_width), no_wrap=True)]

    card_width = max(1, inner_width - 4)
    view_height = max(1, inner_height - 2)
    screen.view_height = view_height

    actions = ActionsView(
        selected=screen.detail_item,
        scroll=0,
        rows=100_000,
        focused=True,
    )
    detail_lines = build_activity_detail_lines(
        entry, node, width=card_width, prompt_expanded=screen.detail_prompt_expanded,
        actions_view=actions, measure=unit,
    )
    screen.detail_item_count = actions.count
    screen.action_positions = list(actions.item_line_offsets)
    total_lines = len(detail_lines)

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
            entry, node, width=card_width, prompt_expanded=screen.detail_prompt_expanded,
            actions_view=actions, measure=unit,
        )

    if extra_lines > 0:
        detail_lines.extend([Text(" " * card_width, no_wrap=True)] * extra_lines)

    screen.detail_item_scroll = 0
    top = screen.detail_scroll + 1 if total_lines > 0 else 0
    bottom = min(total_lines, screen.detail_scroll + view_height)
    note = f"lines {top}–{bottom} of {total_lines}"

    content_slice = detail_lines[screen.detail_scroll : screen.detail_scroll + view_height]
    return boxed(
        content_slice,
        width=inner_width,
        title="Activity detail",
        note=note,
        focused=True,
        height=inner_height,
    )
