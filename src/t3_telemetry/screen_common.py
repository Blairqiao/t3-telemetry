"""Shared screen helpers moved from cli.py."""

from __future__ import annotations

from rich.text import Text

from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.tui import HOME_PROVIDERS, NavigationState
from t3_telemetry.ui import format_measure
from t3_telemetry.usage import PERIOD_LABELS, node_cost, pricing_state


def inspector_layout(width: int, height: int, enabled: bool) -> tuple[int, int, int, int]:
    """Return list width and height followed by inspector width and height."""
    if not enabled:
        return width, height, 0, 0
    if width >= 110:
        list_width = round(width * 0.6)
        return list_width, height, width - list_width - 1, height
    if height >= 12:
        inspector_height = min(20, height - 4, max(11, height * 2 // 5))
        return width, height - inspector_height, width, inspector_height
    return width, height, 0, 0


def provider_tabs_title(nav: NavigationState) -> Text:
    title = Text()
    title.append(" ")
    for i, provider in enumerate(HOME_PROVIDERS, 1):
        if i > 1:
            title.append(" │ ", style="dim")
        is_active = provider == nav.home_provider
        name = provider.capitalize()
        if is_active:
            title.append(f"{i} ● {name}", style="bold cyan")
        else:
            title.append(f"{i} {name}", style="dim")
    title.append(" ")
    return title


def scope_phrase(key: str, offset: int = 0) -> str:
    if key == "lifetime":
        return "lifetime"
    if offset == 0:
        return {"today": "today's", "week": "this week's", "month": "this month's"}.get(key, f"this {key}'s")
    if offset == -1:
        return {"today": "yesterday's", "week": "last week's", "month": "last month's"}.get(key, f"last {key}'s")
    return {"today": "that day's", "week": "that week's", "month": "that month's"}.get(key, f"that {key}'s")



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
    if len(names) <= 1 and not nav.period:
        return "Overview"
    period_label = (
        nav.current_period_window.label
        if nav.current_period_window is not None
        else PERIOD_LABELS.get(nav.period, nav.period)
    ) if nav.period else ""
    crumb = (f"{period_label} › " if nav.period and names else "") + " › ".join(names)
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
