"""Shared screen helpers moved from cli.py."""

from __future__ import annotations

from rich.text import Text

from t3_telemetry.models import ThreadTelemetryNode
from t3_telemetry.tui import NavigationState
from t3_telemetry.ui import format_measure
from t3_telemetry.usage import PERIOD_LABELS, node_cost


def _usage_label(row, measure: str) -> str:
    """A thread's total in the active measure; spend with no list price reads 'unpriced', not $0."""
    if measure == "usd" and row.cost.total <= 0 and row.cost.unpriced_tokens:
        return "unpriced"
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
    crumb = (PERIOD_LABELS[nav.period] + " › " if nav.period and names else "") + " › ".join(names)
    if len(crumb) > width:
        crumb = "… " + crumb[-(width - 2):]
    return crumb


def _agent_total(node: ThreadTelemetryNode, measure: str) -> str:
    """Spend of this agent plus every subagent below it, in the active measure."""
    if measure == "usd":
        cost = node_cost(node)
        return "unpriced" if cost.total <= 0 and cost.unpriced_tokens else format_measure(cost.total, measure)
    return format_measure(node.rollup_metrics.total_tokens, measure)
