"""T3 Telemetry package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    "AppThreadRecord": ("t3_telemetry.models", "AppThreadRecord"),
    "ConversationTelemetry": ("t3_telemetry.models", "ConversationTelemetry"),
    "ModelStep": ("t3_telemetry.models", "ModelStep"),
    "ProviderThreadRecord": ("t3_telemetry.models", "ProviderThreadRecord"),
    "ProviderTurnRecord": ("t3_telemetry.models", "ProviderTurnRecord"),
    "SubagentLinkRecord": ("t3_telemetry.models", "SubagentLinkRecord"),
    "ThreadTelemetryNode": ("t3_telemetry.models", "ThreadTelemetryNode"),
    "TokenMetricsSummary": ("t3_telemetry.models", "TokenMetricsSummary"),
    "build_thread_node": ("t3_telemetry.thread_view", "build_thread_node"),
    "list_root_nodes": ("t3_telemetry.thread_view", "list_root_nodes"),
    "resolve_thread_node": ("t3_telemetry.thread_view", "resolve_thread_node"),
    "build_dashboard_renderable": ("t3_telemetry.ui", "build_dashboard_renderable"),
    "build_threads_list_table": ("t3_telemetry.ui", "build_threads_list_table"),
    "format_duration": ("t3_telemetry.ui", "format_duration"),
    "format_tokens": ("t3_telemetry.ui", "format_tokens"),
    "render_context_bar": ("t3_telemetry.ui", "render_context_bar"),
    "build_parser": ("t3_telemetry.cli", "build_parser"),
    "main": ("t3_telemetry.cli", "main"),
    "run_live_loop": ("t3_telemetry.cli", "run_live_loop"),
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
