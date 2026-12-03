"""CLI entrypoint for T3 Telemetry (t3-top)."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import closing, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import shutil
import sqlite3
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, TypeVar

from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from t3_telemetry.activity import build_activity_entries, launch_targets
from t3_telemetry.aggregator import snapshot_thread_status
from t3_telemetry.cache_cost import (
    cache_alert_items,
    collect_ttl_profiles_from_store,
    estimate_cache,
    format_cache_alert_line,
    format_cache_badge,
    render_ttl_report,
    ttl_profiles_to_dict,
    within_alert_idle_window,
)
from datetime import datetime, timezone, timedelta
from t3_telemetry.usage import filter_period_stats, period_keys, period_spark, PROVIDER_ORDER, ROLLING_PERIODS, UsageCache, UsageReport, PERIOD_LABELS, node_cost, read_store_usage_report, stats_for_node
from t3_telemetry.collector import Collector, default_roots
from t3_telemetry.agy_quota import AgyQuotaPoller, default_poller, is_display_asleep, offline_mode
from t3_telemetry.limits import LimitRow, LimitsReader, Observation
from t3_telemetry.live_activity import LiveActivity, build_live_index
from t3_telemetry.quota_log import (
    ingest_quota_files, mark_quota_poll, mark_tracker, quota_poll_running, record_observation, tracker_running,
)
from t3_telemetry.quota_report import QuotaCache, QuotaReport, build_quota_report, render_quota_report
from t3_telemetry.quota_screen import quota_frame
from t3_telemetry.reasoning import DEFAULT_BASELINE_LEVEL, split_model_reasoning
from t3_telemetry.reasoning_report import ReasoningCache, ReasoningReport, ReasoningScope, build_period_reasoning_report, build_reasoning_report, render_reasoning_report
from t3_telemetry.reasoning_screen import reasoning_frame
from t3_telemetry.store import TelemetryStore, session_rows
from t3_telemetry.sync_remote import decode_bundle, ingest_bundle, prune_sync_changes, push_to_remote
from t3_telemetry.db_t3 import T3StateSnapshot, read_t3_state, sqlite_file_stamp
from t3_telemetry.thread_view import (
    SESSION_PREFIX, build_session_node, build_thread_node, list_root_nodes, list_root_threads,
    resolve_thread_id, resolve_thread_node,
)

from t3_telemetry.context_history import ContextHistoryStore, make_agent_key
from t3_telemetry.models import AppThreadRecord, ContextSample, ThreadTelemetryNode
from t3_telemetry.providers import family_label
from t3_telemetry import paths
from t3_telemetry.prices import (
    RateCatalog,
    catalog_checked_date,
    configure_rate_catalog,
    get_active_catalog,
    set_active_catalog,
)
from t3_telemetry.tui import (
    HOME_PROVIDERS, home_chats, home_roots,
    NavigationState,
    ScreenState,
    TelemetryBrowser,
    TerminalAdapter,
    Viewport,
    table_geometry,
    table_header_lines,
    window_start,
)
from t3_telemetry.ui import (
    SELECTED_ROW_STYLE,
    TurnSummary,
    format_measure,
    usage_graph_lines,
    breakdown_lines,
    build_provider_model_table,
    provider_model_row_count,
    ActionsView,
    build_action_detail_lines,
    section_rule,
    activity_range_label,
    build_activity_detail_lines,
    build_activity_table,
    build_subagents_table,
    build_dashboard_renderable,
    context_graph_lines,
    context_graph_min_height,
    render_context_graph,
    build_scopes_summary,
    build_scopes_table,
    build_threads_list_table,
    build_sessions_table,
    format_duration,
    format_live_age,
    format_output_rate,
    limit_lines,
    boxed, hstack, usage_card_lines, usage_row_line,
    limits_strip,
    format_tokens,
    PROVIDER_STYLES, magnitude_text, model_pill, inspector_lines, short_model, period_model_rows,
    get_status_style,
)
from t3_telemetry.screen_common import (
    _agent_total,
    _breadcrumb,
    _fit,
    _usage_label,
    inspector_layout,
    provider_tabs_title as _provider_tabs_title,
)
from t3_telemetry.session_screens import (
    _activity_tab_body,
    _child_table,
    _identity_line,
    _overview_body,
    _overview_budget,
    _subagents_tab_body,
    session_frame,
)
from t3_telemetry.detail_screens import (
    _action_detail_body,
    _activity_detail_body,
)
from t3_telemetry.period_screen import (
    SCOPE_PHRASE,
    _period_body,
    period_frame,
)



_DEFAULT_READ_T3_STATE = read_t3_state
_DEFAULT_BUILD_LIVE_INDEX = build_live_index

LIMITS_REFRESH_SECONDS = 15.0
IDLE_INTERVAL_SECONDS = 3.0
UNFOCUSED_INTERVAL_SECONDS = 15.0
ASLEEP_INTERVAL_SECONDS = 5.0
ACTIVE_SYNC_SECONDS = 5.0
IDLE_SYNC_SECONDS = 30.0
QUOTA_POLL_SECONDS = 60
# --headless keeps the fast sync cadence this long after a sync last found new data.
HEADLESS_ACTIVE_SECONDS = 120.0
# The quota poll prunes the sync change log about hourly (a hub never pushes, so nothing else would).
PRUNE_EVERY_ROUNDS = 60
MAX_CACHED_ROOT_TREES = 4


def _node_digest(node: ThreadTelemetryNode) -> bytes:
    """Compact 16-byte fingerprint of a ThreadTelemetryNode tree for frame change detection."""
    h = hashlib.blake2b(digest_size=16)

    def feed(value: object) -> None:
        h.update(repr(value).encode("utf-8", errors="surrogatepass"))
        h.update(b"\x00")

    def feed_metrics(m) -> None:
        feed((
            m.input_tokens, m.cache_read_tokens, m.cache_creation_tokens,
            m.thinking_tokens, m.response_tokens, m.output_tokens,
            m.step_count, m.provider_turn_count, m.model_step_count,
            m.active_subagents, m.total_subagents, round(m.duration_seconds, 3),
        ))

    def walk(n: ThreadTelemetryNode) -> None:
        feed((
            n.thread_id, n.title, n.driver, n.provider, n.store_state,
            n.provider_instance_id, n.model, n.thinking_level, n.native_id,
            n.active_provider_thread_id, n.status, n.updated_at,
            n.context_used_tokens, n.context_max_tokens, n.context_limit,
            n.context_provenance, n.context_limit_provenance, n.context_uncertainty,
            n.turn_metrics_availability, n.latest_step_label,
        ))
        feed_metrics(n.self_metrics)
        feed_metrics(n.rollup_metrics)
        if n.current_turn_metrics is not None:
            tm = n.current_turn_metrics
            feed_metrics(tm)
            feed((tm.ordinal, tm.turn_id, tm.status, tm.availability, tm.provenance, tm.activity_kind))
        else:
            feed(None)
        feed(len(n.context_samples))
        for s in n.context_samples:
            feed((s.source_id, s.used_tokens, s.timestamp, s.limit, s.provenance,
                  s.provider_thread_id, s.observed_at, s.timestamp_kind))
        feed(len(n.steps))
        for step in n.steps:
            feed((
                step.step_index, step.source, step.status, step.activity_kind,
                step.provider_turn_id, step.input_tokens, step.cache_read_tokens,
                step.cache_creation_tokens, step.thinking_tokens, step.response_tokens,
                step.output_tokens, step.tool_calls, step.started_at, step.completed_at,
                step.duration_seconds, step.spawned_subagent_ids, step.usage_status,
                step.usage_provenance, step.context_used_tokens, step.context_max_tokens,
                step.model, step.provider, step.turn_key, step.user_turn_index,
                step.reasoning_level,
            ))
            for txt in step.context_texts:
                feed((txt.role, txt.text, txt.truncated))
            for item in step.timeline:
                feed((item.kind, item.text, item.truncated, item.status,
                      item.started_at, item.completed_at, item.duration_seconds))
            for detail in step.tool_details:
                feed((detail.name, detail.fields, detail.truncated))
            if step.usage_parts:
                feed(step.usage_parts)
        feed(len(n.launches))
        for launch in n.launches:
            feed((
                launch.launch_id, launch.title, launch.origin, launch.status,
                launch.child_thread_id, launch.child_native_id, launch.child_present,
                launch.launched_at, launch.launch_time_source, launch.parent_step_index,
                launch.tool_name, launch.sources,
            ))
        feed(len(n.subagents))
        for child in n.subagents:
            walk(child)

    walk(node)
    return h.digest()


def validate_positive_interval(value: str) -> float:
    try:
        val = float(value)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError(f"Invalid interval: '{value}'")
    if not math.isfinite(val) or val <= 0:
        raise argparse.ArgumentTypeError(
            f"--interval must be a finite positive number, got '{value}'"
        )
    return val


def build_parser() -> argparse.ArgumentParser:
    """Build argparse argument parser for t3-top CLI."""
    parser = argparse.ArgumentParser(
        prog="t3-top",
        description="Live telemetry dashboard for T3 Code and subagent runs.",
    )
    parser.add_argument(
        "thread_query",
        nargs="?",
        default=None,
        help="Optional thread ID prefix, native conversation ID prefix, or title substring.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print a single telemetry snapshot to stdout and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON telemetry and exit.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List recent app threads with summary metrics and exit.",
    )
    parser.add_argument(
        "--interval",
        type=validate_positive_interval,
        default=0.5,
        help="Refresh polling interval in seconds for live TUI mode.",
    )
    parser.add_argument(
        "--t3-dir",
        type=Path,
        default=None,
        help="T3 userdata directory (env: T3_TELEMETRY_T3_DIR; default: $T3CODE_HOME/userdata or ~/.t3/userdata).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Max recent steps/turns to display in the stream table.",
    )
    parser.add_argument("--store", type=Path, default=None, help="Path to the local telemetry store (env: T3_TELEMETRY_STORE; default: ~/.t3-telemetry/telemetry.sqlite).")
    parser.add_argument("--no-store", action="store_true", help="Do not sync native session files; read the store as it is.")
    parser.add_argument("--sync", action="store_true", help="Sync the telemetry store once and exit.")
    parser.add_argument("--sessions", action="store_true", help="List recent native sessions from the telemetry store and exit.")
    parser.add_argument("--limits", action="store_true", help="Print each provider's current 5-hour and weekly usage windows and exit.")
    parser.add_argument("--quota", action="store_true",
                        help="Print each model's quota cost per token and the remaining headroom, then exit. "
                             "With --json, print JSON.")
    parser.add_argument("--reasoning", action="store_true",
                        help="Print per-model token and cost usage by reasoning level relative to a baseline "
                             "(default: medium), then exit. With --json, print JSON.")
    parser.add_argument("--days", type=int,
                        help="Restrict --reasoning to the last N days (default: all recorded history).")
    parser.add_argument("--unit", choices=("turn", "step", "both"), default="turn",
                        help="Aggregation unit for --reasoning text output (default: turn; "
                             "--json always includes both).")
    parser.add_argument("--baseline", default=DEFAULT_BASELINE_LEVEL,
                        help="Baseline reasoning level for --reasoning multipliers (default: medium).")
    parser.add_argument("--provider", choices=("all", "claude", "codex", "antigravity"), default="all",
                        help="Filter --reasoning to a single provider (default: all).")
    parser.add_argument("--quota-poll", action="store_true",
                        help="Record 5h and weekly quota readings every 60 seconds until Ctrl-C, without the TUI.")
    parser.add_argument("--headless", action="store_true",
                        help="Track without the TUI until Ctrl-C: sync session files every 5 seconds while "
                             "sessions are active (30 when idle) and record quota readings every 60. "
                             "A dashboard opened meanwhile only renders.")
    parser.add_argument("--view-only", action="store_true",
                        help="Open the dashboard without tracking: no session sync and no quota polls. "
                             "Pair with a --headless process that keeps the store current.")
    parser.add_argument("--cache-ttl", action="store_true",
                        help="Print empirical prompt-cache TTL calibration by provider and model, then exit. "
                             "With --json, print JSON.")
    parser.add_argument("--offline", action="store_true", help="Make no network requests: no live 5h or weekly limits from agy, claude or codex. Env: T3_TELEMETRY_OFFLINE=1.")
    parser.add_argument(
        "--push",
        type=str,
        default=None,
        help="Push local telemetry deltas over SSH to TARGET (e.g. mac-mini; env: T3_TELEMETRY_PUSH_TARGET).",
    )
    parser.add_argument(
        "--push-full",
        action="store_true",
        help="Ignore the saved push cursor and send all local host telemetry.",
    )
    parser.add_argument(
        "--remote-cmd",
        type=str,
        default=None,
        help="Remote command run over SSH during --push (env: T3_TELEMETRY_REMOTE_CMD; default: 't3-top --ingest').",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Read a telemetry bundle from stdin, merge it into the store, print JSON stats, and exit.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host name stamped on locally synced records (env: T3_TELEMETRY_HOST; default: local hostname).",
    )
    parser.add_argument(
        "--print-launchd",
        choices=("shipper", "hub"),
        default=None,
        help="Print a ready-to-install macOS launchd plist for the MacBook shipper or Mac Mini hub and exit.",
    )
    return parser


def _resolved_binary() -> str:
    argv0 = sys.argv[0] if sys.argv else "t3-top"
    found = shutil.which(argv0)
    if found:
        return str(Path(found).resolve())
    return str(Path(argv0).expanduser().resolve())


def render_launchd_plist(
    role: str,
    *,
    binary: str,
    target: str | None = None,
    remote_cmd: str | None = None,
    host: str | None = None,
    interval: int = 30,
) -> str:
    """Render a macOS launchd plist XML document for the shipper or hub role."""
    logs_dir = Path.home() / "Library" / "Logs"
    if role == "shipper":
        program_args = [binary, "--sync", "--push", target or "mac-mini"]
        if remote_cmd:
            program_args.extend(["--remote-cmd", remote_cmd])
        if host:
            program_args.extend(["--host", host])
        log_path = str(logs_dir / "t3-telemetry-shipper.log")
        plist: dict[str, object] = {
            "Label": "com.t3-telemetry.shipper",
            "ProgramArguments": program_args,
            "StartInterval": interval,
            "RunAtLoad": True,
            "StandardOutPath": log_path,
            "StandardErrorPath": log_path,
        }
    elif role == "hub":
        log_path = str(logs_dir / "t3-telemetry-hub.log")
        program_args = [binary, "--headless"]
        if host:
            program_args.extend(["--host", host])
        plist = {
            # The label predates --headless; keeping it lets a regenerated plist replace the old job.
            "Label": "com.t3-telemetry.hub-quota-poll",
            "ProgramArguments": program_args,
            "KeepAlive": True,
            "RunAtLoad": True,
            "StandardOutPath": log_path,
            "StandardErrorPath": log_path,
        }
    else:
        raise ValueError(f"Unknown launchd role: {role!r}")
    # launchd starts jobs with PATH=/usr/bin:/bin:/usr/sbin:/sbin, where the quota poller
    # can't find codex (an npm script that also needs node) or other user-installed CLIs.
    plist["EnvironmentVariables"] = {"PATH": os.environ.get("PATH") or "/usr/bin:/bin:/usr/sbin:/sbin"}
    return plistlib.dumps(plist).decode("utf-8")


def t3_state_problem(t3_dir: Path) -> str | None:
    """Explain why T3's state can't be read, or None when it looks usable."""
    db_path = paths.t3_state_db(t3_dir)
    if db_path.is_file():
        return None
    return (f"T3 state not found at {db_path}. Showing available telemetry from the store and native session files. "
            "Point at T3 with --t3-dir or "
            "T3_TELEMETRY_T3_DIR if it lives elsewhere.")


def _read_t3_or_empty(t3_dir: Path) -> T3StateSnapshot:
    try:
        return read_t3_state(t3_dir)
    except (sqlite3.Error, OSError):
        return T3StateSnapshot()


def _sync_with_progress(collector: Collector, snapshot: T3StateSnapshot | None):
    """Sync, showing a progress line on stderr when it's interactive (the first run can take a while)."""
    err = Console(stderr=True)
    if not err.is_terminal:
        return collector.sync(snapshot)
    with err.status("Indexing session files…") as status:
        def progress(done: int, total: int) -> None:
            if done % 25 == 0 or done == total:
                status.update(f"Indexing session files… {done}/{total}")
        return collector.sync(snapshot, progress=progress)


def _synced_store(args: argparse.Namespace, t3_dir: Path) -> tuple[TelemetryStore, T3StateSnapshot]:
    store = TelemetryStore(paths.store_path(args.store))
    try:
        snapshot = _read_t3_or_empty(t3_dir)
        if not args.no_store:
            collector = Collector(store, default_roots(t3_dir), host=paths.local_host(getattr(args, "host", None)))
            if args.sync or store.get_meta("last_sync_at") is None:
                stats = _sync_with_progress(collector, snapshot)
            else:
                stats = collector.sync(snapshot)
            is_push = getattr(args, "push", None) is not None or getattr(args, "push_full", False)
            if args.sync and not (is_push and getattr(args, "json", False)):
                print(f"files_seen={stats.files_seen} files_read={stats.files_read} steps_written={stats.steps_written} errors={stats.errors}")
        return store, snapshot
    except BaseException:
        store.close()
        raise


_ReadResult = TypeVar("_ReadResult")


def _read_in_background(
    name: str, read: Callable[[], _ReadResult], on_done: Callable[[], None] | None = None,
) -> Future[_ReadResult]:
    result: Future[_ReadResult] = Future()
    if on_done is not None:
        result.add_done_callback(lambda _: on_done())

    def run() -> None:
        try:
            result.set_result(read())
        except Exception as exc:
            result.set_exception(exc)

    threading.Thread(target=run, name=name, daemon=True).start()
    return result


def run_live_loop(
    args: argparse.Namespace,
    console: Console | None = None,
    _max_iterations: int | None = None,
    _adapter: TerminalAdapter | None = None,
    _clock: Callable[[], float] = time.monotonic,
    _live_cls: type[Live] | None = None,
    _history_store: ContextHistoryStore | None = None,
    _usage_cache: UsageCache | None = None,
    _collector: Collector | None = None,
    _agy_poller: AgyQuotaPoller | None = None,
    _quota_cache: QuotaCache | None = None,
    _reasoning_cache: ReasoningCache | None = None,
    _rate_catalog: RateCatalog | None = None,
    _display_asleep: Callable[[], bool] | None = None,
) -> int:
    """Run live watch TUI loop with graceful refresh and error handling."""
    console = console or Console()

    if not math.isfinite(args.interval) or args.interval <= 0:
        raise argparse.ArgumentTypeError("--interval must be a finite positive number")

    t3_dir = paths.t3_dir(args.t3_dir)
    t3_db_path = paths.t3_state_db(t3_dir)
    if _rate_catalog is None:
        configure_rate_catalog(t3_dir)
    else:
        set_active_catalog(_rate_catalog)

    # Noninteractive fallback
    if _adapter is None and _max_iterations is None:
        if not console.is_terminal or not sys.stdin.isatty():
            store, snapshot = _synced_store(args, t3_dir)
            try:
                node = resolve_thread_node(snapshot, store, args.thread_query)
                if node is not None:
                    console.print(build_dashboard_renderable(node, max_steps=args.max_steps))
                return 0
            finally:
                store.close()

    if _adapter is None:
        # termios/tty are POSIX-only; importing here keeps --once/--json usable elsewhere.
        from t3_telemetry.terminal import PosixTerminalAdapter
        adapter = PosixTerminalAdapter()
    else:
        adapter = _adapter
    display_asleep = _display_asleep
    if display_asleep is None:
        display_asleep = is_display_asleep if _adapter is None else lambda: False
    history_store = _history_store if _history_store is not None else ContextHistoryStore()
    browser = TelemetryBrowser(adapter, history_store=history_store)
    if t3_state_problem(t3_dir):
        browser.navigation.notice = f"No T3 state at {paths.t3_state_db(t3_dir)} (see --t3-dir)"
    live_factory = _live_cls or Live

    store_path = paths.store_path(args.store)
    store = TelemetryStore(store_path)
    view_only = getattr(args, "view_only", False)
    collector = (
        None
        if args.no_store or view_only
        else (_collector or Collector(store, default_roots(t3_dir), host=paths.local_host(getattr(args, "host", None))))
    )
    if view_only and not tracker_running(store):
        browser.navigation.notice = "View-only and no t3-top --headless is updating the store"
    if (_adapter is None and collector is not None and store.get_meta("last_sync_at") is None
            and not tracker_running(store)):
        # First run: backfill before the full-screen view opens, with visible progress,
        # so the Usage section doesn't start from partial totals.
        _sync_with_progress(collector, _read_t3_or_empty(t3_dir))
    sync_worker: threading.Thread | None = None

    def live_reader():
        # A report scanning step history should not hold the store lock needed
        # to build a selected chat on the input thread.
        if _adapter is None:
            return closing(TelemetryStore(store_path, read_only=True))
        return nullcontext(store)

    def read_live_usage(_t3_dir: Path, snapshot: T3StateSnapshot) -> UsageReport:
        # Let the current collection pass finish before reading its rows.
        worker = sync_worker
        if worker is not None:
            worker.join()
        with live_reader() as reader:
            return read_store_usage_report(reader, snapshot)

    def read_live_quota(directory: Path) -> QuotaReport:
        with live_reader() as reader:
            return build_quota_report(reader, directory, datetime.now(timezone.utc))

    def read_live_reasoning(scope: ReasoningScope, baseline: str) -> ReasoningReport:
        with live_reader() as reader:
            return build_period_reasoning_report(reader, datetime.now(timezone.utc), scope, baseline=baseline)

    usage_cache = _usage_cache if _usage_cache is not None else UsageCache(
        background=True, reader=read_live_usage,
    )
    quota_cache = _quota_cache if _quota_cache is not None else QuotaCache(
        max_age=15.0,
        background=True,
        reader=read_live_quota,
    )
    reasoning_cache = _reasoning_cache if _reasoning_cache is not None else ReasoningCache(
        max_age=15.0,
        background=True,
        reader=read_live_reasoning,
    )
    # Effort multipliers for every model in the open period, built like the per-model report.
    effort_cache = ReasoningCache(max_age=15.0, background=_reasoning_cache is None, reader=reasoning_cache.reader)
    last_sync = None
    poller = _agy_poller
    # Test-driven loops (_adapter or _max_iterations) never start the real CLIs.
    if (poller is None and _adapter is None and _max_iterations is None and not offline_mode(args.offline)
            and not view_only):
        if args.no_store:
            poller = default_poller(t3_dir)
        else:
            poller = default_poller(t3_dir, on_result=lambda instance, obs: record_observation(store, instance, obs),
                                    defer=lambda: quota_poll_running(store))
    limits_reader = LimitsReader(t3_dir, agy=poller, store=store)
    limits_version = -1
    limits: list[LimitRow] | None = None
    last_limits_read: float | None = None

    def start_sync(snapshot, now, any_running):
        nonlocal sync_worker, last_sync
        if collector is None or (sync_worker is not None and sync_worker.is_alive()):
            return
        sync_interval = ACTIVE_SYNC_SECONDS if any_running or _adapter is not None else IDLE_SYNC_SECONDS
        if last_sync is not None and now - last_sync < sync_interval:
            return
        last_sync = now
        if tracker_running(store):
            return  # A --headless process is syncing the same store.
        def run():
            try:
                collector.sync(snapshot)
            except Exception:
                pass  # Keep worker failures from corrupting the terminal display.
        sync_worker = threading.Thread(target=run, name="telemetry-sync", daemon=True)
        sync_worker.start()
    usage = None
    quota = None
    reasoning = None
    quota_effort = None
    cached_snapshot = None
    cached_roots: list[AppThreadRecord] = []
    cached_live_index: Mapping[str, LiveActivity] = MappingProxyType({})
    live_version = 0
    live_index_valid = False
    live_index_expiry: datetime | None = None
    last_t3_stamp: tuple[int, int, int, int] | None = None
    last_store_stamp: tuple[int, int, int, int] | None = None
    last_frame_now: datetime = datetime.now().astimezone()
    tree_node_cache: dict[str, ThreadTelemetryNode] = {}
    cached_root_trees: OrderedDict[str, tuple[str, ...]] = OrderedDict()
    cached_node: ThreadTelemetryNode | None = None
    syncing = True
    pending_refresh = None
    pending_period = None
    period_usage = None
    displayed_period_key = None

    query_resolved = False
    polls = 0
    focused = True
    any_running = False
    deadline = _clock()
    last_size = adapter.size()
    last_signature = None

    def build_node(tid: str, snapshot: T3StateSnapshot, now: datetime | None = None) -> ThreadTelemetryNode | None:
        """A T3 thread's tree, or a chat run outside T3 (``session:<key>``)."""
        if tid.startswith(SESSION_PREFIX):
            return build_session_node(tid, store, now=now, snapshot=snapshot)
        app = snapshot.threads.get(tid)
        if app is not None:
            return build_thread_node(tid, snapshot, store, now=now) if app.deleted_at is None else None
        if tid in store.t3_threads():
            return build_thread_node(tid, snapshot, store, now=now)
        return None

    def index_telemetry_tree(n: ThreadTelemetryNode, *, protected_root: str | None = None) -> None:
        keys: list[str] = []

        def _collect(cur: ThreadTelemetryNode) -> None:
            tree_node_cache[cur.thread_id] = cur
            keys.append(cur.thread_id)
            if cur.native_id:
                tree_node_cache[cur.native_id] = cur
                keys.append(cur.native_id)
            for c in cur.subagents:
                _collect(c)

        _collect(n)
        cached_root_trees[n.thread_id] = tuple(keys)
        cached_root_trees.move_to_end(n.thread_id)
        while len(cached_root_trees) > MAX_CACHED_ROOT_TREES:
            evict_id = next((rid for rid in cached_root_trees if rid != protected_root), None)
            if evict_id is None:
                break
            evicted_keys = cached_root_trees.pop(evict_id)
            remaining = {k for other_keys in cached_root_trees.values() for k in other_keys}
            for k in evicted_keys:
                if k not in remaining:
                    tree_node_cache.pop(k, None)

    def read_live_data(refresh_limits: bool, initial_sync: bool = False):
        frame_now = datetime.now().astimezone()
        t3_stamp = sqlite_file_stamp(t3_db_path)
        store_stamp = sqlite_file_stamp(store_path)
        t3_changed = True
        if (cached_snapshot is not None and t3_stamp is not None and t3_stamp == last_t3_stamp
                and read_t3_state is _DEFAULT_READ_T3_STATE):
            snapshot = cached_snapshot
            t3_changed = False
        else:
            snapshot = read_t3_state(t3_dir)
        if initial_sync:
            collector.sync(snapshot)
            store_stamp = sqlite_file_stamp(store_path)
        store_changed = store_stamp != last_store_stamp
        live_index_expired = (
            frame_now < last_frame_now
            or (live_index_expiry is not None and frame_now >= live_index_expiry)
        )
        next_expiry = live_index_expiry

        def note_expiry(expiry: datetime) -> None:
            nonlocal next_expiry
            if next_expiry is None or expiry < next_expiry:
                next_expiry = expiry

        if (not t3_changed and not store_changed and store_stamp is not None
                and live_index_valid and not live_index_expired
                and build_live_index is _DEFAULT_BUILD_LIVE_INDEX):
            live_index, is_syncing = cached_live_index, syncing
        else:
            next_expiry = None
            with live_reader() as reader:
                try:
                    expiry_callback = {"expires_at": note_expiry} if build_live_index is _DEFAULT_BUILD_LIVE_INDEX else {}
                    live_index = build_live_index(reader, snapshot, now=frame_now, **expiry_callback)
                except Exception:
                    live_index = None  # Keep the last complete index on screen and retry.
                is_syncing = reader.get_meta("last_sync_at") is None
        limit_rows = limits_reader.read() if refresh_limits else None
        return (frame_now, snapshot, live_index, limit_rows, is_syncing, t3_stamp, store_stamp,
                t3_changed, store_changed, live_index_expired, next_expiry)

    def sync_period_selection(nav):
        nonlocal pending_period, period_usage, displayed_period_key
        if usage is not None:
            nav.sync_period_bounds({key: usage.min_offset(key) for key in period_keys(nav.window_mode)})
        if usage is None or nav.period is None or nav.quota_view or nav.reasoning_view or nav.stack:
            if nav.period is None or nav.quota_view or nav.reasoning_view:
                period_usage = None
                displayed_period_key = None
            return
        key = (nav.period, nav.period_offset, nav.home_provider)
        report = usage
        if _adapter is None and isinstance(report, UsageReport):
            period = report.cached_period(*key)
            if period is None:
                if pending_period is None:
                    pending_period = _read_in_background(
                        "period-refresh", lambda usage_report=report: usage_report.period(*key), on_done=adapter.wake
                    )
                if key != displayed_period_key:
                    period_usage = None
                    displayed_period_key = None
                    nav.sync_top([])
                    nav.sync_period_models([], None)
                    return
                report = period_usage
                period = report.cached_period(*key)
        else:
            period = report.period(*key)
        period_usage, displayed_period_key = report, key
        nav.sync_top([thread.thread_id for thread in period.top(nav.measure)])
        nav.sync_period_models([row.key for row in period_model_rows(period.stats, expanded=True, measure=nav.measure)
                                if row.key is not None], period.window)

    def frame_usage(nav):
        if nav.period and not (nav.stack or nav.quota_view or nav.reasoning_view):
            return period_usage
        return usage

    def refresh_reasoning(nav):
        if nav.reasoning_view and nav.reasoning_scope:
            force = nav.reasoning_refresh_requested
            nav.reasoning_refresh_requested = False
            return reasoning_cache.get(scope=nav.reasoning_scope, baseline=nav.reasoning_baseline, force=force)
        return None

    def quota_effort_scope(nav):
        if not nav.quota_view or nav.stack or nav.reasoning_view:
            return None
        now = datetime.now().astimezone().replace(second=0, microsecond=0)
        start = now - timedelta(days=14)
        return ReasoningScope(start, now, "all", None)

    def refresh_quota_effort(nav, force: bool = False):
        scope = quota_effort_scope(nav)
        return effort_cache.get(scope=scope, baseline=nav.reasoning_baseline, force=force) if scope else None

    def compute_signature(roots, node, nav, size, frame_now: datetime | None = None):
        ref_now = frame_now or last_frame_now
        roots_sig = tuple(
            (
                r.thread_id,
                r.title,
                (
                    cached_snapshot.get_provider_thread(r.thread_id).status
                    if cached_snapshot and cached_snapshot.get_provider_thread(r.thread_id)
                    else None
                ),
                r.model,
                r.updated_at,
                bool(r.is_inactive(ref_now)) if hasattr(r, "is_inactive") else bool(getattr(r, "settled", False)),
            )
            for r in roots
        )
        # Digest covers mutable usage, tool labels, child status, and context
        # provenance without retaining a full serialized dict tree in memory.
        node_sig = _node_digest(node) if node else None
        cur_screen = nav.current_screen
        stack_sig = tuple(s.node_id for s in nav.stack)
        nav_sig = (
            nav.selected_id,
            stack_sig,
            cur_screen.focus if cur_screen else None,
            cur_screen.selected_child_id if cur_screen else None,
            cur_screen.selected_activity_id if cur_screen else None,
            cur_screen.activity_offset if cur_screen else None,
            cur_screen.detail_activity_id if cur_screen else None,
            cur_screen.detail_scroll if cur_screen else None,
            (cur_screen.detail_focus, cur_screen.detail_item, cur_screen.action_open, cur_screen.action_scroll) if cur_screen else None,
            cur_screen.child_scroll if cur_screen else None,
            nav.list_scroll,
            nav.notice,
            nav.home_focus, nav.home_chat_scope, nav.selected_period, nav.window_mode, nav.period, nav.period_offset, nav.selected_top_id, nav.top_scroll,
            nav.home_provider,
            nav.measure, nav.graph_split, nav.models_expanded, nav.inspector,
            nav.period_focus, nav.period_model_key, nav.period_model_scroll,
            nav.quota_view, nav.quota_win, nav.quota_scroll, nav.quota_expanded,
            nav.quota_model_key, nav.quota_panel_family, tuple(sorted(nav.quota_effort_models)),
            nav.reasoning_scope, nav.reasoning_detail_scroll, nav.reasoning_unit,
            nav.reasoning_baseline, nav.reasoning_expanded,
        )
        on_home = not (nav.stack or nav.period or nav.quota_view or nav.reasoning_view)
        live_ages = (
            tuple(
                (key, format_live_age(act.last_step_at, ref_now))
                for key, act in sorted(cached_live_index.items())
                if act.last_step_at is not None
            )
            if on_home and cached_live_index
            else None
        )
        return (
            roots_sig,
            live_version,
            live_ages,
            usage.generated_at if usage else None,
            len(usage.external) if usage is not None else None,
            period_usage.generated_at if period_usage is not None else None,
            syncing,
            quota.generated_at if quota else None,
            quota_cache.refreshing,
            reasoning.generated_at if reasoning else None,
            reasoning_cache.refreshing,
            quota_effort.generated_at if quota_effort else None,
            effort_cache.refreshing,
            nav_sig,
            node_sig,
            size,
            # Refresh limits and cache countdowns on minute boundaries.
            (tuple(limits) if limits is not None else None, int(time.time() // 60))
            if (limits is not None or bool(getattr(usage, "cache_snapshots", None)))
            else None,
        )

    try:
        if poller is not None and poller is not _agy_poller:
            poller.start()
        adapter.begin()
        with live_factory(auto_refresh=False, console=console, screen=True, transient=True) as live:
            while True:
                if _max_iterations is not None and polls >= _max_iterations:
                    break

                now = _clock()
                period_ready = pending_period is not None and pending_period.done()
                if period_ready:
                    pending_period.result()
                    pending_period = None
                    sync_period_selection(browser.navigation)

                if now >= deadline and polls > 0 and display_asleep():
                    deadline = now + ASLEEP_INTERVAL_SECONDS

                if now >= deadline:
                    poller_version = poller.version if poller is not None else -1
                    refresh_limits = (last_limits_read is None or now - last_limits_read >= LIMITS_REFRESH_SECONDS
                                      or poller_version != limits_version)
                    # Keep the first frame synchronous, then serve input from the
                    # published snapshot while the next refresh reads from disk.
                    if polls and _adapter is None and pending_refresh is None:
                        pending_refresh = _read_in_background(
                            "live-refresh",
                            lambda version=poller_version, refresh=refresh_limits: (version, read_live_data(refresh)),
                            on_done=adapter.wake,
                        )

                if now >= deadline and (pending_refresh is None or pending_refresh.done()):
                    polls += 1
                    try:
                        if pending_refresh is None:
                            initial_sync = polls == 1 and collector is not None and store.get_meta("last_sync_at") is None
                            data = read_live_data(refresh_limits, initial_sync)
                            if initial_sync:
                                last_sync = now
                        else:
                            completed, pending_refresh = pending_refresh, None
                            poller_version, data = completed.result()
                        (frame_now, snapshot, new_live, new_limits, syncing,
                         t3_stamp, store_stamp, t3_changed, store_changed,
                         live_index_expired, next_expiry) = data
                        last_t3_stamp, last_store_stamp = t3_stamp, store_stamp
                        last_frame_now = frame_now
                        live_index_valid = new_live is not None
                        if live_index_valid:
                            live_index_expiry = next_expiry
                        if new_live is not None and new_live != cached_live_index:
                            cached_live_index = MappingProxyType(new_live)
                            live_version += 1
                        any_running = any(act.status == "running" for act in cached_live_index.values())
                        if poller is not None and hasattr(poller, "set_active"):
                            poller.set_active(any_running)
                        if focused:
                            start_sync(snapshot, now, any_running)
                            if _usage_cache is None or (
                                t3_stamp is not None and store_stamp is not None and isinstance(usage_cache, UsageCache)
                            ):
                                # Calendar totals change at midnight. A visible rolling window
                                # moves each minute even while the databases stay unchanged.
                                nav = browser.navigation
                                rolling_minute = int(frame_now.timestamp() // 60) if nav.window_mode == "rolling" else None
                                usage_version = (t3_stamp, store_stamp, frame_now.date(), frame_now.tzinfo, rolling_minute)
                                usage = usage_cache.get(t3_dir, snapshot, version=usage_version)
                            else:
                                usage = usage_cache.get(t3_dir, snapshot)
                            if browser.navigation.quota_view and not browser.navigation.stack:
                                force_q = browser.navigation.quota_refresh_requested
                                browser.navigation.quota_refresh_requested = False
                                quota = quota_cache.get(t3_dir, force=force_q)
                            reasoning = refresh_reasoning(browser.navigation)
                            sync_period_selection(browser.navigation)
                            quota_effort = refresh_quota_effort(browser.navigation)
                        rebuild_tree = t3_changed or store_changed or live_index_expired or cached_snapshot is None
                        cached_snapshot = snapshot
                        if new_limits is not None:
                            limits_version = poller_version
                            limits = new_limits
                            last_limits_read = now
                        if rebuild_tree:
                            tree_node_cache.clear()
                            cached_root_trees.clear()
                            cached_roots = list_root_threads(snapshot, store)
                        roots = cached_roots

                        browser.navigation.reconcile_roots(roots, usage.external if usage else (), getattr(usage, "chat_history", None))

                        if args.thread_query and not query_resolved:
                            chosen_id = resolve_thread_id(snapshot, store, args.thread_query)
                            if chosen_id:
                                browser.navigation.selected_id = chosen_id
                                browser.navigation.detail_id = chosen_id
                            query_resolved = True

                        def get_or_build_node(tid: str | None) -> ThreadTelemetryNode | None:
                            if not tid:
                                return None
                            if tid in tree_node_cache:
                                if tid in cached_root_trees:
                                    cached_root_trees.move_to_end(tid)
                                return tree_node_cache[tid]
                            n = build_node(tid, snapshot, now=frame_now)
                            if n is not None:
                                active_root = browser.navigation.stack[0].node_id if browser.navigation.stack else None
                                index_telemetry_tree(n, protected_root=active_root)
                            return n

                        # Build root tree for active detail view or selection
                        if browser.navigation.stack:
                            active_root_id = browser.navigation.stack[0].node_id
                            if get_or_build_node(active_root_id) is None and active_root_id.startswith(SESSION_PREFIX):
                                browser.navigation.drop_missing_root()
                        else:
                            if browser.navigation.selected_id:
                                get_or_build_node(browser.navigation.selected_id)

                        # Disappearance reconciliation for tree
                        browser.navigation.reconcile_tree(
                            set(tree_node_cache.keys()),
                            {k: v.title for k, v in tree_node_cache.items()}
                        )

                        active_id = browser.navigation.detail_id or browser.navigation.selected_id
                        node = tree_node_cache.get(active_id) if active_id else None
                        if browser.navigation.stack and node:
                            cur_screen = browser.navigation.current_screen
                            if cur_screen:
                                cur_screen.title = node.title
                                browser.navigation.sync_children([c.thread_id for c in node.subagents])
                                feed = build_activity_entries(node, args.max_steps)
                                browser.navigation.sync_activities([e.entry_id for e in feed], launch_targets(feed))
                        cached_node = node

                        def sample_agent_context(target_node: ThreadTelemetryNode | None) -> None:
                            if target_node is None:
                                return
                            key = make_agent_key(target_node)
                            obs = None
                            if target_node.context_provenance != "unknown":
                                now_iso = datetime.now(timezone.utc).isoformat()
                                obs = ContextSample(
                                    source_id=f"obs:{target_node.active_provider_thread_id or target_node.thread_id}:{now_iso}",
                                    used_tokens=target_node.context_used_tokens,
                                    timestamp=None,
                                    limit=target_node.context_limit,
                                    provenance=target_node.context_provenance,
                                    provider_thread_id=target_node.active_provider_thread_id,
                                    observed_at=now_iso,
                                    timestamp_kind="observation",
                                )
                            target_node.context_samples = history_store.merge(
                                key,
                                target_node.context_samples,
                                obs,
                            )

                        sample_agent_context(cached_node)

                        height, width = last_size
                        sig = compute_signature(roots, node, browser.navigation, last_size, frame_now=frame_now)

                        if sig != last_signature:
                            last_signature = sig
                            frame = _browser_frame(
                                roots,
                                node,
                                browser.navigation,
                                height,
                                width,
                                args.max_steps,
                                snapshot,
                                usage=frame_usage(browser.navigation), now=frame_now, syncing=syncing, limits=limits,
                                quota=quota, quota_refreshing=quota_cache.refreshing,
                                reasoning=reasoning, reasoning_refreshing=reasoning_cache.refreshing,
                                quota_effort=quota_effort,
                                live_index=cached_live_index,
                            )
                            live.update(frame, refresh=True)
                            period_ready = False
                            # The frame may settle list offsets; record the settled state.
                            last_signature = compute_signature(roots, node, browser.navigation, last_size, frame_now=frame_now)
                    except (sqlite3.Error, OSError) as e:
                        frame = Panel(f"[yellow]Database unavailable: {e}[/]", title="T3 Telemetry")
                        if str(e) != last_signature:
                            last_signature = str(e)
                            live.update(frame, refresh=True)

                    next_interval = args.interval
                    if not focused:
                        next_interval = max(next_interval, UNFOCUSED_INTERVAL_SECONDS)
                    elif not any_running and _adapter is None:
                        next_interval = max(next_interval, IDLE_INTERVAL_SECONDS)
                    deadline = _clock() + next_interval

                if _max_iterations is not None and polls >= _max_iterations:
                    break

                try:
                    time_to_deadline = max(0.0, deadline - _clock())
                    if _adapter is None:
                        waiting_for_refresh = pending_refresh is not None and not pending_refresh.done()
                        wait_time = 1.0 if waiting_for_refresh or pending_period is not None else time_to_deadline
                    else:
                        wait_time = 0.05 if pending_refresh is not None else min(0.05, time_to_deadline)
                    key = adapter.read_key(wait_time)
                except KeyboardInterrupt:
                    break

                if key in ("FOCUS_IN", "FOCUS_OUT"):
                    focused = key == "FOCUS_IN"
                    if poller is not None and hasattr(poller, "set_focused"):
                        poller.set_focused(focused)
                    if focused:
                        deadline = _clock()
                    continue

                now_size = adapter.size()
                size_changed = (now_size != last_size)
                if size_changed:
                    last_size = now_size

                if key is not None:
                    nav = browser.navigation
                    prior_reasoning_key = (nav.reasoning_scope, nav.reasoning_baseline)
                    prior_screen = nav.current_screen
                    prior_node = cached_node
                    if not browser.handle_key(key):
                        break

                    if prior_reasoning_key != (nav.reasoning_scope, nav.reasoning_baseline) or nav.reasoning_refresh_requested:
                        reasoning = refresh_reasoning(nav)
                    sync_period_selection(nav)
                    if nav.quota_view and not nav.stack and (quota is None or nav.quota_refresh_requested):
                        force_q = nav.quota_refresh_requested
                        nav.quota_refresh_requested = False
                        quota = quota_cache.get(t3_dir, force=force_q)
                        quota_effort = refresh_quota_effort(nav, force=force_q)
                    else:
                        quota_effort = refresh_quota_effort(nav)
                    active_id = browser.navigation.detail_id or browser.navigation.selected_id
                    built = (build_node(active_id, cached_snapshot, now=last_frame_now)
                             if active_id and active_id not in tree_node_cache and cached_snapshot else None)
                    if built is not None:
                        active_root = nav.stack[0].node_id if nav.stack else None
                        index_telemetry_tree(built, protected_root=active_root)
                        cached_node = built
                    else:
                        if active_id and active_id in cached_root_trees:
                            cached_root_trees.move_to_end(active_id)
                        cached_node = tree_node_cache.get(active_id) if active_id else None

                    cur_screen = nav.current_screen
                    if cur_screen and cached_node and (cur_screen is not prior_screen or cached_node is not prior_node):
                        cur_screen.title = cached_node.title
                        nav.sync_children([c.thread_id for c in cached_node.subagents])
                        feed = build_activity_entries(cached_node, args.max_steps)
                        nav.sync_activities([e.entry_id for e in feed], launch_targets(feed))

                    if cached_node is not None and cached_node is not prior_node:
                        node_key = make_agent_key(cached_node)
                        stored_samples = history_store.get(node_key)
                        if stored_samples:
                            cached_node.context_samples = stored_samples
                        else:
                            obs = None
                            if cached_node.context_provenance != "unknown":
                                now_iso = datetime.now(timezone.utc).isoformat()
                                obs = ContextSample(
                                    source_id=f"obs:{cached_node.active_provider_thread_id or cached_node.thread_id}:{now_iso}",
                                    used_tokens=cached_node.context_used_tokens,
                                    timestamp=None,
                                    limit=cached_node.context_limit,
                                    provenance=cached_node.context_provenance,
                                    provider_thread_id=cached_node.active_provider_thread_id,
                                    observed_at=now_iso,
                                    timestamp_kind="observation",
                                )
                            cached_node.context_samples = history_store.merge(
                                node_key,
                                cached_node.context_samples,
                                obs,
                            )

                    height, width = last_size
                    frame = _browser_frame(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        height,
                        width,
                        args.max_steps,
                        cached_snapshot,
                        usage=frame_usage(browser.navigation), now=last_frame_now, syncing=syncing, limits=limits,
                        quota=quota, quota_refreshing=quota_cache.refreshing,
                        reasoning=reasoning, reasoning_refreshing=reasoning_cache.refreshing,
                        quota_effort=quota_effort,
                        live_index=cached_live_index,
                    )
                    live.update(frame, refresh=True)
                    last_signature = compute_signature(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        last_size,
                        frame_now=last_frame_now,
                    )
                elif size_changed or period_ready:
                    height, width = last_size
                    frame = _browser_frame(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        height,
                        width,
                        args.max_steps,
                        cached_snapshot,
                        usage=frame_usage(browser.navigation), now=last_frame_now, syncing=syncing, limits=limits,
                        quota=quota, quota_refreshing=quota_cache.refreshing,
                        reasoning=reasoning, reasoning_refreshing=reasoning_cache.refreshing,
                        quota_effort=quota_effort,
                        live_index=cached_live_index,
                    )
                    live.update(frame, refresh=True)
                    last_signature = compute_signature(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        last_size,
                        frame_now=last_frame_now,
                    )
    finally:
        try:
            adapter.end()
        finally:
            # Bounded joins keep quit fast during a long first sync. Writes are single locked
            # transactions, so close() lands between them and a late write fails as sqlite3.Error.
            if sync_worker is not None:
                sync_worker.join(timeout=1.0)
            if poller is not None:
                poller.stop()
            if store is not None:
                if getattr(usage_cache, "_worker", None) is not None:
                    usage_cache._worker.join(timeout=1.0)
                if getattr(quota_cache, "_worker", None) is not None:
                    quota_cache._worker.join(timeout=1.0)
                for cache in (reasoning_cache, effort_cache):
                    if getattr(cache, "_worker", None) is not None:
                        cache._worker.join(timeout=1.0)
                store.close()
    return 0


def _cost_footer_note(catalog: RateCatalog) -> str:
    if catalog.is_empty:
        return "  · no T3 rate cache"
    checked = catalog_checked_date(catalog)
    if checked is not None:
        return f"  · est. at list prices checked {checked}"
    return "  · est. at list prices"


def _footer_line(nav: NavigationState, node: ThreadTelemetryNode | None, width: int) -> Text:
    """The only place key help appears; the keys match the current focus."""
    screen = nav.current_screen
    money = "$ tokens" if nav.measure == "usd" else "$ cost"
    if nav.detail_id and node and screen is not None:
        if screen.detail_activity_id in screen.activity_targets:
            keys = "E/Enter open subagent  W/S scroll  Esc back  q quit"
        elif screen.detail_activity_id and screen.action_open:
            keys = "W/S scroll  Esc back  q quit"
        elif screen.detail_activity_id and screen.detail_item_count:
            keys = f"W/S scroll  E/Enter payload  Tab prompt  {money}  Esc back  q quit"
        elif screen.detail_activity_id:
            keys = f"W/S scroll  Tab prompt  {money}  Esc back  q quit"
        elif screen.focus == "overview":
            tabs = "1-3 tab" if node.subagents else "1-2 tab"
            models = "M/F fewer models" if nav.models_expanded else "M/F models"
            keys = f"{tabs}  Tab activity  {money}  {models}  Esc back  q quit"
        elif screen.focus == "subagents":
            tabs = "1-3 tab" if node.subagents else "1-2 tab"
            keys = f"{tabs}  Tab overview  W/S move  E/Enter open subagent  I inspector  {money}  Esc back  q quit"
        else:
            tabs = "1-3 tab" if node.subagents else "1-2 tab"
            next_tab = "subagents" if node.subagents else "overview"
            keys = f"{tabs}  Tab {next_tab}  W/S move  E/Enter details  I inspector  {money}  Esc back  q quit"
    elif nav.quota_view and not nav.stack:
        models = "M confident" if nav.quota_expanded else "M all"
        action = "W/S model  E effort" if nav.quota_model_keys else "W/S scroll"
        panel = "Tab panel  " if len(nav.quota_panel_families) > 1 or nav.home_provider != "all" else ""
        keys = f"{action}  {panel}A/D win:{nav.quota_win}  U {nav.reasoning_unit}  B base:{nav.reasoning_baseline}  {money}  {models}  R refresh  1-4 provider  Esc home  q quit"
    elif nav.reasoning_view:
        details = "M compact" if nav.reasoning_expanded else "M stats"
        keys = f"W/S scroll  U {nav.reasoning_unit}  B baseline  {money}  {details}  R refresh  Esc back  q quit"
    elif nav.period and not nav.stack:
        mode = ("V roll" if width < 96 else "V rolling") if nav.window_mode == "calendar" else ("V cal" if width < 96 else "V calendar")
        dates = "[/] win" if width < 96 else "[/] dates"
        focus_hint = "Tab threads" if nav.period_focus == "models" else "Tab models"
        models = "M/F fewer models" if nav.period_focus == "models" else "M/F models"
        prov = "1-4 prov" if width < 96 else "1-4 provider"
        keys = f"{focus_hint}  W/S move  A/D period  {mode}  {money}  {dates}  E/Enter open  T now  {models}  G split  {prov}  Esc home  q quit"
    else:
        if nav.home_focus == "usage":
            mode = ("V roll" if width < 96 else "V rolling") if nav.window_mode == "calendar" else ("V cal" if width < 96 else "V calendar")
            keys = f"Tab chats  A/D period  E/Enter open  {mode}  {money}  5 quota  1-4 provider  q quit"
        else:
            keys = f"Tab usage  W/S move  A/D tab  E/Enter open  I inspector  {money}  5 quota  1-4 provider  q quit"
    foot = Text()
    if nav.notice:
        foot.append(nav.notice, style="bold yellow")
        foot.append("  ·  ")

    items = keys.split("  ")
    # Every footer ends with how to leave (Esc …, q quit); keep those and drop
    # the lowest-priority keys before them when the line is too narrow.
    tail = [item for item in items if item.startswith(("Esc ", "q "))]
    body = [item for item in items if item not in tail]
    budget = width - foot.cell_len - sum(len(item) + 2 for item in tail)
    kept: list[str] = []
    for item in body:
        if sum(len(k) + 2 for k in kept) + len(item) > budget:
            break
        kept.append(item)
    items = kept + tail
    while items and foot.cell_len + sum(len(item) for item in items) + 2 * (len(items) - 1) > width:
        items.pop()
    for i, item in enumerate(items):
        if i > 0:
            foot.append("  ")
        parts = item.split(" ", 1)
        if len(parts) == 2:
            key, action = parts
            foot.append(key, style="bold cyan")
            foot.append(f" {action}", style="bold")
        else:
            foot.append(item, style="bold")

    if nav.measure == "usd":
        # Costs are list-price estimates; say how fresh the price table is when there's room.
        note = _cost_footer_note(get_active_catalog())
        if foot.cell_len + len(note) <= width:
            foot.append(note, style="dim")
    return _fit(foot, width)


def _normalized_live_status(status: str | None) -> str:
    """Display status for a live row. Write recency alone ("recent") is not "running"."""
    if status in (None, "unknown"):
        return "idle"
    return status


def _chat_status(snapshot, chat, live_index: Mapping[str, LiveActivity] | None = None) -> str:
    if live_index is not None:
        act = live_index.get(chat.thread_id)
        if act is not None:
            return _normalized_live_status(act.status)
    if chat.origin == "T3" and snapshot is not None:
        return snapshot_thread_status(snapshot, chat.thread_id)
    return "idle"


def _live_rate_label(act: LiveActivity | None, status: str) -> str:
    """The chat list's only live figure: output tokens per second while running.

    The column header names the unit. What the agent is doing (tool, last step,
    running subagents) lives in the Inspector.
    """
    if act is None or status != "running":
        return ""
    return format_output_rate(act.output_tps, act.rate_basis, label="")


def _chats_panel_title(nav, focused: bool, t3_count: int | None, all_count: int | None) -> Text:
    title = Text()
    title.append("Chats", style="bold cyan" if focused else "dim")
    title.append(" · ", style="dim")
    tabs = [
        ("t3", f"T3 {t3_count}" if t3_count is not None else "T3"),
        ("all", f"All {all_count}" if all_count is not None else "All"),
    ]
    active = getattr(nav, "home_chat_scope", "t3")
    for idx, (key, label) in enumerate(tabs):
        if idx > 0:
            title.append(" │ ", style="dim")
        if key == active:
            title.append(f"● {label}", style="bold cyan" if focused else "bold")
        else:
            title.append(label, style="dim")
    return title


def _current_turn_summary(snapshot, thread_id: str) -> TurnSummary | None:
    """The chat's latest T3 provider turn and its position among all of the chat's turns."""
    turns = getattr(snapshot, "provider_turns_by_thread", {}).get(thread_id, ()) if snapshot is not None else ()
    if not turns:
        return None
    ordered = sorted(turns, key=lambda t: (getattr(t, "started_at", None) or "", getattr(t, "ordinal", 0) or 0,
                                           getattr(t, "provider_turn_id", "") or ""))
    latest = ordered[-1]

    def parse(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

    return TurnSummary(len(ordered), getattr(latest, "status", None) or "unknown",
                       parse(getattr(latest, "started_at", None)), parse(getattr(latest, "completed_at", None)))


def _chats_body(chats, nav, height, width, snapshot, usage=None, syncing=False, now=None, node=None,
                *, t3_count: int | None = None, all_count: int | None = None,
                live_index: Mapping[str, LiveActivity] | None = None):
    if height <= 0:
        return []
    focused = nav.home_focus == "threads"
    list_w, list_h, iw, ih = inspector_layout(width, height, nav.inspector)
    stacked = list_h < height
    details = []
    if ih:
        chat = next((c for c in chats if c.thread_id == nav.selected_id), None)
        if chat is None:
            details = boxed([Text("No chat selected", style="dim italic")], iw, title="Inspector")
        else:
            selected = node if node is not None and node.thread_id == chat.thread_id else None
            act = live_index.get(chat.thread_id) if live_index is not None else None
            # The list row and the Inspector read the same live status; the built node is a fallback.
            if act is not None:
                status = _normalized_live_status(act.status)
            else:
                status = selected.status if selected else _chat_status(snapshot, chat, live_index=live_index)
            effective_now = now or datetime.now(timezone.utc)
            snap = (getattr(usage, "cache_snapshots", None) or {}).get(chat.thread_id)
            ttl_profiles = getattr(usage, "ttl_profiles", None)
            details = inspector_lines(
                title=chat.title, status=status, model=selected.model if selected else chat.model,
                family=family_label(chat.provider), reasoning=selected.thinking_level if selected else chat.reasoning,
                created_at=chat.created_at, usage=usage.all_time.get(chat.thread_id) if usage else None,
                measure=nav.measure, width=iw, height=ih, now=effective_now,
                last_active=chat.last_active,
                cache_estimate=estimate_cache(snap, effective_now, running=(status == "running" and not (act is not None and act.current_tool)), ttl_profiles=ttl_profiles) if snap else None,
                live_activity=act,
                turn=_current_turn_summary(snapshot, chat.thread_id),
            )
        if stacked:
            list_h = height - len(details)
    visible = max(0, list_h - 2)
    unit = "lifetime est. $" if nav.measure == "usd" else "lifetime tokens"
    rows = _root_list_rows(chats, nav, visible, list_w - 4, snapshot, focused, usage, syncing, now=now, live_index=live_index, header=True)
    shown = max(1, visible - 1) if chats else visible  # the column header takes a row
    note = activity_range_label(nav.list_scroll, min(shown, max(0, len(chats) - nav.list_scroll)), len(chats)) + " · " + unit
    t3_n = t3_count if t3_count is not None else (sum(1 for c in chats if c.origin == "T3") if usage is not None else None)
    all_n = all_count if all_count is not None else (len(chats) if usage is not None else None)
    title = _chats_panel_title(nav, focused, t3_n, all_n)
    listing = boxed(rows, list_w, title=title, note=note, focused=focused, height=list_h)[:list_h]
    if not details:
        return listing
    if stacked:
        return details + listing
    return hstack([listing, details], [list_w, iw], gap=1)


def _home_model_label(chat, width: int | None = None) -> Text:
    history = chat.history
    has_starter = history is not None and history.starting_provider is not None
    provider = history.starting_provider if has_starter else chat.provider
    model = history.starting_model if has_starter else chat.model
    family = family_label(provider)
    others = [family_label(key) for key in history.providers if key != (provider or "other")] if history else []
    pill = model_pill(model, family)
    if not others:
        label = pill if model else Text(family, style=pill.style)
        if width is not None and label.cell_len > width and not model and family == "Antigravity":
            label = Text("Antig.", style=pill.style)
        return _fit(label, width) if width is not None else label
    leading = Text(short_model(split_model_reasoning(model)[0]) if model else family, style=pill.style)
    names = others

    def suffix_text(names: list[str], short: bool) -> Text:
        """``+Codex+Claude`` with each provider in its own color."""
        text = Text()
        for name in names:
            text.append("+", style="dim")
            text.append("Antig." if short and name == "Antigravity" else name,
                        style=PROVIDER_STYLES.get(name, "dim"))
        return text

    suffix = suffix_text(names, False)
    if width is not None and leading.cell_len + suffix.cell_len > width:
        if not model and family == "Antigravity":
            leading = Text("Antig.", style=pill.style)
        suffix = suffix_text(names, True)
        # Keep enough of the starting model to identify it before dropping providers.
        keep = min(leading.cell_len, 4)
        while names and width - suffix.cell_len < keep:
            names.pop()
            suffix = suffix_text(names, True)
        leading = _fit(leading, width - suffix.cell_len)
    leading.append_text(suffix)
    return leading


LIST_HEADER_STYLE = "dim"


# Muted xterm-256 cube hues so host dots stay quiet next to titles and provider pills.
_HOST_DOT_COLORS = {
    "mini": "#5f87af",
    "mbp": "#af87af",
}
_HOST_FALLBACK_COLORS = ("#5f8787", "#af875f", "#8787af", "#87af87")


def _short_host_badge(host: str | None) -> str:
    """Compact machine label for multi-host chat lists."""
    if not host or not isinstance(host, str):
        return ""
    cleaned = host.strip()
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if "macbook" in lower or "mbp" in lower:
        return "mbp"
    if "mini" in lower or lower.startswith("mac-"):
        return "mini"
    return lower.split(".")[0][:6]


def _host_dot_style(host: str | None) -> str:
    """Color for a chat's host dot in multi-host lists."""
    label = _short_host_badge(host)
    if not label:
        return ""
    if label in _HOST_DOT_COLORS:
        return _HOST_DOT_COLORS[label]
    return _HOST_FALLBACK_COLORS[sum(ord(ch) for ch in label) % len(_HOST_FALLBACK_COLORS)]


def _chat_list_title_style(status: str) -> str:
    """Resting chats (idle/completed) share one uniform color; active/error states stay distinct."""
    if status == "completed":
        return get_status_style("idle") or "bold"
    return get_status_style(status) or "bold"


def _root_list_rows(roots, nav, visible_rows, inner_width, snapshot, focused, usage=None, syncing=False, now: datetime | None = None,
                    live_index: Mapping[str, LiveActivity] | None = None, *, header: bool = False):
    """Chat list rows; with ``header`` the first row names the columns and takes one of ``visible_rows``."""
    body = []
    if header and roots:
        visible_rows = max(1, visible_rows - 1)
    ids = [t.thread_id for t in roots]
    sel_idx = ids.index(nav.selected_id) if nav.selected_id in ids else 0
    start = window_start(len(roots), sel_idx, nav.list_scroll, max(1, visible_rows))
    nav.list_scroll = start
    if not roots:
        body.append(Text("No chats found. Waiting for activity.", style="italic"))
        return body

    effective_now = now or datetime.now(timezone.utc)
    snapshots = getattr(usage, "cache_snapshots", None) or {}
    ttl_profiles = getattr(usage, "ttl_profiles", None)

    window = roots[start : start + visible_rows]
    totals = []
    badges = []
    statuses = []
    rates: list[str] = []
    cold_tints: list[bool] = []
    for root in window:
        row = usage.all_time.get(root.thread_id) if usage is not None else None
        totals.append(_usage_label(row, nav.measure) if row is not None else ("syncing…" if syncing or usage is None else "—"))
        status = _chat_status(snapshot, root, live_index=live_index)
        statuses.append(status)
        act = live_index.get(root.thread_id) if live_index is not None else None
        rates.append(_live_rate_label(act, status))
        if root.thread_id in snapshots and not getattr(root, "settled", False):
            # While the agent waits on a tool or subagent its own cache keeps aging, so a
            # running row can still read cold; only an agent mid-inference counts as warm.
            generating = status == "running" and not (act is not None and act.current_tool)
            est = estimate_cache(snapshots[root.thread_id], effective_now, running=generating, ttl_profiles=ttl_profiles)
            if within_alert_idle_window(root, est):
                badges.append(format_cache_badge(est))
                cold_tints.append(est.status == "cold" and bool(badges[-1].plain))
            else:
                badges.append(Text(""))
                cold_tints.append(False)
        else:
            badges.append(Text(""))
            cold_tints.append(False)
    total_head = "Cost" if nav.measure == "usd" else "Tokens"
    token_w = max([len(x) for x in totals] + [len(total_head)])
    cache_w = max((b.cell_len for b in badges), default=0)
    if cache_w:
        cache_w = max(cache_w, len("Cache"))
    # The rate column stays on screen even when nothing is running, so it reads as a column.
    live_w = max([len(rate) for rate in rates] + [len("tok/s")])

    prefix_w = 2
    distinct_hosts = {b for b in (_short_host_badge(getattr(r, "host", None)) for r in roots) if b}
    show_host_dot = len(distinct_hosts) > 1
    host_styles = [_host_dot_style(getattr(r, "host", None)) for r in window] if show_host_dot else [""] * len(window)
    host_w = 2 if show_host_dot else 0
    model_w = min(max((_home_model_label(root).cell_len for root in window), default=0), max(0, inner_width - prefix_w - host_w - token_w - 20))
    if model_w:
        model_w = max(model_w, len("Model"))

    def _title_space() -> int:
        return (
            inner_width
            - prefix_w
            - host_w
            - (2 + model_w if model_w else 0)
            - (2 + live_w if live_w else 0)
            - (2 + cache_w if cache_w else 0)
            - (2 + token_w)
        )

    title_floor = max(14, inner_width // 3)
    if _title_space() < title_floor and model_w:
        # Titles keep a third of the row: the model column shrinks first, and its labels
        # shorten to fit (``+Antig.``, then dropped providers).
        model_w = max(10, model_w - (title_floor - _title_space()))
    if _title_space() < 14:
        model_w = 0
    if _title_space() < 14:
        # Narrow: the rate joins the rest of the live detail in the Inspector.
        live_w = 0
    if _title_space() < 14:
        cache_w = 0
    if _title_space() < 14:
        host_w = 0
    title_w = max(1, _title_space())

    if header:
        head = Text(style=LIST_HEADER_STYLE)
        head.append(" " * (prefix_w + host_w))
        head.append("Chat".ljust(title_w))
        if model_w:
            head.append("  " + "Model".ljust(model_w))
        if live_w:
            head.append("  " + "tok/s".rjust(live_w))
        if cache_w:
            head.append("  " + "Cache".rjust(cache_w))
        head.append(" " * max(0, inner_width - token_w - head.cell_len))
        head.append(total_head.rjust(token_w))
        body.append(_fit(head, inner_width))

    for root, host_style, total_str, badge, status, rate, cold in zip(window, host_styles, totals, badges, statuses, rates, cold_tints):
        # The pointer always marks the selection; only the focused section highlights it.
        is_pointed = root.thread_id == nav.selected_id
        is_selected = focused and is_pointed

        line = Text()
        line.append("▶ " if is_pointed else "  ", style="bold cyan" if focused else "dim")
        if host_w:
            if host_style:
                line.append("●", style=host_style)
                line.append(" ")
            else:
                line.append("  ")
        # Running titles retain their status color, including on the selected row.
        # Cache warnings remain visible in the badge; resting cold titles also use its tint.
        if status == "running":
            title_style = _chat_list_title_style(status)
        elif cold:
            title_style = badge.style
        elif is_selected:
            title_style = ""
        else:
            title_style = _chat_list_title_style(status)
        title = _fit(Text(root.title or root.thread_id, style=title_style), title_w)
        line.append_text(title)
        line.append(" " * (title_w - title.cell_len))
        if model_w:
            model_label = _home_model_label(root, model_w)
            line.append("  ")
            fitted_model = _fit(Text(model_label.plain) if is_selected else model_label, model_w)
            line.append_text(fitted_model)
            # Pad to the column width so live info and cache badges line up across rows.
            line.append(" " * max(0, model_w - fitted_model.cell_len))
        if live_w:
            # Right-aligned so the figures line up down the list.
            line.append("  ")
            line.append(rate.rjust(live_w), style="" if is_selected else "bright_white")
        if cache_w:
            line.append("  ")
            line.append(" " * max(0, cache_w - badge.cell_len))
            line.append_text(badge)
        line.append(" " * max(0, inner_width - token_w - line.cell_len))
        line.append(" " * (token_w - len(total_str)))
        line.append_text(magnitude_text(total_str, is_total=True))
        if is_selected:
            line.stylize_before(SELECTED_ROW_STYLE)
        body.append(_fit(line, inner_width))
    return body





def _home_header(roots, usage, nav, snapshot, now: datetime, width: int, syncing: bool = False,
                 live_index: Mapping[str, LiveActivity] | None = None) -> Text:
    if width <= 0:
        return Text("", no_wrap=True)

    t3_top = Text("t3-top", style="bold cyan")

    today_seg = Text()
    today_seg.append("today ", style="dim")
    if usage is not None and hasattr(usage, "periods") and "today" in usage.periods:
        today_period = usage.periods["today"]
        if today_period is not None and hasattr(today_period, "stats") and today_period.stats is not None:
            stats = filter_period_stats(today_period.stats, nav.home_provider)
            val = stats.cost.total if nav.measure == "usd" else stats.tokens.total
            total_str = format_measure(val, nav.measure)
        else:
            total_str = "…"
    else:
        total_str = "…"
    today_seg.append_text(magnitude_text(total_str, is_total=True))

    this_hour_seg = Text()
    this_hour_seg.append("this hour ", style="dim")
    if usage is not None and hasattr(usage, "hour_value"):
        hour_val = usage.hour_value(now, nav.measure, nav.home_provider)
    else:
        hour_val = 0
    this_hour_seg.append_text(magnitude_text(format_measure(hour_val, nav.measure)))

    running_count = 0
    visible = home_roots(home_chats(roots, usage.external if usage else (), getattr(usage, "chat_history", None)), nav.home_provider)
    for root in visible:
        if _chat_status(snapshot, root, live_index=live_index) == "running":
            running_count += 1

    if running_count > 0:
        running_seg = Text(f"● {running_count} running", style="bold bright_green")
    else:
        running_seg = Text("idle", style="dim")

    syncing_seg = Text("syncing…", style="dim") if syncing else None

    suffix = f"{now:%a} {now.day} {now:%b}"
    suffix_len = Text(suffix).cell_len

    candidates = []
    if syncing:
        candidates.append([t3_top, today_seg, this_hour_seg, running_seg, syncing_seg])
    candidates.append([t3_top, today_seg, this_hour_seg, running_seg])
    candidates.append([t3_top, today_seg, running_seg])
    # The running count outranks today's total once only one segment fits.
    candidates.append([t3_top, running_seg] if running_count else [t3_top, today_seg])

    def _assemble(parts: list[Text]) -> Text:
        t = Text()
        for i, p in enumerate(parts):
            if i > 0:
                t.append("  ·  ", style="dim")
            t.append_text(p)
        return t

    chosen_line = None
    for cand in candidates:
        cand_line = _assemble(cand)
        if cand_line.cell_len + 2 + suffix_len <= width:
            chosen_line = cand_line
            break

    if chosen_line is None:
        chosen_line = _assemble(candidates[-1])

    line = chosen_line
    line.no_wrap = True

    if suffix_len > 0 and line.cell_len + 2 + suffix_len <= width:
        pad = width - line.cell_len - suffix_len
        line.append(" " * pad)
        line.append(suffix, style="dim")
    elif line.cell_len > width:
        line.truncate(width, overflow="ellipsis")
    elif line.cell_len < width:
        line.append(" " * (width - line.cell_len))

    return line


CARDS_MIN_WIDTH = 96
CHATS_MIN_LINES = 8


def _home_body(roots, usage, nav, snapshot, inner_height, inner_width, now, syncing=False, limits=None, node=None,
               live_index: Mapping[str, LiveActivity] | None = None):
    external = usage.external if usage is not None else []
    history = getattr(usage, "chat_history", None)
    nav.reconcile_roots(roots, external, history)
    all_provider_chats = home_roots(home_chats(roots, external, history, now=now), nav.home_provider, scope="all")
    t3_provider_chats = [c for c in all_provider_chats if c.origin == "T3"]
    chats = t3_provider_chats if nav.home_chat_scope == "t3" else all_provider_chats

    if limits is not None and nav.home_provider != "all":
        limits = [row for row in limits if row.provider.lower() == nav.home_provider]
    focused = nav.home_focus == "usage"
    unit_note = "est. $" if nav.measure == "usd" else "tokens"
    mode_label = "Rolling" if nav.window_mode == "rolling" else "Calendar"
    periods = []
    for key in period_keys(nav.window_mode):
        if usage is not None and hasattr(usage, "period"):
            # The Overview only needs provider totals and buckets, which are
            # already available in the unfiltered period.
            period = usage.period(key)
        elif usage is not None and hasattr(usage, "periods") and key in usage.periods:
            period = usage.periods[key]
        else:
            period = None
        if key == "lifetime" and period is None and usage is not None and hasattr(usage, "lifetime_stats"):
            stats = filter_period_stats(usage.lifetime_stats, nav.home_provider)
            date_label = "all time"
        else:
            stats = filter_period_stats(period.stats, nav.home_provider) if period else None
            date_label = ""
            if period:
                if key == "lifetime":
                    date_label = "all time"
                elif key == "today":
                    date_label = f"{period.window.start:%b %d}"
                elif key == "24h":
                    date_label = f"{period.window.start:%H:%M}–{period.window.end:%H:%M}"
                elif key in ROLLING_PERIODS:
                    date_label = f"{period.window.start:%b %d}–{period.window.end:%b %d}"
                else:
                    start = period.window.start
                    last = period.window.end - timedelta(days=1)
                    date_label = f"{start:%b %d}–{last:%b %d}"
        periods.append((key, period, stats, date_label))
    if inner_width >= CARDS_MIN_WIDTH and inner_height >= 6 + CHATS_MIN_LINES:
        cw = (inner_width - 3) // len(periods)
        widths = [cw] * (len(periods) - 1) + [inner_width - 3 - (len(periods) - 1) * cw]
        usage_lines = hstack([
            usage_card_lines(stats, nav.measure, width, title=PERIOD_LABELS.get(key, "Lifetime"),
                             date_label=date_label, spark=period_spark(period, nav.measure, now, nav.home_provider) if period else [],
                             focused=focused, selected=key == nav.selected_period,
                             spark_states=period.bucket_pricing_states("provider", nav.home_provider) if (period and hasattr(period, "bucket_pricing_states")) else None)
            for (key, period, stats, date_label), width in zip(periods, widths)
        ], widths, gap=1)
    else:
        use_box = inner_height >= 6 + CHATS_MIN_LINES
        row_width = inner_width - 4 if use_box else inner_width
        narrow_note = f"{mode_label} · {unit_note}"
        rows = [usage_row_line(PERIOD_LABELS.get(key, "Lifetime"), "" if key == "lifetime" else date_label, stats, nav.measure, row_width,
                               pointed=key == nav.selected_period, focused=focused)
                for key, _, stats, date_label in periods]
        usage_lines = (boxed(rows, inner_width, title="Usage", note=narrow_note, focused=focused)
                       if use_box else [section_rule("Usage", inner_width, note=narrow_note, focused=focused), *rows])
    top = []
    if limits is not None:
        rows = limit_lines(limits, now, inner_width - 4)
        if inner_height - len(usage_lines) - (len(rows) + 2) >= CHATS_MIN_LINES + 4:
            top.extend(boxed(rows, inner_width, title="Limits", note="5 quota · 5h · week"))
    top.extend(usage_lines)

    snapshots = getattr(usage, "cache_snapshots", None) or {}
    ttl_profiles = getattr(usage, "ttl_profiles", None)
    running_ids = {c.thread_id for c in chats if _chat_status(snapshot, c, live_index=live_index) == "running"}
    alerts = cache_alert_items(chats, snapshots, now, running_ids, ttl_profiles=ttl_profiles)
    if alerts and inner_height - len(top) >= CHATS_MIN_LINES + 1:
        alert_line = format_cache_alert_line(alerts, inner_width)
        if alert_line is not None:
            top.append(alert_line)

    chats_height = max(0, inner_height - len(top))
    chats = _chats_body(
        chats, nav, chats_height, inner_width, snapshot, usage, syncing, now, node,
        t3_count=len(t3_provider_chats) if usage is not None else None,
        all_count=len(all_provider_chats) if usage is not None else None,
        live_index=live_index,
    )
    result = top + list(chats[:chats_height])
    result.extend(Text() for _ in range(max(0, inner_height - len(result))))
    return [_fit(line, inner_width) for line in result[:inner_height]]


def _browser_frame(
    roots: list[AppThreadRecord],
    node: ThreadTelemetryNode | None,
    nav: NavigationState,
    height: int,
    width: int,
    max_steps: int = 20,
    snapshot=None,
    *, usage: UsageReport | None = None, now: datetime | None = None, syncing: bool = False,
    limits: list[LimitRow] | None = None,
    quota: QuotaReport | None = None, quota_refreshing: bool = False,
    reasoning: ReasoningReport | None = None, reasoning_refreshing: bool = False,
    quota_effort: ReasoningReport | None = None,
    period_effort: ReasoningReport | None = None,
    live_index: Mapping[str, LiveActivity] | None = None,
    **extra: Any,
) -> Layout:
    """Construct Rich Layout bounded strictly to (height, width).

    One limits strip, a bordered body, and one footer line.
    """
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()
    effort = quota_effort if quota_effort is not None else (period_effort if period_effort is not None else extra.get("effort"))

    if nav.detail_id and node:
        cache_snapshots = getattr(usage, "cache_snapshots", None) or {}
        header, body_panel = session_frame(
            node, nav, height, width, max_steps, limits=limits, now=today,
            cache_history=cache_snapshots.get(node.thread_id),
            ttl_profiles=getattr(usage, "ttl_profiles", None),
        )
    elif nav.reasoning_view:
        header, body_panel = reasoning_frame(
            reasoning, nav, height, width, now=today, refreshing=reasoning_refreshing
        )
    elif nav.quota_view:
        header, body_panel = quota_frame(
            quota, nav, height, width, now=today, refreshing=quota_refreshing, limits=limits, effort=effort,
        )
    elif nav.period:
        header, body_panel = period_frame(
            usage, nav, height, width, limits=limits, now=today, effort=effort,
        )
    else:
        body_panel = Panel(
            Group(*_home_body(roots, usage, nav, snapshot, inner_height, inner_width, today, syncing, limits, node, live_index=live_index)),
            title=_provider_tabs_title(nav),
            title_align="left",
            box=box.ROUNDED,
            expand=True,
        )
        header = _home_header(roots, usage, nav, snapshot, today, width, syncing, live_index=live_index)

    return _assemble_frame(header, body_panel, _footer_line(nav, node, width))


def _assemble_frame(header, body_panel: Panel, footer) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(header, size=1),
        Layout(body_panel),
        Layout(footer, size=1),
    )
    return layout


def run_quota_poll(
    store: TelemetryStore, poller: AgyQuotaPoller | None, t3_dir: Path, *,
    sleep: Callable[[float], None] = time.sleep,
    max_rounds: int | None = None,
    out: Callable[[str], None] = print,
) -> int:
    """Ingest file history and poll the live accounts once per round."""
    live_inserted = 0

    def on_result(instance: str, obs: Observation) -> None:
        nonlocal live_inserted
        live_inserted += record_observation(store, instance, obs)

    if poller is None:
        poller = default_poller(t3_dir, on_result=on_result)
        previous_callback = None
    else:
        previous_callback = poller.on_result
        poller.on_result = on_result
    try:
        codex_dirs = default_roots(t3_dir).codex_dirs
        rounds = 0
        reported: dict[str, str | None] = {}
        while max_rounds is None or rounds < max_rounds:
            live_inserted = 0
            try:
                historical_inserted = ingest_quota_files(store, t3_dir, codex_dirs)
            except (OSError, sqlite3.Error) as exc:
                # File history can be read again next round; live Antigravity readings can't,
                # so a locked store or unreadable directory must not stop the poll loop.
                historical_inserted = 0
                out(f"{datetime.now():%H:%M:%S} history ingest failed: {exc}")
            poller.poll_once()
            try:
                mark_quota_poll(store)
            except sqlite3.Error:
                pass  # Other readers then poll for themselves, which is only wasteful.
            out(f"{datetime.now():%H:%M:%S} recorded {historical_inserted + live_inserted} readings")
            # A failing account keeps its last reading on screen, so say when one starts or stops failing.
            for instance in poller.instances() if hasattr(poller, "instances") else ():
                result = poller.result(instance)
                error = result.error if result is not None else None
                if reported.get(instance) != error:
                    if error is not None or instance in reported:
                        out(f"{datetime.now():%H:%M:%S} {instance}: {error or 'ok'}")
                    reported[instance] = error
            if rounds % PRUNE_EVERY_ROUNDS == 0:
                try:
                    prune_sync_changes(store)
                except sqlite3.Error as exc:
                    out(f"{datetime.now():%H:%M:%S} change-log prune failed: {exc}")
            rounds += 1
            if max_rounds is None or rounds < max_rounds:
                sleep(QUOTA_POLL_SECONDS)
        return 0
    finally:
        poller.on_result = previous_callback


def run_headless(
    store: TelemetryStore, collector: Collector, poller: AgyQuotaPoller | None, t3_dir: Path, *,
    out: Callable[[str], None] = print,
    stop: threading.Event | None = None,
    sync_seconds: float = ACTIVE_SYNC_SECONDS,
    idle_sync_seconds: float = IDLE_SYNC_SECONDS,
    max_quota_rounds: int | None = None,
    _clock: Callable[[], float] = time.monotonic,
) -> int:
    """Sync session files and, unless offline, run the quota poll alongside.

    Syncs every ``sync_seconds`` while sessions are writing (new data within
    ``HEADLESS_ACTIVE_SECONDS``), else every ``idle_sync_seconds``: an idle sync still
    stats every session file, which is wasted work around the clock.
    """
    stop = stop or threading.Event()

    def sync_loop() -> None:
        reported: str | None = None
        last_data: float | None = None
        t3_db_path = paths.t3_state_db(t3_dir)
        last_t3_stamp: tuple[int, int, int, int] | None = None
        cached_t3_snapshot: T3StateSnapshot | None = None
        while not stop.is_set():
            try:
                t3_stamp = sqlite_file_stamp(t3_db_path)
                if (cached_t3_snapshot is not None and t3_stamp is not None
                        and t3_stamp == last_t3_stamp and read_t3_state is _DEFAULT_READ_T3_STATE):
                    snapshot = cached_t3_snapshot
                else:
                    snapshot = _read_t3_or_empty(t3_dir)
                    cached_t3_snapshot = snapshot
                    last_t3_stamp = t3_stamp
                stats = collector.sync(snapshot)
                if getattr(stats, "files_read", 0) or getattr(stats, "steps_written", 0):
                    last_data = _clock()
                mark_tracker(store)
                error = None
            except Exception as exc:  # A bad file or locked store must not end tracking.
                error = f"{type(exc).__name__}: {exc}"
            if error != reported:
                out(f"{datetime.now():%H:%M:%S} session sync {'failed: ' + error if error else 'ok'}")
                reported = error
            active = last_data is not None and _clock() - last_data < HEADLESS_ACTIVE_SECONDS
            stop.wait(sync_seconds if active else idle_sync_seconds)

    syncer = threading.Thread(target=sync_loop, name="telemetry-sync", daemon=True)
    syncer.start()
    try:
        if poller is None:
            while not stop.wait(3600):
                pass
            return 0
        return run_quota_poll(store, poller, t3_dir, out=out, max_rounds=max_quota_rounds,
                              sleep=lambda seconds: stop.wait(seconds))
    finally:
        stop.set()
        syncer.join()


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.print_launchd:
        plist_xml = render_launchd_plist(
            args.print_launchd,
            binary=_resolved_binary(),
            target=paths.push_target(args.push),
            remote_cmd=args.remote_cmd or (os.environ.get("T3_TELEMETRY_REMOTE_CMD") or None),
            host=args.host or (os.environ.get("T3_TELEMETRY_HOST") or None),
        )
        print(plist_xml, end="")
        return 0

    if args.ingest:
        raw = sys.stdin.buffer.read()
        try:
            payload = decode_bundle(raw)
        except ValueError as exc:
            print(f"t3-top: invalid ingest bundle: {exc}", file=sys.stderr)
            return 2
        store = TelemetryStore(paths.store_path(args.store))
        try:
            stats = ingest_bundle(store, payload)
        except (
            ValueError, KeyError, TypeError, OverflowError, sqlite3.IntegrityError, sqlite3.ProgrammingError
        ) as exc:
            print(f"t3-top: invalid ingest bundle: {exc}", file=sys.stderr)
            return 2
        finally:
            store.close()
        print(json.dumps(stats.to_dict()))
        return 0

    t3_dir = paths.t3_dir(args.t3_dir)
    if args.headless:
        store = TelemetryStore(paths.store_path(args.store))
        collector = Collector(store, default_roots(t3_dir), host=paths.local_host(args.host))
        poller = None if offline_mode(args.offline) else default_poller(t3_dir)
        out = lambda line: print(line, flush=True)  # noqa: E731
        out(f"{datetime.now():%H:%M:%S} tracking {paths.store_path(args.store)}"
            + (" (offline: no quota polls)" if poller is None else ""))
        try:
            return run_headless(store, collector, poller, t3_dir, out=out)
        except KeyboardInterrupt:
            return 0
        finally:
            store.close()

    if args.quota_poll:
        if offline_mode(args.offline):
            print("t3-top: --quota-poll needs network access (drop --offline)", file=sys.stderr)
            return 2
        store = TelemetryStore(paths.store_path(args.store))
        try:
            return run_quota_poll(store, None, t3_dir, out=lambda line: print(line, flush=True))
        except KeyboardInterrupt:
            return 0
        finally:
            store.close()

    console = Console()
    problem = t3_state_problem(t3_dir)
    if problem and not args.json:
        print(f"t3-top: {problem}", file=sys.stderr)

    if args.limits:
        now = datetime.now().astimezone()
        offline = offline_mode(args.offline)
        store = None if offline or args.no_store else TelemetryStore(paths.store_path(args.store))
        try:
            poller = None
            if store is not None:
                poller = default_poller(t3_dir, on_result=lambda instance, obs: record_observation(store, instance, obs))
            elif not offline:
                poller = default_poller(t3_dir)
            # The hub's --quota-poll keeps the store at most a minute behind; don't run every CLI again.
            if poller is not None and not quota_poll_running(store):
                poller.poll_once()
            rows = LimitsReader(t3_dir, agy=poller, store=store).read(now)
            if args.json:
                print(json.dumps([r.to_dict(now) for r in rows], indent=2))
            else:
                for line in limit_lines(rows, now, console.width):
                    console.print(line)
            return 0
        finally:
            if store is not None:
                store.close()

    if args.quota:
        configure_rate_catalog(t3_dir)
        store, _ = _synced_store(args, t3_dir)
        try:
            if not offline_mode(args.offline) and not quota_poll_running(store):
                poller = default_poller(t3_dir, on_result=lambda instance, obs: record_observation(store, instance, obs))
                poller.poll_once()
            report = build_quota_report(store, t3_dir, datetime.now(timezone.utc))
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
            else:
                for renderable in render_quota_report(report, console.width):
                    console.print(renderable)
            return 0
        finally:
            store.close()

    if args.reasoning:
        if args.days is not None and args.days <= 0:
            print("t3-top: --days must be a positive integer", file=sys.stderr)
            return 2
        configure_rate_catalog(t3_dir)
        store, _ = _synced_store(args, t3_dir)
        try:
            report = build_reasoning_report(
                store, datetime.now(timezone.utc), days=args.days,
                baseline=args.baseline, provider=args.provider,
            )
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
            else:
                for renderable in render_reasoning_report(report, console.width, unit=args.unit):
                    console.print(renderable)
            return 0
        finally:
            store.close()

    if args.cache_ttl:
        if args.days is not None and args.days <= 0:
            print("t3-top: --days must be a positive integer", file=sys.stderr)
            return 2
        configure_rate_catalog(t3_dir)
        store, _ = _synced_store(args, t3_dir)
        try:
            profiles, by_model = collect_ttl_profiles_from_store(
                store, now=datetime.now(timezone.utc), days=args.days,
            )
            if args.json:
                print(json.dumps(ttl_profiles_to_dict(profiles, by_model), indent=2))
            else:
                for renderable in render_ttl_report(profiles, console.width, by_model=by_model):
                    console.print(renderable)
            return 0
        finally:
            store.close()

    if args.push is not None or args.push_full:
        target = paths.push_target(args.push)
        if not target:
            print("t3-top: --push-full requires a target (--push TARGET or T3_TELEMETRY_PUSH_TARGET)", file=sys.stderr)
            return 2
        source_host = paths.local_host(args.host)
        remote_cmd = paths.remote_ingest_cmd(args.remote_cmd)
        if args.sync:
            args.no_store = False
        store, _ = _synced_store(args, t3_dir)
        try:
            try:
                result = push_to_remote(
                    store,
                    target,
                    source_host=source_host,
                    remote_cmd=remote_cmd,
                    full=args.push_full,
                )
            except (RuntimeError, OSError) as exc:
                print(f"t3-top: {exc}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps({
                    "target": result.target,
                    "source_host": result.source_host,
                    "skipped": result.skipped,
                    "stats": result.stats.to_dict() if result.stats is not None else None,
                }, indent=2))
            elif result.skipped:
                print(f"push target={result.target} host={result.source_host} skipped=true")
            else:
                s = result.stats
                assert s is not None
                print(
                    f"push target={result.target} host={result.source_host} "
                    f"sessions={s.sessions} steps={s.steps} turns={s.turns} items={s.items} "
                    f"threads={s.threads} bindings={s.bindings} quota={s.quota_readings}"
                )
            return 0
        finally:
            store.close()

    if args.sessions or args.sync or args.list or args.json or args.once:
        store, snapshot = _synced_store(args, t3_dir)
        try:
            if args.sessions:
                rows = session_rows(store)
                for row in rows:
                    row["status"] = (snapshot_thread_status(snapshot, row["thread_id"])
                                     if row["thread_id"] in snapshot.threads else None)
                if args.json:
                    print(json.dumps(rows, indent=2))
                else:
                    console.print(build_sessions_table(rows))
                return 0
            if args.sync:
                return 0
            configure_rate_catalog(t3_dir)
            if args.list:
                nodes = list_root_nodes(snapshot, store, limit=50)
                if args.json:
                    print(json.dumps([n.to_dict() for n in nodes], indent=2))
                else:
                    console.print(build_threads_list_table(nodes))
                return 0
            node = resolve_thread_node(snapshot, store, args.thread_query)
            if node is None:
                if args.json:
                    print(json.dumps({"error": f"No thread found matching '{args.thread_query}'"}, indent=2), file=sys.stderr)
                else:
                    query_desc = f"'{args.thread_query}'" if args.thread_query else "any active thread"
                    print(f"Error: No thread found matching {query_desc} in {t3_dir}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(node.to_dict(), indent=2))
            else:
                console.print(build_dashboard_renderable(node, max_steps=args.max_steps))
            return 0
        finally:
            store.close()

    # Mode 4: Live TUI mode
    try:
        return run_live_loop(args, console=console)
    except KeyboardInterrupt:
        return 0


def _entrypoint() -> None:
    sys.exit(main())


if __name__ == "__main__":
    _entrypoint()
