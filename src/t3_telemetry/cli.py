"""CLI entrypoint for T3 Telemetry (t3-top)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Callable

from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from t3_telemetry.activity import build_activity_entries, launch_targets
from t3_telemetry.aggregator import (
    resolve_thread_id_in_snapshot,
    snapshot_thread_status,
)
from datetime import datetime, timezone, timedelta
from t3_telemetry.usage import filter_period_stats, period_spark, PROVIDER_ORDER, UsageCache, UsageReport, PERIOD_LABELS, PERIODS, node_cost, read_store_usage_report, stats_for_node
from t3_telemetry.collector import Collector, default_roots
from t3_telemetry.agy_quota import AgyQuotaPoller, default_poller, offline_mode
from t3_telemetry.limits import LimitRow, LimitsReader
from t3_telemetry.store import TelemetryStore, session_rows
from t3_telemetry.db_t3 import T3StateSnapshot, read_t3_state
from t3_telemetry.thread_view import SESSION_PREFIX, build_session_node, build_thread_node, resolve_thread_node, list_root_nodes

from t3_telemetry.context_history import ContextHistoryStore, make_agent_key
from t3_telemetry.models import AppThreadRecord, ContextSample, ThreadTelemetryNode
from t3_telemetry.providers import provider_key, family_label
from t3_telemetry import paths
from t3_telemetry.prices import PRICES_CHECKED
from t3_telemetry.tui import (
    HOME_PROVIDERS, home_roots,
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
    limit_lines,
    boxed, hstack, usage_card_lines, usage_row_line,
    limits_strip,
    PROVIDER_GLYPHS,
    PROVIDER_STYLES,
    format_tokens,
    magnitude_text, model_pill, inspector_lines,
    get_status_style,
)


LIMITS_REFRESH_SECONDS = 15.0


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
    parser.add_argument("--offline", action="store_true", help="Make no network requests: no live 5h or weekly limits from agy, claude or codex. Env: T3_TELEMETRY_OFFLINE=1.")
    return parser


def t3_state_problem(t3_dir: Path) -> str | None:
    """Explain why T3's state can't be read, or None when it looks usable."""
    db_path = paths.t3_state_db(t3_dir)
    if db_path.is_file():
        return None
    return (f"T3 state not found at {db_path}. Chat titles and thread views need T3 Code; "
            "usage from native session files still works. Point at T3 with --t3-dir or "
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
            collector = Collector(store, default_roots(t3_dir))
            if args.sync or store.get_meta("last_sync_at") is None:
                stats = _sync_with_progress(collector, snapshot)
            else:
                stats = collector.sync(snapshot)
            if args.sync:
                print(f"files_seen={stats.files_seen} files_read={stats.files_read} steps_written={stats.steps_written} errors={stats.errors}")
        return store, snapshot
    except BaseException:
        store.close()
        raise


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
) -> int:
    """Run live watch TUI loop with graceful refresh and error handling."""
    console = console or Console()

    if not math.isfinite(args.interval) or args.interval <= 0:
        raise argparse.ArgumentTypeError("--interval must be a finite positive number")

    # Noninteractive fallback
    if _adapter is None and _max_iterations is None:
        if not console.is_terminal or not sys.stdin.isatty():
            store, snapshot = _synced_store(args, paths.t3_dir(args.t3_dir))
            try:
                node = resolve_thread_node(snapshot, store, args.thread_query)
                if node is not None:
                    console.print(build_dashboard_renderable(node, max_steps=args.max_steps))
                return 0
            finally:
                store.close()

    t3_dir = paths.t3_dir(args.t3_dir)
    if _adapter is None:
        # termios/tty are POSIX-only; importing here keeps --once/--json usable elsewhere.
        from t3_telemetry.terminal import PosixTerminalAdapter
        adapter = PosixTerminalAdapter()
    else:
        adapter = _adapter
    history_store = _history_store if _history_store is not None else ContextHistoryStore()
    browser = TelemetryBrowser(adapter, history_store=history_store)
    if t3_state_problem(t3_dir):
        browser.navigation.notice = f"No T3 state at {paths.t3_state_db(t3_dir)}; usage only (see --t3-dir)"
    live_factory = _live_cls or Live

    store = TelemetryStore(paths.store_path(args.store))
    collector = None if args.no_store else (_collector or Collector(store, default_roots(t3_dir)))
    if _adapter is None and collector is not None and store.get_meta("last_sync_at") is None:
        # First run: backfill before the full-screen view opens, with visible progress,
        # so the Usage section doesn't start from partial totals.
        _sync_with_progress(collector, _read_t3_or_empty(t3_dir))
    usage_cache = _usage_cache if _usage_cache is not None else UsageCache(
        background=True, reader=lambda d, s: read_store_usage_report(store, s)
    )
    sync_worker = None
    last_sync = None
    poller = _agy_poller
    # Test-driven loops (_adapter or _max_iterations) never start the real CLIs.
    if poller is None and _adapter is None and _max_iterations is None and not offline_mode(args.offline):
        poller = default_poller(t3_dir)
    limits_reader = LimitsReader(t3_dir, agy=poller)
    limits_version = -1
    limits: list[LimitRow] | None = None
    last_limits_read: float | None = None

    def start_sync(snapshot, now):
        nonlocal sync_worker, last_sync
        if collector is None or (sync_worker is not None and sync_worker.is_alive()):
            return
        if last_sync is not None and now - last_sync < 5:
            return
        last_sync = now
        def run():
            try:
                collector.sync(snapshot)
            except Exception:
                pass  # Keep worker failures from corrupting the terminal display.
        sync_worker = threading.Thread(target=run, name="telemetry-sync", daemon=True)
        sync_worker.start()
    usage = None
    last_period = None
    cached_snapshot = None
    cached_roots: list[AppThreadRecord] = []
    tree_node_cache: dict[str, ThreadTelemetryNode] = {}
    cached_node: ThreadTelemetryNode | None = None
    cached_frame = None

    query_resolved = False
    polls = 0
    deadline = _clock()
    last_size = adapter.size()
    last_signature = None

    def build_node(tid: str, snapshot: T3StateSnapshot) -> ThreadTelemetryNode | None:
        """A T3 thread's tree, or a chat run outside T3 (``session:<key>``)."""
        if tid.startswith(SESSION_PREFIX):
            return build_session_node(tid, store)
        if tid in snapshot.threads:
            return build_thread_node(tid, snapshot, store)
        return None

    def index_telemetry_tree(n: ThreadTelemetryNode) -> None:
        tree_node_cache[n.thread_id] = n
        if n.native_id:
            tree_node_cache[n.native_id] = n
        for c in n.subagents:
            index_telemetry_tree(c)

    def compute_signature(roots, node, nav, size):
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
            )
            for r in roots
        )
        # Serialized values include mutable usage, tool labels, child status,
        # and context provenance. Counts alone miss in-flight updates.
        node_sig = node.to_dict() if node else None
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
            nav.home_focus, nav.selected_period, nav.period, nav.selected_top_id, nav.top_scroll,
            nav.chats_tab, nav.home_provider,
            nav.measure, nav.graph_split, nav.models_expanded,
        )
        return (
            roots_sig,
            usage.generated_at if usage else None,
            nav_sig,
            node_sig,
            size,
            # Limits change with new readings; the countdown changes every minute.
            (tuple(limits), int(time.time() // 60)) if limits is not None else None,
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
                if now >= deadline:
                    polls += 1
                    try:
                        snapshot = read_t3_state(t3_dir)
                        if polls == 1 and collector is not None and store.get_meta("last_sync_at") is None:
                            collector.sync(snapshot)
                            last_sync = now
                        start_sync(snapshot, now)
                        if _usage_cache is None and not args.no_store and usage_cache.report is None:
                            # UsageCache normally reads its first report synchronously.
                            if (usage_cache.built_at is None or
                                    usage_cache.clock() - usage_cache.built_at >= usage_cache.max_age):
                                usage_cache._start_worker(t3_dir, snapshot)
                        else:
                            usage = usage_cache.get(t3_dir, snapshot, force=polls == 1 or browser.navigation.period != last_period)
                        last_period = browser.navigation.period
                        if usage and browser.navigation.period:
                            browser.navigation.sync_top([t.thread_id for t in usage.periods[browser.navigation.period].top(browser.navigation.measure)])
                        cached_snapshot = snapshot
                        if (last_limits_read is None or now - last_limits_read >= LIMITS_REFRESH_SECONDS
                                or (poller is not None and poller.version != limits_version)):
                            limits_version = poller.version if poller is not None else -1
                            limits = limits_reader.read()
                            last_limits_read = now
                        tree_node_cache.clear()

                        roots = [
                            t for t in snapshot.threads.values()
                            if t.parent_thread_id is None and t.deleted_at is None
                        ]
                        roots.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
                        cached_roots = roots

                        browser.navigation.reconcile_roots(roots)

                        if args.thread_query and not query_resolved:
                            chosen_id = resolve_thread_id_in_snapshot(snapshot, args.thread_query)
                            if chosen_id:
                                browser.navigation.selected_id = chosen_id
                                browser.navigation.detail_id = chosen_id
                            query_resolved = True

                        def get_or_build_node(tid: str | None) -> ThreadTelemetryNode | None:
                            if not tid:
                                return None
                            if tid in tree_node_cache:
                                return tree_node_cache[tid]
                            n = build_node(tid, snapshot)
                            if n is not None:
                                index_telemetry_tree(n)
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
                        sig = compute_signature(roots, node, browser.navigation, last_size)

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
                                usage=usage, now=datetime.now().astimezone(), syncing=store.get_meta("last_sync_at") is None, limits=limits,
                            )
                            cached_frame = frame
                            live.update(frame, refresh=True)
                            # The frame may settle list offsets; record the settled state.
                            last_signature = compute_signature(roots, node, browser.navigation, last_size)
                    except (sqlite3.Error, OSError) as e:
                        frame = Panel(f"[yellow]Database unavailable: {e}[/]", title="T3 Telemetry")
                        if str(e) != last_signature:
                            last_signature = str(e)
                            cached_frame = frame
                            live.update(frame, refresh=True)

                    deadline = _clock() + args.interval

                if _max_iterations is not None and polls >= _max_iterations:
                    break

                try:
                    time_to_deadline = max(0.0, deadline - _clock())
                    wait_time = min(0.05, time_to_deadline)
                    key = adapter.read_key(wait_time)
                except KeyboardInterrupt:
                    break

                now_size = adapter.size()
                size_changed = (now_size != last_size)
                if size_changed:
                    last_size = now_size

                if key is not None:
                    if not browser.handle_key(key):
                        break

                    if usage and browser.navigation.period:
                        browser.navigation.sync_top([t.thread_id for t in usage.periods[browser.navigation.period].top(browser.navigation.measure)])
                    active_id = browser.navigation.detail_id or browser.navigation.selected_id
                    built = (build_node(active_id, cached_snapshot)
                             if active_id and active_id not in tree_node_cache and cached_snapshot else None)
                    if built is not None:
                        index_telemetry_tree(built)
                        cached_node = built
                    else:
                        cached_node = tree_node_cache.get(active_id) if active_id else None

                    if browser.navigation.stack and cached_node:
                        cur_screen = browser.navigation.current_screen
                        if cur_screen:
                            cur_screen.title = cached_node.title
                            browser.navigation.sync_children([c.thread_id for c in cached_node.subagents])
                            feed = build_activity_entries(cached_node, args.max_steps)
                            browser.navigation.sync_activities([e.entry_id for e in feed], launch_targets(feed))

                    if cached_node is not None:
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
                        usage=usage, now=datetime.now().astimezone(), syncing=store.get_meta("last_sync_at") is None, limits=limits,
                    )
                    cached_frame = frame
                    live.update(frame, refresh=True)
                    last_signature = compute_signature(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        last_size,
                    )
                elif size_changed:
                    height, width = last_size
                    frame = _browser_frame(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        height,
                        width,
                        args.max_steps,
                        cached_snapshot,
                        usage=usage, now=datetime.now().astimezone(), syncing=store.get_meta("last_sync_at") is None, limits=limits,
                    )
                    cached_frame = frame
                    live.update(frame, refresh=True)
                    last_signature = compute_signature(
                        cached_roots,
                        cached_node,
                        browser.navigation,
                        last_size,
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
                store.close()
    return 0


def _usage_label(row, measure: str) -> str:
    """A thread's total in the active measure; spend with no list price reads 'unpriced', not $0."""
    if measure == "usd" and row.cost.total <= 0 and row.cost.unpriced_tokens:
        return "unpriced"
    return format_measure(row.value(measure), measure)


def _fit(text: Text, width: int) -> Text:
    text.no_wrap = True
    text.truncate(max(1, width), overflow="ellipsis")
    return text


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
            models = "M fewer models" if nav.models_expanded else "M models"
            keys = f"Tab activity  {money}  {models}  Esc back  q quit"
        elif screen.focus == "subagents":
            keys = f"Tab overview  W/S move  E/Enter open subagent  {money}  Esc back  q quit"
        else:
            next_tab = "subagents" if node.subagents else "overview"
            keys = f"Tab {next_tab}  W/S move  E/Enter details  {money}  Esc back  q quit"
    elif nav.period and not nav.stack:
        models = "M fewer models" if nav.models_expanded else "M models"
        keys = f"W/S move  E/Enter open thread  {money}  {models}  G split  Esc home  q quit"
    else:
        if nav.home_focus == "usage":
            keys = f"1-4 provider  Tab chats  A/D period  E/Enter open  {money}  q quit"
        elif nav.chats_tab == "external":
            keys = f"1-4 provider  Tab usage  M T3 chats  {money}  q quit"
        else:
            inspector = "  I inspector" if width - 4 >= INSPECTOR_MIN_WIDTH else ""
            keys = f"1-4 provider  Tab usage  W/S move  E/Enter open  M other chats{inspector}  {money}  q quit"
    foot = Text()
    if nav.notice:
        foot.append(nav.notice, style="bold yellow")
        foot.append("  ·  ")

    items = keys.split("  ")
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
        note = f"  · est. at list prices checked {PRICES_CHECKED}"
        if foot.cell_len + len(note) <= width:
            foot.append(note, style="dim")
    return _fit(foot, width)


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


def _identity_line(node: ThreadTelemetryNode, width: int, measure: str = "tokens") -> Text:
    """Selected agent: title in status color, then textual status, total spend, driver and model."""
    style = get_status_style(node.status)
    tail = Text()
    tail.append("  ")
    tail.append(node.status.upper(), style=style or "bold")
    ident = node.native_id if node.thread_id.startswith(SESSION_PREFIX) and node.native_id else node.thread_id
    title = Text(f"{node.title} ({ident[:8]})", style=style or "bold")
    total = _agent_total(node, measure)
    unit = (" est." if total.startswith("$") else "") if measure == "usd" else " tokens"
    total_text = f"  ·  Total {total}{unit}"
    meta = [node.driver, node.model or "unknown"] if width >= 76 + len(total_text) else [node.model or "unknown"]
    if getattr(node, "thinking_level", None) and width >= 76:
        meta.append(f"reasoning: {node.thinking_level}")
    meta_text = "".join(f"  ·  {m}" for m in meta)
    # The total is shown only when the title still fits whole (or keeps 24 cells).
    show_total = width - tail.cell_len - len(meta_text) - len(total_text) >= min(title.cell_len, 24)
    if show_total:
        tail.append("  ·  ", style="dim")
        tail.append("Total ", style="dim")
        tail.append(total, style="bold")
        tail.append(unit, style="dim")
    for m in meta:
        tail.append("  ·  ", style="dim")
        if m.startswith("reasoning: "):
            tail.append("reasoning: ", style="dim")
            tail.append(m.removeprefix("reasoning: "), style="bold cyan")
        elif m == node.driver:
            tail.append(m, style="dim")
        else:
            tail.append(m, style="bold")
    _fit(title, max(12, width - tail.cell_len))
    title.append_text(tail)
    return _fit(title, width)


def _child_table(node: ThreadTelemetryNode, screen: ScreenState, window: list, show_header: bool, focused: bool, width: int, range_label: str, measure: str = "tokens") -> Table:
    # The section rule above carries the name, range and focus; the header names columns only.
    table = Table(box=None, expand=True, padding=(0, 1), show_header=show_header, pad_edge=False, show_edge=False, header_style="dim")
    table.add_column("", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Model", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Steps", justify="right", no_wrap=True)
    table.add_column("Cost" if measure == "usd" else "Tokens", justify="right", no_wrap=True)
    table.add_column("Time", justify="right", no_wrap=True)
    for child in window:
        is_sel = child.thread_id == screen.selected_child_id
        highlighted = is_sel and focused
        # On the highlight background the row style supplies bright text.
        title = Text()
        title.append("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
        title.append(child.title, style="" if highlighted else (get_status_style(child.status) or "bold"))
        m = child.rollup_metrics
        table.add_row(
            title,
            child.model or "unknown",
            str(m.step_count),
            magnitude_text(_agent_total(child, measure)),
            format_duration(m.duration_seconds),
            style=SELECTED_ROW_STYLE if highlighted else "",
        )
    return table


def _tab_strip(screen: ScreenState, activity_count: int, width: int, subagent_count: int = 0) -> Text:
    """Tab strip for an agent screen: Overview, Activity (N), and optionally Subagents (N)."""
    strip = Text()
    if subagent_count <= 0:
        if screen.focus == "activity":
            strip.append(" Overview", style="dim")
            strip.append("  ")
            strip.append(f"▌ Activity ({activity_count}) ", style="bold cyan")
        else:
            strip.append("▌ Overview", style="bold cyan")
            strip.append("   ")
            strip.append(f"Activity ({activity_count}) ", style="dim")
        return _fit(strip, width)

    if screen.focus == "activity":
        strip.append(" Overview", style="dim")
        strip.append("  ")
        strip.append(f"▌ Activity ({activity_count}) ", style="bold cyan")
        strip.append("  ")
        strip.append(f"Subagents ({subagent_count}) ", style="dim")
    elif screen.focus == "subagents":
        strip.append(" Overview", style="dim")
        strip.append("   ")
        strip.append(f"Activity ({activity_count})", style="dim")
        strip.append("  ")
        strip.append(f"▌ Subagents ({subagent_count}) ", style="bold cyan")
    else:
        strip.append("▌ Overview", style="bold cyan")
        strip.append("   ")
        strip.append(f"Activity ({activity_count})", style="dim")
        strip.append("   ")
        strip.append(f"Subagents ({subagent_count}) ", style="dim")
    return _fit(strip, width)


def _activity_tab_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    entries: list,
    inner_height: int,
    inner_width: int,
) -> list:
    """Full-height activity tab for an agent screen."""
    identity = _identity_line(node, inner_width, nav.measure)
    tab_strip = _tab_strip(screen, len(entries), inner_width, subagent_count=len(node.subagents))
    lines = max(0, inner_height - 3)

    entry_ids = [e.entry_id for e in entries]
    act_total = len(entries)
    act_sel = entry_ids.index(screen.selected_activity_id) if screen.selected_activity_id in entry_ids else max(0, act_total - 1)

    if not entries:
        note = "0 of 0"
        table = build_activity_table(
            [],
            interactive=True,
            focused=True,
            range_label=note,
            measure=nav.measure,
            detailed=True,
            width=inner_width,
        )
        return [
            identity,
            tab_strip,
            section_rule("Activity", inner_width, note=note, focused=True),
            Viewport(table, height=lines, width=inner_width),
        ]

    header_lines, rows = table_geometry(lines)
    start = window_start(act_total, act_sel, screen.activity_offset, rows)
    screen.activity_offset = start
    window = entries[start : start + rows]
    note = activity_range_label(start, len(window), act_total)
    table = build_activity_table(
        window,
        selected_id=entry_ids[act_sel],
        focused=True,
        interactive=True,
        show_header=header_lines > 0,
        range_label=note,
        measure=nav.measure,
        model=node.model,
        syncing=node.store_state == "syncing",
        detailed=True,
        width=inner_width,
    )
    return [
        identity,
        tab_strip,
        section_rule("Activity", inner_width, note=note, focused=True),
        Viewport(table, height=lines, width=inner_width),
    ]


def _subagents_tab_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    inner_height: int,
    inner_width: int,
    entries: list | None = None,
) -> list:
    """Full-height subagents tab for an agent screen."""
    identity = _identity_line(node, inner_width, nav.measure)
    children = list(node.subagents)
    act_count = len(entries) if entries is not None else len(build_activity_entries(node, 20))
    tab_strip = _tab_strip(screen, act_count, inner_width, subagent_count=len(children))
    lines = max(0, inner_height - 3)

    child_ids = [c.thread_id for c in children]
    sub_total = len(children)
    child_sel = child_ids.index(screen.selected_child_id) if screen.selected_child_id in child_ids else 0

    if not children:
        note = "0 of 0"
        table = build_subagents_table(
            [],
            selected_id=None,
            focused=True,
            width=inner_width,
            measure=nav.measure,
            show_header=True,
        )
        return [
            identity,
            tab_strip,
            section_rule("Subagents", inner_width, note=note, focused=True),
            Viewport(table, height=lines, width=inner_width),
        ]

    header_lines, rows = table_geometry(lines)
    start = window_start(sub_total, child_sel, screen.child_scroll, rows)
    screen.child_scroll = start
    window = children[start : start + rows]
    note = activity_range_label(start, len(window), sub_total)
    table = build_subagents_table(
        window,
        selected_id=screen.selected_child_id,
        focused=True,
        width=inner_width,
        measure=nav.measure,
        show_header=header_lines > 0,
    )
    return [
        identity,
        tab_strip,
        section_rule("Subagents", inner_width, note=note, focused=True),
        Viewport(table, height=lines, width=inner_width),
    ]


def _overview_budget(inner_height: int, stats, legend_lines: int, graph_min: int,
                     graph_full: int, graph_natural: int, children: int = 0,
                     has_samples: bool = False, syncing: bool = False, expanded: bool = False,
                     graph_max: int | None = None) -> dict:
    """Allocate overview lines in display priority order."""
    providers = sum(1 for tokens in stats.provider_tokens.values() if tokens.total > 0)
    pm_rows = 0 if syncing else provider_model_row_count(stats, max_rows=max(1, providers))
    # Syncing replaces the table with a single status line.
    # identity + strip, scope grid (header + 2 rows), 3 section rules (Usage, Context, Providers & models), kind bar
    fixed = 2 + 3 + 3 + (0 if syncing else 1)
    fixed += 1 if syncing else 1 + pm_rows
    sub_rows = 0
    graph = graph_min
    spare = inner_height - fixed - graph
    if spare < 0:
        graph = max(1, graph + spare)
        spare = max(0, inner_height - fixed - graph)
    headline = False
    legend = False
    if not syncing and spare >= 1:
        headline = True
        spare -= 1
    if not syncing and spare >= legend_lines:
        legend = True
        spare -= legend_lines
    if not syncing:
        full_rows = provider_model_row_count(stats, max_rows=10**6, expanded=expanded)
        # A model group may need multiple rows before any additional rows appear.
        for limit in range(pm_rows + 1, full_rows + 1):
            count = provider_model_row_count(stats, max_rows=limit, expanded=expanded)
            if count - pm_rows <= spare:
                spare -= count - pm_rows
                pm_rows = count
    limit = graph_max if graph_max is not None else graph_natural
    def grow_graph(amount):
        nonlocal graph, spare
        allowed = max(0, limit - graph)
        added = min(max(0, amount), spare, allowed)
        graph += added
        spare -= added
    grow_graph(graph_full - graph)
    grow_graph(graph_natural - graph)
    if has_samples:
        grow_graph(limit - graph)
    return dict(graph=graph, pm_rows=pm_rows, sub_rows=0,
                headline=headline, legend=legend, spare=spare)


def _overview_body(
    node: ThreadTelemetryNode,
    nav: NavigationState,
    screen: ScreenState,
    entries: list,
    inner_height: int,
    inner_width: int,
    width: int,
) -> list:
    identity = _identity_line(node, inner_width, nav.measure)
    scope_lines = [_fit(line, inner_width) for line in build_scopes_summary(node, width=inner_width, measure=nav.measure)]
    children = list(node.subagents)
    stats = stats_for_node(node)
    syncing = node.store_state == "syncing"
    plot_rows = 3 if inner_height <= 20 else (5 if inner_height <= 26 else (7 if inner_height <= 32 else (9 if inner_height <= 44 else 11)))
    graph_min = context_graph_min_height(node, inner_width, 3)
    graph_full = max(graph_min, len(context_graph_lines(node, inner_width, 3)))
    graph_natural = max(graph_full, len(context_graph_lines(node, inner_width, plot_rows)))
    legend_count = len(breakdown_lines(stats, nav.measure, inner_width, scope="this chat's", headline_on=False, legend="compact")) - 1
    alloc = _overview_budget(inner_height, stats, legend_count, graph_min, graph_full,
                             graph_natural, len(children), bool(node.context_samples), syncing,
                             expanded=nav.models_expanded, graph_max=graph_natural)
    block = [] if syncing else breakdown_lines(stats, nav.measure, inner_width, scope="this chat's",
                                                headline_on=alloc["headline"],
                                                legend="compact" if alloc["legend"] else "none")
    body: list = [identity, _tab_strip(screen, len(entries), inner_width, subagent_count=len(children)),
                  section_rule("Usage", inner_width), *scope_lines, *block,
                  section_rule("Context", inner_width),
                  render_context_graph(node, width=inner_width, as_panel=False, height=alloc["graph"], min_plot_rows=3),
                  section_rule("Providers & models", inner_width, note="est. $" if nav.measure == "usd" else "tokens")]
    if syncing:
        body.append(Text("syncing…", style="dim"))
    else:
        table = build_provider_model_table(stats, nav.measure, inner_width, max_rows=alloc["pm_rows"], show_header=True,
                                           expanded=nav.models_expanded)
        body.append(Viewport(table, height=1 + alloc["pm_rows"], width=inner_width))
    return body


def _action_detail_body(node: ThreadTelemetryNode, screen: ScreenState, lines: list, inner_height: int, inner_width: int, unit: str = "tokens") -> list:
    """Scrollable full text of one 'What it did' item."""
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


def _activity_detail_body(node: ThreadTelemetryNode, screen: ScreenState, entry, inner_height: int, inner_width: int, unit: str = "tokens") -> list:
    """Scrollable full detail for one activity; shows everything the one-line row elides."""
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


def _chats_tabs_title(nav, t3_count, other_count):
    title = Text()
    for i, (key, label) in enumerate((("threads", f"T3 {t3_count}"), ("external", f"Other {other_count if other_count is not None else '…'}"))):
        if i:
            title.append(" ─ ", style="dim")
        active = nav.chats_tab == key
        title.append(f"{'●' if active else '○'} {label}", style="bold cyan" if active else "dim")
    return title


def _chats_body(roots, nav, height, width, snapshot, usage=None, syncing=False, now=None):
    if height <= 0:
        return []
    focused = nav.home_focus == "threads"
    external = usage.external if usage is not None else None
    split = nav.chats_tab == "threads" and nav.inspector and width >= INSPECTOR_MIN_WIDTH
    list_w = round(width * INSPECTOR_SHARE) if split else width
    visible = max(0, height - 2)
    unit = "lifetime est. $" if nav.measure == "usd" else "lifetime tokens"
    if nav.chats_tab == "external":
        note = f"{len(external) if external is not None else 0} chats · {unit}"
        rows = _external_summary_rows(usage, nav, list_w - 4)
    else:
        rows = _root_list_rows(roots, nav, visible, list_w - 4, snapshot, focused, usage, syncing)
        note = activity_range_label(nav.list_scroll, min(visible, max(0, len(roots) - nav.list_scroll)), len(roots)) + " · " + unit
    left = boxed(rows, list_w, title=_chats_tabs_title(nav, len(roots), len(external) if external is not None else None), note=note, focused=focused, height=height)[:height]
    if not split:
        return left
    iw = width - list_w - 1
    root = next((r for r in roots if getattr(r, "thread_id", None) == nav.selected_id), None)
    if root is None:
        right = boxed([Text("No chat selected", style="dim italic")], iw, title="Inspector", height=height)
    else:
        rid = getattr(root, "thread_id", None)
        pt = snapshot.get_provider_thread(rid) if snapshot else None
        right = inspector_lines(title=getattr(root, "title", None) or rid, status=pt.status if pt else getattr(root, "status", "idle"), model=getattr(root, "model", None), family=family_label(provider_key(getattr(root, "default_provider", None), getattr(root, "provider_instance_id", None))), reasoning=getattr(root, "thinking_level", None), created_at=getattr(root, "created_at", None), usage=usage.all_time.get(rid) if usage else None, measure=nav.measure, width=iw, height=height, now=now or datetime.now(timezone.utc))
    return hstack([left, right[:height]], [list_w, iw], gap=1)[:height]


def _total_label(total, measure: str) -> str:
    """A total in the active measure; spend with no list price reads 'unpriced', not $0."""
    if measure == "usd" and total.cost.total <= 0 and total.cost.unpriced_tokens:
        return "unpriced"
    return format_measure(total.value(measure), measure)


def _external_summary_rows(usage, nav: NavigationState, inner_width: int) -> list[Text]:
    """Chats run outside T3 (CLI, SDK), as one lifetime total per provider and a grand total."""
    body = []
    if usage is None:
        body.append(Text("Loading chats…", style="italic"))
        return body
    if not usage.external_by_provider:
        body.append(Text("No chats outside T3 found.", style="italic"))
        return body
    rows = [(Text(f"{PROVIDER_GLYPHS.get(family, '░')} ", style=PROVIDER_STYLES.get(family, "")), family, _total_label(total, nav.measure))
            for family, total in usage.external_by_provider.items()]
    grand = format_measure(usage.external_value(nav.measure), nav.measure)
    if nav.measure == "usd" and usage.external_value("usd") <= 0 and any(
            t.cost.unpriced_tokens for t in usage.external_by_provider.values()):
        grand = "unpriced"
    rows.append((Text("  "), "Total", grand))
    for glyph, label, value in rows:
        line = Text("  ")
        line.append_text(glyph)
        line.append(label, style="bold" if label == "Total" else "")
        line.append(" " * max(1, inner_width - line.cell_len - len(value)))
        line.append_text(magnitude_text(value))
        body.append(_fit(line, inner_width))
    return body


def _root_list_rows(roots, nav, visible_rows, inner_width, snapshot, focused, usage=None, syncing=False):
    body = []
    ids = [t.thread_id for t in roots]
    sel_idx = ids.index(nav.selected_id) if nav.selected_id in ids else 0
    start = window_start(len(roots), sel_idx, nav.list_scroll, max(1, visible_rows))
    nav.list_scroll = start
    if not roots:
        body.append(Text("No app threads found. Waiting for activity.", style="italic"))
        return body

    window = roots[start : start + visible_rows]
    totals = []
    for root in window:
        row = usage.all_time.get(root.thread_id) if usage is not None else None
        totals.append(_usage_label(row, nav.measure) if row is not None else ("syncing…" if syncing or usage is None else "—"))
    token_w = max((len(x) for x in totals), default=0)

    models = [model_pill(getattr(root, "model", None), family_label(provider_key(getattr(root, "default_provider", None), getattr(root, "provider_instance_id", None)))) for root in window]
    model_w = min(max((m.cell_len for m in models), default=0), max(0, inner_width // 3))
    if inner_width - 2 - (2 + model_w) - (2 + token_w) < 14:
        model_w = 0
    title_w = max(1, inner_width - 2 - (2 + model_w if model_w else 0) - (2 + token_w))

    for root, model_label, total_str in zip(window, models, totals):
        # The pointer always marks the selection; only the focused section highlights it.
        is_pointed = root.thread_id == nav.selected_id
        is_selected = focused and is_pointed
        pt = snapshot.get_provider_thread(root.thread_id) if snapshot else None
        status = pt.status if pt else getattr(root, "status", "idle")

        line = Text()
        line.append("▶ " if is_pointed else "  ", style="bold cyan" if focused else "dim")
        title = _fit(Text(root.title or root.thread_id, style="" if is_selected else (get_status_style(status) or "bold")), title_w)
        line.append_text(title)
        line.append(" " * (title_w - title.cell_len))
        if model_w:
            line.append("  ")
            line.append_text(_fit(Text(model_label.plain) if is_selected else model_label, model_w))
        line.append(" " * max(0, inner_width - token_w - line.cell_len))
        line.append(" " * (token_w - len(total_str)))
        line.append_text(magnitude_text(total_str))
        if is_selected:
            line.stylize(SELECTED_ROW_STYLE)
        body.append(_fit(line, inner_width))
    return body


def _provider_tabs_title(nav: NavigationState) -> Text:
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


def _home_header(roots, usage, nav, snapshot, now: datetime, width: int, syncing: bool = False) -> Text:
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
    today_seg.append_text(magnitude_text(total_str))

    this_hour_seg = Text()
    this_hour_seg.append("this hour ", style="dim")
    if usage is not None and hasattr(usage, "hour_value"):
        hour_val = usage.hour_value(now, nav.measure, nav.home_provider)
    else:
        hour_val = 0
    this_hour_seg.append(format_measure(hour_val, nav.measure))

    running_count = 0
    visible = home_roots(roots, nav.home_provider) if roots else []
    for root in visible:
        tid = getattr(root, "thread_id", None)
        pt = snapshot.get_provider_thread(tid) if (snapshot and tid) else None
        status = pt.status if pt else getattr(root, "status", "idle")
        if (status or "").lower() == "running":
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
    candidates.append([t3_top, today_seg, this_hour_seg])
    candidates.append([t3_top, today_seg])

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


INSPECTOR_MIN_WIDTH = 110
INSPECTOR_SHARE = 0.6
CARDS_MIN_WIDTH = 72
CHATS_MIN_LINES = 8


def _home_body(roots, usage, nav, snapshot, inner_height, inner_width, now, syncing=False, limits=None):
    nav.reconcile_roots(roots)
    roots = home_roots(roots, nav.home_provider)
    if limits is not None and nav.home_provider != "all":
        limits = [row for row in limits if row.provider.lower() == nav.home_provider]
    focused = nav.home_focus == "usage"
    unit_note = "est. $" if nav.measure == "usd" else "tokens"
    periods = []
    for key in PERIODS:
        period = usage.periods[key] if usage is not None else None
        stats = filter_period_stats(period.stats, nav.home_provider) if period else None
        date_label = ""
        if period:
            start = period.window.start
            last = period.window.end - timedelta(days=1)
            date_label = f"{start:%b %d}" if key == "today" else f"{start:%b %d}–{last:%b %d}"
        periods.append((key, period, stats, date_label))
    if inner_width >= CARDS_MIN_WIDTH and inner_height >= 5 + CHATS_MIN_LINES:
        cw = (inner_width - 2) // 3
        widths = [cw, cw, inner_width - 2 - 2 * cw]
        usage_lines = hstack([
            usage_card_lines(stats, nav.measure, width, title=PERIOD_LABELS[key],
                             date_label=date_label, spark=period_spark(period, nav.measure, now, nav.home_provider) if period else [],
                             focused=focused, selected=key == nav.selected_period)
            for (key, period, stats, date_label), width in zip(periods, widths)
        ], widths, gap=1)
    else:
        use_box = inner_height >= 5 + CHATS_MIN_LINES
        row_width = inner_width - 4 if use_box else inner_width
        rows = [usage_row_line(PERIOD_LABELS[key], date_label, stats, nav.measure, row_width,
                               pointed=key == nav.selected_period, focused=focused)
                for key, _, stats, date_label in periods]
        usage_lines = (boxed(rows, inner_width, title="Usage", note=unit_note, focused=focused)
                       if use_box else [section_rule("Usage", inner_width, note=unit_note, focused=focused), *rows])
    top = []
    if limits is not None:
        rows = limit_lines(limits, now, inner_width - 4)
        if inner_height - len(usage_lines) - (len(rows) + 2) >= CHATS_MIN_LINES + 4:
            top.extend(boxed(rows, inner_width, title="Limits", note="5h · week"))
    top.extend(usage_lines)
    chats_height = max(0, inner_height - len(top))
    chats = _chats_body(roots, nav, chats_height, inner_width, snapshot, usage, syncing, now)
    result = top + list(chats[:chats_height])
    result.extend(Text() for _ in range(max(0, inner_height - len(result))))
    return [_fit(line, inner_width) for line in result[:inner_height]]


SCOPE_PHRASE = {"today": "today's", "week": "this week's", "month": "this month's"}


def _period_body(usage, nav, inner_height, inner_width, now) -> list:
    if usage is None:
        return [Text("Loading usage…", style="italic")]
    p = usage.periods[nav.period]
    start = p.window.start
    end = p.window.end - timedelta(days=1)
    date = lambda d: f"{d:%a} {d.day} {d:%b}"
    label = (date(start) if nav.period == "today" else f"{start:%B %Y}" if nav.period == "month" else f"{date(start)} – {date(end)}")
    header = Text()
    header.append(label, style="bold")
    header.append("  ·  ", style="dim")
    header.append("Total ", style="dim")
    header.append(format_measure(p.total_value(nav.measure), nav.measure), style="bold")
    if nav.measure == "usd":
        header.append(" est.", style="dim")
    block = []
    variants = (
        dict(headline_on=True, legend="detailed", kpis_on=True),
        dict(headline_on=True, legend="compact", kpis_on=True),
        dict(headline_on=True, legend="compact", kpis_on=False),
        dict(headline_on=False, legend="compact", kpis_on=False),
        dict(headline_on=False, legend="none", kpis_on=False),
    )
    min_pm_rows = provider_model_row_count(p.stats, len(p.by_provider)) or 1
    thinking_lines = int(p.stats.thinking_tokens > 0)
    rest_min = 12 + min_pm_rows + thinking_lines
    for variant in variants:
        lines = breakdown_lines(p.stats, nav.measure, inner_width, scope=SCOPE_PHRASE[nav.period], **variant)
        if 1 + len(lines) + rest_min <= inner_height:
            block = [section_rule("Breakdown", inner_width, note="tokens" if nav.measure == "tokens" else "est. $"), *lines]
            break
    inner_height_rest = inner_height - len(block)
    plot_rows = 4 if inner_height_rest <= 24 else (6 if inner_height_rest <= 34 else 8)
    graph = usage_graph_lines(p, inner_width, plot_rows, now, split=nav.graph_split, measure=nav.measure)
    if 1 + 1 + len(graph) + 1 + 1 + thinking_lines + min_pm_rows + 4 > inner_height_rest:
        plot_rows = 3
        graph = usage_graph_lines(p, inner_width, plot_rows, now, split=nav.graph_split, measure=nav.measure)
    show_header = 1 + 1 + len(graph) + 1 + 1 + thinking_lines + min_pm_rows + 4 <= inner_height_rest
    fixed_lines = 1 + 1 + 1 + int(show_header) + thinking_lines + 1
    expanded = nav.models_expanded
    pm_rows = max(min_pm_rows, min(provider_model_row_count(p.stats, 10**6, expanded), inner_height_rest - len(graph) - fixed_lines - 3))
    pm_rows = provider_model_row_count(p.stats, pm_rows, expanded)  # rows actually drawn; a collapsed group can leave the cap unused
    table = build_provider_model_table(p.stats, nav.measure, inner_width, max_rows=pm_rows, show_header=show_header, expanded=expanded)
    thinking_line = None
    if p.stats.thinking_tokens > 0:
        entries = [f"Thinking {format_tokens(p.stats.thinking_tokens)} (included in output)"]
        for prov in PROVIDER_ORDER:
            n = p.stats.provider_thinking.get(prov, 0)
            if n > 0:
                entries.append(f"{prov} {format_tokens(n)}")
        for prov, n in p.stats.provider_thinking.items():
            if prov not in PROVIDER_ORDER and n > 0:
                entries.append(f"{prov} {format_tokens(n)}")
        thinking_line = _fit(Text(" · ".join(entries), style="dim"), inner_width)
    threads = p.top(nav.measure)
    rows = max(1, inner_height_rest - (len(graph) + fixed_lines + pm_rows))
    ids = [t.thread_id for t in threads]
    selected = ids.index(nav.selected_top_id) if nav.selected_top_id in ids else 0
    start_idx = window_start(len(threads), selected, nav.top_scroll, rows)
    nav.top_scroll = start_idx
    window = threads[start_idx:start_idx + rows]
    result = [header, *block, section_rule("Usage over time", inner_width), *graph, section_rule("Providers & models", inner_width), table]
    if thinking_line is not None:
        result.append(thinking_line)
    result.append(section_rule("Top threads", inner_width, note=activity_range_label(start_idx, len(window), len(threads)), focused=True))
    # Fixed provider and token columns so titles all end at the same place.
    provider_labels = ["+".join(t.providers) for t in window]
    token_labels = [_usage_label(t, nav.measure) for t in window]
    token_w = max((len(x) for x in token_labels), default=0)
    provider_w = min(max((len(x) for x in provider_labels), default=0), max(0, (inner_width - 2) // 3))
    title_w = max(1, inner_width - 2 - (2 + provider_w) - (2 + token_w))
    for thread, providers, tokens in zip(window, provider_labels, token_labels):
        is_selected = thread.thread_id == nav.selected_top_id
        line = Text("▶ " if is_selected else "  ", style="bold cyan")
        title = _fit(Text(thread.title, style="" if is_selected else get_status_style(thread.status)), title_w)
        line.append_text(title)
        line.append(" " * (title_w - title.cell_len))
        line.append_text(_fit(Text("  " + providers, style="" if is_selected else "dim"), 2 + provider_w) if provider_w else Text())
        line.append(" " * max(0, inner_width - token_w - line.cell_len))
        line.append(" " * (token_w - len(tokens)))
        line.append_text(magnitude_text(tokens))
        if is_selected:
            line.stylize(SELECTED_ROW_STYLE)
        result.append(_fit(line, inner_width))
    if not threads:
        result.append(Text("No usage recorded", style="italic"))
    return result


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
) -> Layout:
    """Construct Rich Layout bounded strictly to (height, width).

    One limits strip, a bordered body, and one footer line.
    """
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()

    if nav.detail_id and node:
        screen = nav.current_screen or ScreenState(node_id=node.thread_id)
        entries = build_activity_entries(node, max_steps)
        if nav.current_screen is screen:
            nav.sync_activities([e.entry_id for e in entries], launch_targets(entries))
        detail_entry = next((e for e in entries if e.entry_id == screen.detail_activity_id), None) if screen.detail_activity_id else None
        action_lines = None
        if detail_entry is not None and screen.action_open:
            action_lines = build_action_detail_lines(detail_entry.detail, screen.detail_item, inner_width)
            if action_lines is None:
                screen.close_action()
                nav.notice = "Action is no longer available"
        if action_lines is not None:
            body = _action_detail_body(node, screen, action_lines, inner_height, inner_width, nav.measure)
        elif detail_entry is not None:
            body = _activity_detail_body(node, screen, detail_entry, inner_height, inner_width, nav.measure)
        elif screen.focus == "activity":
            body = _activity_tab_body(node, nav, screen, entries, inner_height, inner_width)
        elif screen.focus == "subagents":
            body = _subagents_tab_body(node, nav, screen, inner_height, inner_width, entries=entries)
        else:
            body = _overview_body(node, nav, screen, entries, inner_height, inner_width, width)
        title = Text(_breadcrumb(nav, max(10, width - 8)), style="bold cyan")
        body_panel = Panel(Group(*body), title=title, box=box.ROUNDED, expand=True)
        # "%-d" (no zero padding) is not portable, so the day goes in separately.
        header = limits_strip(limits, today, width, suffix=f"{today:%a} {today.day} {today:%b}")
    elif nav.period:
        body_panel = Panel(Group(*_period_body(usage, nav, inner_height, inner_width, today)), title=Text(PERIOD_LABELS[nav.period], style="bold cyan"), box=box.ROUNDED, expand=True)
        # "%-d" (no zero padding) is not portable, so the day goes in separately.
        header = limits_strip(limits, today, width, suffix=f"{today:%a} {today.day} {today:%b}")
    else:
        body_panel = Panel(
            Group(*_home_body(roots, usage, nav, snapshot, inner_height, inner_width, today, syncing, limits)),
            title=_provider_tabs_title(nav),
            title_align="left",
            box=box.ROUNDED,
            expand=True,
        )
        header = _home_header(roots, usage, nav, snapshot, today, width, syncing)

    return _assemble_frame(header, body_panel, _footer_line(nav, node, width))


def _assemble_frame(header, body_panel: Panel, footer) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(header, size=1),
        Layout(body_panel),
        Layout(footer, size=1),
    )
    return layout


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    t3_dir = paths.t3_dir(args.t3_dir)
    console = Console()
    problem = t3_state_problem(t3_dir)
    if problem and not args.json:
        print(f"t3-top: {problem}", file=sys.stderr)

    if args.limits:
        now = datetime.now().astimezone()
        poller = None if offline_mode(args.offline) else default_poller(t3_dir)
        if poller is not None:
            poller.poll_once()
        rows = LimitsReader(t3_dir, agy=poller).read(now)
        if args.json:
            print(json.dumps([r.to_dict(now) for r in rows], indent=2))
        else:
            for line in limit_lines(rows, now, console.width):
                console.print(line)
        return 0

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
