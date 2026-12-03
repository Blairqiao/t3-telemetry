"""Bounded live-activity summary for visible app threads and native sessions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import sqlite3
from typing import Literal, Sequence

from t3_telemetry.aggregator import OwnerKey, OwnerKind, build_descendant_index
from t3_telemetry.db_t3 import T3StateSnapshot
from t3_telemetry.models import ProviderThreadRecord, ProviderTurnRecord, SubagentLinkRecord
from t3_telemetry.providers import provider_key
from t3_telemetry.store import SessionRecord, TelemetryStore

SESSION_PREFIX = "session:"
RECENT_SECONDS = 120.0
STALE_RUNNING_SECONDS = 1800.0

_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "idle"})
_EXPLICIT_TERMINAL_PT_STATUSES = frozenset({"completed", "failed", "cancelled"})
_EXPLICIT_TERMINAL_TURNS = frozenset({"completed", "failed"})
_NON_TOOL_ITEM_KINDS = frozenset({"think", "compact"})


@dataclass(frozen=True, slots=True)
class LiveActivity:
    """Live execution summary for one visible agent row."""

    status: str
    current_tool: str | None = None
    last_step_at: datetime | None = None
    output_tps: float | None = None
    rate_basis: Literal["step", "interval"] | None = None
    running_descendants: int = 0
    total_descendants: int = 0


_T3_SYNTHETIC_TURN_PREFIX = "turn:run-attempt:"


def _ensure_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _parse_utc(value: str | None) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _norm_model(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def _is_tool_item(item: sqlite3.Row) -> bool:
    return item["kind"] not in _NON_TOOL_ITEM_KINDS


def _tool_display_name(item: sqlite3.Row) -> str | None:
    name = item["tool_name"]
    if isinstance(name, str) and name.strip():
        return name.strip()
    kind = item["kind"]
    if isinstance(kind, str) and kind.strip():
        return kind.strip()
    return None


def _current_native_turn(
    turns: Sequence[sqlite3.Row],
    preferred_turn_id: str | None = None,
) -> sqlite3.Row | None:
    if preferred_turn_id:
        for turn in reversed(turns):
            if turn["turn_id"] == preferred_turn_id:
                return turn
        return None
    return turns[-1] if turns else None


def _has_running_tool(
    items: Sequence[sqlite3.Row],
    current_turn: sqlite3.Row | None,
) -> bool:
    if current_turn is not None and current_turn["status"] in _EXPLICIT_TERMINAL_TURNS:
        return False
    turn_id = current_turn["turn_id"] if current_turn is not None else None
    for item in items:
        if item["status"] != "running" or not _is_tool_item(item):
            continue
        item_turn_id = item["turn_id"]
        if not item_turn_id:
            continue
        if turn_id is not None and item_turn_id != turn_id:
            continue
        return True
    return False


def _latest_session_observation(
    session: SessionRecord | None,
    turns: Sequence[sqlite3.Row],
    steps: Sequence[sqlite3.Row],
    items: Sequence[sqlite3.Row],
) -> datetime | None:
    candidates: list[datetime] = []
    if session is not None:
        ts = _parse_utc(session.last_ts)
        if ts is not None:
            candidates.append(ts)
    for turn in turns:
        for col in ("started_at", "completed_at"):
            ts = _parse_utc(turn[col])
            if ts is not None:
                candidates.append(ts)
    for step in steps:
        ts = _parse_utc(step["ts"])
        if ts is not None:
            candidates.append(ts)
    for item in items:
        for col in ("started_at", "completed_at"):
            ts = _parse_utc(item[col])
            if ts is not None:
                candidates.append(ts)
    return max(candidates) if candidates else None


def native_explicit_status(
    turns: Sequence[sqlite3.Row],
    items: Sequence[sqlite3.Row],
) -> str | None:
    """Return explicit native lifecycle status ('running', 'completed', 'failed') or None."""
    current_turn = _current_native_turn(turns)
    if current_turn is not None:
        turn_status = current_turn["status"]
        if turn_status in _EXPLICIT_TERMINAL_TURNS:
            return turn_status
        if turn_status == "running":
            return "running"
    if _has_running_tool(items, current_turn):
        return "running"
    return None


def native_session_status(
    session: SessionRecord | None,
    turns: Sequence[sqlite3.Row],
    steps: Sequence[sqlite3.Row],
    items: Sequence[sqlite3.Row],
    now: datetime,
    *,
    expires_at: Callable[[datetime], None] | None = None,
) -> str:
    """Resolve status for a native session without authoritative T3 snapshot state."""
    explicit = native_explicit_status(turns, items)
    last_obs = _latest_session_observation(session, turns, steps, items)

    if explicit in _EXPLICIT_TERMINAL_TURNS:
        return explicit

    if explicit == "running":
        if last_obs is not None:
            stale_at = last_obs + timedelta(seconds=STALE_RUNNING_SECONDS)
            if now > stale_at:
                return "unknown"
            if expires_at is not None:
                expires_at(stale_at + datetime.resolution)
        return "running"

    if last_obs is not None:
        recent_until = last_obs + timedelta(seconds=RECENT_SECONDS)
        if now < last_obs:
            if expires_at is not None:
                expires_at(last_obs)
        elif now <= recent_until:
            if expires_at is not None:
                expires_at(recent_until + datetime.resolution)
            return "recent"
    return "unknown"


def _select_current_tool(
    items: Sequence[sqlite3.Row],
    current_turn: sqlite3.Row | None,
    preferred_turn_id: str | None = None,
) -> str | None:
    if current_turn is not None and current_turn["status"] in _EXPLICIT_TERMINAL_TURNS:
        return None
    target_turn_id = preferred_turn_id or (current_turn["turn_id"] if current_turn is not None else None)
    best_key: tuple[int, float, str] | None = None
    best_name: str | None = None
    for item in items:
        if item["status"] != "running" or not _is_tool_item(item):
            continue
        item_turn_id = item["turn_id"]
        if not item_turn_id:
            continue
        if target_turn_id is not None and item_turn_id != target_turn_id:
            continue
        name = _tool_display_name(item)
        if not name:
            continue
        started = _parse_utc(item["started_at"])
        key = (1, started.timestamp(), item["item_id"]) if started is not None else (0, 0.0, item["item_id"])
        if best_key is None or key > best_key:
            best_key = key
            best_name = name
    return best_name


def _compute_last_step_at(
    turns: Sequence[sqlite3.Row],
    steps: Sequence[sqlite3.Row],
) -> datetime | None:
    candidates: list[datetime] = []
    for step in steps:
        ts = _parse_utc(step["ts"])
        if ts is not None:
            candidates.append(ts)
    for turn in turns:
        if turn["kind"] == "model_step":
            ts = _parse_utc(turn["completed_at"])
            if ts is not None:
                candidates.append(ts)
    return max(candidates) if candidates else None


def _generation_window_start(
    items: Sequence[sqlite3.Row],
    turn_id: str,
    prev_ts: datetime,
    curr_ts: datetime,
) -> datetime | None:
    """Return when the model began generating the step at curr_ts, or None if unknown.

    Without tools in between, that is the previous step's time. A tool that finished
    between the two steps moves the start to its completion, so time spent waiting on
    the tool is not counted as generation. A tool overlapping curr_ts, or one with no
    usable timestamps, leaves the window unknown.
    """
    window_start = prev_ts
    for item in items:
        if not _is_tool_item(item):
            continue
        item_turn_id = item["turn_id"]
        if item_turn_id not in (turn_id, ""):
            continue
        start = _parse_utc(item["started_at"])
        end = _parse_utc(item["completed_at"])
        if end is not None:
            if end <= prev_ts:
                continue
            if start is not None and start >= end:
                # Codex logs instant commands with start == end, sometimes just before the
                # usage record of the response that issued them; they hold no wait time.
                continue
            if end > curr_ts:
                if start is None or start < curr_ts:
                    return None
                continue
            window_start = max(window_start, end)
        elif item_turn_id == turn_id:
            if start is None or start < curr_ts:
                return None
    return window_start


def _compute_output_rate(
    provider: str | None,
    session_model: str | None,
    turns: Sequence[sqlite3.Row],
    steps: Sequence[sqlite3.Row],
    items: Sequence[sqlite3.Row],
    current_turn: sqlite3.Row | None,
    preferred_turn_id: str | None = None,
    user_turn_id: str | None = None,
) -> tuple[float | None, Literal["step", "interval"] | None]:
    if not steps:
        return None, None

    if provider == "antigravity":
        turns_by_id = {turn["turn_id"]: turn for turn in turns}
        latest_step = steps[-1]
        if user_turn_id is not None:
            # T3 names the running user turn (`turn:N`); every model step in it qualifies.
            if latest_step["user_turn_id"] != user_turn_id:
                return None, None
        elif preferred_turn_id is not None:
            if current_turn is None or latest_step["turn_id"] != preferred_turn_id:
                return None, None
        elif current_turn is not None and latest_step["turn_id"] != current_turn["turn_id"]:
            return None, None
        latest_model = _norm_model(latest_step["model"] or session_model)
        latest_user_turn = latest_step["user_turn_id"]
        # The newest finished model step with output, staying within the same user turn and
        # model. An in-flight step, or one that finished without output tokens (a tool call
        # whose usage has not landed yet), falls back to the step before it.
        for candidate in reversed(steps):
            if candidate is not latest_step:
                if latest_user_turn is None or candidate["user_turn_id"] != latest_user_turn:
                    break
                if latest_model is not None and _norm_model(candidate["model"] or session_model) != latest_model:
                    break
            cand_turn = turns_by_id.get(candidate["turn_id"]) if candidate["turn_id"] else None
            if cand_turn is None:
                continue
            start = _parse_utc(cand_turn["started_at"])
            end = _parse_utc(cand_turn["completed_at"])
            output = candidate["output_tokens"]
            if start is None or end is None or output is None or output <= 0:
                continue
            elapsed = (end - start).total_seconds()
            if elapsed <= 0.0:
                continue
            return output / elapsed, "step"
        return None, None

    if provider in ("claude", "codex"):
        if current_turn is not None and current_turn["status"] in _EXPLICIT_TERMINAL_TURNS:
            return None, None
        target_turn_id = preferred_turn_id or (
            current_turn["turn_id"] if current_turn is not None else steps[-1]["turn_id"]
        )
        if not target_turn_id:
            return None, None
        turn_steps: list[sqlite3.Row] = []
        seen_ids: set[str] = set()
        for step in steps:
            if step["turn_id"] != target_turn_id:
                continue
            event_id = step["event_id"]
            if not event_id or event_id in seen_ids:
                continue
            seen_ids.add(event_id)
            turn_steps.append(step)
        if len(turn_steps) < 2:
            return None, None
        prev_step, curr_step = turn_steps[-2], turn_steps[-1]
        if prev_step["event_id"] == curr_step["event_id"]:
            return None, None
        prev_model = _norm_model(prev_step["model"] or session_model)
        curr_model = _norm_model(curr_step["model"] or session_model)
        if not prev_model or not curr_model or prev_model != curr_model:
            return None, None
        output = curr_step["output_tokens"]
        if output is None or output <= 0:
            return None, None
        prev_ts = _parse_utc(prev_step["ts"])
        curr_ts = _parse_utc(curr_step["ts"])
        if prev_ts is None or curr_ts is None:
            return None, None
        elapsed = (curr_ts - prev_ts).total_seconds()
        if elapsed <= 0.0:
            return None, None
        window_start = _generation_window_start(items, target_turn_id, prev_ts, curr_ts)
        if window_start is None:
            return None, None
        elapsed = (curr_ts - window_start).total_seconds()
        if elapsed <= 0.0:
            return None, None
        return output / elapsed, "interval"

    return None, None


def _active_provider_thread(
    snapshot: T3StateSnapshot,
    thread_id: str,
) -> tuple[str | None, ProviderThreadRecord | None]:
    app = snapshot.threads.get(thread_id)
    if app is not None and app.active_provider_thread_id:
        return app.active_provider_thread_id, snapshot.provider_threads.get(app.active_provider_thread_id)
    pts = snapshot.provider_threads_by_thread.get(thread_id, ())
    if pts:
        pt = pts[-1]
        return pt.provider_thread_id, pt
    turns = snapshot.provider_turns_by_thread.get(thread_id, ())
    if turns:
        latest = max(turns, key=lambda t: (t.ordinal, t.started_at or "", t.provider_turn_id))
        return latest.provider_thread_id, snapshot.provider_threads.get(latest.provider_thread_id)
    return None, None


def _latest_provider_turn(
    snapshot: T3StateSnapshot,
    thread_id: str,
    active_pt_id: str | None,
) -> ProviderTurnRecord | None:
    turns = snapshot.provider_turns_by_thread.get(thread_id, ())
    if active_pt_id is not None:
        turns = [t for t in turns if t.provider_thread_id == active_pt_id]
    if not turns:
        return None
    return max(turns, key=lambda t: (t.ordinal, t.started_at or "", t.provider_turn_id))


def _active_native_turn_id(latest_turn: ProviderTurnRecord | None) -> str | None:
    if latest_turn is not None and latest_turn.status == "running" and latest_turn.native_turn_id:
        return latest_turn.native_turn_id
    return None


def _select_thread_session_key(
    thread_id: str,
    own_keys: Sequence[str],
    snapshot: T3StateSnapshot,
    sessions: dict[str, SessionRecord],
) -> str | None:
    if not own_keys:
        return None
    active_pt_id, pt = _active_provider_thread(snapshot, thread_id)
    if pt is not None:
        provider = provider_key(pt.driver, pt.provider_instance_id)
        if not pt.native_id or pt.native_id.startswith("pending:"):
            if provider is None:
                fallback_key = f"other:{pt.provider_thread_id}"
                if fallback_key in own_keys:
                    return fallback_key
            return None
        if provider is not None:
            exact = f"{provider}:{pt.native_id}"
            return exact if exact in own_keys else None
        fallback_key = f"other:{pt.provider_thread_id}"
        if fallback_key in own_keys:
            return fallback_key
        for key in own_keys:
            session = sessions.get(key)
            if session is not None and session.native_id == pt.native_id:
                return key
        return None
    if active_pt_id is not None:
        return None
    return max(own_keys, key=lambda key: (sessions[key].last_ts or "", key))


def _thread_snapshot_status(
    thread_id: str,
    snapshot: T3StateSnapshot,
    incoming_links: Sequence[SubagentLinkRecord],
    now: datetime,
) -> str | None:
    app = snapshot.threads.get(thread_id)
    active_pt_id, pt = _active_provider_thread(snapshot, thread_id)
    latest_turn = _latest_provider_turn(snapshot, thread_id, active_pt_id)

    if app is not None and app.is_inactive(now):
        if pt is not None and pt.status in _TERMINAL_STATUSES:
            return pt.status
        if latest_turn is not None and latest_turn.status in _TERMINAL_STATUSES:
            return latest_turn.status
        return "idle"

    if pt is not None or latest_turn is not None:
        if pt is not None and pt.status == "running":
            return "running"
        if latest_turn is not None and latest_turn.status == "running":
            if pt is None or pt.status not in _EXPLICIT_TERMINAL_PT_STATUSES:
                return "running"
        if pt is not None and pt.status in _TERMINAL_STATUSES:
            return pt.status
        if latest_turn is not None and latest_turn.status in _TERMINAL_STATUSES:
            return latest_turn.status
        return "completed"

    if incoming_links:
        if any(link.status == "running" for link in incoming_links):
            return "running"
        fallback = next((link.status for link in reversed(incoming_links) if link.status), None)
        if fallback:
            return fallback if fallback in _TERMINAL_STATUSES else "unknown"

    return None


def _needs_item_lookup(
    session: SessionRecord,
    turns: Sequence[sqlite3.Row],
    now: datetime,
    expires_at: Callable[[datetime], None] | None,
) -> bool:
    current_turn = turns[-1] if turns else None
    if current_turn is not None and current_turn["status"] in _EXPLICIT_TERMINAL_TURNS:
        return False
    last_ts = _parse_utc(session.last_ts)
    if last_ts is None:
        return True
    stale_at = last_ts + timedelta(seconds=STALE_RUNNING_SECONDS)
    if now > stale_at:
        return False
    if expires_at is not None:
        expires_at(stale_at + datetime.resolution)
    return True


def build_live_index(
    store: TelemetryStore,
    snapshot: T3StateSnapshot | None = None,
    now: datetime | None = None,
    *,
    expires_at: Callable[[datetime], None] | None = None,
) -> dict[str, LiveActivity]:
    """Compute bounded live-activity summaries and optionally report cache expiry times."""
    ref_now = _ensure_utc(now)
    snap = snapshot if snapshot is not None else T3StateSnapshot()
    sessions = store.sessions_by_key()
    bindings, store_threads = store.live_bindings_and_threads()
    index = build_descendant_index(snap, sessions, bindings, store_threads)

    incoming_links: dict[str, list[SubagentLinkRecord]] = defaultdict(list)
    for parent_id, links in snap.subagents_by_parent.items():
        parent_app = snap.threads.get(parent_id)
        if parent_app is not None and parent_app.deleted_at is not None:
            continue
        for link in links:
            if link.child_thread_id and link.child_thread_id != parent_id:
                incoming_links[link.child_thread_id].append(link)

    thread_ids: set[str] = {
        tid for tid, app in snap.threads.items() if app.deleted_at is None
    }
    for tid in store_threads:
        if tid not in snap.threads:
            thread_ids.add(tid)
    for tid in index.bindings.values():
        app = snap.threads.get(tid)
        if app is None or app.deleted_at is None:
            thread_ids.add(tid)
    for tid in incoming_links:
        app = snap.threads.get(tid)
        if app is None or app.deleted_at is None:
            thread_ids.add(tid)

    unbound_session_keys = [key for key in sessions if key not in index.bindings]

    thread_meta: dict[str, tuple[str | None, str | None, str | None]] = {}
    terminal_provider_turns: set[str] = set()
    needed_keys: list[str] = []
    seen_needed: set[str] = set()

    for tid in thread_ids:
        app = snap.threads.get(tid)
        if expires_at is not None and app is not None:
            snoozed_until = _parse_utc(app.snoozed_until)
            if snoozed_until is not None and ref_now < snoozed_until:
                expires_at(snoozed_until)
        own_keys = index.own_session_keys("thread", tid)
        current_key = _select_thread_session_key(tid, own_keys, snap, sessions)
        snap_status = _thread_snapshot_status(tid, snap, incoming_links.get(tid, ()), ref_now)
        active_pt_id, _ = _active_provider_thread(snap, tid)
        latest_turn = _latest_provider_turn(snap, tid, active_pt_id)
        if latest_turn is not None and latest_turn.status in _TERMINAL_STATUSES:
            terminal_provider_turns.add(tid)
        preferred_turn_id = _active_native_turn_id(latest_turn)
        thread_meta[tid] = (current_key, snap_status, preferred_turn_id)
        if current_key is not None and current_key not in seen_needed:
            seen_needed.add(current_key)
            needed_keys.append(current_key)

    for key in unbound_session_keys:
        if key not in seen_needed:
            seen_needed.add(key)
            needed_keys.append(key)

    stale_cutoff = ref_now - timedelta(seconds=STALE_RUNNING_SECONDS)

    def _is_potentially_active(key: str, snap_status: str | None, preferred_turn_id: str | None) -> bool:
        if snap_status == "running" or preferred_turn_id is not None:
            return True
        if snap_status is not None:
            return False
        session = sessions.get(key)
        if session is None:
            return False
        last_ts = _parse_utc(session.last_ts)
        return last_ts is None or last_ts >= stale_cutoff

    active_key_set: set[str] = set()
    for tid in thread_ids:
        current_key, snap_status, preferred_turn_id = thread_meta[tid]
        if current_key is not None and _is_potentially_active(current_key, snap_status, preferred_turn_id):
            active_key_set.add(current_key)
    for key in unbound_session_keys:
        if _is_potentially_active(key, None, None):
            active_key_set.add(key)

    idle_key_set = set(needed_keys) - active_key_set
    summaries: dict[str, tuple[str | None, str | None, str | None, str | None, str | None]] = {}
    if idle_key_set and hasattr(store, "live_session_summaries"):
        summaries = store.live_session_summaries()
        # Promote any idle key whose stored turn/step timestamps are actually recent or in the future.
        for key in list(idle_key_set):
            summary = summaries.get(key)
            if summary is None:
                continue
            _t_status, t_start, t_comp, s_ts, ms_comp = summary
            for raw in (t_start, t_comp, s_ts, ms_comp):
                ts = _parse_utc(raw)
                if ts is not None and ts >= stale_cutoff:
                    idle_key_set.discard(key)
                    active_key_set.add(key)
                    break
    else:
        active_key_set.update(idle_key_set)
        idle_key_set.clear()

    active_keys = [key for key in needed_keys if key in active_key_set]
    turns_by_session = store.live_turns_for(active_keys) if active_keys else {}
    steps_by_session = store.live_steps_for(active_keys) if active_keys else {}

    # T3 can record its own run-attempt ID as the "native" turn (`turn:run-attempt:...`),
    # which never matches the harness's turn IDs. Treat that as "no preferred turn" so the
    # latest native turn supplies the current tool and output rate. A real native ID that
    # is not on disk yet stays preferred, so an older turn's details don't leak through.
    for tid, (current_key, snap_status, preferred_turn_id) in list(thread_meta.items()):
        if preferred_turn_id is None or not preferred_turn_id.startswith(_T3_SYNTHETIC_TURN_PREFIX):
            continue
        turns = turns_by_session.get(current_key, ()) if current_key is not None else ()
        if not any(turn["turn_id"] == preferred_turn_id for turn in turns):
            thread_meta[tid] = (current_key, snap_status, None)

    # Antigravity's native turn from T3 is `<conversation>:turn:N`, a user turn, while its
    # stored turns are model steps (`step:N`) tagged with `user_turn_id = turn:N`. Match on
    # the user turn for the rate, and let the latest model step supply the current tool.
    agy_user_turns: dict[str, str] = {}
    for tid, (current_key, snap_status, preferred_turn_id) in list(thread_meta.items()):
        session = sessions.get(current_key) if current_key is not None else None
        if preferred_turn_id is None or session is None or session.provider != "antigravity":
            continue
        _, sep, number = preferred_turn_id.rpartition(":turn:")
        if sep and number:
            agy_user_turns[tid] = f"turn:{number}"
            thread_meta[tid] = (current_key, snap_status, None)

    item_keys: list[str] = []
    seen_item_keys: set[str] = set()
    turn_ids_by_session: dict[str, str] = {}

    for tid in thread_ids:
        current_key, snap_status, preferred_turn_id = thread_meta[tid]
        if current_key is None or current_key in idle_key_set or current_key not in sessions or tid in terminal_provider_turns:
            continue
        turns = turns_by_session.get(current_key, ())
        need_items = (
            snap_status == "running"
            or (snap_status is None and _needs_item_lookup(sessions[current_key], turns, ref_now, expires_at))
        )
        if not need_items:
            continue
        if current_key not in seen_item_keys:
            seen_item_keys.add(current_key)
            item_keys.append(current_key)
        target_turn = preferred_turn_id or (turns[-1]["turn_id"] if turns else None)
        if target_turn:
            turn_ids_by_session[current_key] = target_turn

    for key in unbound_session_keys:
        if key in idle_key_set:
            continue
        turns = turns_by_session.get(key, ())
        if not _needs_item_lookup(sessions[key], turns, ref_now, expires_at):
            continue
        if key not in seen_item_keys:
            seen_item_keys.add(key)
            item_keys.append(key)
        if turns and turns[-1]["turn_id"]:
            turn_ids_by_session[key] = turns[-1]["turn_id"]

    items_by_session = store.live_items_for(item_keys, turn_ids_by_session=turn_ids_by_session) if item_keys else {}

    def _idle_summary_status_and_last(key: str) -> tuple[str, datetime | None]:
        summary = summaries.get(key)
        if summary is None:
            return "unknown", None
        t_status, _t_start, _t_comp, s_ts, ms_comp = summary
        status = t_status if t_status in _EXPLICIT_TERMINAL_TURNS else "unknown"
        ts1 = _parse_utc(s_ts)
        ts2 = _parse_utc(ms_comp)
        if ts1 is not None and ts2 is not None:
            last_at: datetime | None = ts1 if ts1 >= ts2 else ts2
        else:
            last_at = ts1 or ts2
        return status, last_at

    own_status: dict[OwnerKey, str] = {}
    own_details: dict[OwnerKey, tuple[str | None, datetime | None, float | None, Literal["step", "interval"] | None]] = {}

    for tid in thread_ids:
        current_key, snap_status, preferred_turn_id = thread_meta[tid]
        if current_key is not None and current_key in idle_key_set:
            idle_status, last_step_at = _idle_summary_status_and_last(current_key)
            status = snap_status if snap_status is not None else idle_status
            own_status[("thread", tid)] = status
            own_details[("thread", tid)] = (None, last_step_at, None, None)
            continue
        current_session = sessions.get(current_key) if current_key is not None else None
        turns = turns_by_session.get(current_key, ()) if current_key is not None else ()
        steps = steps_by_session.get(current_key, ()) if current_key is not None else ()
        items = items_by_session.get(current_key, ()) if current_key is not None else ()

        status = snap_status
        if status is None:
            if current_key is not None:
                status = native_session_status(current_session, turns, steps, items, ref_now, expires_at=expires_at)
            else:
                status = "unknown"

        current_turn = _current_native_turn(turns, preferred_turn_id)
        last_step_at = _compute_last_step_at(turns, steps)

        if status == "running" and current_session is not None and tid not in terminal_provider_turns:
            current_tool = _select_current_tool(items, current_turn, preferred_turn_id)
            output_tps, rate_basis = _compute_output_rate(
                current_session.provider, current_session.model,
                turns, steps, items, current_turn, preferred_turn_id,
                user_turn_id=agy_user_turns.get(tid),
            )
        else:
            current_tool = None
            output_tps, rate_basis = None, None

        own_status[("thread", tid)] = status
        own_details[("thread", tid)] = (current_tool, last_step_at, output_tps, rate_basis)

    for key in unbound_session_keys:
        if key in idle_key_set:
            status, last_step_at = _idle_summary_status_and_last(key)
            own_status[("session", key)] = status
            own_details[("session", key)] = (None, last_step_at, None, None)
            continue
        session = sessions[key]
        turns = turns_by_session.get(key, ())
        steps = steps_by_session.get(key, ())
        items = items_by_session.get(key, ())

        status = native_session_status(session, turns, steps, items, ref_now, expires_at=expires_at)
        current_turn = _current_native_turn(turns)
        last_step_at = _compute_last_step_at(turns, steps)

        if status == "running":
            current_tool = _select_current_tool(items, current_turn)
            output_tps, rate_basis = _compute_output_rate(
                session.provider, session.model, turns, steps, items, current_turn,
            )
        else:
            current_tool = None
            output_tps, rate_basis = None, None

        own_status[("session", key)] = status
        own_details[("session", key)] = (current_tool, last_step_at, output_tps, rate_basis)

    children_cache: dict[OwnerKey, tuple[OwnerKey, ...]] = {}

    def _children_of(node: OwnerKey) -> tuple[OwnerKey, ...]:
        cached = children_cache.get(node)
        if cached is None:
            cached = tuple(
                (ref.kind, ref.owner_id)
                for ref in index.direct_children(node[0], node[1])
            )
            children_cache[node] = cached
        return cached

    def _count_descendants(root_kind: OwnerKind, root_id: str) -> tuple[int, int]:
        visited: set[OwnerKey] = set()
        index.claim(root_kind, root_id, visited)
        running_count = 0
        total_count = 0
        # Iterative pre-order DFS matching thread_view's recursive depth-first ownership:
        # explore each child's full subtree before checking or claiming its next sibling.
        stack: list[OwnerKey] = list(reversed(_children_of((root_kind, root_id))))
        while stack:
            child_kind, child_id = stack.pop()
            if index.is_claimed(child_kind, child_id, visited):
                continue
            index.claim(child_kind, child_id, visited)
            total_count += 1
            if own_status.get((child_kind, child_id)) == "running":
                running_count += 1
            children = _children_of((child_kind, child_id))
            if children:
                stack.extend(reversed(children))
        return running_count, total_count

    result: dict[str, LiveActivity] = {}
    for tid in thread_ids:
        current_tool, last_step_at, output_tps, rate_basis = own_details[("thread", tid)]
        running_desc, total_desc = _count_descendants("thread", tid)
        result[tid] = LiveActivity(
            status=own_status[("thread", tid)],
            current_tool=current_tool,
            last_step_at=last_step_at,
            output_tps=output_tps,
            rate_basis=rate_basis,
            running_descendants=running_desc,
            total_descendants=total_desc,
        )

    for key in unbound_session_keys:
        current_tool, last_step_at, output_tps, rate_basis = own_details[("session", key)]
        running_desc, total_desc = _count_descendants("session", key)
        result[f"{SESSION_PREFIX}{key}"] = LiveActivity(
            status=own_status[("session", key)],
            current_tool=current_tool,
            last_step_at=last_step_at,
            output_tps=output_tps,
            rate_basis=rate_basis,
            running_descendants=running_desc,
            total_descendants=total_desc,
        )

    return result
