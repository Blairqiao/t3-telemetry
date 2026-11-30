"""Build thread telemetry from the persisted native-session store."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json

from t3_telemetry.aggregator import (
    build_descendant_index,
    build_subagent_launches,
    resolve_thread_id_in_snapshot,
    snapshot_thread_status,
)
from t3_telemetry.context_limits import context_limit_for
from t3_telemetry.db_t3 import T3StateSnapshot, parse_iso_duration
from t3_telemetry.live_activity import native_session_status
from t3_telemetry.models import (
    AppThreadRecord, ContextSample, ModelStep, RecordedText, RequestUsage, SubagentLaunch, ThreadTelemetryNode,
    TokenMetricsSummary, ToolCallDetail, TurnItem, TurnMetrics,
)
from t3_telemetry.providers import provider_key
from t3_telemetry.prices import model_key
from t3_telemetry.reasoning import extract_model_reasoning_level, normalize_reasoning_level, split_model_reasoning
from t3_telemetry.store import TelemetryStore
from t3_telemetry.usage import session_title


def _used(row) -> int:
    return sum(row[name] for name in ("input_tokens", "cache_read_tokens", "cache_creation_tokens", "output_tokens"))


def _request_usage(row, session_model: str | None) -> RequestUsage:
    row_keys = row.keys()
    model = row["model"] or session_model or None
    speed = row["speed"] if "speed" in row_keys else None
    cache_write_1h = int(row["cache_write_1h"] or 0) if "cache_write_1h" in row_keys else 0
    return RequestUsage(
        model=model,
        timestamp=row["ts"],
        input=row["input_tokens"],
        cache_read=row["cache_read_tokens"],
        cache_write=row["cache_creation_tokens"],
        output=row["output_tokens"],
        speed=speed,
        cache_write_1h=cache_write_1h,
    )


def _own_data(keys, ctx, running):
    """Build steps, context and metrics for the node's bound sessions."""
    store, sessions = ctx["store"], ctx["sessions"]
    rows = store.steps_for(keys)
    turns = store.turns_for(keys)
    items = store.items_for(keys)
    turn_keys = {(turn["session_key"], turn["turn_id"]) for turn in turns}
    grouped_steps = defaultdict(list)
    grouped_items = defaultdict(list)
    for row in rows:
        if row["turn_id"] is not None and (row["session_key"], row["turn_id"]) in turn_keys:
            grouped_steps[(row["session_key"], row["turn_id"])].append(row)
    for item in items:
        grouped_items[(item["session_key"], item["turn_id"])].append(item)

    # Orphan records retain their usage even when no enclosing turn was recorded.
    entries = [(turn["started_at"] or "", turn["session_key"], turn["turn_id"], turn, None) for turn in turns]
    entries.extend(
        (row["ts"] or "", row["session_key"], row["event_id"], None, row)
        for row in rows
        if row["turn_id"] is None or (row["session_key"], row["turn_id"]) not in turn_keys
    )
    entries.sort(key=lambda entry: entry[:3])
    newest_turn = (turns[-1]["session_key"], turns[-1]["turn_id"]) if turns else None
    steps = []
    actual_turn_steps = []
    for index, (_, session_key, identity, turn, orphan) in enumerate(entries, 1):
        turn_rows = grouped_steps[(session_key, identity)] if turn is not None else [orphan]
        turn_items = grouped_items[(session_key, identity)] if turn is not None else []
        kind = turn["kind"] if turn is not None else "model_step"
        turn_key = f"{session_key}|{identity}" if turn is not None else None
        started = turn["started_at"] if turn is not None else orphan["ts"]
        completed = turn["completed_at"] if turn is not None else None
        totals = {name: sum(row[name] for row in turn_rows) for name in
                  ("input_tokens", "cache_read_tokens", "cache_creation_tokens", "output_tokens", "thinking_tokens")}
        texts = []
        if turn is not None:
            for role, column in (("user", "prompt"), ("assistant", "reply")):
                if turn[column]:
                    texts.append(RecordedText(role, turn[column], bool(turn[column + "_truncated"])))
        timeline = [TurnItem(item["kind"], item["text"], bool(item["truncated"]), item["status"],
                             item["started_at"], item["completed_at"],
                             parse_iso_duration(item["started_at"], item["completed_at"]))
                    for item in turn_items] if kind == "provider_turn" else []
        details = [ToolCallDetail(item["tool_name"] or item["text"], json.loads(item["fields_json"]),
                                  json.loads(item["truncated_fields_json"]))
                   for item in turn_items] if kind == "model_step" else []
        usage_parts = tuple(
            _request_usage(row, sessions[row["session_key"]].model if row["session_key"] in sessions else None)
            for row in turn_rows
        )
        step = ModelStep(step_index=index, activity_kind=kind, provider_turn_id=turn_key,
                         turn_key=turn_key, status="running" if running and turn is not None and
                         (session_key, identity) == newest_turn else "completed",
                         **totals, response_tokens=totals["output_tokens"] - totals["thinking_tokens"],
                         model=turn_rows[-1]["model"] if turn_rows else None,
                         reasoning_level=turn_rows[-1]["reasoning_level"] if turn_rows else None,
                         provider=sessions[session_key].provider, started_at=started, completed_at=completed,
                         duration_seconds=parse_iso_duration(started, completed),
                         usage_status="complete" if turn_rows else "unavailable", usage_provenance="exact",
                         context_used_tokens=_used(turn_rows[-1]) if turn_rows else None,
                         context_texts=texts, timeline=timeline, tool_details=details,
                         tool_calls=[detail.name for detail in details],
                         usage_parts=usage_parts)
        steps.append(step)
        if turn is not None:
            actual_turn_steps.append(step)

    recent_key = max(keys, key=lambda key: (sessions[key].last_ts or "", key)) if keys else None
    recent_rows = [row for row in rows if row["session_key"] == recent_key]
    recent_turns = [turn for turn in turns if turn["session_key"] == recent_key and turn["context_limit"] is not None]
    measured_limit = recent_turns[-1]["context_limit"] if recent_turns else None
    limit = measured_limit if measured_limit is not None else context_limit_for(recent_rows[-1]["model"] if recent_rows else None)
    samples = [ContextSample(source_id=recent_key, used_tokens=_used(row), timestamp=row["ts"],
                             limit=limit, provenance="measured") for row in recent_rows]
    metrics = TokenMetricsSummary()
    for step in steps:
        metrics.add_step(step)
    current = None
    if actual_turn_steps:
        step = actual_turn_steps[-1]
        current = TurnMetrics(ordinal=step.step_index, turn_id=step.turn_key, status=step.status,
                              availability="available" if step.usage_status == "complete" else "unavailable",
                              provenance="exact", activity_kind=step.activity_kind,
                              input_tokens=step.input_tokens, cache_read_tokens=step.cache_read_tokens,
                              cache_creation_tokens=step.cache_creation_tokens, output_tokens=step.output_tokens,
                              thinking_tokens=step.thinking_tokens, response_tokens=step.response_tokens,
                              duration_seconds=step.duration_seconds, step_count=1,
                              provider_turn_count=int(step.activity_kind == "provider_turn"),
                              model_step_count=int(step.activity_kind == "model_step"))
    return steps, {
        "current_turn_metrics": current,
        "turn_metrics_availability": current.availability if current else "unavailable",
        "context_samples": samples,
        "context_used_tokens": samples[-1].used_tokens if samples else 0,
        "context_limit": limit,
        "context_limit_provenance": "measured" if limit is not None else "default",
        "context_provenance": "measured" if samples else "unknown",
        "latest_step_label": steps[-1].row_label if steps else None,
    }, metrics


def build_thread_node(thread_id: str, snapshot: T3StateSnapshot, store: TelemetryStore,
                      *, now: datetime | None = None, _visited: set[str] | None = None) -> ThreadTelemetryNode:
    """Build a telemetry tree, sharing store indexes across its descendants."""
    sessions = store.sessions_by_key()
    bindings = store.bindings()
    store_threads = store.t3_threads()
    index = build_descendant_index(snapshot, sessions, bindings, store_threads=store_threads)
    ctx = {"store": store, "sessions": sessions, "bindings": index.bindings, "index": index,
           "store_threads": store_threads,
           "syncing": store.get_meta("last_sync_at") is None, "now": now or datetime.now(timezone.utc)}
    visited: set[tuple[str, str]] = (
        {("thread", v) if isinstance(v, str) else v for v in _visited}
        if _visited is not None else set()
    )
    return _build_thread_node(thread_id, snapshot, ctx, visited)


def _finalize_rollup(node: ThreadTelemetryNode) -> None:
    node.rollup_metrics = TokenMetricsSummary()
    node.rollup_metrics.add_summary(node.self_metrics)
    for child in node.subagents:
        node.rollup_metrics.add_summary(child.rollup_metrics)
    total = len(node.subagents) + sum(child.rollup_metrics.total_subagents for child in node.subagents)
    active = sum((child.status == "running") + child.rollup_metrics.active_subagents for child in node.subagents)
    node.self_metrics.total_subagents = node.rollup_metrics.total_subagents = total
    node.self_metrics.active_subagents = node.rollup_metrics.active_subagents = active
    node.combined_steps = sorted(
        [*node.steps, *(step for child in node.subagents for step in child.combined_steps)],
        key=lambda step: (step.started_at or "", step.step_index),
    )


def _apply_link_metadata(child: ThreadTelemetryNode, child_id: str, links, snapshot: T3StateSnapshot) -> None:
    if not links:
        return
    if not child.title or child.title == child_id:
        title = next((link.title for link in links if link.title), None)
        if title:
            child.title = title
    if child.model in ("unknown", "", None):
        model = next((link.model for link in links if link.model), None)
        if model:
            child.model = model
    has_authoritative_status = (
        snapshot.get_provider_thread(child_id) is not None
        or bool(snapshot.provider_turns_by_thread.get(child_id))
    )
    if not has_authoritative_status:
        if any(link.status == "running" for link in links):
            child.status = "running"
        elif child.status == "idle":
            fallback = next((link.status for link in reversed(links) if link.status), None)
            if fallback:
                child.status = fallback
    link_duration = sum(link.duration_seconds for link in links if link.duration_seconds > 0)
    if link_duration > 0 and child.self_metrics.duration_seconds == 0.0:
        child.self_metrics.duration_seconds = link_duration
        child.rollup_metrics.duration_seconds = max(child.rollup_metrics.duration_seconds, link_duration)


def _native_launch(session, child: ThreadTelemetryNode) -> SubagentLaunch:
    return SubagentLaunch(
        launch_id=f"native:{session.native_id}" if session is not None else f"child:{child.thread_id}",
        title=child.title,
        origin="native",
        status=child.status,
        child_thread_id=child.thread_id,
        child_native_id=session.native_id if session is not None else child.native_id,
        child_present=True,
        launched_at=session.first_ts if session is not None else None,
        launch_time_source="child session start" if session is not None and session.first_ts else None,
        sources=["C"],
    )


def _native_status(store, session_key: str, session, now: datetime) -> str:
    """Native lifecycle status with the live index's staleness rules (no T3 snapshot state)."""
    return native_session_status(
        session,
        store.live_turns_for([session_key]).get(session_key, ()),
        (),
        store.live_items_for([session_key]).get(session_key, ()),
        now.astimezone(timezone.utc),
    )


def _build_native_child_node(session_key: str, parent_node: ThreadTelemetryNode, snapshot: T3StateSnapshot,
                             ctx: dict, visited: set[tuple[str, str]]) -> ThreadTelemetryNode:
    sessions, index = ctx["sessions"], ctx["index"]
    index.claim("session", session_key, visited)
    session = sessions[session_key]
    store = ctx["store"]
    native = _native_status(store, session_key, session, ctx.get("now") or datetime.now(timezone.utc))
    child_status = native if native in ("running", "failed") else "completed"
    child_steps, child_fields, child_metrics = _own_data([session_key], ctx, child_status == "running")
    child_model = session.model or next((step.model for step in reversed(child_steps) if step.model), None)
    child = ThreadTelemetryNode(
        thread_id=session.native_id, title=session.title or f"Native subagent {session.native_id[:8]}",
        driver=parent_node.driver, provider_instance_id=parent_node.provider_instance_id,
        provider=session.provider, model=child_model or split_model_reasoning(parent_node.model)[0] or "unknown",
        status=child_status,
        thinking_level=normalize_reasoning_level(session.reasoning_level) or extract_model_reasoning_level(child_model),
        native_id=session.native_id, active_provider_thread_id=session.native_id,
        store_state=parent_node.store_state, steps=child_steps, combined_steps=list(child_steps),
        self_metrics=child_metrics, rollup_metrics=replace(child_metrics), **child_fields,
    )
    for grand_ref in index.direct_children("session", session_key):
        if index.is_claimed(grand_ref.kind, grand_ref.owner_id, visited):
            continue
        if grand_ref.kind == "thread":
            grandchild = _build_thread_node(grand_ref.owner_id, snapshot, ctx, visited)
            _apply_link_metadata(grandchild, grand_ref.owner_id, grand_ref.links, snapshot)
            child.subagents.append(grandchild)
            grand_session = sessions[grand_ref.native_session_keys[0]] if grand_ref.native_session_keys else None
            child.launches.append(_native_launch(grand_session, grandchild))
        else:
            grandchild = _build_native_child_node(grand_ref.owner_id, child, snapshot, ctx, visited)
            child.subagents.append(grandchild)
            child.launches.append(_native_launch(sessions[grand_ref.owner_id], grandchild))
    _finalize_rollup(child)
    return child


def _reasoning_for_thread(model, app, pt, runs, bound_sessions) -> str | None:
    level = normalize_reasoning_level(app.thinking_level if app else None) or extract_model_reasoning_level(model)
    if level:
        return level

    def identity(name: str | None) -> str | None:
        base, _ = split_model_reasoning(name)
        return (model_key(base) or base.strip().lower()) if base and base != "unknown" else None

    selected_model = identity(model)
    if selected_model is None:
        return None
    run = next((run for run in reversed(runs)
                if not pt or run.provider_thread_id in (None, pt.provider_thread_id)), None)
    if run and identity(run.model) == selected_model:
        level = normalize_reasoning_level(run.thinking_level) or extract_model_reasoning_level(run.model)
        if level:
            return level
    session = max(
        (session for session in bound_sessions
         if (not pt or not pt.native_id or session.native_id == pt.native_id)
         and identity(session.model) == selected_model),
        key=lambda session: (session.last_ts or "", session.session_key),
        default=None,
    )
    if session:
        return normalize_reasoning_level(session.reasoning_level) or extract_model_reasoning_level(session.model)
    return None


def _build_thread_node(thread_id, snapshot, ctx, visited):
    sessions, index = ctx["sessions"], ctx["index"]
    if index.is_claimed("thread", thread_id, visited):
        return ThreadTelemetryNode(thread_id=thread_id, title=thread_id, driver="",
                                   provider_instance_id=None, model="unknown", status="completed")
    index.claim("thread", thread_id, visited)
    keys = index.own_session_keys("thread", thread_id)
    app = snapshot.threads.get(thread_id)
    store_threads = ctx.get("store_threads") or {}
    store_row = store_threads.get(thread_id) if app is None else None
    pt = snapshot.get_provider_thread(thread_id)
    recent_key = max(keys, key=lambda key: (sessions[key].last_ts or "", key)) if keys else None
    has_snapshot_state = (
        app is not None
        or pt is not None
        or bool(snapshot.provider_turns_by_thread.get(thread_id))
        or bool(snapshot.subagents_by_parent.get(thread_id))
    )
    if has_snapshot_state:
        status = snapshot_thread_status(snapshot, thread_id)
    elif recent_key is not None:
        native = _native_status(
            ctx["store"], recent_key, sessions[recent_key], ctx.get("now") or datetime.now(timezone.utc),
        )
        status = "running" if native in ("running", "recent") else native if native in ("completed", "failed") else "idle"
    else:
        status = "idle"
    steps, fields, metrics = _own_data(keys, ctx, status == "running")
    syncing = ctx["syncing"]
    for provider_thread in snapshot.provider_threads_by_thread.get(thread_id, []):
        native_id = provider_thread.native_id
        provider = provider_key(provider_thread.driver, provider_thread.provider_instance_id)
        # Unparsed harnesses have no native file to wait for (see t3_mirror._fallback_session).
        if provider is not None and native_id and not native_id.startswith("pending:"):
            key = f"{provider}:{native_id}"
            if key not in sessions:
                syncing = True
    thread_model = (
        (app.model if app and app.model and app.model != "unknown" else None)
        or next((sessions[k].model for k in keys if k in sessions and sessions[k].model), None)
        or next((s.model for s in reversed(steps) if s.model), None)
        or "unknown"
    )
    title = (
        app.title if app is not None
        else (store_row["title"] if store_row is not None and store_row["title"] else thread_id)
    )
    driver = (
        app.default_provider if app is not None
        else ((store_row["driver"] or "") if store_row is not None else "")
    )
    provider_instance_id = (
        app.provider_instance_id if app is not None
        else (store_row["provider_instance_id"] if store_row is not None else None)
    )
    updated_at = (
        app.updated_at if app is not None
        else (
            (store_row["updated_at"] if store_row is not None and store_row["updated_at"] else None)
            or (sessions[recent_key].last_ts if recent_key is not None else None)
            or (store_row["created_at"] if store_row is not None else None)
        )
    )
    provider = (
        provider_key(app.default_provider, app.provider_instance_id) if app is not None
        else (
            provider_key(store_row["driver"], store_row["provider_instance_id"])
            if store_row is not None and (store_row["driver"] or store_row["provider_instance_id"])
            else (sessions[keys[0]].provider if keys else None)
        )
    )
    node = ThreadTelemetryNode(
        thread_id=thread_id, title=title,
        driver=driver, provider_instance_id=provider_instance_id,
        model=thread_model, thinking_level=_reasoning_for_thread(
            thread_model, app, pt, getattr(snapshot, "runs_by_thread", {}).get(thread_id, ()),
            (sessions[key] for key in keys),
        ),
        updated_at=updated_at, status=status,
        native_id=pt.native_id if pt else (sessions[recent_key].native_id if recent_key is not None else None),
        active_provider_thread_id=pt.provider_thread_id if pt else None,
        provider=provider,
        store_state="syncing" if syncing else "ready", steps=steps, combined_steps=list(steps),
        self_metrics=metrics, rollup_metrics=replace(metrics), **fields,
    )
    links = snapshot.subagents_by_parent.get(thread_id, [])
    native_children = []
    for child_ref in index.direct_children("thread", thread_id):
        if index.is_claimed(child_ref.kind, child_ref.owner_id, visited):
            continue
        if child_ref.kind == "thread":
            child = _build_thread_node(child_ref.owner_id, snapshot, ctx, visited)
            _apply_link_metadata(child, child_ref.owner_id, child_ref.links, snapshot)
            node.subagents.append(child)
            if not child_ref.links and not child_ref.from_lineage and child_ref.native_session_keys:
                native_children.append((sessions[child_ref.native_session_keys[0]], child))
        else:
            child = _build_native_child_node(child_ref.owner_id, node, snapshot, ctx, visited)
            node.subagents.append(child)
            native_children.append((sessions[child_ref.owner_id], child))

    node.launches = build_subagent_launches(node, links, snapshot, None, store_threads=store_threads)
    for session, child in native_children:
        if not any(launch.child_thread_id == child.thread_id for launch in node.launches):
            node.launches.append(_native_launch(session, child))

    _finalize_rollup(node)
    return node


SESSION_PREFIX = "session:"


def build_session_node(row_id: str, store: TelemetryStore, now: datetime | None = None,
                       snapshot: T3StateSnapshot | None = None) -> ThreadTelemetryNode | None:
    """Build a tree for a chat run outside T3, from ``session:<root key>``.

    The root session is the node; native child sessions (subagents) nest under
    their parent session. Returns None when the session is not in the store.
    """
    if not row_id.startswith(SESSION_PREFIX):
        return None
    sessions = store.sessions_by_key()
    root_key = row_id[len(SESSION_PREFIX):]
    if root_key not in sessions:
        return None
    snap = snapshot if snapshot is not None else T3StateSnapshot()
    bindings = store.bindings()
    store_threads = store.t3_threads()
    index = build_descendant_index(snap, sessions, bindings, store_threads=store_threads)
    ctx = {"store": store, "sessions": sessions, "bindings": index.bindings, "index": index,
           "store_threads": store_threads,
           "snapshot": snap, "syncing": store.get_meta("last_sync_at") is None, "prompts": store.first_prompts()}
    now = now or datetime.now(timezone.utc)
    ctx["now"] = now
    return _build_session_node(root_key, ctx, set(), now)


def _build_session_node(key, ctx, visited, now):
    index = ctx["index"]
    index.claim("session", key, visited)
    session = ctx["sessions"][key]
    store = ctx["store"]
    native = _native_status(store, key, session, now)
    # "recent" keeps the earlier write-recency heuristic; a stale unfinished turn reads as idle.
    status = "running" if native in ("running", "recent") else native if native in ("completed", "failed") else "idle"
    steps, fields, metrics = _own_data([key], ctx, status == "running")
    model = session.model or next((step.model for step in reversed(steps) if step.model), None) or "unknown"
    node = ThreadTelemetryNode(
        thread_id=SESSION_PREFIX + key, title=session_title(session, ctx["prompts"].get(key)), driver=session.provider,
        provider_instance_id=None, provider=session.provider,
        model=model,
        thinking_level=normalize_reasoning_level(session.reasoning_level) or extract_model_reasoning_level(model),
        updated_at=session.last_ts, status=status,
        native_id=session.native_id, active_provider_thread_id=session.native_id,
        store_state="syncing" if ctx["syncing"] else "ready", steps=steps, combined_steps=list(steps),
        self_metrics=metrics, rollup_metrics=replace(metrics), **fields,
    )
    snapshot = ctx["snapshot"]
    for child_ref in index.direct_children("session", key):
        if index.is_claimed(child_ref.kind, child_ref.owner_id, visited):
            continue
        if child_ref.kind == "thread":
            child = _build_thread_node(child_ref.owner_id, snapshot, ctx, visited)
            _apply_link_metadata(child, child_ref.owner_id, child_ref.links, snapshot)
            node.subagents.append(child)
            child_session = ctx["sessions"][child_ref.native_session_keys[0]] if child_ref.native_session_keys else None
            node.launches.append(_native_launch(child_session, child))
        else:
            child_key = child_ref.owner_id
            child = _build_session_node(child_key, ctx, visited, now)
            if child.status == "idle":
                child.status = "completed"
            node.subagents.append(child)
            node.launches.append(_native_launch(ctx["sessions"][child_key], child))
    _finalize_rollup(node)
    return node


def _store_thread_parent(row) -> str | None:
    parent = row["parent_thread_id"]
    if parent and parent != row["thread_id"]:
        return parent
    root = row["root_thread_id"]
    if root and root != row["thread_id"]:
        return root
    return None


def _merged_app_threads(snapshot: T3StateSnapshot, store: TelemetryStore) -> dict[str, AppThreadRecord]:
    """Merge live snapshot threads with store-backed threads absent from the snapshot."""
    store_threads = store.t3_threads()
    merged: dict[str, AppThreadRecord] = {}
    for tid, app in snapshot.threads.items():
        if app.deleted_at is not None:
            continue
        row = store_threads.get(tid)
        row_host = row["host"] if row is not None and "host" in row.keys() else None
        merged[tid] = replace(app, host=row_host) if row_host and app.host is None else app
    missing_ids = [tid for tid in store_threads if tid not in snapshot.threads]
    if not missing_ids:
        return merged

    sessions = store.sessions_by_key()
    sessions_by_thread: dict[str, list] = defaultdict(list)
    for session_key, tid in store.bindings().items():
        session = sessions.get(session_key)
        if session is not None and tid in store_threads and tid not in snapshot.threads:
            sessions_by_thread[tid].append(session)
    for bound in sessions_by_thread.values():
        bound.sort(key=lambda s: (s.last_ts or "", s.session_key), reverse=True)

    for tid in missing_ids:
        row = store_threads[tid]
        row_keys = set(row.keys())
        bound = sessions_by_thread.get(tid, ())
        model = next((s.model for s in bound if s.model), None)
        thinking = next(
            (
                normalize_reasoning_level(s.reasoning_level) or extract_model_reasoning_level(s.model)
                for s in bound
                if s.reasoning_level or s.model
            ),
            None,
        )
        updated_at = (
            row["updated_at"]
            or next((s.last_ts for s in bound if s.last_ts), None)
            or row["created_at"]
        )
        merged[tid] = AppThreadRecord(
            thread_id=tid,
            project_id=None,
            title=row["title"] or "",
            default_provider=row["driver"] or (bound[0].provider if bound else ""),
            provider_instance_id=row["provider_instance_id"],
            model=model,
            thinking_level=thinking,
            active_provider_thread_id=None,
            parent_thread_id=_store_thread_parent(row),
            root_thread_id=row["root_thread_id"],
            relationship_to_parent=None,
            created_at=row["created_at"],
            updated_at=updated_at,
            archived_at=row["archived_at"] if "archived_at" in row_keys else None,
            deleted_at=row["deleted_at"] if "deleted_at" in row_keys else None,
            settled_at=row["settled_at"] if "settled_at" in row_keys else None,
            settled_override=row["settled_override"] if "settled_override" in row_keys else None,
            unsettled_at=row["unsettled_at"] if "unsettled_at" in row_keys else None,
            snoozed_until=row["snoozed_until"] if "snoozed_until" in row_keys else None,
            host=(row["host"] if "host" in row_keys else None) or next((s.host for s in bound if s.host), None),
        )
    return merged


def list_root_threads(snapshot: T3StateSnapshot, store: TelemetryStore) -> list[AppThreadRecord]:
    """Return non-deleted root app threads from the live snapshot and persisted store."""
    merged = _merged_app_threads(snapshot, store)
    roots = [t for t in merged.values() if t.parent_thread_id is None and t.deleted_at is None]
    roots.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
    return roots


def resolve_thread_id(snapshot: T3StateSnapshot, store: TelemetryStore, query: str | None = None) -> str | None:
    """Resolve a thread ID across the live snapshot and persisted store."""
    merged = _merged_app_threads(snapshot, store)
    if not merged:
        return None

    if query is None or query.strip() == "":
        roots = [t for t in merged.values() if t.parent_thread_id is None and t.deleted_at is None]
        candidates = roots or list(merged.values())
        candidates.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
        return candidates[0].thread_id

    raw_q = query.strip()
    q = raw_q.lower()

    if raw_q in merged:
        return raw_q

    prefix_matches = [t for t in merged.values() if t.thread_id.lower().startswith(q)]
    if prefix_matches:
        prefix_matches.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
        return prefix_matches[0].thread_id

    for pt in snapshot.provider_threads.values():
        if pt.native_id and pt.native_id.lower().startswith(q) and pt.thread_id in merged:
            return pt.thread_id

    sessions = store.sessions_by_key()
    for session_key, tid in store.bindings().items():
        if tid not in merged:
            continue
        session = sessions.get(session_key)
        if session and session.native_id and session.native_id.lower().startswith(q):
            return tid

    title_matches = [t for t in merged.values() if q in (t.title or "").lower()]
    if title_matches:
        title_matches.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
        return title_matches[0].thread_id

    return None


def resolve_thread_node(snapshot: T3StateSnapshot, store: TelemetryStore, query: str | None = None) -> ThreadTelemetryNode | None:
    """Resolve a query against the snapshot and store, then build its node."""
    thread_id = resolve_thread_id(snapshot, store, query)
    return build_thread_node(thread_id, snapshot, store) if thread_id is not None else None


def list_root_nodes(snapshot: T3StateSnapshot, store: TelemetryStore, limit: int = 20) -> list[ThreadTelemetryNode]:
    """Build non-deleted root nodes in most recently updated order."""
    roots = list_root_threads(snapshot, store)
    return [build_thread_node(t.thread_id, snapshot, store) for t in roots[:limit]]
