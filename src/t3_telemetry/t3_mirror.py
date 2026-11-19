"""Mirror T3 threads and provider session bindings into TelemetryStore."""

from __future__ import annotations

from datetime import datetime, timedelta
import re
from typing import TYPE_CHECKING
from urllib.parse import unquote

from t3_telemetry.providers import provider_key
from t3_telemetry.reasoning import normalize_reasoning_level
from t3_telemetry.store import SessionRecord, StepRecord, utc_iso

if TYPE_CHECKING:
    from t3_telemetry.db_t3 import T3StateSnapshot
    from t3_telemetry.store import TelemetryStore


_RUN_TOLERANCE = timedelta(seconds=5)


def _parse_timestamp(value: str | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(utc_iso(value))
    except (ValueError, OverflowError):
        return None


def _resolve_t3_reasoning(ts_utc: str, thread_id: str, snapshot: T3StateSnapshot) -> str | None:
    step_time = _parse_timestamp(ts_utc)
    if step_time is None:
        return None

    runs = getattr(snapshot, "runs_by_thread", {}).get(thread_id, [])
    known_levels = set()
    latest_match = None
    matched_level = None
    for run in runs:
        level = normalize_reasoning_level(run.thinking_level)
        if level is not None:
            known_levels.add(level)
        requested = _parse_timestamp(run.requested_at)
        if requested is None or requested - step_time > _RUN_TOLERANCE:
            continue
        if run.completed_at is not None:
            completed = _parse_timestamp(run.completed_at)
            if completed is None or step_time - completed > _RUN_TOLERANCE:
                continue
        match = (requested, run.ordinal)
        if latest_match is None or match > latest_match:
            latest_match, matched_level = match, level

    if latest_match is not None:
        return matched_level
    if len(known_levels) > 1:
        return None
    threads = snapshot.threads
    app = threads.get(thread_id) if isinstance(threads, dict) else next(
        (thread for thread in threads if thread.thread_id == thread_id), None,
    )
    return normalize_reasoning_level(getattr(app, "thinking_level", None))


def mirror_t3_graph(store: TelemetryStore, snapshot: T3StateSnapshot) -> None:
    """Mirror snapshot app threads and provider session bindings into store."""
    raw_threads = snapshot.threads.values() if isinstance(snapshot.threads, dict) else snapshot.threads
    threads = [
        {
            "thread_id": t.thread_id,
            "title": t.title,
            "parent_thread_id": t.parent_thread_id,
            "root_thread_id": t.root_thread_id,
            "driver": t.default_provider,
            "provider_instance_id": t.provider_instance_id,
            "created_at": t.created_at,
            "updated_at": t.updated_at,
        }
        for t in raw_threads
    ]

    raw_provider_threads = (
        snapshot.provider_threads.values()
        if isinstance(snapshot.provider_threads, dict)
        else snapshot.provider_threads
    )
    bindings: list[dict[str, str | None]] = []
    fallback_sessions: list[SessionRecord] = []
    fallback_steps: list[StepRecord] = []
    for pt in raw_provider_threads:
        if not pt.thread_id:
            continue
        provider = provider_key(pt.driver, pt.provider_instance_id)
        if provider is None:
            # No parser for this harness: keep its usage visible as "Other"
            # from the turn totals T3 itself recorded.
            session, steps = _fallback_session(snapshot, pt)
            if steps:
                fallback_sessions.append(session)
                fallback_steps.extend(steps)
                bindings.append({"session_key": session.session_key, "thread_id": pt.thread_id,
                                 "provider_thread_id": pt.provider_thread_id})
            continue
        if not pt.native_id or pt.native_id.startswith("pending:"):
            continue
        bindings.append({
            "session_key": f"{provider}:{pt.native_id}",
            "thread_id": pt.thread_id,
            "provider_thread_id": pt.provider_thread_id,
        })

    session_keys = set(store.sessions_by_key())
    for parent_thread_id, links in snapshot.subagents_by_parent.items():
        for link in links:
            if (
                link.origin != "provider_native"
                or provider_key(link.driver, link.provider_instance_id) != "claude"
                or not link.child_thread_id
            ):
                continue
            unquoted_id = unquote(link.subagent_id)
            if "task:" not in unquoted_id:
                continue
            agent_id = unquoted_id.rsplit("task:", 1)[1]
            candidates = [
                pt for pt in snapshot.provider_threads.values()
                if pt.thread_id == parent_thread_id
                and provider_key(pt.driver, pt.provider_instance_id) == "claude"
                and pt.native_id and not pt.native_id.startswith("pending:")
            ]
            # Native child IDs can encode their provider thread ID. Prefer that
            # direct reference over an inference from the available sessions.
            child_id = unquote(link.child_thread_id)
            referenced = [pt for pt in candidates if re.search(r"(?:^|:)" + re.escape(pt.provider_thread_id) + r"(?:$|:)", child_id)]
            matching = referenced or [
                pt for pt in candidates
                if f"claude:{pt.native_id}/agent-{agent_id}" in session_keys
            ]
            if not matching and len(candidates) == 1:
                matching = candidates
            if len(matching) != 1:
                continue
            parent_pt = matching[0]
            bindings.append({
                "session_key": f"claude:{parent_pt.native_id}/agent-{agent_id}",
                "thread_id": link.child_thread_id,
                "provider_thread_id": None,
            })

    if fallback_sessions:
        store.upsert_sessions(fallback_sessions)
        store.upsert_steps(fallback_steps)
    store.replace_t3_graph(threads, bindings)

    updates = []
    for row in store.null_reasoning_steps():
        level = _resolve_t3_reasoning(row["ts"], row["thread_id"], snapshot)
        if level is not None:
            updates.append((level, row["session_key"], row["event_id"]))
    if updates:
        store.backfill_step_reasoning(updates)


FALLBACK_PROVIDER = "other"


def _fallback_session(snapshot: T3StateSnapshot, pt) -> tuple[SessionRecord, list[StepRecord]]:
    """Build an ``other:`` session from T3's recorded turn usage for an unparsed harness."""
    app = snapshot.threads.get(pt.thread_id)
    model = getattr(app, "model", None) if app else None
    key = f"{FALLBACK_PROVIDER}:{pt.provider_thread_id}"
    steps = []
    for turn in snapshot.provider_turns_by_thread.get(pt.thread_id, []):
        if turn.provider_thread_id != pt.provider_thread_id:
            continue
        ts = turn.completed_at or turn.started_at
        total = turn.input_tokens + turn.cache_read_tokens + turn.cache_creation_tokens + turn.output_tokens
        if not ts or total <= 0:
            continue
        ts = utc_iso(ts)
        steps.append(StepRecord(
            session_key=key, event_id=turn.provider_turn_id, ts=ts, model=model,
            input_tokens=turn.input_tokens, cache_read_tokens=turn.cache_read_tokens,
            cache_creation_tokens=turn.cache_creation_tokens, output_tokens=turn.output_tokens,
            thinking_tokens=turn.thinking_tokens,
            reasoning_level=_resolve_t3_reasoning(ts, pt.thread_id, snapshot),
        ))
    steps.sort(key=lambda step: step.ts)
    session = SessionRecord(
        session_key=key, provider=FALLBACK_PROVIDER, native_id=pt.native_id or pt.provider_thread_id,
        title=app.title if app else None, model=model, origin_hint="t3",
        first_ts=steps[0].ts if steps else None, last_ts=steps[-1].ts if steps else None,
        reasoning_level=normalize_reasoning_level(getattr(app, "thinking_level", None)),
    )
    return session, steps
