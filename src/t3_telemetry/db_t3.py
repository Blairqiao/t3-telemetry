"""T3 statev2.sqlite reader for orchestration projections."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from t3_telemetry.models import (
    AppThreadRecord,
    ProviderRunRecord,
    ProviderThreadRecord,
    ProviderTurnRecord,
    SubagentLinkRecord,
    normalize_speed,
)
from t3_telemetry import paths
from t3_telemetry.reasoning import normalize_reasoning_level

# Bounds for message text associated with provider turns.
CONTEXT_ID_CHUNK = 500  # well under SQLite's default 999 bound-variable limit


def _usage_counts(usage: dict) -> tuple[int, int, int, int, int]:
    cache_read = int(usage.get("cachedInputTokens") or 0)
    cache_creation = int(usage.get("cacheCreationTokens") or 0)
    uncached = max(0, int(usage.get("inputTokens") or 0) - cache_read - cache_creation)
    output = int(usage.get("outputTokens") or 0)
    thinking = int(usage.get("reasoningTokens") or usage.get("reasoningOutputTokens") or 0)
    return uncached, cache_read, cache_creation, output, thinking


def sqlite_file_stamp(db_path: Path | str) -> tuple[int, int, int, int] | None:
    """Return the main database and WAL modification stamps."""
    try:
        main = Path(db_path).stat()
    except OSError:
        return None
    try:
        wal = Path(f"{db_path}-wal").stat()
        wal_stamp = (wal.st_mtime_ns, wal.st_size)
    except OSError:
        wal_stamp = (0, 0)
    return (main.st_mtime_ns, main.st_size, *wal_stamp)


def connect_readonly_sqlite(db_path: Path | str) -> sqlite3.Connection:
    """Open a read-only SQLite connection using URI mode.

    ``as_uri`` percent-encodes the path: a raw ``?``, ``#`` or ``%`` in a folder name
    would otherwise be read as URI syntax and open the wrong file or fail.
    """
    return sqlite3.connect(paths.readonly_uri(db_path), uri=True, timeout=1.0)


def parse_iso_duration(started_at: str | None, completed_at: str | None) -> float:
    """Calculate duration in seconds between two ISO-8601 timestamps."""
    if not started_at or not completed_at:
        return 0.0
    try:
        s_str = started_at.replace("Z", "+00:00")
        c_str = completed_at.replace("Z", "+00:00")
        dt_start = datetime.fromisoformat(s_str)
        dt_end = datetime.fromisoformat(c_str)
        diff = (dt_end - dt_start).total_seconds()
        return max(0.0, float(diff))
    except Exception:
        return 0.0


@dataclass(slots=True)
class T3StateSnapshot:
    """In-memory snapshot of orchestration projections from statev2.sqlite."""

    threads: dict[str, AppThreadRecord] = field(default_factory=dict)
    provider_threads: dict[str, ProviderThreadRecord] = field(default_factory=dict)
    provider_turns_by_thread: dict[str, list[ProviderTurnRecord]] = field(default_factory=dict)
    subagents_by_parent: dict[str, list[SubagentLinkRecord]] = field(default_factory=dict)
    provider_threads_by_thread: dict[str, list[ProviderThreadRecord]] = field(default_factory=dict)
    runs_by_thread: dict[str, list[ProviderRunRecord]] = field(default_factory=dict)
    # Soft-deleted app threads (thread_id -> deleted_at). Kept out of ``threads`` so
    # nothing renders them, but mirrored so the store stops treating them as live.
    deleted_threads: dict[str, str] = field(default_factory=dict)

    def get_provider_thread(self, thread_id: str) -> ProviderThreadRecord | None:
        """Get the active provider thread for an app thread, or latest available."""
        app_thread = self.threads.get(thread_id)
        if app_thread and app_thread.active_provider_thread_id:
            pt = self.provider_threads.get(app_thread.active_provider_thread_id)
            if pt is not None:
                return pt
        pts = self.provider_threads_by_thread.get(thread_id, [])
        if pts:
            return pts[-1]
        return None


def _extract_thinking_level(options: object) -> str | None:
    keys = ("thinking_level", "thought_level", "reasoningEffort", "effort")
    if isinstance(options, dict):
        candidates = (options.get(key) for key in keys)
    elif isinstance(options, list):
        candidates = (opt.get("value") for opt in options if isinstance(opt, dict) and opt.get("id") in keys)
    else:
        return None
    for value in candidates:
        level = normalize_reasoning_level(value)
        if level is not None:
            return level
    return None


def _normalize_fast_mode(value: object) -> str | None:
    if isinstance(value, bool):
        return "fast" if value else "standard"
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower == "true":
            return "fast"
        if lower == "false":
            return "standard"
    return None


def _extract_speed(options: object) -> tuple[str | None, bool]:
    """Return (speed, conflicted) from T3 modelSelection.options."""
    tiers: set[str] = set()
    if isinstance(options, dict):
        items = list(options.items())
    elif isinstance(options, list):
        items = [
            (opt.get("id"), opt.get("value"))
            for opt in options
            if isinstance(opt, dict)
        ]
    else:
        return None, False

    for key, value in items:
        if key in ("serviceTier", "service_tier"):
            tier = normalize_speed(value)
            if tier is not None:
                tiers.add(tier)
        elif key in ("fastMode", "fast_mode"):
            tier = _normalize_fast_mode(value)
            if tier is not None:
                tiers.add(tier)

    if len(tiers) > 1:
        return None, True
    if len(tiers) == 1:
        return next(iter(tiers)), False
    return None, False


def read_t3_state(t3_dir: Path | str) -> T3StateSnapshot:
    """Read statev2.sqlite from t3_dir into T3StateSnapshot."""
    base_path = Path(t3_dir)
    if base_path.is_file() and (base_path.name == "statev2.sqlite" or base_path.suffix in (".sqlite", ".db")):
        db_path = base_path
    else:
        db_path = base_path / "statev2.sqlite"

    if not db_path.is_file():
        return T3StateSnapshot()

    snapshot = T3StateSnapshot()

    conn = connect_readonly_sqlite(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()

        # Check existing tables
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cur.fetchall()}

        # 1. orchestration_v2_projection_threads
        if "orchestration_v2_projection_threads" in tables:
            cur.execute("""
                SELECT thread_id, project_id, title, default_provider, runtime_mode,
                       interaction_mode, active_provider_thread_id, created_at, updated_at,
                       archived_at, deleted_at, payload_json, provider_instance_id
                FROM orchestration_v2_projection_threads
                WHERE deleted_at IS NULL
            """)
            for row in cur:
                thread_id = row["thread_id"]
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                except Exception:
                    payload = {}

                model_selection = payload.get("modelSelection") or {}
                model = model_selection.get("model")
                options = model_selection.get("options")
                thinking_level = _extract_thinking_level(options)

                lineage = payload.get("lineage") or {}
                parent_thread_id = lineage.get("parentThreadId")
                root_thread_id = lineage.get("rootThreadId")
                relationship_to_parent = lineage.get("relationshipToParent")

                app_record = AppThreadRecord(
                    thread_id=thread_id,
                    project_id=row["project_id"],
                    title=row["title"] or "",
                    default_provider=row["default_provider"] or "",
                    provider_instance_id=row["provider_instance_id"] or payload.get("providerInstanceId"),
                    model=model,
                    thinking_level=thinking_level,
                    active_provider_thread_id=row["active_provider_thread_id"],
                    parent_thread_id=parent_thread_id,
                    root_thread_id=root_thread_id,
                    relationship_to_parent=relationship_to_parent,
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    archived_at=row["archived_at"] or payload.get("archivedAt"),
                    deleted_at=row["deleted_at"],
                    settled_at=payload.get("settledAt"),
                    settled_override=payload.get("settledOverride"),
                    unsettled_at=payload.get("unsettledAt"),
                    snoozed_until=payload.get("snoozedUntil"),
                )
                snapshot.threads[thread_id] = app_record

            cur.execute("""
                SELECT thread_id, deleted_at
                FROM orchestration_v2_projection_threads
                WHERE deleted_at IS NOT NULL
            """)
            snapshot.deleted_threads = {row["thread_id"]: row["deleted_at"] for row in cur}

        if "orchestration_v2_projection_runs" in tables:
            cur.execute("""
                SELECT run_id, thread_id, provider_thread_id, ordinal,
                       requested_at, completed_at, payload_json
                FROM orchestration_v2_projection_runs
                ORDER BY ordinal ASC
            """)
            for row in cur:
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                except (ValueError, TypeError):
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                model_selection = payload.get("modelSelection")
                if not isinstance(model_selection, dict):
                    model_selection = {}
                run_speed, run_speed_conflict = _extract_speed(model_selection.get("options"))
                raw_root_node = payload.get("rootNodeId")
                root_node_id = raw_root_node if isinstance(raw_root_node, str) and raw_root_node else None
                raw_active_attempt = payload.get("activeAttemptId")
                active_attempt_id = raw_active_attempt if isinstance(raw_active_attempt, str) and raw_active_attempt else None
                run = ProviderRunRecord(
                    run_id=row["run_id"],
                    thread_id=row["thread_id"],
                    provider_thread_id=row["provider_thread_id"],
                    ordinal=row["ordinal"],
                    requested_at=row["requested_at"] or payload.get("requestedAt") or payload.get("startedAt"),
                    completed_at=row["completed_at"] or payload.get("completedAt"),
                    model=model_selection.get("model"),
                    thinking_level=_extract_thinking_level(model_selection.get("options")),
                    speed=run_speed,
                    speed_conflict=run_speed_conflict,
                    root_node_id=root_node_id,
                    active_attempt_id=active_attempt_id,
                )
                snapshot.runs_by_thread.setdefault(run.thread_id, []).append(run)

        attempt_to_run: dict[str, str] = {}
        if "orchestration_v2_projection_run_attempts" in tables:
            attempt_cols = {info[1] for info in cur.execute("PRAGMA table_info(orchestration_v2_projection_run_attempts)")}
            if {"attempt_id", "run_id"} <= attempt_cols:
                for row in cur.execute(
                    "SELECT attempt_id, run_id FROM orchestration_v2_projection_run_attempts WHERE run_id IS NOT NULL"
                ):
                    if row["attempt_id"] and row["run_id"]:
                        attempt_to_run[row["attempt_id"]] = row["run_id"]

        node_to_run: dict[str, str] = {}
        if "orchestration_v2_projection_nodes" in tables:
            node_cols = {info[1] for info in cur.execute("PRAGMA table_info(orchestration_v2_projection_nodes)")}
            if {"node_id", "run_id"} <= node_cols:
                for row in cur.execute(
                    "SELECT node_id, run_id FROM orchestration_v2_projection_nodes WHERE run_id IS NOT NULL"
                ):
                    if row["node_id"] and row["run_id"]:
                        node_to_run[row["node_id"]] = row["run_id"]

        # 2. orchestration_v2_projection_provider_threads
        if "orchestration_v2_projection_provider_threads" in tables:
            cur.execute("""
                SELECT provider_thread_id, thread_id, owner_node_id, provider, status,
                       updated_at, payload_json, driver, provider_instance_id
                FROM orchestration_v2_projection_provider_threads
            """)
            for row in cur:
                pt_id = row["provider_thread_id"]
                th_id = row["thread_id"]
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                except Exception:
                    payload = {}

                driver = row["driver"] or payload.get("driver") or row["provider"] or ""
                prov_inst = row["provider_instance_id"] or payload.get("providerInstanceId") or ""
                native_ref = payload.get("nativeThreadRef") or {}
                native_id = native_ref.get("nativeId")

                context_usage = payload.get("contextUsage") or {}
                used_tokens = context_usage.get("usedTokens")
                max_tokens = context_usage.get("maxTokens")

                pt_record = ProviderThreadRecord(
                    provider_thread_id=pt_id,
                    thread_id=th_id,
                    driver=driver,
                    provider_instance_id=prov_inst,
                    native_id=native_id,
                    status=row["status"] or "idle",
                    used_tokens=int(used_tokens) if used_tokens is not None else None,
                    max_tokens=int(max_tokens) if max_tokens is not None else None,
                    updated_at=row["updated_at"],
                )
                snapshot.provider_threads[pt_id] = pt_record
                if th_id:
                    snapshot.provider_threads_by_thread.setdefault(th_id, []).append(pt_record)

        # 3. orchestration_v2_projection_provider_turns
        if "orchestration_v2_projection_provider_turns" in tables:
            turn_cols = {info[1] for info in cur.execute("PRAGMA table_info(orchestration_v2_projection_provider_turns)")}
            attempt_select = "run_attempt_id" if "run_attempt_id" in turn_cols else "NULL AS run_attempt_id"
            cur.execute(f"""
                SELECT provider_turn_id, thread_id, provider_thread_id, node_id, {attempt_select}, ordinal,
                       status, started_at, completed_at, payload_json
                FROM orchestration_v2_projection_provider_turns
                ORDER BY ordinal ASC
            """)
            for row in cur:
                th_id = row["thread_id"]
                started_at = row["started_at"]
                completed_at = row["completed_at"]
                duration = parse_iso_duration(started_at, completed_at)

                try:
                    payload = json.loads(row["payload_json"] or "{}")
                except Exception:
                    payload = {}

                native_ref = payload.get("nativeTurnRef") or {}
                driver = native_ref.get("driver") or ""
                native_turn_id = native_ref.get("nativeId")

                model_selection = payload.get("modelSelection")
                if not isinstance(model_selection, dict):
                    model_selection = {}
                raw_turn_model = model_selection.get("model") or payload.get("model")
                turn_model = raw_turn_model if isinstance(raw_turn_model, str) and raw_turn_model.strip() else None
                turn_speed, turn_speed_conflict = _extract_speed(model_selection.get("options"))
                raw_attempt_id = row["run_attempt_id"] or payload.get("runAttemptId")
                turn_run_attempt_id = raw_attempt_id if isinstance(raw_attempt_id, str) and raw_attempt_id else None
                raw_run_id = payload.get("runId")
                turn_run_id = raw_run_id if isinstance(raw_run_id, str) and raw_run_id else None
                if turn_run_id is None and turn_run_attempt_id:
                    turn_run_id = attempt_to_run.get(turn_run_attempt_id)
                if turn_run_id is None and row["node_id"]:
                    turn_run_id = node_to_run.get(row["node_id"])

                token_usage = payload.get("tokenUsage") or {}
                used_tokens = token_usage.get("usedTokens")
                max_tokens = token_usage.get("maxTokens")

                turn_token_usage = payload.get("turnTokenUsage")
                usage_provenance = "unavailable"
                usage_status = "unavailable"
                input_tokens = 0
                cache_read = 0
                cache_creation = 0
                output_tokens = 0
                thinking = 0
                response_tokens = 0

                if turn_token_usage is not None and isinstance(turn_token_usage, dict):
                    raw_status = turn_token_usage.get("usageStatus", "unavailable")
                    if raw_status != "unavailable":
                        usage_status = raw_status
                        usage_provenance = "exact"
                        input_tokens, cache_read, cache_creation, output_tokens, thinking = _usage_counts(turn_token_usage)
                        response_tokens = max(0, output_tokens - thinking)
                    else:
                        # turnTokenUsage explicitly unavailable, check fallback for non-antigravity
                        if driver != "antigravity" and (token_usage.get("inputTokens") or token_usage.get("outputTokens")):
                            input_tokens, cache_read, cache_creation, output_tokens, thinking = _usage_counts(token_usage)
                            response_tokens = max(0, output_tokens - thinking)
                            usage_status = "complete"
                            usage_provenance = "cumulative_fallback"
                        else:
                            usage_status = "unavailable"
                            usage_provenance = "unavailable"
                else:
                    # turnTokenUsage absent, fallback to tokenUsage if non-antigravity
                    if driver != "antigravity" and (token_usage.get("inputTokens") or token_usage.get("outputTokens")):
                        input_tokens, cache_read, cache_creation, output_tokens, thinking = _usage_counts(token_usage)
                        response_tokens = max(0, output_tokens - thinking)
                        usage_status = "complete"
                        usage_provenance = "cumulative_fallback"
                    else:
                        usage_status = "unavailable"
                        usage_provenance = "unavailable"

                turn_record = ProviderTurnRecord(
                    provider_turn_id=row["provider_turn_id"],
                    thread_id=th_id,
                    provider_thread_id=row["provider_thread_id"],
                    driver=driver,
                    native_turn_id=native_turn_id,
                    ordinal=row["ordinal"],
                    status=row["status"] or "completed",
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_seconds=duration,
                    used_tokens=int(used_tokens) if used_tokens is not None else None,
                    max_tokens=int(max_tokens) if max_tokens is not None else None,
                    input_tokens=input_tokens,
                    cache_read_tokens=cache_read,
                    cache_creation_tokens=cache_creation,
                    thinking_tokens=thinking,
                    response_tokens=response_tokens,
                    output_tokens=output_tokens,
                    usage_status=usage_status,
                    usage_provenance=usage_provenance,
                    node_id=row["node_id"],
                    model=turn_model,
                    speed=turn_speed,
                    run_id=turn_run_id,
                    speed_conflict=turn_speed_conflict,
                    run_attempt_id=turn_run_attempt_id,
                )
                snapshot.provider_turns_by_thread.setdefault(th_id, []).append(turn_record)

        # 4. orchestration_v2_projection_subagents
        if "orchestration_v2_projection_subagents" in tables:
            cur.execute("""
                SELECT subagent_id, thread_id, parent_node_id, provider, provider_thread_id,
                       child_thread_id, origin, status, started_at, completed_at, updated_at,
                       payload_json, driver, provider_instance_id
                FROM orchestration_v2_projection_subagents
            """)
            for row in cur:
                parent_th_id = row["thread_id"]
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                except Exception:
                    payload = {}

                child_th_id = row["child_thread_id"] or payload.get("childThreadId")
                title = payload.get("title") or ""
                model = payload.get("model") or (payload.get("modelSelection") or {}).get("model")
                driver = row["driver"] or payload.get("driver") or row["provider"] or ""
                status = row["status"] or payload.get("status") or "completed"
                origin = row["origin"] or payload.get("origin") or "app_owned"
                prov_inst = row["provider_instance_id"] or payload.get("providerInstanceId")

                started_at = row["started_at"] or payload.get("startedAt")
                completed_at = row["completed_at"] or payload.get("completedAt")
                duration = parse_iso_duration(started_at, completed_at)

                sub_record = SubagentLinkRecord(
                    subagent_id=row["subagent_id"],
                    parent_thread_id=parent_th_id,
                    child_thread_id=child_th_id,
                    driver=driver,
                    provider_instance_id=prov_inst,
                    model=model,
                    title=title,
                    status=status,
                    origin=origin,
                    run_id=payload.get("runId"),
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_seconds=duration,
                )
                snapshot.subagents_by_parent.setdefault(parent_th_id, []).append(sub_record)

    finally:
        conn.close()

    return snapshot
