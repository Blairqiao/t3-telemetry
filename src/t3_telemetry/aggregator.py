"""Subagent and delegation tree aggregator for T3 Code & Antigravity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from t3_telemetry.db_t3 import T3StateSnapshot
from t3_telemetry.models import (
    ConversationTelemetry,
    NativeLaunchRecord,
    SubagentLaunch,
    SubagentLinkRecord,
    ThreadTelemetryNode,
)
from t3_telemetry.providers import provider_key

if TYPE_CHECKING:
    from t3_telemetry.store import SessionRecord

OwnerKind = Literal["thread", "session"]
OwnerKey = tuple[OwnerKind, str]


@dataclass(frozen=True, slots=True)
class DirectChildRef:
    """One reconciled immediate child of a thread or native session."""

    kind: OwnerKind
    owner_id: str  # thread_id when kind == "thread", session_key when kind == "session"
    links: tuple[SubagentLinkRecord, ...] = ()
    from_lineage: bool = False
    native_session_keys: tuple[str, ...] = ()


@dataclass(slots=True)
class _ChildAcc:
    kind: OwnerKind
    owner_id: str
    links: list[SubagentLinkRecord] = field(default_factory=list)
    from_lineage: bool = False
    native_session_keys: list[str] = field(default_factory=list)


def effective_session_bindings(
    snapshot: T3StateSnapshot,
    bindings: dict[str, str],
) -> dict[str, str]:
    """Return session_key -> thread_id bindings, filling unmirrored snapshot provider threads."""
    merged = dict(bindings)
    for pt in snapshot.provider_threads.values():
        if not pt.thread_id or not pt.native_id or pt.native_id.startswith("pending:"):
            continue
        provider = provider_key(pt.driver, pt.provider_instance_id)
        if provider is None:
            continue
        app = snapshot.threads.get(pt.thread_id)
        if app is not None and app.deleted_at is not None:
            continue
        merged.setdefault(f"{provider}:{pt.native_id}", pt.thread_id)
    return merged


@dataclass(slots=True)
class DescendantIndex:
    """Precomputed indexes for deterministic, alias-reconciled child traversal."""

    snapshot: T3StateSnapshot
    sessions: dict[str, SessionRecord]
    bindings: dict[str, str]
    sessions_by_thread: dict[str, list[str]]
    lineage_by_parent: dict[str, list[str]]
    native_children_by_parent: dict[str, list[str]]
    subagent_parents_by_child: dict[str, set[str]]
    store_threads: Mapping[str, Any] = field(default_factory=dict)

    def own_session_keys(self, kind: OwnerKind, owner_id: str) -> list[str]:
        if kind == "thread":
            return list(self.sessions_by_thread.get(owner_id, ()))
        return [owner_id] if owner_id in self.sessions else []

    def claim(self, kind: OwnerKind, owner_id: str, visited: set[OwnerKey]) -> None:
        """Mark a node and every session it owns as visited."""
        visited.add((kind, owner_id))
        for key in self.own_session_keys(kind, owner_id):
            visited.add(("session", key))

    def is_claimed(self, kind: OwnerKind, owner_id: str, visited: set[OwnerKey]) -> bool:
        if (kind, owner_id) in visited:
            return True
        if kind == "session":
            bound_tid = self.bindings.get(owner_id)
            return bound_tid is not None and ("thread", bound_tid) in visited
        return any(("session", key) in visited for key in self.own_session_keys("thread", owner_id))

    def _has_competing_owner(self, thread_id: str, kind: OwnerKind, owner_id: str) -> bool:
        app = self.snapshot.threads.get(thread_id)
        if app is not None:
            if app.deleted_at is not None:
                return True
            if app.parent_thread_id and app.parent_thread_id != thread_id:
                if kind != "thread" or app.parent_thread_id != owner_id:
                    return True
        else:
            store_row = self.store_threads.get(thread_id)
            if store_row is not None:
                store_parent = store_row["parent_thread_id"] or (
                    store_row["root_thread_id"] if store_row["root_thread_id"] != thread_id else None
                )
                if store_parent and store_parent != thread_id:
                    if kind != "thread" or store_parent != owner_id:
                        return True
        other_parents = self.subagent_parents_by_child.get(thread_id, set())
        if kind == "thread":
            other_parents = other_parents - {owner_id}
        return bool(other_parents)

    def direct_children(self, kind: OwnerKind, owner_id: str) -> list[DirectChildRef]:
        """Resolve and reconcile direct children from links, lineage, and parent_session_key."""
        entries: dict[OwnerKey, _ChildAcc] = {}

        if kind == "thread":
            thread_id = owner_id
            # 1. Subagent links (grouped per child_thread_id, deterministically ordered).
            links_by_child: dict[str, list[SubagentLinkRecord]] = defaultdict(list)
            for link in self.snapshot.subagents_by_parent.get(thread_id, ()):
                child_id = link.child_thread_id
                if not child_id or child_id == thread_id:
                    continue
                app = self.snapshot.threads.get(child_id)
                if app is not None and app.deleted_at is not None:
                    continue
                links_by_child[child_id].append(link)

            def _link_sort_key(item: tuple[str, list[SubagentLinkRecord]]) -> tuple[str, str]:
                cid, child_links = item
                started = min((l.started_at for l in child_links if l.started_at), default=None)
                if started is None:
                    app = self.snapshot.threads.get(cid)
                    started = app.created_at if app and app.created_at else ""
                return (started, cid)

            for child_id, child_links in sorted(links_by_child.items(), key=_link_sort_key):
                entries[("thread", child_id)] = _ChildAcc("thread", child_id, links=list(child_links))

            # 2. Thread lineage.
            for child_id in self.lineage_by_parent.get(thread_id, ()):
                if child_id == thread_id:
                    continue
                key: OwnerKey = ("thread", child_id)
                if key in entries:
                    entries[key].from_lineage = True
                else:
                    entries[key] = _ChildAcc("thread", child_id, from_lineage=True)

        # 3. Native parent_session_key edges.
        own_keys = self.own_session_keys(kind, owner_id)
        own_keys_set = set(own_keys)
        native_candidates: list[str] = []
        seen_candidates: set[str] = set()
        for parent_key in own_keys:
            for child_key in self.native_children_by_parent.get(parent_key, ()):
                if child_key in seen_candidates or child_key in own_keys_set:
                    continue
                seen_candidates.add(child_key)
                native_candidates.append(child_key)
        native_candidates.sort(key=lambda k: (self.sessions[k].first_ts or "", k))

        parent_bound_tid = owner_id if kind == "thread" else self.bindings.get(owner_id)
        for child_key in native_candidates:
            bound_tid = self.bindings.get(child_key)
            if bound_tid is not None:
                if bound_tid == parent_bound_tid:
                    continue
                target_key: OwnerKey = ("thread", bound_tid)
                if target_key in entries:
                    entries[target_key].native_session_keys.append(child_key)
                    continue
                if self._has_competing_owner(bound_tid, kind, owner_id):
                    continue
                entries[target_key] = _ChildAcc("thread", bound_tid, native_session_keys=[child_key])
            else:
                target_key = ("session", child_key)
                if target_key not in entries:
                    entries[target_key] = _ChildAcc("session", child_key, native_session_keys=[child_key])

        return [
            DirectChildRef(
                kind=acc.kind,
                owner_id=acc.owner_id,
                links=tuple(acc.links),
                from_lineage=acc.from_lineage,
                native_session_keys=tuple(acc.native_session_keys),
            )
            for acc in entries.values()
        ]


def build_descendant_index(
    snapshot: T3StateSnapshot,
    sessions: dict[str, SessionRecord],
    bindings: dict[str, str],
    store_threads: Mapping[str, Any] | None = None,
) -> DescendantIndex:
    """Build reusable indexes for deterministic direct-child resolution."""
    resolved_bindings = effective_session_bindings(snapshot, bindings)
    stored = dict(store_threads) if store_threads else {}
    sessions_by_thread: dict[str, list[str]] = defaultdict(list)
    for key, owner in resolved_bindings.items():
        if key in sessions:
            sessions_by_thread[owner].append(key)
    for keys in sessions_by_thread.values():
        keys.sort(key=lambda k: (sessions[k].first_ts or "", k))

    lineage_by_parent: dict[str, list[str]] = defaultdict(list)
    for thread in snapshot.threads.values():
        if thread.deleted_at is not None:
            continue
        if thread.parent_thread_id and thread.parent_thread_id != thread.thread_id:
            lineage_by_parent[thread.parent_thread_id].append(thread.thread_id)
    for tid, row in stored.items():
        if tid in snapshot.threads:
            continue
        parent_id = row["parent_thread_id"] or (
            row["root_thread_id"] if row["root_thread_id"] != tid else None
        )
        if not parent_id or parent_id == tid:
            continue
        parent_app = snapshot.threads.get(parent_id)
        if parent_app is not None and parent_app.deleted_at is not None:
            continue
        lineage_by_parent[parent_id].append(tid)

    def _lineage_created_at(cid: str) -> str:
        app = snapshot.threads.get(cid)
        if app is not None:
            return app.created_at or ""
        row = stored.get(cid)
        return (row["created_at"] or "") if row is not None else ""

    for child_ids in lineage_by_parent.values():
        child_ids.sort(key=lambda cid: (_lineage_created_at(cid), cid))

    native_children_by_parent: dict[str, list[str]] = defaultdict(list)
    for key, session in sessions.items():
        parent_key = session.parent_session_key
        if parent_key and parent_key != key:
            native_children_by_parent[parent_key].append(key)
    for child_keys in native_children_by_parent.values():
        child_keys.sort(key=lambda k: (sessions[k].first_ts or "", k))

    subagent_parents_by_child: dict[str, set[str]] = defaultdict(set)
    for parent_id, links in snapshot.subagents_by_parent.items():
        parent_app = snapshot.threads.get(parent_id)
        if parent_app is not None and parent_app.deleted_at is not None:
            continue
        for link in links:
            if link.child_thread_id and link.child_thread_id != parent_id:
                subagent_parents_by_child[link.child_thread_id].add(parent_id)

    return DescendantIndex(
        snapshot=snapshot,
        sessions=sessions,
        bindings=resolved_bindings,
        sessions_by_thread=dict(sessions_by_thread),
        lineage_by_parent=dict(lineage_by_parent),
        native_children_by_parent=dict(native_children_by_parent),
        subagent_parents_by_child=dict(subagent_parents_by_child),
        store_threads=stored,
    )


def snapshot_thread_status(snapshot: T3StateSnapshot, thread_id: str) -> str:
    """Resolve status using only the already loaded snapshot."""
    app_thread = snapshot.threads.get(thread_id)
    pt = snapshot.get_provider_thread(thread_id)
    turns = snapshot.provider_turns_by_thread.get(thread_id, [])
    active_id = (app_thread.active_provider_thread_id if app_thread else None) or (pt.provider_thread_id if pt else None) or (turns[-1].provider_thread_id if turns else None)
    if active_id and (not pt or pt.provider_thread_id != active_id):
        pt = snapshot.provider_threads.get(active_id) or pt
    base_status = pt.status if pt else "idle"
    if base_status == "running" or any(t.status == "running" for t in turns) or any(s.status == "running" for s in snapshot.subagents_by_parent.get(thread_id, [])):
        return "running"
    return base_status if base_status in ("idle", "completed", "failed", "cancelled") else "completed"


def running_root_ids(snapshot: T3StateSnapshot) -> list[str]:
    return [t.thread_id for t in snapshot.threads.values() if t.parent_thread_id is None and t.deleted_at is None and snapshot_thread_status(snapshot, t.thread_id) == "running"]


def parse_iso_timestamp(ts: str | None) -> float | None:
    """Parse ISO-8601 timestamp string into epoch float timestamp, or None."""
    if not ts:
        return None
    try:
        s = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def build_subagent_launches(
    node: ThreadTelemetryNode,
    subagent_links: list,
    snapshot: T3StateSnapshot,
    agy_telemetry: ConversationTelemetry | None,
    *,
    store_threads: Mapping[str, Any] | None = None,
) -> list[SubagentLaunch]:
    """One launch per known invocation of an immediate child, merged across Sources A/B/C.

    Identity: Source A uses ``subagent_id``, so repeated links to one child stay
    distinct. Source C uses the child conversation ID. Source B lineage has no
    invocation ID, so it falls back to the parent/child pair (``child:<id>``) and
    merges into any A or C launch that already targets that child. Times are only
    copied from records; nothing is inferred.
    """
    present = {c.thread_id for c in node.subagents}
    native_to_thread = {c.native_id: c.thread_id for c in node.subagents if c.native_id}
    status_by_id = {c.thread_id: c.status for c in node.subagents}
    launches: list[SubagentLaunch] = []
    by_id: dict[str, SubagentLaunch] = {}
    by_target: dict[str, SubagentLaunch] = {}

    def add(launch: SubagentLaunch) -> None:
        launch.child_present = bool(launch.child_thread_id and launch.child_thread_id in present)
        by_id[launch.launch_id] = launch
        if launch.child_thread_id:
            by_target.setdefault(launch.child_thread_id, launch)
        launches.append(launch)

    # Source A: app-owned or provider-native subagent records.
    for link_index, link in enumerate(subagent_links):
        launch_id = (
            f"subagent:{link.subagent_id}"
            if link.subagent_id
            else f"child:{link.child_thread_id or f'{node.thread_id}:unlinked:{link_index}'}"
        )
        if launch_id in by_id:
            continue  # same record read twice
        add(
            SubagentLaunch(
                launch_id=launch_id,
                title=link.title or "",
                origin=link.origin or "app_owned",
                status=link.status or "unknown",
                child_thread_id=link.child_thread_id,
                launched_at=link.started_at,
                launch_time_source="subagent record start" if link.started_at else None,
                sources=["A"],
            )
        )

    # Source B: thread lineage (discovery only).
    lineage_entries: list[tuple[str, str, str | None]] = [
        (th.thread_id, th.title or "", th.created_at)
        for th in snapshot.threads.values()
        if th.parent_thread_id == node.thread_id and th.thread_id != node.thread_id and th.deleted_at is None
    ]
    if store_threads:
        for tid, row in store_threads.items():
            if tid in snapshot.threads or tid == node.thread_id:
                continue
            parent_id = row["parent_thread_id"] or (
                row["root_thread_id"] if row["root_thread_id"] != tid else None
            )
            if parent_id == node.thread_id:
                lineage_entries.append((tid, row["title"] or "", row["created_at"]))
    lineage_entries.sort(key=lambda item: (item[2] or "", item[0]))
    for tid, title, created_at in lineage_entries:
        existing = by_target.get(tid)
        if existing is not None:
            if "B" not in existing.sources:
                existing.sources.append("B")
            continue
        add(
            SubagentLaunch(
                launch_id=f"child:{tid}",
                title=title,
                origin="lineage",
                status=status_by_id.get(tid, "unknown"),
                child_thread_id=tid,
                launched_at=created_at,
                launch_time_source="child thread created" if created_at else None,
                sources=["B"],
            )
        )

    # Source C: native Antigravity transcript launches.
    if agy_telemetry is not None:
        records = list(agy_telemetry.launches)
        recorded = {r.child_native_id for r in records}
        records += [
            NativeLaunchRecord(child_native_id=cid) for cid in agy_telemetry.child_native_ids if cid not in recorded
        ]
        for rec in records:
            target = native_to_thread.get(rec.child_native_id, rec.child_native_id)
            existing = by_id.get(f"native:{rec.child_native_id}") or by_target.get(target)
            if existing is not None:
                if "C" not in existing.sources:
                    existing.sources.append("C")
                existing.child_native_id = existing.child_native_id or rec.child_native_id
                if existing.parent_step_index is None:
                    existing.parent_step_index = rec.step_index
                    existing.tool_name = rec.tool_name
                # A recorded tool-call time beats a lineage proxy (child thread creation).
                if rec.launched_at and (
                    existing.launched_at is None or existing.launch_time_source == "child thread created"
                ):
                    existing.launched_at = rec.launched_at
                    existing.launch_time_source = "transcript tool call"
                if not existing.title and rec.task:
                    existing.title = rec.task
                continue
            add(
                SubagentLaunch(
                    launch_id=f"native:{rec.child_native_id}",
                    title=rec.task or "",
                    origin="native",
                    status=status_by_id.get(target, "unknown"),
                    child_thread_id=target,
                    child_native_id=rec.child_native_id,
                    launched_at=rec.launched_at,
                    launch_time_source="transcript tool call" if rec.launched_at else None,
                    parent_step_index=rec.step_index,
                    tool_name=rec.tool_name,
                    sources=["C"],
                )
            )
    return launches


def resolve_thread_id_in_snapshot(snapshot: T3StateSnapshot, query: str | None = None) -> str | None:
    """Resolve a thread ID purely from a snapshot without building telemetry."""
    if not snapshot.threads:
        return None

    if query is None or query.strip() == "":
        root_candidates = [
            t for t in snapshot.threads.values()
            if t.parent_thread_id is None and t.deleted_at is None
        ]
        if not root_candidates:
            root_candidates = [t for t in snapshot.threads.values() if t.deleted_at is None]
        if not root_candidates:
            return None

        root_candidates.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
        return root_candidates[0].thread_id

    q = query.strip().lower()

    # 1. Exact thread_id
    for t in snapshot.threads.values():
        if t.thread_id == query.strip():
            return t.thread_id

    # 2. Prefix thread_id
    matches = [t for t in snapshot.threads.values() if t.thread_id.lower().startswith(q)]
    if matches:
        matches.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
        return matches[0].thread_id

    # 3. Provider native_id match
    for pt in snapshot.provider_threads.values():
        if pt.native_id and pt.native_id.lower().startswith(q) and pt.thread_id in snapshot.threads:
            return pt.thread_id

    # 4. Title substring (case-insensitive)
    title_matches = [t for t in snapshot.threads.values() if q in (t.title or "").lower()]
    if title_matches:
        title_matches.sort(key=lambda t: t.updated_at or t.created_at or "", reverse=True)
        return title_matches[0].thread_id

    return None
