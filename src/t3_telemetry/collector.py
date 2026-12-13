"""Discover native telemetry and incrementally ingest it into the store."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Callable

from t3_telemetry import paths
from t3_telemetry.db_agy import read_agy_cli_names, read_agy_conversation
from t3_telemetry.db_t3 import T3StateSnapshot
from t3_telemetry.quota_log import ingest_quota_files
from t3_telemetry.sources.antigravity import parse_antigravity_conversation
from t3_telemetry.sources.claude import parse_claude_file
from t3_telemetry.sources.codex import parse_codex_file
from t3_telemetry.store import SessionRecord, TelemetryStore, utc_iso
from t3_telemetry.t3_mirror import mirror_t3_graph


@dataclass(slots=True)
class SourceRoots:
    claude_projects: Path
    codex_dirs: list[Path]
    antigravity_dirs: list[Path]
    t3_dir: Path


def default_roots(t3_dir: Path) -> SourceRoots:
    claude = paths.claude_home()
    codex = paths.codex_home()
    t3_dir = Path(t3_dir)
    agy = list((t3_dir / "providers" / "antigravity").glob("*/antigravity-acp/conversations"))
    agy.extend(app / "conversations" for app in paths.antigravity_app_dirs())
    agy.append(paths.antigravity_cli_dir() / "conversations")
    return SourceRoots(claude / "projects", [codex / "sessions", codex / "archived_sessions"], agy, t3_dir)


@dataclass(slots=True)
class SyncStats:
    files_seen: int = 0
    files_read: int = 0
    steps_written: int = 0
    errors: int = 0
    wrote_data: bool = False


class Collector:
    def __init__(self, store: TelemetryStore, roots: SourceRoots, reader: Callable = read_agy_conversation,
                 agy_cli_dir: Path | None = None, host: str | None = None):
        self.store = store
        self._last_mirrored_snapshot: T3StateSnapshot | None = None
        self.roots = roots
        self.reader = reader
        self.host = paths.local_host(host)
        # Folders outside T3 that keep their own conversation_summaries.db index of titles.
        native = [root.parent for root in roots.antigravity_dirs
                  if root.name == "conversations" and root.parent.name != "antigravity-acp"]
        # Defaults to the CLI folder named among the roots, so a test's roots never read the real one.
        cli = paths.antigravity_cli_dir()
        self.agy_cli_dir = agy_cli_dir or (cli if cli in native else next(iter(native), None))
        self.agy_name_dirs = list(dict.fromkeys(([self.agy_cli_dir] if self.agy_cli_dir else []) + native))

    def _name_agy_cli_sessions(self) -> bool:
        """Return whether missing Antigravity session titles or workspaces were filled."""
        names: dict[str, tuple[str | None, str | None]] = {}
        for folder in reversed(self.agy_name_dirs):  # the CLI index wins on a shared ID
            names.update(read_agy_cli_names(folder))
        if not names:
            return False
        updates = [
            SessionRecord(
                session.session_key,
                session.provider,
                session.native_id,
                title=title,
                cwd=cwd,
                host=self.host,
            )
            for session in self.store.sessions()
            if session.provider == "antigravity" and not session.title and not session.cwd
            and session.host in (None, self.host) and session.native_id in names
            for title, cwd in [names[session.native_id]]
        ]
        if updates:
            self.store.upsert_sessions(updates)
        return bool(updates)

    def _antigravity_dirs(self) -> list[Path]:
        t3_agy = (self.roots.t3_dir / "providers" / "antigravity").glob("*/antigravity-acp/conversations")
        return list(dict.fromkeys([*self.roots.antigravity_dirs, *t3_agy]))

    def sync(self, snapshot: T3StateSnapshot | None = None,
             progress: Callable[[int, int], None] | None = None) -> SyncStats:
        """Ingest new or changed session files. ``progress(done, total)`` is called once per file."""
        stats = SyncStats()
        sessions = self.store.sessions()
        models = {s.session_key: s.model for s in sessions}
        reasoning_levels = {s.session_key: s.reasoning_level for s in sessions}
        speeds = {s.session_key: s.speed for s in sessions}
        files = [(p, "claude") for p in self.roots.claude_projects.glob("*/*.jsonl")]
        files.extend((p, "claude") for p in self.roots.claude_projects.glob("*/*/subagents/agent-*.jsonl"))
        for root in self.roots.codex_dirs:
            files.extend((p, "codex") for p in root.rglob("rollout-*.jsonl"))
        agy_dirs = self._antigravity_dirs()
        for root in agy_dirs:
            files.extend((p, "antigravity") for p in root.glob("*.db"))
        files = list(dict.fromkeys(files))
        for index, (path, provider) in enumerate(files, 1):
            if progress is not None:
                progress(index, len(files))
            stats.files_seen += 1
            try:
                stat = path.stat()
                size, mtime, inode = stat.st_size, stat.st_mtime_ns, stat.st_ino
                if provider == "antigravity":
                    wal = Path(f"{path}-wal")
                    try:
                        wal_stat = wal.stat()
                    except FileNotFoundError:
                        pass
                    else:
                        size += wal_stat.st_size
                        mtime = max(mtime, wal_stat.st_mtime_ns)
                previous = self.store.get_file_state(path)
                same_inode = previous is not None and (previous[3] is None or previous[3] == inode)
                if previous and previous[:2] == (size, mtime) and same_inode:
                    continue
                offset = previous[2] if previous and same_inode and size >= previous[2] else 0
                if provider == "claude":
                    key = self.store.get_file_session_key(path)
                    result = parse_claude_file(
                        path, offset, turn_id=self.store.last_turn_id(key) if offset else None,
                        reasoning_level=reasoning_levels.get(key) if offset else None,
                    )
                elif provider == "codex":
                    key = self.store.get_file_session_key(path) if offset else None
                    session_id = key.removeprefix("codex:") if key and key.startswith("codex:") else None
                    result = parse_codex_file(
                        path, offset, session_id, model=models.get(key),
                        reasoning_level=reasoning_levels.get(key), speed=speeds.get(key),
                    )
                else:
                    result = parse_antigravity_conversation(path.stem, self.roots.t3_dir, reader=self.reader)
                for session in result.sessions:
                    if session.host is None:
                        session.host = self.host
                self.store.commit_file_batch(path, provider, size, mtime, result, inode=inode)
                # Binding inference and step backfill also depend on the stored native data.
                self._last_mirrored_snapshot = None
                models.update((s.session_key, s.model) for s in result.sessions if s.model is not None)
                reasoning_levels.update(
                    (s.session_key, s.reasoning_level) for s in result.sessions if s.reasoning_level is not None
                )
                speeds.update((s.session_key, s.speed) for s in result.sessions if s.speed is not None)
                stats.files_read += 1
                stats.wrote_data = True
                stats.steps_written += len(result.steps)
            except (OSError, sqlite3.Error, ValueError, json.JSONDecodeError):
                stats.errors += 1
        # Antigravity files carry no origin; their folder says whether T3 or the agy CLI wrote them.
        # The Antigravity app's own folders stay unknown.
        t3_providers = (self.roots.t3_dir / "providers").resolve()
        for root in agy_dirs:
            resolved = root.resolve()
            if resolved.is_relative_to(t3_providers):
                origin = "t3"
            elif self.agy_cli_dir is None or root.parent == self.agy_cli_dir:
                origin = "cli"
            else:
                continue
            if self.store.mark_origin_under(root, origin):
                stats.wrote_data = True
        if self._name_agy_cli_sessions():
            stats.wrote_data = True
        if snapshot is not None and snapshot is not self._last_mirrored_snapshot:
            mirror_t3_graph(self.store, snapshot, host=self.host)
            self._last_mirrored_snapshot = snapshot
            stats.wrote_data = True
        try:
            if ingest_quota_files(self.store, self.roots.t3_dir, self.roots.codex_dirs) > 0:
                stats.wrote_data = True
        except (OSError, sqlite3.Error):
            stats.errors += 1
        if stats.wrote_data or self.store.get_meta("last_sync_at") is None:
            self.store.set_meta("last_sync_at", utc_iso(datetime.now(timezone.utc)))
        return stats
