"""Attribute stored telemetry to subscription quota accounts and pools."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re

from t3_telemetry.limits import read_settings_instances
from t3_telemetry.quota_log import POOL_ALL
from t3_telemetry.store import TelemetryStore

EFFORT_SUFFIX = re.compile(r"-(minimal|low|medium|high|xhigh|tiered)$")
PoolKey = tuple[str, str, str]


def base_model(model: str | None) -> str | None:
    name = (model or "").strip().lower()
    if not name or name.startswith("<"):
        return None
    return EFFORT_SUFFIX.sub("", name) or None


def pool_for(provider: str, model: str | None) -> str:
    if provider != "antigravity":
        return POOL_ALL
    name = base_model(model) or ""
    if "argon" in name:
        return "argon"
    if name.startswith(("claude-", "gpt-")):
        return "3p"
    return "gemini"


def session_accounts(
    store: TelemetryStore, t3_dir: Path, *, agy_homes: dict[str, Path],
    home: Path, cli_dir: Path,
) -> dict[str, str]:
    agy_ids = [key for key, config in read_settings_instances(t3_dir).items()
               if config.get("driver") == "antigravity"]
    agy_hashes = {hashlib.sha256(key.encode()).hexdigest(): key for key in agy_ids}
    resolved_home = home.resolve()
    cli_account = next((key for key, path in agy_homes.items()
                        if path.expanduser().resolve() == resolved_home), None)
    if cli_account is None and len(agy_ids) == 1:
        cli_account = agy_ids[0]
    cli_dir = cli_dir.resolve()

    sessions = store.sessions_by_key()
    files = store.session_files()
    bindings = store.bindings()
    threads = store.t3_threads()
    defaults = {"claude": "claudeAgent", "codex": "codex"}
    direct = {}
    for key, source in files.items():
        session = sessions.get(key)
        if session is None:
            continue
        account = defaults.get(session.provider)
        if session.provider == "antigravity":
            path = Path(source)
            account = next((agy_hashes[part] for part in path.parts if part in agy_hashes), None)
            if account is None and path.resolve().is_relative_to(cli_dir):
                account = cli_account
        elif session.provider == "codex":
            thread = threads.get(bindings.get(key))
            instance = thread["provider_instance_id"] if thread is not None else None
            if instance and instance.startswith("codex"):
                account = instance
        if account is not None:
            direct[key] = account

    accounts = direct.copy()
    for key, session in sessions.items():
        if key in files:
            continue
        parent = session.parent_session_key
        for _ in range(5):
            if parent in direct:
                accounts[key] = direct[parent]
                break
            if parent not in sessions:
                break
            parent = sessions[parent].parent_session_key
        if key not in accounts and session.provider in defaults:
            accounts[key] = defaults[session.provider]
    return accounts


@dataclass(frozen=True, slots=True)
class Interval:
    instance_id: str
    pool: str
    win: str
    start: datetime
    end: datetime
    delta: float
    tokens: dict[tuple[str, str], int]
    cost: dict[str, float]
    unpriced: frozenset[str]
    precise: bool
