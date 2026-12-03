"""Read Antigravity's five-hour and weekly quotas by running ``agy -p /usage``.

``agy`` keeps its sign-in in the macOS keychain under ``$HOME``, so each
account runs with its own HOME. T3's own Antigravity credentials are never
read; map each T3 account to an ``agy`` HOME in the config file::

    [antigravity.homes]
    antigravity_gemini_main = "~"
    antigravity_gemini_secondary = "~/.config/agent-ping/homes/agy-2"

With a single Antigravity account and no mapping, the real HOME is used.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import ctypes.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from t3_telemetry.limits import Observation, read_settings_instances
from t3_telemetry.quota_log import QuotaReading

USAGE_ARGS = ["-p", "/usage", "--output-format", "json"]
TIMEOUT_SECONDS = 30
NOOP_BROWSER = shutil.which("true") or "/usr/bin/true"
SLEEP_CHECK_INTERVAL = 5.0
AUTH_MARKERS = ("authentication required", "please visit the url to log in", "not logged in",
                "please log in", "authentication expired")
# (argv, env, cwd, timeout) -> (returncode, stdout, stderr)
Runner = Callable[[list[str], dict[str, str], str, float], tuple[int, str, str]]

_cg_lib: object | None = None
_cg_loaded = False


def is_display_asleep() -> bool:
    """Return True on macOS when the main display is asleep or the lid is closed."""
    if sys.platform != "darwin":
        return False
    global _cg_lib, _cg_loaded
    if not _cg_loaded:
        _cg_loaded = True
        try:
            path = ctypes.util.find_library("CoreGraphics")
            if path:
                cg = ctypes.cdll.LoadLibrary(path)
                cg.CGMainDisplayID.restype = ctypes.c_uint32
                cg.CGMainDisplayID.argtypes = []
                cg.CGDisplayIsAsleep.restype = ctypes.c_bool
                cg.CGDisplayIsAsleep.argtypes = [ctypes.c_uint32]
                _cg_lib = cg
        except Exception:
            _cg_lib = None
    if _cg_lib is None:
        return False
    try:
        return bool(_cg_lib.CGDisplayIsAsleep(_cg_lib.CGMainDisplayID()))
    except Exception:
        return False


_iokit_lib: object | None = None
_iokit_loaded = False


def is_on_battery() -> bool:
    """Return whether macOS reports a battery power estimate."""
    if sys.platform != "darwin":
        return False
    global _iokit_lib, _iokit_loaded
    if not _iokit_loaded:
        _iokit_loaded = True
        try:
            path = ctypes.util.find_library("IOKit")
            if path:
                lib = ctypes.cdll.LoadLibrary(path)
                lib.IOPSGetTimeRemainingEstimate.restype = ctypes.c_double
                lib.IOPSGetTimeRemainingEstimate.argtypes = []
                _iokit_lib = lib
        except Exception:
            _iokit_lib = None
    try:
        return _iokit_lib is not None and bool(_iokit_lib.IOPSGetTimeRemainingEstimate() != -2.0)
    except Exception:
        return False


def config_path() -> Path:
    """``T3_TELEMETRY_CONFIG`` or ``~/.t3-telemetry/config.toml``."""
    custom = os.environ.get("T3_TELEMETRY_CONFIG")
    return Path(custom).expanduser() if custom else Path.home() / ".t3-telemetry" / "config.toml"


def load_agy_config(path: Path | None = None) -> tuple[dict[str, Path], str | None]:
    """Return (instance -> HOME, binary override) from the config file; missing or bad file is empty."""
    try:
        data = tomllib.loads((path or config_path()).read_text())
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
        return {}, None
    section = data.get("antigravity")
    if not isinstance(section, dict):
        return {}, None
    homes = section.get("homes")
    mapping = {str(k): Path(v).expanduser() for k, v in homes.items() if isinstance(v, str)} \
        if isinstance(homes, dict) else {}
    binary = section.get("binary")
    return mapping, binary if isinstance(binary, str) and binary else None


def find_agy(override: str | None = None) -> str | None:
    if override:
        return str(Path(override).expanduser())
    from t3_telemetry.live_limits import _find_tool

    return _find_tool("agy")


def subprocess_runner(argv: list[str], env: dict[str, str], cwd: str, timeout: float) -> tuple[int, str, str]:
    proc = subprocess.run(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def _unlock_keychain(home: Path) -> None:
    """Unlock a per-HOME keychain made with an empty password (as agent-ping does); it relocks on reboot."""
    keychain = home / "Library" / "Keychains" / "login.keychain-db"
    if not keychain.exists():
        return
    try:
        subprocess.run(["security", "unlock-keychain", "-p", "", str(keychain)],
                       env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
                       capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        pass


def _bucket_field(bucket: dict, snake: str, camel: str):
    return bucket[snake] if snake in bucket else bucket.get(camel)


def _bucket_window(bucket: dict) -> str | None:
    bucket_id = _bucket_field(bucket, "id", "bucketId")
    for window in ("5h", "weekly"):
        if bucket.get("window") == window or (isinstance(bucket_id, str) and bucket_id.endswith(f"-{window}")):
            return window
    return None


def _bucket_reading(bucket: dict) -> tuple[float, datetime] | None:
    try:
        resets = datetime.fromisoformat(_bucket_field(bucket, "reset_time", "resetTime").replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    # Zero-valued proto fields are omitted, so a missing fraction means nothing left.
    remaining = _bucket_field(bucket, "remaining_fraction", "remainingFraction") or 0
    if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
        return None
    if resets.tzinfo is None:
        resets = resets.replace(tzinfo=timezone.utc)
    return max(0.0, min(1.0, 1 - remaining)), resets.astimezone(timezone.utc)


def _is_gemini_models_group(group: dict) -> bool:
    name = _bucket_field(group, "name", "displayName")
    if isinstance(name, str) and name:
        clean = name.strip().lower()
        if any(marker in clean for marker in ("claude", "gpt", "3p")):
            return False
        if clean in ("gemini models", "gemini") or clean.startswith("gemini models"):
            return True
        return False
    buckets = group.get("buckets", [])
    if isinstance(buckets, list):
        for b in buckets:
            if isinstance(b, dict):
                bid = (_bucket_field(b, "id", "bucketId") or "").lower()
                if "3p" in bid:
                    return False
                if bid in ("gemini-weekly", "gemini-5h") or bid.startswith("gemini-"):
                    return True
    return False


def _is_excluded_group(group: dict) -> bool:
    name = _bucket_field(group, "name", "displayName")
    if isinstance(name, str) and name:
        clean = name.strip().lower()
        if any(marker in clean for marker in ("claude", "gpt", "3p")):
            return True
    buckets = group.get("buckets", [])
    if isinstance(buckets, list):
        for b in buckets:
            if isinstance(b, dict):
                bid = (_bucket_field(b, "id", "bucketId") or "").lower()
                if "3p" in bid:
                    return True
    return False


def agy_pool(group: dict) -> str:
    raw_name = _bucket_field(group, "name", "displayName")
    name = raw_name.strip().lower() if isinstance(raw_name, str) else ""
    buckets = group.get("buckets")
    ids = []
    if isinstance(buckets, list):
        for bucket in buckets:
            if isinstance(bucket, dict):
                bid = _bucket_field(bucket, "id", "bucketId")
                if isinstance(bid, str):
                    ids.append(bid.lower())
    if any(marker in name for marker in ("claude", "gpt", "3p")) or any(bid.startswith("3p") for bid in ids):
        return "3p"
    if name == "gemini" or name.startswith("gemini models") or any(bid.startswith("gemini-") for bid in ids):
        return "gemini"
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-") or "unknown"


def parse_quota_buckets(data: dict, instance_id: str, now: datetime) -> list[QuotaReading]:
    """The most-used enabled bucket per pool and window.

    A store row is keyed by pool and window, not bucket, so a second bucket in the same
    pool and window would be dropped on insert. The most-used one is the binding limit,
    as in ``parse_quota_summary``.
    """
    groups = data.get("groups")
    if not isinstance(groups, list):
        return []
    readings: dict[tuple[str, str], QuotaReading] = {}
    now = now.astimezone(timezone.utc)
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("buckets"), list):
            continue
        pool = agy_pool(group)
        for bucket in group["buckets"]:
            if not isinstance(bucket, dict) or bucket.get("disabled") is True:
                continue
            window = _bucket_window(bucket)
            reading = _bucket_reading(bucket) if window else None
            if reading is not None:
                used, resets = reading
                bid = _bucket_field(bucket, "id", "bucketId")
                held = readings.get((pool, window))
                if held is None or used > held.used:
                    readings[pool, window] = QuotaReading(instance_id, pool, window, used, resets, now,
                                                          "agy_poll", bid if isinstance(bid, str) else None)
    return list(readings.values())


def parse_quota_summary(data: dict, now: datetime) -> Observation | None:
    """Most-used active bucket for each window in the Gemini models shared quota group.

    Excludes 3rd-party models (Claude/GPT).
    A weekly cap still applies when its group's 5h window is disabled or absent.
    With only weekly data, the required 5h fields are an expired zero reading;
    the weekly utilization and reset remain available to consumers.
    Accepts agy's snake_case and Google's camelCase keys.
    """
    five_hour: list[tuple[float, datetime]] = []
    weekly: list[tuple[float, datetime]] = []
    groups = data.get("groups", [])
    if not isinstance(groups, list):
        return None
    gemini_groups = [g for g in groups if isinstance(g, dict) and _is_gemini_models_group(g)]
    target_groups = gemini_groups if gemini_groups else [g for g in groups if isinstance(g, dict) and not _is_excluded_group(g)]
    for group in target_groups:
        if not isinstance(group.get("buckets"), list):
            continue
        found: dict[str, list[tuple[float, datetime]]] = {"5h": [], "weekly": []}
        for bucket in group["buckets"]:
            if not isinstance(bucket, dict) or bucket.get("disabled") is True:
                continue
            window = _bucket_window(bucket)
            reading = _bucket_reading(bucket) if window else None
            if window and reading:
                found[window].append(reading)
        five_hour.extend(found["5h"])
        weekly.extend(found["weekly"])
    if not five_hour and not weekly:
        return None
    used, resets = max(five_hour, key=lambda r: r[0], default=(0.0, now))
    week = max(weekly, key=lambda r: r[0], default=None)
    return Observation(used, resets, now, week[0] if week else None, week[1] if week else None)


class AgyQuotaClient:
    def __init__(self, t3_dir: Path, runner: Runner | None = None,
                 homes: dict[str, Path] | None = None, binary: str | None = None):
        self.t3_dir = Path(t3_dir)
        self.runner = runner  # None: subprocess_runner, looked up per call so tests can block it
        if homes is None:
            homes, configured_binary = load_agy_config()
            binary = binary or configured_binary
        self.homes = homes
        self.binary = binary

    def home_for(self, instance_id: str) -> Path | None:
        if instance_id in self.homes:
            return self.homes[instance_id]
        instances = [i for i, cfg in read_settings_instances(self.t3_dir).items()
                     if cfg.get("driver") == "antigravity" and cfg.get("enabled") is not False]
        return Path.home() if instances == [instance_id] else None

    def fetch(self, instance_id: str, now: datetime) -> Observation | str:
        home = self.home_for(instance_id)
        if home is None:
            return "no agy HOME configured"
        agy = find_agy(self.binary)
        if agy is None:
            return "agy not installed"
        if home != Path.home():
            if not home.is_dir():
                return "agy HOME missing"
            _unlock_keychain(home)
        from t3_telemetry.live_limits import tool_env

        env = dict(tool_env(agy), HOME=str(home))
        try:
            run = self.runner or subprocess_runner
            code, out, err = run([agy, *USAGE_ARGS], env, tempfile.gettempdir(), TIMEOUT_SECONDS)
        except FileNotFoundError:
            return "agy not installed"
        except subprocess.TimeoutExpired:
            return "agy timed out"
        except OSError:
            return "agy failed to start"
        try:
            payload = json.loads(out)
        except ValueError:
            payload = None
        command = payload.get("command") if isinstance(payload, dict) else None
        data = command.get("data") if isinstance(command, dict) else None
        if isinstance(data, dict):
            obs = parse_quota_summary(data, now)
            if obs is None:
                return "no quota window reported"
            return replace(obs, readings=tuple(parse_quota_buckets(data, instance_id, now)))
        if any(marker in f"{out}\n{err}".lower() for marker in AUTH_MARKERS):
            return "not signed in"
        return f"agy failed (exit {code})" if code else "unexpected agy output"


def offline_mode(flag: bool) -> bool:
    return flag or os.environ.get("T3_TELEMETRY_OFFLINE", "").lower() in {"1", "true", "yes"}


@dataclass(frozen=True, slots=True)
class AgyResult:
    observation: Observation | None
    error: str | None


class AgyQuotaPoller:
    """Background fetches for every account read live: each Antigravity account, plus
    ``live`` (instance id -> client with the same ``fetch``), e.g. Claude and Codex."""

    def __init__(self, t3_dir: Path, client: AgyQuotaClient | None = None, interval: float = 60.0,
                 live: dict | None = None,
                 on_result: Callable[[str, Observation], None] | None = None,
                 display_asleep: Callable[[], bool] | None = None,
                 sleep_check_interval: float | None = None,
                 unfocused_interval: float = 300.0, idle_interval: float = 300.0,
                 battery_multiplier: float = 2.0, on_battery: Callable[[], bool] | None = None,
                 defer: Callable[[], bool] | None = None):
        self.t3_dir = Path(t3_dir)
        self.client = client if client is not None else AgyQuotaClient(self.t3_dir)
        self.live = dict(live or {})
        self.interval = interval
        self.on_result = on_result
        self._display_asleep = display_asleep  # None: is_display_asleep, looked up per call
        self._sleep_check_interval = (
            sleep_check_interval if sleep_check_interval is not None
            else min(SLEEP_CHECK_INTERVAL, interval)
        )
        self.unfocused_interval = unfocused_interval
        self.idle_interval = idle_interval
        self.battery_multiplier = battery_multiplier
        self._on_battery = on_battery
        # True while another process (the hub's --quota-poll) already polls into the shared store.
        self._defer = defer
        self._focused = True
        self._active = True
        self._last_poll_at: float | None = None
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._results: dict[str, AgyResult] = {}
        self._version = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def instances(self) -> list[str]:
        agy = [instance for instance, cfg in read_settings_instances(self.t3_dir).items()
               if cfg.get("driver") == "antigravity" and cfg.get("enabled") is not False]
        return [*self.live, *(i for i in agy if i not in self.live)]

    def _fetch(self, instance: str) -> Observation | str:
        client = self.live.get(instance, self.client)
        try:
            return client.fetch(instance, datetime.now(timezone.utc))
        except Exception:
            return "quota fetch failed"

    def poll_once(self) -> None:
        instances = self.instances()
        if len(instances) > 1:  # Each CLI run takes 1–3 s; run the accounts side by side.
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(instances)) as pool:
                results = list(pool.map(self._fetch, instances))
        else:
            results = [self._fetch(instance) for instance in instances]
        for instance, result in zip(instances, results):
            with self._lock:
                previous = self._results.get(instance)
                if isinstance(result, Observation):
                    self._results[instance] = AgyResult(result, None)
                else:
                    self._results[instance] = AgyResult(previous.observation if previous else None, result)
            if isinstance(result, Observation) and self.on_result is not None:
                try:
                    self.on_result(instance, result)
                except Exception:
                    # Storage errors should not stop the quota display from refreshing.
                    pass
        with self._lock:
            self._version += 1

    def _is_display_asleep(self) -> bool:
        check = self._display_asleep or is_display_asleep
        try:
            return bool(check())
        except Exception:
            return False

    def _is_on_battery(self) -> bool:
        try:
            return bool((self._on_battery or is_on_battery)())
        except Exception:
            return False

    def deferred(self) -> bool:
        """Whether to skip a round because another poller is keeping the store current."""
        try:
            return self._defer is not None and bool(self._defer())
        except Exception:
            return False

    def effective_interval(self) -> float:
        """The base interval, stretched while unfocused (more when also idle) and on battery.

        Idle alone doesn't stretch it: with the window focused someone is reading the
        numbers, and usage from other machines or plain CLI runs keeps moving them.
        """
        with self._lock:
            base = self.interval
            if not self._focused:
                base = max(base, self.unfocused_interval)
                if not self._active:
                    base = max(base, self.idle_interval)
            if self._is_on_battery():
                base *= max(1.0, self.battery_multiplier)
            return max(self.interval, base)

    def set_focused(self, focused: bool) -> None:
        with self._condition:
            was_focused = self._focused
            self._focused = focused
            if focused and not was_focused:
                self._condition.notify_all()

    def set_active(self, active: bool) -> None:
        with self._condition:
            was_active = self._active
            self._active = active
            if active and not was_active:
                self._condition.notify_all()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        def run() -> None:
            while not self._stop.is_set():
                if self._is_display_asleep():
                    if self._stop.wait(self._sleep_check_interval):
                        break
                    continue
                if not self.deferred():
                    self.poll_once()
                with self._condition:
                    self._last_poll_at = time.monotonic()
                    while not self._stop.is_set():
                        remaining = self.effective_interval() - (time.monotonic() - self._last_poll_at)
                        if remaining <= 0:
                            break
                        self._condition.wait(remaining)
        self._thread = threading.Thread(target=run, name="agy-quota", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._condition:
            self._stop.set()
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def result(self, instance_id: str) -> AgyResult | None:
        with self._lock:
            return self._results.get(instance_id)


def default_poller(t3_dir: Path, interval: float = 60.0,
                   on_result: Callable[[str, Observation], None] | None = None,
                   defer: Callable[[], bool] | None = None) -> AgyQuotaPoller:
    """Antigravity accounts plus live Claude Code and Codex readings for T3's default instances."""
    from t3_telemetry.live_limits import ClaudeUsageClient, CodexRateLimitsClient

    return AgyQuotaPoller(t3_dir, interval=interval, on_result=on_result, defer=defer,
                          live={"claudeAgent": ClaudeUsageClient(), "codex": CodexRateLimitsClient()})
