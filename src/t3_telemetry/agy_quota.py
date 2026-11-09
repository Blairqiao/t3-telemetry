"""Fetch Antigravity's five-hour quota without modifying its credentials."""

from __future__ import annotations

import hashlib
import json
import os
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from t3_telemetry.limits import Observation, read_settings_instances

QUOTA_URL = "https://cloudcode-pa.googleapis.com/v1internal:retrieveUserQuotaSummary"
HttpPost = Callable[[str, bytes, dict[str, str]], tuple[int, bytes]]


def account_token_path(t3_dir: Path, instance_id: str) -> Path:
    digest = hashlib.sha256(instance_id.encode()).hexdigest()
    return Path(t3_dir) / "providers" / "antigravity" / digest / "antigravity-acp" / "acp_token.json"


def urllib_post(url: str, body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def parse_quota_summary(data: dict, now: datetime) -> Observation | None:
    observations = []
    groups = data.get("groups", [])
    if not isinstance(groups, list):
        return None
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("buckets"), list):
            continue
        for bucket in group["buckets"]:
            if not isinstance(bucket, dict):
                continue
            bucket_id = bucket.get("bucketId")
            if bucket.get("window") != "5h" and not (isinstance(bucket_id, str) and bucket_id.endswith("-5h")):
                continue
            try:
                resets = datetime.fromisoformat(bucket["resetTime"].replace("Z", "+00:00"))
                remaining = bucket.get("remainingFraction", 0)
                if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
                    continue
                if resets.tzinfo is None:
                    resets = resets.replace(tzinfo=timezone.utc)
                observations.append(Observation(max(0.0, min(1.0, 1 - remaining)), resets.astimezone(timezone.utc), now))
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    return max(observations, key=lambda obs: obs.used, default=None)


class AgyQuotaClient:
    def __init__(self, t3_dir: Path, http_post: HttpPost = urllib_post, clock=time.time):
        self.t3_dir = Path(t3_dir)
        self.http_post = http_post
        self.clock = clock
        self._tokens: dict[str, tuple[str, float]] = {}

    def fetch(self, instance_id: str, now: datetime) -> Observation | str:
        try:
            token_data = json.loads(account_token_path(self.t3_dir, instance_id).read_text())
            if not isinstance(token_data, dict):
                return "not signed in"
        except (OSError, ValueError):
            return "not signed in"
        try:
            cached = self._tokens.get(instance_id)
            if cached and self.clock() < cached[1]:
                token = cached[0]
            else:
                form = urllib.parse.urlencode({key: token_data[key] for key in ("client_id", "client_secret", "refresh_token")}
                                              | {"grant_type": "refresh_token"}).encode()
                code, body = self.http_post(token_data["token_uri"], form,
                                            {"Content-Type": "application/x-www-form-urlencoded"})
                if code in (400, 401):
                    return "sign-in expired"
                if code != 200:
                    return f"quota fetch failed (HTTP {code})"
                response = json.loads(body)
                token = response["access_token"]
                self._tokens[instance_id] = (token, self.clock() + float(response["expires_in"]) - 60)
            body = json.dumps({"project": token_data["project_id"]}).encode()
            code, response_body = self.http_post(QUOTA_URL, body, {
                "Authorization": f"Bearer {token}", "Content-Type": "application/json", "User-Agent": "t3-top",
            })
            if code == 401:
                self._tokens.pop(instance_id, None)
                return "sign-in expired"
            if code != 200:
                return f"quota fetch failed (HTTP {code})"
            data = json.loads(response_body)
            observation = parse_quota_summary(data, now) if isinstance(data, dict) else None
            return observation or "no 5h window reported"
        except (OSError, urllib.error.URLError, ValueError, KeyError, TypeError):
            return "network unavailable"


def offline_mode(flag: bool) -> bool:
    return flag or os.environ.get("T3_TELEMETRY_OFFLINE", "").lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class AgyResult:
    observation: Observation | None
    error: str | None


class AgyQuotaPoller:
    def __init__(self, t3_dir: Path, client: AgyQuotaClient | None = None, interval: float = 60.0):
        self.t3_dir = Path(t3_dir)
        self.client = client if client is not None else AgyQuotaClient(self.t3_dir)
        self.interval = interval
        self._lock = threading.Lock()
        self._results: dict[str, AgyResult] = {}
        self._version = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def instances(self) -> list[str]:
        return [instance for instance, cfg in read_settings_instances(self.t3_dir).items()
                if cfg.get("driver") == "antigravity" and cfg.get("enabled") is not False]

    def poll_once(self) -> None:
        for instance in self.instances():
            try:
                result = self.client.fetch(instance, datetime.now(timezone.utc))
            except Exception:
                result = "quota fetch failed"
            with self._lock:
                previous = self._results.get(instance)
                if isinstance(result, Observation):
                    self._results[instance] = AgyResult(result, None)
                else:
                    self._results[instance] = AgyResult(previous.observation if previous else None, result)
        with self._lock:
            self._version += 1

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        def run() -> None:
            while not self._stop.is_set():
                self.poll_once()
                if self._stop.wait(self.interval):
                    break
        self._thread = threading.Thread(target=run, name="agy-quota", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def result(self, instance_id: str) -> AgyResult | None:
        with self._lock:
            return self._results.get(instance_id)
