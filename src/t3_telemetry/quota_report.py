"""Build and render the subscription quota efficiency report."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from math import fsum
from pathlib import Path
import sqlite3
import threading
import time as clock_time
from typing import Callable

from rich import box
from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from t3_telemetry import paths
from t3_telemetry.agy_quota import load_agy_config
from t3_telemetry.limits import read_settings_instances
from t3_telemetry.quota_fit import (
    Estimate, Headroom, ModelFit, PoolFit, cost_squared_error, fit_pool, headroom, rows_for_fit,
)
from t3_telemetry.quota_intervals import (
    Interval, PoolKey, _parse_utc, argon_split_until, build_intervals, group_readings, pool_usage,
    pool_usage_from_iter, session_accounts,
)
from t3_telemetry.quota_log import QuotaReading
from t3_telemetry.store import TelemetryStore, utc_iso
from t3_telemetry.ui import format_tokens

LAG_CANDIDATES = (0, 15, 30, 60, 120, 300)
# 5h limits reset often enough that a week is plenty and tracks limit changes quickly.
# Weekly fits need more than one reset, so they keep two weeks but fade older rows.
FIT_DAYS = {"5h": 7, "weekly": 14}
WEEKLY_HALF_LIFE_DAYS = 7
# Pools agy no longer reports; their stored readings stay in the store but leave the report.
RETIRED_POOLS = frozenset({"argon"})
AGY_POOLS = (("gemini", "weekly"), ("gemini", "5h"), ("3p", "weekly"), ("3p", "5h"))


def _json_value(value):
    if isinstance(value, datetime):
        return utc_iso(value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class QuotaReport:
    generated_at: datetime
    days: int
    fits: list[PoolFit]
    collecting: list[tuple[str, str, str, int]]
    headroom: list[Headroom]
    unmapped_steps: int

    def to_dict(self) -> dict:
        payload = asdict(self)
        for fit, entry in zip(self.fits, payload["fits"]):
            for models, entries in ((fit.models, entry["models"]), (fit.cross, entry["cross"])):
                for model, model_entry in zip(models, entries):
                    model_entry["tokens_per_1pct"] = fit.tokens_for_quota(model, 0.01)
                    model_entry["tokens_per_100pct"] = fit.tokens_for_quota(model, 1.0)
        return _json_value(payload)


def _group_intervals(intervals: list[Interval], now: datetime, days: int) -> dict[PoolKey, list[Interval]]:
    groups = defaultdict(list)
    for interval in intervals:
        if interval.end >= now - timedelta(days=min(days, FIT_DAYS.get(interval.win, days))):
            groups[interval.instance_id, interval.pool, interval.win].append(interval)
    return groups


def local_first(rows: list, local_host: str) -> list:
    """Drop synced readings for any pool this machine reads itself.

    Interleaving two hosts' readings of one instance id would difference two accounts
    whenever the hosts sign in differently; a pool only this machine's peers read
    keeps their readings.
    """
    def is_local(row) -> bool:
        host = row["host"] if "host" in row.keys() else None
        return host is None or host == local_host

    local_keys = {(row["instance_id"], row["pool"], row["win"]) for row in rows if is_local(row)}
    return [row for row in rows if is_local(row) or (row["instance_id"], row["pool"], row["win"]) not in local_keys]


def _stream_grouped_readings(
    store: TelemetryStore, since: str, until: str, local_host: str, now: datetime, days: int,
) -> tuple[dict[PoolKey, list[QuotaReading]], dict[str, datetime], set[str]]:
    """Stream quota readings pool-by-pool, applying local_first, retired-pool filtering and deduplication."""
    grouped: dict[PoolKey, list[QuotaReading]] = {}
    split: dict[str, datetime] = {}
    agy_poll_ids: set[str] = set()
    min_keep_by_win = {
        win: now - timedelta(days=min(days, fit_days)) - timedelta(hours=6)
        for win, fit_days in FIT_DAYS.items()
    }

    def flush_pool(key: PoolKey, local_rows: list[tuple], remote_rows: list[tuple]) -> None:
        chosen = local_rows if local_rows else remote_rows
        if not chosen:
            return
        instance_id, pool, win = key
        if pool == "argon":
            latest = _parse_utc(chosen[-1][0])
            prev = split.get(instance_id)
            split[instance_id] = latest if prev is None or latest > prev else prev
            return
        if pool in RETIRED_POOLS:
            return
        cutoff = min_keep_by_win.get(win)
        deduped: list[QuotaReading] = []
        last_ts: datetime | None = None
        last_reading: QuotaReading | None = None
        last_reset_raw: str | None = None
        last_reset_dt: datetime | None = None
        pre_cutoff: tuple[str, float, str, str, datetime] | None = None
        for obs_raw, used, reset_raw, source in chosen:
            if source == "agy_poll":
                agy_poll_ids.add(instance_id)
            obs_dt = _parse_utc(obs_raw)
            if cutoff is not None and obs_dt < cutoff:
                if pre_cutoff is None or obs_dt > pre_cutoff[4] or (obs_dt == pre_cutoff[4] and used > pre_cutoff[1]):
                    pre_cutoff = (obs_raw, used, reset_raw, source, obs_dt)
                continue
            if pre_cutoff is not None:
                _, p_used, p_reset_raw, p_source, p_obs_dt = pre_cutoff
                last_reset_raw = p_reset_raw
                last_reset_dt = _parse_utc(p_reset_raw)
                last_reading = QuotaReading(instance_id, pool, win, p_used, last_reset_dt, p_obs_dt, p_source)
                deduped.append(last_reading)
                last_ts = p_obs_dt
                pre_cutoff = None
            if last_ts is not None and obs_dt == last_ts:
                if used > last_reading.used:
                    if reset_raw != last_reset_raw:
                        last_reset_raw = reset_raw
                        last_reset_dt = _parse_utc(reset_raw)
                    last_reading = QuotaReading(instance_id, pool, win, used, last_reset_dt, obs_dt, source)
                    deduped[-1] = last_reading
                continue
            if reset_raw != last_reset_raw:
                last_reset_raw = reset_raw
                last_reset_dt = _parse_utc(reset_raw)
            reading = QuotaReading(instance_id, pool, win, used, last_reset_dt, obs_dt, source)
            deduped.append(reading)
            last_ts = obs_dt
            last_reading = reading
        if pre_cutoff is not None and not deduped:
            _, p_used, p_reset_raw, p_source, p_obs_dt = pre_cutoff
            deduped.append(QuotaReading(instance_id, pool, win, p_used, _parse_utc(p_reset_raw), p_obs_dt, p_source))
        if deduped:
            grouped[key] = deduped

    cur_key: PoolKey | None = None
    local_rows: list[tuple] = []
    remote_rows: list[tuple] = []
    for instance_id, pool, win, obs_raw, used, reset_raw, source, host in store.iter_quota_readings(since, until):
        key = (instance_id, pool, win)
        if key != cur_key:
            if cur_key is not None:
                flush_pool(cur_key, local_rows, remote_rows)
            cur_key = key
            local_rows = []
            remote_rows = []
        if host is None or host == local_host:
            local_rows.append((obs_raw, used, reset_raw, source))
        elif not local_rows:
            remote_rows.append((obs_raw, used, reset_raw, source))
    if cur_key is not None:
        flush_pool(cur_key, local_rows, remote_rows)
    return grouped, split, agy_poll_ids


def build_quota_report(store: TelemetryStore, t3_dir: Path, now: datetime, *, days: int = 14) -> QuotaReport:
    since = utc_iso(now - timedelta(days=days))
    until = utc_iso(now)
    host = paths.local_host()
    if hasattr(store, "iter_quota_readings"):
        grouped, split, agy_poll_ids = _stream_grouped_readings(store, since, until, host, now, days)
    else:
        window = local_first([row for row in store.quota_readings(since) if row["observed_at"] <= until], host)
        split = argon_split_until(window)
        readings = [row for row in window if row["pool"] not in RETIRED_POOLS]
        grouped = group_readings(readings)
        agy_poll_ids = {row["instance_id"] for row in readings if row["source"] == "agy_poll"}

    accounts = session_accounts(store, t3_dir, agy_homes=load_agy_config()[0],
                                home=Path.home(), cli_dir=paths.antigravity_cli_dir())

    # Pricing every step dominates the build; the lag search below reuses one pass.
    if hasattr(store, "iter_usage_steps"):
        usage, unmapped_steps, has_steps = pool_usage_from_iter(
            store.iter_usage_steps(since, until), accounts, argon_split_until=split,
        )
    else:
        steps = store.steps_between(since, until)
        usage = pool_usage(steps, accounts, argon_split_until=split)
        unmapped_steps = sum(step["session_key"] not in accounts for step in steps)
        has_steps = bool(steps)

    min_end_by_win = {win: now - timedelta(days=min(days, fit_days)) for win, fit_days in FIT_DAYS.items()}
    intervals = build_intervals([], [], accounts, usage=usage, groups=grouped, min_end_by_win=min_end_by_win)
    groups = _group_intervals(intervals, now, days)
    del intervals
    lag = 0
    precise_pools = {key for key, group in groups.items() if group[0].precise}
    if precise_pools and has_steps:
        best_error = fsum(cost_squared_error(rows_for_fit(groups[key])) for key in sorted(precise_pools))
        precise_groups = {key: group for key, group in grouped.items() if key in precise_pools}
        for candidate in LAG_CANDIDATES[1:]:
            shifted = _group_intervals(build_intervals(
                [], [], accounts, lag=timedelta(seconds=candidate), usage=usage,
                groups=precise_groups, min_end_by_win=min_end_by_win,
            ), now, days)
            error = fsum(cost_squared_error(rows_for_fit(group)) for group in shifted.values())
            if error < best_error:
                best_error = error
                lag = candidate
                groups.update(shifted)
    del usage

    keys = set(grouped.keys())
    agy_ids = {key for key, config in read_settings_instances(t3_dir).items()
               if config.get("driver") == "antigravity"}
    agy_ids.update(agy_poll_ids)
    for instance in agy_ids - {key[0] for key in keys}:
        keys.update((instance, pool, win) for pool, win in AGY_POOLS)

    def pool_order(key: PoolKey) -> tuple[int, str, int, int, str]:
        instance, pool, win = key
        provider = 0 if instance in agy_ids else 1 if instance.startswith("claude") else 2
        pool_rank = {"gemini": 0, "all": 0, "3p": 1}.get(pool, 2)
        return provider, instance, pool_rank, 0 if win == "5h" else 1, pool

    fits = []
    collecting = []
    for key in sorted(keys, key=pool_order):
        instance, pool, win = key
        group = groups.get(key, [])
        fit = fit_pool(group, instance_id=instance, pool=pool, win=win, lag_seconds=lag if key in precise_pools else 0,
                       now=now, half_life_days=WEEKLY_HALF_LIFE_DAYS if win == "weekly" else None)
        if fit is None:
            collecting.append((*key, len(rows_for_fit(group))))
        else:
            fits.append(fit)

    remaining = headroom([], fits, [], now, groups=grouped)
    remaining.sort(key=lambda row: pool_order((row.instance_id, row.pool, row.win)))
    return QuotaReport(now, days, fits, collecting, remaining, unmapped_steps)


def _percent(fraction: float | None) -> str:
    return "—" if fraction is None else f"{fraction * 100:.3g}%"


def _estimate(value: Estimate | None, confidence: str) -> Text:
    if value is None:
        return Text("—")
    cell = Text(_percent(value.value))
    if confidence != "high":
        lower, upper = _percent(value.low), _percent(value.high)
        separator = "–" if len(lower) + len(upper) <= 12 else "–\n"
        cell.append(f"\n{lower}{separator}{upper}", style="dim")
    return cell


def format_quota_tokens(fit: PoolFit, model: ModelFit, fraction: float) -> str:
    tokens = fit.tokens_for_quota(model, fraction)
    return "—" if tokens is None else format_tokens(tokens)


def format_quota_cost(fit: PoolFit, model: ModelFit, fraction: float = 1.0) -> str:
    if model.unpriced:
        return "unpriced"
    if fit.r2 <= 0 or model.per_dollar is None or model.per_dollar.value <= 0:
        return "—"
    if model.per_dollar.low is not None and model.per_dollar.low <= 0:
        return "—"
    cost = fraction / model.per_dollar.value
    if cost >= 1000:
        return f"${cost:,.0f}"
    return f"${cost:.3g}"


def _model_table(fit: PoolFit, models: list[ModelFit], width: int) -> Table:
    table = Table(box=box.SIMPLE, width=width, padding=(0, 1, 0, 0), pad_edge=False, show_edge=False)
    table.add_column("Model", overflow="fold", width=max(18, width - 62))
    table.add_column("× per\ntoken", justify="right", width=7)
    table.add_column("quota/$1", justify="right", width=13, overflow="fold")
    table.add_column("Tokens\n/ 1%", justify="right", width=7, overflow="fold")
    table.add_column("Tokens\n/ 100%", justify="right", width=8, overflow="fold")
    table.add_column("implied\n$/1M\nin/out", justify="right", width=7)
    table.add_column("solo", justify="right", width=4)
    table.add_column("conf.", justify="right", width=6)
    for model in models:
        price = model.implied_price or {}
        implied = " / ".join(f"{price[kind]:.3g}" if kind in price else "—" for kind in ("input", "output"))
        table.add_row(
            Text(model.model), "—" if model.relative is None else f"{model.relative:.3g}×",
            _estimate(model.per_dollar, model.confidence),
            format_quota_tokens(fit, model, 0.01), format_quota_tokens(fit, model, 1.0),
            implied if price else "—", str(model.solo_rows), model.confidence,
        )
    return table


def _local_time(stamp: datetime | None) -> str:
    return "—" if stamp is None else stamp.astimezone().strftime("%m-%d %H:%M")


def _headroom_table(rows: list[Headroom], width: int, *, measure: str = "tokens") -> Table:
    table = Table(title="Headroom", title_justify="left", box=box.SIMPLE, width=width,
                  padding=(0, 1, 0, 0), pad_edge=False, show_edge=False)
    table.add_column("Pool", overflow="fold", width=18)
    table.add_column("used", justify="right", width=6)
    table.add_column("resets", width=11)
    table.add_column("burn/h", justify="right", width=6)
    table.add_column("blocks at", width=11)
    table.add_column("$ left" if measure == "usd" else "tokens left", overflow="fold", width=max(18, width - 62))
    for row in rows:
        left = Text("\n").join(
            Text(
                f"{model}:\n" + (
                    (f"${dollars:.3g}" if dollars is not None else "—")
                    if measure == "usd"
                    else (f"{format_tokens(tokens)} tok" if tokens is not None else "—")
                )
            )
            for model, (dollars, tokens) in row.left.items()
        )
        table.add_row(Text(f"{row.instance_id}\n{row.pool} · {row.win}"), _percent(row.used),
                      _local_time(row.resets_at), _percent(row.burn_per_hour),
                      _local_time(row.blocks_at), left or "—")
    return table


def render_quota_report(report: QuotaReport, width: int, *, measure: str = "tokens") -> list[RenderableType]:
    output = []
    if report.fits:
        output.append(Text("Token estimates use each window’s observed mix, including cached tokens.", style="dim"))
    for fit in report.fits:
        verdict = "unknown" if fit.proportional is None else "yes" if fit.proportional else "no"
        output.extend([
            Text(f"{fit.instance_id} · {fit.pool} · {fit.win} — {fit.rows} rows, lag {fit.lag_seconds:g}s, "
                 f"leak {_percent(fit.leak_per_hour.value)}/h, R² {fit.r2:.3g}, quota ∝ API price: {verdict}"),
            _model_table(fit, fit.models, width),
        ])
        if fit.r2 <= 0:
            output.append(Text("Token estimates unavailable. Fit performs no better than a flat average.", style="dim"))
        if fit.cross:
            output.extend([Text("Also checked against this pool"), _model_table(fit, fit.cross, width)])
    for instance, pool, win, rows in report.collecting:
        output.append(Text(f"{instance} · {pool} · {win} — collecting ({rows} rows)", style="dim"))
    if report.unmapped_steps:
        output.append(Text(f"Steps without a quota account: {report.unmapped_steps:,}", style="dim"))
    output.append(_headroom_table(report.headroom, width, measure=measure) if report.headroom
                  else Text("Headroom — no current quota readings"))
    return output


class QuotaCache:
    """Rebuild the quota report at most every ``max_age`` seconds.

    With ``background=True``, builds (including the first build) run on a daemon
    thread and ``get`` returns the previous report (or ``None`` while building).
    """

    def __init__(
        self,
        max_age: float = 15.0,
        clock: Callable[[], float] = clock_time.monotonic,
        reader: Callable[[Path], QuotaReport] | None = None,
        background: bool = False,
    ) -> None:
        self.max_age = max_age
        self.clock = clock
        self.reader = reader
        self.background = background
        self.report: QuotaReport | None = None
        self.built_at: float | None = None
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    @property
    def refreshing(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def get(self, t3_dir: Path, force: bool = False) -> QuotaReport | None:
        with self._lock:
            stale = force or self.built_at is None or self.clock() - self.built_at >= self.max_age
        if stale:
            if self.background:
                self._start_worker(t3_dir)
            else:
                self._refresh(t3_dir)
        with self._lock:
            return self.report

    def _refresh(self, t3_dir: Path) -> None:
        try:
            report = self.reader(t3_dir) if self.reader is not None else None
        except (sqlite3.Error, OSError):
            report = None
        with self._lock:
            self.built_at = self.clock()
            if report is not None:
                self.report = report

    def _start_worker(self, t3_dir: Path) -> None:
        if self._worker is not None and self._worker.is_alive():
            return

        def run() -> None:
            try:
                self._refresh(t3_dir)
            except Exception:
                with self._lock:
                    self.built_at = self.clock()

        self._worker = threading.Thread(target=run, name="quota-refresh", daemon=True)
        self._worker.start()
