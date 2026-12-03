"""Compare observed token usage and API-equivalent cost across reasoning levels."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import groupby
from math import fsum
from sqlite3 import Row
from statistics import fmean, median
import threading
import time as clock_time
from typing import Callable

from rich import box
from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from t3_telemetry.prices import get_active_catalog, model_key, step_cost
from t3_telemetry.providers import PROVIDER_KEYS, family_label, provider_key
from t3_telemetry.reasoning import (
    DEFAULT_BASELINE_LEVEL,
    extract_model_reasoning_level,
    normalize_reasoning_level,
    reasoning_level_sort_key,
)
from t3_telemetry.store import TelemetryStore, utc_iso
from t3_telemetry.ui import PROVIDER_STYLES, format_tokens, format_usd
from t3_telemetry.usage import PROVIDER_ORDER

LOW_SAMPLE_THRESHOLD = 5


@dataclass(frozen=True, slots=True)
class LevelStats:
    level: str
    samples: int
    total_steps: int
    avg_steps_per_sample: float
    mean_thinking: float
    median_thinking: float
    mean_output: float
    median_output: float
    mean_total: float
    median_total: float
    mean_cost: float
    median_cost: float
    sum_thinking: int
    sum_output: int
    sum_total: int
    sum_cost: float
    thinking_ratio: float | None = None
    output_ratio: float | None = None
    total_ratio: float | None = None
    cost_ratio: float | None = None
    median_output_ratio: float | None = None
    median_total_ratio: float | None = None
    mean_thinking_cost: float = 0.0
    mean_output_cost: float = 0.0
    sum_thinking_cost: float = 0.0
    sum_output_cost: float = 0.0
    median_output_cost: float = 0.0
    priced_samples: int = 0
    unpriced_samples: int = 0
    unpriced_tokens: int = 0


@dataclass(frozen=True, slots=True)
class ModelReasoningComparison:
    provider: str
    family: str
    model: str
    baseline_level: str
    has_baseline: bool
    levels: tuple[LevelStats, ...]


@dataclass(frozen=True, slots=True)
class ReasoningScope:
    """A provider/model selection in a timezone-aware, half-open calendar range.

    ``provider="all"`` or ``model=None`` widens the scope to every provider or model.
    """

    start: datetime
    end: datetime
    provider: str
    model: str | None


@dataclass(frozen=True, slots=True)
class ReasoningReport:
    generated_at: datetime
    days: int | None
    provider_filter: str
    baseline_level: str
    total_steps: int
    labeled_steps: int
    unlabeled_steps: int
    ungrouped_turn_steps: int
    per_turn: tuple[ModelReasoningComparison, ...]
    per_step: tuple[ModelReasoningComparison, ...]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["generated_at"] = utc_iso(self.generated_at)
        for unit in ("per_turn", "per_step"):
            payload[unit] = list(payload[unit])
            for model in payload[unit]:
                model["levels"] = list(model["levels"])
        return payload


@dataclass(slots=True)
class _Sample:
    thinking: int = 0
    output: int = 0
    total: int = 0
    cost: float = 0.0
    steps: int = 0
    thinking_cost: float = 0.0
    output_cost: float = 0.0
    unpriced_tokens: int = 0

    def add(self, step: _Sample) -> None:
        self.thinking += step.thinking
        self.output += step.output
        self.total += step.total
        self.cost += step.cost
        self.steps += step.steps
        self.thinking_cost += step.thinking_cost
        self.output_cost += step.output_cost
        self.unpriced_tokens += step.unpriced_tokens


type _ModelKey = tuple[str, str]
type _Buckets = dict[_ModelKey, dict[str, list[_Sample]]]


def _summarize(level: str, samples: list[_Sample]) -> LevelStats:
    thinking = [sample.thinking for sample in samples]
    output = [sample.output for sample in samples]
    total = [sample.total for sample in samples]
    priced = [sample for sample in samples if sample.unpriced_tokens == 0]
    unpriced_samples = len(samples) - len(priced)
    unpriced_tokens = sum(sample.unpriced_tokens for sample in samples)
    cost = [sample.cost for sample in priced]
    th_cost = [sample.thinking_cost for sample in priced]
    out_cost = [sample.output_cost for sample in priced]
    steps = sum(sample.steps for sample in samples)

    return LevelStats(
        level=level,
        samples=len(samples),
        total_steps=steps,
        avg_steps_per_sample=steps / len(samples),
        mean_thinking=fmean(thinking),
        median_thinking=float(median(thinking)),
        mean_output=fmean(output),
        median_output=float(median(output)),
        mean_total=fmean(total),
        median_total=float(median(total)),
        mean_cost=fmean(cost) if priced else 0.0,
        median_cost=float(median(cost)) if priced else 0.0,
        sum_thinking=sum(thinking),
        sum_output=sum(output),
        sum_total=sum(total),
        sum_cost=fsum(sample.cost for sample in samples),
        mean_thinking_cost=fmean(th_cost) if priced else 0.0,
        mean_output_cost=fmean(out_cost) if priced else 0.0,
        sum_thinking_cost=fsum(sample.thinking_cost for sample in samples),
        sum_output_cost=fsum(sample.output_cost for sample in samples),
        median_output_cost=float(median(out_cost)) if priced else 0.0,
        priced_samples=len(priced),
        unpriced_samples=unpriced_samples,
        unpriced_tokens=unpriced_tokens,
    )


def _ratio(value: float, base_value: float | None) -> float | None:
    return value / base_value if base_value is not None and base_value > 0 else None


def _compare_models(buckets: _Buckets, baseline: str) -> tuple[ModelReasoningComparison, ...]:
    models = []
    for (provider, model), levels in buckets.items():
        stats = [_summarize(level, levels[level]) for level in sorted(levels, key=reasoning_level_sort_key)]
        base = next((level for level in stats if level.level == baseline), None)
        if base is not None:
            stats = [
                replace(
                    level,
                    thinking_ratio=_ratio(level.mean_thinking, base.mean_thinking),
                    output_ratio=_ratio(level.mean_output, base.mean_output),
                    total_ratio=_ratio(level.mean_total, base.mean_total),
                    cost_ratio=(
                        _ratio(level.mean_cost, base.mean_cost)
                        if level.unpriced_samples == 0 and base.unpriced_samples == 0
                        else None
                    ),
                    median_output_ratio=_ratio(level.median_output, base.median_output),
                    median_total_ratio=_ratio(level.median_total, base.median_total),
                )
                for level in stats
            ]
        models.append(ModelReasoningComparison(
            provider, family_label(provider), model, baseline, base is not None, tuple(stats),
        ))
    return tuple(sorted(models, key=lambda model: (
        PROVIDER_ORDER.index(model.family),
        -sum(level.sum_total for level in model.levels),
        model.model,
    )))


def _stream_reasoning_rows(
    store: TelemetryStore,
    start_utc: str | None = None,
    end_utc: str | None = None,
    *,
    provider: str | None = None,
):
    if hasattr(store, "iter_reasoning_steps"):
        yield from store.iter_reasoning_steps(start_utc, end_utc, provider=provider)
        return
    if start_utc is None or end_utc is None:
        rows = store.all_steps()
    else:
        rows = store.steps_between(start_utc, end_utc)
    for row in rows:
        if provider is not None and row["provider"] != provider:
            continue
        keys = row.keys()
        yield (
            row["ts"],
            row["provider"],
            row["session_key"],
            row["model"],
            row["input_tokens"],
            row["cache_read_tokens"],
            row["cache_creation_tokens"],
            row["output_tokens"],
            row["thinking_tokens"],
            row["turn_id"],
            row["reasoning_level"],
            row["user_turn_id"],
            row["speed"] if "speed" in keys else None,
            row["cache_write_1h"] if "cache_write_1h" in keys else 0,
        )


def build_reasoning_report(
    store: TelemetryStore, now: datetime, *, days: int | None = None,
    baseline: str = DEFAULT_BASELINE_LEVEL, provider: str = "all",
) -> ReasoningReport:
    start_utc = utc_iso(now - timedelta(days=days)) if days is not None else None
    end_utc = utc_iso(now) if days is not None else None
    rows = _stream_reasoning_rows(store, start_utc, end_utc, provider=None if provider == "all" else provider)
    return _build_reasoning_report_tuples(rows, now, days=days, baseline=baseline, provider=provider)


def build_period_reasoning_report(
    store: TelemetryStore, now: datetime, scope: ReasoningScope, *,
    baseline: str = DEFAULT_BASELINE_LEVEL,
) -> ReasoningReport:
    rows = _stream_reasoning_rows(store, utc_iso(scope.start), utc_iso(scope.end))
    session_models = {session.session_key: session.model for session in store.sessions()}
    return _build_reasoning_report_tuples(
        rows, now, days=None, baseline=baseline, provider=scope.provider,
        model_filter=(None if scope.provider == "all" else scope.provider, scope.model),
        session_models=session_models,
    )


def _build_reasoning_report_tuples(
    rows, now: datetime, *, days: int | None, baseline: str, provider: str,
    model_filter: tuple[str | None, str | None] | None = None, session_models: dict[str, str | None] | None = None,
) -> ReasoningReport:
    baseline = normalize_reasoning_level(baseline) or DEFAULT_BASELINE_LEVEL
    catalog = get_active_catalog()
    step_buckets: _Buckets = defaultdict(lambda: defaultdict(list))
    turn_accum: dict[tuple[_ModelKey, str, str, str], _Sample] = defaultdict(_Sample)
    total_steps = unlabeled_steps = ungrouped_turn_steps = 0
    for (
        _raw_ts, raw_provider, session_key, raw_model,
        input_tokens, cache_read, cache_creation, output, thinking_tokens,
        raw_turn_id, raw_reasoning_level, raw_user_turn_id, raw_speed, raw_cw1h,
    ) in rows:
        if model_filter is None:
            model = (raw_model or "").strip()
            source = raw_provider if raw_provider in PROVIDER_KEYS else "other"
            name = ""
        else:
            source = provider_key(raw_provider) or "other"
            if model_filter[0] is not None and source != model_filter[0]:
                continue
            model = raw_model
            if not model and session_models is not None:
                model = session_models.get(session_key)
            name = model_key(model) or (model if model and not model.startswith("<") else "unknown")
            if model_filter[1] is not None and name != model_filter[1]:
                continue

        total_steps += 1
        level = normalize_reasoning_level(raw_reasoning_level) or extract_model_reasoning_level(model)
        if level is None or not model or not model.strip() or model.lstrip().startswith("<"):
            unlabeled_steps += 1
            continue
        key = (source, name) if model_filter is not None else (source, model_key(model) or model)

        speed = raw_speed or "standard"
        cache_write_1h = raw_cw1h or 0
        cb = catalog.step_cost(
            model, input_tokens, cache_read, cache_creation, output,
            speed=speed, cache_write_1h=cache_write_1h,
        )
        cost = cb.total
        th_cost = (thinking_tokens / output * cb.output) if output > 0 else 0.0
        sample = _Sample(
            thinking_tokens, output, input_tokens + cache_read + cache_creation + output, cost, 1,
            th_cost, cb.output, cb.unpriced_tokens,
        )
        step_buckets[key][level].append(sample)

        turn = (raw_user_turn_id or "").strip()
        if not turn and source != "antigravity":
            turn = (raw_turn_id or "").strip()
        if turn:
            turn_accum[key, level, session_key, turn].add(sample)
        else:
            ungrouped_turn_steps += 1

    turn_buckets: _Buckets = defaultdict(lambda: defaultdict(list))
    for (key, level, _, _), sample in turn_accum.items():
        turn_buckets[key][level].append(sample)

    return ReasoningReport(
        generated_at=now,
        days=days,
        provider_filter=provider,
        baseline_level=baseline,
        total_steps=total_steps,
        labeled_steps=total_steps - unlabeled_steps,
        unlabeled_steps=unlabeled_steps,
        ungrouped_turn_steps=ungrouped_turn_steps,
        per_turn=_compare_models(turn_buckets, baseline),
        per_step=_compare_models(step_buckets, baseline),
    )


def _build_reasoning_report(
    rows: list[Row], now: datetime, *, days: int | None, baseline: str, provider: str,
    model_filter: tuple[str | None, str | None] | None = None, session_models: dict[str, str | None] | None = None,
) -> ReasoningReport:
    tuples = (
        (
            row["ts"], row["provider"], row["session_key"], row["model"],
            row["input_tokens"], row["cache_read_tokens"], row["cache_creation_tokens"],
            row["output_tokens"], row["thinking_tokens"], row["turn_id"],
            row["reasoning_level"], row["user_turn_id"],
            row["speed"] if "speed" in row.keys() else None,
            row["cache_write_1h"] if "cache_write_1h" in row.keys() else 0,
        )
        for row in rows
    )
    return _build_reasoning_report_tuples(
        tuples, now, days=days, baseline=baseline, provider=provider,
        model_filter=model_filter, session_models=session_models,
    )


def _metric(value: str, ratio: float | None, *, baseline: bool, compact: bool) -> Text:
    cell = Text(value)
    if ratio is None:
        cell.append(" (—)", style="dim")
    elif not baseline:
        delta = "" if compact else f" {(ratio - 1) * 100:+.0f}%"
        style = ""
        if ratio < 0.95:
            style = "green"
        elif ratio >= 1.5:
            style = "red"
        elif ratio > 1.05:
            style = "yellow"
        cell.append(f" ({ratio:.2f}×{delta})", style=style)
    return cell


def _format_level_cost(cost: float, stats: LevelStats) -> str:
    if stats.unpriced_samples > 0 and stats.priced_samples == 0:
        return "unpriced"
    cost_text = f"${cost:.2g}" if 0 < cost < 0.01 else format_usd(cost)
    if stats.unpriced_samples > 0:
        cost_text = f"{cost_text}+"
    return cost_text


def _row_cells(
    model: ModelReasoningComparison, index: int, stats: LevelStats,
    *, show_steps: bool, show_median: bool, compact: bool, measure: str = "tokens",
) -> list[Text]:
    baseline = stats.level == model.baseline_level
    label = Text(stats.level, style="bold cyan" if baseline else "")
    if baseline:
        label.append(" (base)", style="dim")
    count = Text(f"{stats.samples:,}")
    if stats.samples < LOW_SAMPLE_THRESHOLD:
        count.append("*", style="dim")

    cells = [Text(model.model if index == 0 else ""), label, count]
    if show_steps:
        cells.append(Text(f"{stats.avg_steps_per_sample:.1f}"))
    if measure == "usd":
        metrics: list[tuple[str, float | None]] = [
            (_format_level_cost(stats.mean_output_cost, stats), None),
        ]
        if show_median:
            metrics.append((_format_level_cost(stats.median_output_cost, stats), None))
        metrics.append((_format_level_cost(stats.mean_cost, stats), stats.cost_ratio))
    else:
        metrics = [
            (format_tokens(stats.mean_output), stats.output_ratio),
        ]
        if show_median:
            metrics.append((format_tokens(stats.median_output), stats.median_output_ratio))
        metrics.append((format_tokens(stats.mean_total), stats.total_ratio))
    cells.extend(_metric(value, ratio, baseline=baseline, compact=compact) for value, ratio in metrics)
    return cells


def _provider_table(
    family: str, models: list[ModelReasoningComparison], width: int, *, per_turn: bool, measure: str = "tokens",
) -> Table:
    model_width = max(5, min(max(len(model.model) for model in models), width // 4, 28))
    level_width = max(
        len(stats.level) + (len(" (base)") if stats.level == model.baseline_level else 0)
        for model in models for stats in model.levels
    )
    level_width = max(5, min(level_width, width // 5, 20))
    count_header = "Turns" if per_turn else "Steps"
    out_header = "Output $" if measure == "usd" else "Output"
    tot_header = "Est. $" if measure == "usd" else "Total"

    # Width caps from the spec, then drop the redundant percent first, then the
    # median and steps columns, until every row fits on one line.
    layouts = dict.fromkeys(
        (show_steps and per_turn and width >= 92, show_median and width >= 115, compact or width < 100)
        for show_steps, show_median, compact in (
            (True, True, False), (True, True, True), (True, False, True), (False, False, True),
        )
    )
    for show_steps, show_median, compact in layouts:
        headers = [count_header] + (["Steps/t"] if show_steps else []) + [out_header]
        headers += (["Med. Out"] if show_median else []) + [tot_header]
        rows = [
            _row_cells(model, index, stats, show_steps=show_steps, show_median=show_median, compact=compact, measure=measure)
            for model in models for index, stats in enumerate(model.levels)
        ]
        widths = [
            max(len(header), *(row[column].cell_len for row in rows))
            for column, header in enumerate(headers, start=2)
        ]
        if model_width + level_width + sum(widths) + len(headers) + 1 <= width:
            break

    title = Text(family, style=PROVIDER_STYLES[family])
    table = Table(title=title, title_justify="left", box=box.SIMPLE,
                  padding=(0, 1, 0, 0), pad_edge=False, show_edge=False)
    table.add_column("Model", width=model_width, overflow="fold")
    table.add_column("Level", width=level_width, overflow="fold")
    for header in headers:
        table.add_column(header, justify="right")
    for row in rows:
        table.add_row(*row)
    return table


def render_reasoning_report(
    report: ReasoningReport, width: int, *, unit: str = "turn", measure: str = "tokens",
) -> list[RenderableType]:
    window = "all time" if report.days is None else f"last {report.days} days"
    header = Text(f"Reasoning level comparison (baseline: {report.baseline_level} = 1.00×)", style="bold")
    header.append(f" · {window}", style="dim")
    if report.provider_filter != "all":
        header.append(f" · {family_label(report.provider_filter)}", style="dim")

    result: list[RenderableType] = [header]
    sections = []
    if unit in ("turn", "both"):
        sections.append(("Per turn", report.per_turn))
    if unit in ("step", "both"):
        sections.append(("Per step", report.per_step))

    low_samples = False
    for title, models in sections:
        per_turn = title == "Per turn"
        result.append(Text(title, style="bold"))
        if not models:
            message = "No labeled steps were found."
            if per_turn and report.labeled_steps:
                message = "No labeled steps with a turn ID were found."
            if report.unlabeled_steps:
                message += " Run t3-top --sync to refresh stored labels."
            result.append(Text(message, style="dim"))
        for family, group in groupby(models, key=lambda model: model.family):
            provider_models = list(group)
            result.append(_provider_table(family, provider_models, width, per_turn=per_turn, measure=measure))
        low_samples |= any(stats.samples < LOW_SAMPLE_THRESHOLD for model in models for stats in model.levels)

    if low_samples:
        result.append(Text(f"* fewer than {LOW_SAMPLE_THRESHOLD} samples (noisy)", style="dim"))
    if report.unlabeled_steps:
        result.append(Text(f"Unlabeled steps excluded: {report.unlabeled_steps:,}", style="dim"))
    if unit in ("turn", "both") and report.ungrouped_turn_steps:
        result.append(Text(f"Steps without a turn ID excluded from per-turn totals: {report.ungrouped_turn_steps:,}",
                           style="dim"))
    return result


class ReasoningCache:
    """Rebuild the reasoning report at most every ``max_age`` seconds or when parameters change.

    With ``background=True``, builds run on a daemon thread and ``get`` returns
    a previous report only when it matches the requested scope and baseline.
    """

    def __init__(
        self,
        max_age: float = 15.0,
        clock: Callable[[], float] = clock_time.monotonic,
        reader: Callable[[ReasoningScope, str], ReasoningReport] | None = None,
        background: bool = False,
    ) -> None:
        self.max_age = max_age
        self.clock = clock
        self.reader = reader
        self.background = background
        self.report: ReasoningReport | None = None
        self.built_at: float | None = None
        self._key: tuple[ReasoningScope, str] | None = None
        self._pending_force: tuple[ReasoningScope, str] | None = None
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    @property
    def refreshing(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def get(
        self,
        *,
        scope: ReasoningScope,
        baseline: str = DEFAULT_BASELINE_LEVEL,
        force: bool = False,
    ) -> ReasoningReport | None:
        key = (scope, baseline)
        with self._lock:
            report = self.report if self._key == key else None
            if self._pending_force != key:
                self._pending_force = None
            if self.refreshing:
                if force:
                    self._pending_force = key
                return report
            now = self.clock()
            stale = (force or self._pending_force == key or self._key != key or self.built_at is None
                     or now - self.built_at >= self.max_age)
            if not stale or self.reader is None:
                return report
            self._pending_force = None
            if not self.background:
                self.report = self.reader(scope, baseline)
                self.built_at = now
                self._key = key
                return self.report

            def work() -> None:
                try:
                    result = self.reader(scope, baseline)
                except Exception:
                    result = None
                with self._lock:
                    if result is not None or self._key != key:
                        self.report = result
                    self.built_at = self.clock()
                    self._key = key

            self._worker = threading.Thread(target=work, name="reasoning-cache", daemon=True)
            self._worker.start()
            return report
