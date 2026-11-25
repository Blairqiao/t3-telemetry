"""Tests for calendar effort detail, ReasoningCache, and TUI navigation."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dataclasses import replace
from threading import Event

import pytest
from rich.console import Console

from t3_telemetry.cli import _browser_frame, _footer_line
from t3_telemetry.reasoning_report import (
    LevelStats,
    ModelReasoningComparison,
    ReasoningCache,
    ReasoningReport,
    ReasoningScope,
    build_reasoning_report,
)
from t3_telemetry.reasoning_screen import _model_detail_lines, reasoning_frame
from t3_telemetry.usage import period_window
from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter


def _render(renderable, width: int, height: int) -> str:
    buf = io.StringIO()
    Console(file=buf, width=width, height=height, color_system=None).print(renderable)
    return buf.getvalue()


def _sample_report(now: datetime) -> ReasoningReport:
    low = LevelStats(
        level="low",
        samples=10,
        total_steps=15,
        avg_steps_per_sample=1.5,
        mean_thinking=500.0,
        median_thinking=450.0,
        mean_output=1_000.0,
        median_output=900.0,
        mean_total=1_500.0,
        median_total=1_350.0,
        mean_cost=0.015,
        median_cost=0.0135,
        sum_thinking=5_000,
        sum_output=10_000,
        sum_total=15_000,
        sum_cost=0.15,
        thinking_ratio=0.5,
        output_ratio=0.5,
        total_ratio=0.5,
        cost_ratio=0.5,
        median_output_ratio=0.5,
        median_total_ratio=0.5,
        mean_thinking_cost=0.005,
        mean_output_cost=0.010,
        sum_thinking_cost=0.05,
        sum_output_cost=0.10,
    )
    medium = LevelStats(
        level="medium",
        samples=20,
        total_steps=40,
        avg_steps_per_sample=2.0,
        mean_thinking=1_000.0,
        median_thinking=950.0,
        mean_output=2_000.0,
        median_output=1_900.0,
        mean_total=3_000.0,
        median_total=2_850.0,
        mean_cost=0.03,
        median_cost=0.0285,
        sum_thinking=20_000,
        sum_output=40_000,
        sum_total=60_000,
        sum_cost=0.60,
        thinking_ratio=1.0,
        output_ratio=1.0,
        total_ratio=1.0,
        cost_ratio=1.0,
        median_output_ratio=1.0,
        median_total_ratio=1.0,
        mean_thinking_cost=0.010,
        mean_output_cost=0.020,
        sum_thinking_cost=0.20,
        sum_output_cost=0.40,
    )
    high = LevelStats(
        level="high",
        samples=15,
        total_steps=45,
        avg_steps_per_sample=3.0,
        mean_thinking=2_500.0,
        median_thinking=2_400.0,
        mean_output=4_000.0,
        median_output=3_800.0,
        mean_total=6_500.0,
        median_total=6_200.0,
        mean_cost=0.065,
        median_cost=0.062,
        sum_thinking=37_500,
        sum_output=60_000,
        sum_total=97_500,
        sum_cost=0.975,
        thinking_ratio=2.5,
        output_ratio=2.0,
        total_ratio=2.17,
        cost_ratio=3.50,
        median_output_ratio=2.0,
        median_total_ratio=2.18,
        mean_thinking_cost=0.025,
        mean_output_cost=0.040,
        sum_thinking_cost=0.375,
        sum_output_cost=0.600,
    )

    model_codex = ModelReasoningComparison(
        provider="codex",
        family="Codex",
        model="gpt-6.2-sol",
        baseline_level="medium",
        has_baseline=True,
        levels=(low, medium, high),
    )
    model_claude = ModelReasoningComparison(
        provider="claude",
        family="Claude",
        model="claude-sonnet-5-5",
        baseline_level="medium",
        has_baseline=True,
        levels=(medium,),
    )

    return ReasoningReport(
        generated_at=now,
        days=14,
        provider_filter="all",
        baseline_level="medium",
        total_steps=150,
        labeled_steps=140,
        unlabeled_steps=10,
        ungrouped_turn_steps=5,
        per_turn=(model_codex, model_claude),
        per_step=(model_codex,),
    )


def test_reasoning_cache_sync_and_invalidation():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    scope = ReasoningScope(now - timedelta(days=7), now, "codex", "gpt-6.2-sol")
    tick = 100.0
    calls = []

    def reader(scope, baseline):
        calls.append((scope, baseline))
        return replace(_sample_report(now), provider_filter=scope.provider, baseline_level=baseline)

    cache = ReasoningCache(max_age=15.0, clock=lambda: tick, reader=reader)
    first = cache.get(scope=scope)
    assert cache.get(scope=scope) is first
    assert len(calls) == 1
    earlier = replace(scope, start=scope.start - timedelta(days=7), end=scope.start)
    assert cache.get(scope=earlier) is not first
    assert cache.get(scope=earlier, baseline="low").baseline_level == "low"
    other = replace(earlier, provider="claude")
    assert cache.get(scope=other, baseline="low").provider_filter == "claude"
    cache.get(scope=other, baseline="low", force=True)
    assert calls == [(scope, "medium"), (earlier, "medium"), (earlier, "low"), (other, "low"), (other, "low")]
    tick += 16
    cache.get(scope=other, baseline="low")
    assert len(calls) == 6


def test_reasoning_cache_worker_ignores_reports_for_previous_key():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    scope = ReasoningScope(now - timedelta(days=7), now, "codex", "gpt-6.2-sol")
    release = Event()
    calls = []

    def reader(scope, baseline):
        calls.append((scope, baseline))
        assert release.wait(3)
        return replace(_sample_report(now), baseline_level=baseline)

    cache = ReasoningCache(reader=reader, background=True)
    assert cache.get(scope=scope) is None
    assert cache.get(scope=scope, baseline="low") is None
    release.set()
    cache._worker.join(3)
    assert cache.get(scope=scope, baseline="low") is None
    cache._worker.join(3)
    assert cache.get(scope=scope, baseline="low").baseline_level == "low"
    assert calls == [(scope, "medium"), (scope, "low")]
    assert cache.get(scope=scope, baseline="low", force=True).baseline_level == "low"
    cache._worker.join(3)
    assert len(calls) == 3


def test_period_effort_navigation_keys():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    nav = NavigationState(quota_view=True, home_provider="codex")
    browser = TelemetryBrowser(TerminalAdapter(), nav)
    browser.handle_key("6")
    assert not nav.reasoning_view
    # In Quota view, E does NOT open a new reasoning page
    browser.handle_key("E")
    assert not nav.reasoning_view
    assert nav.quota_view is True

    # Quota view directly handles U, B, M, $, R without navigating away
    browser.handle_key("U")
    assert nav.reasoning_unit == "step"
    browser.handle_key("B")
    assert nav.reasoning_baseline == "low"
    browser.handle_key("M")
    assert nav.quota_expanded is True
    browser.handle_key("$")
    assert nav.measure == "usd"
    browser.handle_key("R")
    assert nav.quota_refresh_requested is True

    # In period view, F and ENTER on models does NOT open reasoning
    window = period_window("week", now, -1)
    nav_p = NavigationState(period="week", period_offset=-1, selected_top_id="thread-1")
    models = [("codex", "gpt-6.2"), ("codex", "gpt-6.2-sol")]
    nav_p.sync_period_models(models, window)
    browser_p = TelemetryBrowser(TerminalAdapter(), nav_p)
    browser_p.handle_key("F")
    browser_p.handle_key("ENTER")
    assert not nav_p.reasoning_view
    assert nav_p.detail_id == "thread-1"


def test_model_detail_lines_compact_and_expanded():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    model = report.per_turn[0]  # gpt-6.2-sol

    # Compact mode (tokens): one total column, no Est. $ or Think
    lines_tok = _model_detail_lines(model, unit="turn", expanded=False, width=80, measure="tokens")
    rendered_tok = "\n".join(line.plain for line in lines_tok)
    assert "medium" in rendered_tok
    assert "base" in rendered_tok
    assert "low" in rendered_tok
    assert "high" in rendered_tok
    assert "Multiplier" in rendered_tok
    assert "Change" in rendered_tok
    assert "Total tok" in rendered_tok
    assert "Est. $" not in rendered_tok
    assert "Think" not in rendered_tok
    assert "2.17×" in rendered_tok
    assert "+117%" in rendered_tok
    assert "-50%" in rendered_tok
    assert "Totals:" in rendered_tok

    # Compact mode (usd): Output, Total and multiplier all in USD, no token totals
    lines_usd = _model_detail_lines(model, unit="turn", expanded=False, width=80, measure="usd")
    rendered_usd = "\n".join(line.plain for line in lines_usd)
    assert "Multiplier" in rendered_usd
    assert "Change" in rendered_usd
    assert "Est. $" in rendered_usd
    assert "Total tok" not in rendered_usd
    assert "Think" not in rendered_usd
    assert "3.50×" in rendered_usd
    assert "+250%" in rendered_usd
    assert "$0.07" in rendered_usd
    assert "$0.04" in rendered_usd
    assert "$1.72" in rendered_usd
    assert "6.5k" not in rendered_usd
    assert "172k" not in rendered_usd

    # Expanded mode (tokens and usd)
    lines_exp = _model_detail_lines(model, unit="turn", expanded=True, width=120, measure="tokens")
    rendered_exp = "\n".join(line.plain for line in lines_exp)
    assert "Think" not in rendered_exp
    assert "Est. $" not in rendered_exp
    assert "Median" in rendered_exp and "Sum" in rendered_exp
    assert "Output" in rendered_exp and "Total tok" in rendered_exp

    lines_exp_usd = _model_detail_lines(model, unit="turn", expanded=True, width=120, measure="usd")
    rendered_exp_usd = "\n".join(line.plain for line in lines_exp_usd)
    assert "Median" in rendered_exp_usd and "Sum" in rendered_exp_usd
    assert "$1.72" in rendered_exp_usd and "tok" not in rendered_exp_usd.split("Extended Statistics", 1)[1]


def test_model_detail_lines_partial_and_unpriced_usd():
    partial = LevelStats(
        level="medium", samples=2, total_steps=2, avg_steps_per_sample=1.0,
        mean_thinking=0.0, median_thinking=0.0, mean_output=150.0, median_output=150.0,
        mean_total=150.0, median_total=150.0, mean_cost=0.002, median_cost=0.002,
        sum_thinking=0, sum_output=300, sum_total=300, sum_cost=0.002,
        mean_output_cost=0.002, sum_output_cost=0.002, median_output_cost=0.002,
        priced_samples=1, unpriced_samples=1, unpriced_tokens=200,
    )
    absent = LevelStats(
        level="high", samples=1, total_steps=1, avg_steps_per_sample=1.0,
        mean_thinking=0.0, median_thinking=0.0, mean_output=300.0, median_output=300.0,
        mean_total=300.0, median_total=300.0, mean_cost=0.0, median_cost=0.0,
        sum_thinking=0, sum_output=300, sum_total=300, sum_cost=0.0,
        mean_output_cost=0.0, sum_output_cost=0.0, median_output_cost=0.0,
        priced_samples=0, unpriced_samples=1, unpriced_tokens=300,
    )
    entry = ModelReasoningComparison("codex", "Codex", "hand-paid", "medium", True, (partial, absent))
    rendered = "\n".join(line.plain for line in _model_detail_lines(entry, width=100, expanded=True, measure="usd"))
    assert "$0.002+" in rendered
    assert "unpriced" in rendered
    assert "1.00×" not in rendered


def test_model_detail_lines_same_turn_mixed_and_free_baseline(tmp_path):
    from t3_telemetry.prices import RateCatalog, use_catalog

    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    catalog = RateCatalog.from_document({
        "hand-paid-medium": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
        },
        "hand-free": {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        },
    })
    store = TelemetryStore(tmp_path / "store.db")
    try:
        store.upsert_sessions([SessionRecord("codex", "codex", "codex")])
        store.upsert_steps([
            StepRecord(
                "codex", "paid-step", utc_iso(now - timedelta(hours=2)), "hand-paid-medium",
                input_tokens=1000, output_tokens=500, reasoning_level="medium", turn_id="t1",
            ),
            StepRecord(
                "codex", "unpriced-step", utc_iso(now - timedelta(hours=1)), "hand-paid",
                input_tokens=300, output_tokens=200, reasoning_level="medium", turn_id="t1",
            ),
            StepRecord(
                "codex", "free-med", utc_iso(now - timedelta(hours=2)), "hand-free",
                input_tokens=100, output_tokens=100, reasoning_level="medium", turn_id="tf1",
            ),
            StepRecord(
                "codex", "free-high", utc_iso(now - timedelta(hours=1)), "hand-free",
                input_tokens=200, output_tokens=300, reasoning_level="high", turn_id="tf2",
            ),
        ])
        with use_catalog(catalog):
            report = build_reasoning_report(store, now, provider="codex")
    finally:
        store.close()

    by_model = {m.model: m for m in report.per_turn}
    mixed = by_model["hand-paid"]
    med = mixed.levels[0]
    assert med.samples == 1
    assert med.priced_samples == 0
    assert med.unpriced_samples == 1
    assert med.cost_ratio is None
    assert med.sum_output_cost == pytest.approx(0.005)
    assert med.sum_cost == pytest.approx(0.007)

    mixed_lines = [line.plain for line in _model_detail_lines(mixed, width=100, expanded=True, unit="turn", measure="usd")]
    mixed_text = "\n".join(mixed_lines)
    assert "unpriced" in mixed_text
    assert "1.00×" not in mixed_text
    assert any(line.startswith("Totals:") and "$0.005+" in line and "$0.007+" in line for line in mixed_lines)
    assert any(line.startswith("Sum") and "$0.005+" in line and "$0.007+" in line for line in mixed_lines)
    assert any(line.startswith("Median") and "unpriced" in line for line in mixed_lines)

    free = by_model["hand-free"]
    free_text = "\n".join(line.plain for line in _model_detail_lines(free, width=100, expanded=True, unit="turn", measure="usd"))
    assert "$0.00" in free_text
    assert "1.00×" not in free_text


def test_reasoning_frame_loading_and_empty():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    nav = NavigationState(reasoning_view=True)

    # Loading / refreshing state
    header_load, panel_load = reasoning_frame(None, nav, 24, 80, now=now, refreshing=True)
    out_load = _render(panel_load, 80, 22)
    assert "Models › Effort" in out_load
    assert "Building reasoning efficiency report" in out_load
    assert "Effort" in header_load.plain

    # Empty report
    empty = ReasoningReport(now, 14, "all", "medium", 0, 0, 0, 0, (), ())
    _, panel_empty = reasoning_frame(empty, nav, 24, 80, now=now)
    out_empty = _render(panel_empty, 80, 22)
    assert "No labeled samples for this model and unit" in out_empty


def test_reasoning_frame_renders_and_fits_geometries():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    report = _sample_report(now)

    for h, w in [(24, 60), (24, 80), (40, 120)]:
        scope = ReasoningScope(now - timedelta(days=7), now, "codex", "gpt-6.2-sol")
        nav = NavigationState(reasoning_view=True, reasoning_scope=scope, reasoning_window_label="Last week")
        report = replace(report, per_turn=(replace(report.per_turn[0], has_baseline=False), report.per_turn[1]))
        frame = _browser_frame([], None, nav, h, w, reasoning=report, now=now)
        out = _render(frame, w, h)
        assert "Last week › Models › Effort" in out
        assert "No medium baseline samples" in out
        assert "without an end-user turn" in out
        assert "claude-sonnet" not in out and "Think" not in out
        assert "gpt-6.2-sol" in out
        lines = out.splitlines()
        assert len(lines) <= h, f"Height exceeded at {w}x{h}: got {len(lines)}"
        assert all(len(line) <= w for line in lines), f"Width exceeded at {w}x{h}"


def test_footer_line_for_reasoning_view():
    nav = NavigationState(reasoning_view=True, period="week")
    footer = _footer_line(nav, None, 110).plain
    for hint in ("U turn", "B baseline", "W/S scroll", "$ cost", "Esc back", "M stats", "R refresh"):
        assert hint in footer
    nav.measure = "usd"
    assert "$ tokens" in _footer_line(nav, None, 80).plain


def test_live_loop_opens_historical_model_effort_and_returns(tmp_path):
    from argparse import Namespace
    from types import SimpleNamespace

    from t3_telemetry.cli import run_live_loop
    from t3_telemetry.prices import CostBreakdown
    from t3_telemetry.quota_report import QuotaCache
    from t3_telemetry.usage import UsageStep, build_store_usage_report

    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    store = TelemetryStore(":memory:")
    try:
        usage = build_store_usage_report(store, now)
    finally:
        store.close()
    window = period_window("week", now, -1)
    usage.steps.append(UsageStep(window.start, "Codex", "historical", "Historical chat", "idle",
                                 False, "gpt-6.2-sol", (100, 0, 0, 50), CostBreakdown(), 0))
    usage_cache = SimpleNamespace(get=lambda *args, **kwargs: usage)
    calls = []

    def reader(scope, baseline):
        calls.append((scope, baseline))
        report = _sample_report(now)
        comparison = replace(report.per_turn[0], baseline_level=baseline, has_baseline=(baseline == "medium"))
        return replace(report, baseline_level=baseline, per_turn=(comparison,), per_step=(comparison,))

    from test_quota_screen import _sample_report as _sample_quota_report

    reasoning_cache = ReasoningCache(reader=reader)
    quota_cache = QuotaCache(reader=lambda d: _sample_quota_report(now), background=False)
    frames = []

    class CaptureLive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, frame, refresh=True):
            frames.append(_render(frame, 80, 24))

    keys = iter(["5", None, "B", "U", "M", "$", "R", "ESC", "q"])

    class Adapter(TerminalAdapter):
        def read_key(self, timeout):
            return next(keys)

        def size(self):
            return 24, 80

    args = Namespace(interval=1.0, t3_dir=tmp_path, store=tmp_path / "store.db",
                     no_store=True, offline=True, max_steps=20, thread_query=None)
    assert run_live_loop(args, console=Console(file=io.StringIO(), width=80, height=24),
                         _adapter=Adapter(), _clock=lambda: 0.0, _live_cls=lambda **kwargs: CaptureLive(),
                         _usage_cache=usage_cache, _quota_cache=quota_cache,
                         _reasoning_cache=reasoning_cache) == 0
    # Quota page asks for reasoning report to populate effort column and inline levels
    assert any(call[0].model is None for call in calls)
    assert any("Quota" in frame and "Effort" in frame for frame in frames)


def test_open_reasoning_retains_current_period_window_bounds():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    hist_win = period_window("7d", now, -1)
    nav = NavigationState(window_mode="rolling", period="7d", period_offset=-1)
    nav.sync_period_models([("codex", "gpt-6.2-sol")], hist_win)
    nav.period_model_key = ("codex", "gpt-6.2-sol")
    nav.open_reasoning()
    assert nav.reasoning_view is True
    assert nav.reasoning_scope == ReasoningScope(hist_win.start, hist_win.end, "codex", "gpt-6.2-sol")
    assert nav.reasoning_window_label == hist_win.label
    # Quota reasoning retains quota origin (period is None, quota_view is True)
    nav_q = NavigationState(quota_view=True)
    assert nav_q.period is None and nav_q.quota_view is True
