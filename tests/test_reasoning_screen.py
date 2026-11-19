"""Tests for Tab 6 (Reasoning) screen, ReasoningCache, and TUI navigation."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from rich.console import Console

from t3_telemetry.cli import _browser_frame, _footer_line
from t3_telemetry.reasoning_report import (
    LevelStats,
    ModelReasoningComparison,
    ReasoningCache,
    ReasoningReport,
    build_reasoning_report,
)
from t3_telemetry.reasoning_screen import (
    ReasoningModelEntry,
    _build_models_table,
    _model_detail_lines,
    _reasoning_body,
    reasoning_frame,
    reasoning_model_entries,
)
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


def test_reasoning_cache_sync_and_invalidation(tmp_path: Path):
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    calls = 0
    tick = 100.0

    def reader(days=14, baseline="medium", provider="all") -> ReasoningReport:
        nonlocal calls
        calls += 1
        return ReasoningReport(
            generated_at=now + timedelta(seconds=calls),
            days=days,
            provider_filter=provider,
            baseline_level=baseline,
            total_steps=100,
            labeled_steps=100,
            unlabeled_steps=0,
            ungrouped_turn_steps=0,
            per_turn=(),
            per_step=(),
        )

    cache = ReasoningCache(max_age=15.0, clock=lambda: tick, reader=reader, background=False)

    # First call builds cache
    r1 = cache.get(days=14, baseline="medium", provider="all")
    assert calls == 1 and r1 is not None

    # Repeated call with same params returns cached
    r2 = cache.get(days=14, baseline="medium", provider="all")
    assert calls == 1 and r2 == r1

    # Invalidation on changed param
    r3 = cache.get(days=7, baseline="medium", provider="all")
    assert calls == 2 and r3.days == 7

    r4 = cache.get(days=7, baseline="low", provider="all")
    assert calls == 3 and r4.baseline_level == "low"

    r5 = cache.get(days=7, baseline="low", provider="claude")
    assert calls == 4 and r5.provider_filter == "claude"

    # Force refresh
    tick += 5.0
    r6 = cache.get(days=7, baseline="low", provider="claude", force=True)
    assert calls == 5 and r6 != r5


def test_tab6_navigation_keys():
    nav = NavigationState(home_provider="claude", period="week")
    nav.reconcile(["thread-1"])
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    # Pressing 6 opens Reasoning tab and clears period & quota
    browser.handle_key("6")
    assert nav.reasoning_view is True
    assert nav.quota_view is False
    assert nav.period is None

    # Enter does not navigate into thread detail
    browser.handle_key("ENTER")
    assert nav.detail_id is None

    # Sync reasoning models and navigate
    nav.sync_reasoning_models([("Codex", "gpt-6.2-sol"), ("Claude", "claude-sonnet-5-5")])
    assert nav.reasoning_model_key == ("Codex", "gpt-6.2-sol")
    browser.handle_key("s")
    assert nav.reasoning_model_key == ("Claude", "claude-sonnet-5-5")
    browser.handle_key("w")
    assert nav.reasoning_model_key == ("Codex", "gpt-6.2-sol")

    # Tab toggles focus between models and detail
    browser.handle_key("TAB")
    assert nav.reasoning_focus == "detail"
    nav.reasoning_max_detail_scroll = 5
    browser.handle_key("s")
    assert nav.reasoning_detail_scroll == 1
    browser.handle_key("TAB")
    assert nav.reasoning_focus == "models"

    # U cycles unit (turn -> step -> turn)
    assert nav.reasoning_unit == "turn"
    browser.handle_key("u")
    assert nav.reasoning_unit == "step"
    browser.handle_key("u")
    assert nav.reasoning_unit == "turn"

    # B cycles baseline (medium -> low -> high -> none -> medium)
    assert nav.reasoning_baseline == "medium"
    browser.handle_key("b")
    assert nav.reasoning_baseline == "low"
    browser.handle_key("b")
    assert nav.reasoning_baseline == "high"
    browser.handle_key("b")
    assert nav.reasoning_baseline == "none"
    browser.handle_key("b")
    assert nav.reasoning_baseline == "medium"

    # A/D cycles days: (None, 30, 14, 7)
    assert nav.reasoning_days is None
    browser.handle_key("d")
    assert nav.reasoning_days == 30
    browser.handle_key("d")
    assert nav.reasoning_days == 14
    browser.handle_key("d")
    assert nav.reasoning_days == 7
    browser.handle_key("a")
    assert nav.reasoning_days == 14

    # P cycles provider (all -> claude -> codex -> antigravity -> all)
    assert nav.reasoning_provider == "all"
    browser.handle_key("p")
    assert nav.reasoning_provider == "claude"
    browser.handle_key("p")
    assert nav.reasoning_provider == "codex"
    browser.handle_key("p")
    assert nav.reasoning_provider == "antigravity"
    browser.handle_key("p")
    assert nav.reasoning_provider == "all"

    # M toggles detail expansion
    assert nav.reasoning_expanded is False
    browser.handle_key("m")
    assert nav.reasoning_expanded is True

    # $ toggles measure (tokens -> usd -> tokens)
    assert nav.measure == "tokens"
    browser.handle_key("$")
    assert nav.measure == "usd"
    browser.handle_key("$")
    assert nav.measure == "tokens"

    # R requests refresh
    assert nav.reasoning_refresh_requested is False
    browser.handle_key("r")
    assert nav.reasoning_refresh_requested is True

    # Esc returns to previous provider tab
    browser.handle_key("ESC")
    assert nav.reasoning_view is False
    assert nav.home_provider == "claude"

    # 6 -> 3 switches directly to codex
    browser.handle_key("6")
    assert nav.reasoning_view is True
    browser.handle_key("3")
    assert nav.reasoning_view is False
    assert nav.home_provider == "codex"


def test_reasoning_model_entries_extraction():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    report = _sample_report(now)

    # Unit 'turn' with tokens measure (multipliers based on tokens)
    entries_tokens = reasoning_model_entries(report, unit="turn", measure="tokens")
    assert len(entries_tokens) == 2
    sol_entry = entries_tokens[0]
    assert sol_entry.model == "gpt-6.2-sol"
    assert sol_entry.provider == "codex"
    assert sol_entry.total_samples == 45  # 10 + 20 + 15
    assert sol_entry.total_tokens == 172_500
    assert sol_entry.total_thinking == 62_500
    assert sol_entry.total_output == 110_000
    assert sol_entry.total_cost == pytest.approx(1.725)
    assert sol_entry.max_ratio == 2.17
    assert len(sol_entry.levels) == 3

    # Unit 'turn' with usd measure (multipliers based on cost!)
    entries_usd = reasoning_model_entries(report, unit="turn", measure="usd")
    assert entries_usd[0].max_ratio == 3.50

    # Unit 'step'
    entries_step = reasoning_model_entries(report, unit="step")
    assert len(entries_step) == 1
    assert entries_step[0].model == "gpt-6.2-sol"


def test_reasoning_models_table_responsiveness():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    entries = reasoning_model_entries(report, unit="turn")

    # Narrow width 60
    table_60 = _build_models_table(entries, selected_key=("Codex", "gpt-6.2-sol"), focused=True, show_header=True, width=60)
    out_60 = _render(table_60, 60, 10)
    assert "gpt-6.2-sol" in out_60
    assert max(len(line) for line in out_60.splitlines()) <= 60

    # Medium width 80
    table_80 = _build_models_table(entries, selected_key=("Codex", "gpt-6.2-sol"), focused=False, show_header=True, width=80)
    out_80 = _render(table_80, 80, 10)
    assert "gpt-6.2-sol" in out_80
    assert "cost" in out_80 or "Est. $" in out_80
    assert max(len(line) for line in out_80.splitlines()) <= 80

    # Wide width 120
    table_120 = _build_models_table(entries, selected_key=("Claude", "claude-sonnet-5-5"), focused=True, show_header=True, width=120)
    out_120 = _render(table_120, 120, 10)
    assert "Think" in out_120
    assert "Output" in out_120
    assert "Est. $" in out_120
    assert "Levels" not in out_120
    assert max(len(line) for line in out_120.splitlines()) <= 120

    # Measure = USD (headers remain stable without shifting columns, ratios flip to cost)
    entries_usd = reasoning_model_entries(report, unit="turn", measure="usd")
    table_usd = _build_models_table(entries_usd, selected_key=("Codex", "gpt-6.2-sol"), focused=False, show_header=True, width=120, measure="usd")
    out_usd = _render(table_usd, 120, 10)
    assert "Max ×" in out_usd
    assert "3.50×" in out_usd
    assert "Est. $" in out_usd
    assert "Levels" not in out_usd


def test_model_detail_lines_compact_and_expanded():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    model = report.per_turn[0]  # gpt-6.2-sol

    # Compact mode (tokens)
    lines_tok = _model_detail_lines(model, unit="turn", expanded=False, width=80, measure="tokens")
    rendered_tok = "\n".join(line.plain for line in lines_tok)
    assert "medium" in rendered_tok
    assert "base" in rendered_tok
    assert "low" in rendered_tok
    assert "high" in rendered_tok
    assert "Multiplier" in rendered_tok
    assert "Change" in rendered_tok
    assert "Est. $" in rendered_tok
    assert "2.17×" in rendered_tok
    assert "+117%" in rendered_tok
    assert "-50%" in rendered_tok
    assert "Totals:" in rendered_tok

    # Compact mode (usd): headers stay stable, ratios flip to cost
    lines_usd = _model_detail_lines(model, unit="turn", expanded=False, width=80, measure="usd")
    rendered_usd = "\n".join(line.plain for line in lines_usd)
    assert "Multiplier" in rendered_usd
    assert "Change" in rendered_usd
    assert "Est. $" in rendered_usd
    assert "3.50×" in rendered_usd
    assert "+250%" in rendered_usd
    assert "62.5k" in rendered_usd  # Tokens remain visible
    assert "172k" in rendered_usd

    # Expanded mode
    lines_exp = _model_detail_lines(model, unit="turn", expanded=True, width=120, measure="tokens")
    rendered_exp = "\n".join(line.plain for line in lines_exp)
    assert "med.think" in rendered_exp
    assert "med.output" in rendered_exp
    assert "med.total" in rendered_exp
    assert "med.cost" in rendered_exp
    assert "sum:" in rendered_exp


def test_reasoning_frame_loading_and_empty():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    nav = NavigationState(reasoning_view=True)

    # Loading / refreshing state
    header_load, panel_load = reasoning_frame(None, nav, 24, 80, now=now, refreshing=True)
    out_load = _render(panel_load, 80, 22)
    assert "6 ● Reasoning" in out_load
    assert "Building reasoning efficiency report" in out_load
    assert "building…" in header_load.plain

    # Empty report
    empty = ReasoningReport(now, 14, "all", "medium", 0, 0, 0, 0, (), ())
    _, panel_empty = reasoning_frame(empty, nav, 24, 80, now=now)
    out_empty = _render(panel_empty, 80, 22)
    assert "No labeled reasoning steps recorded yet" in out_empty


def test_reasoning_frame_renders_and_fits_geometries():
    now = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
    report = _sample_report(now)

    for h, w in [(24, 60), (24, 80), (40, 120)]:
        nav = NavigationState(reasoning_view=True)
        nav.sync_reasoning_models([e.key for e in reasoning_model_entries(report, unit="turn")])
        frame = _browser_frame([], None, nav, h, w, reasoning=report, now=now)
        out = _render(frame, w, h)
        assert "Reasoning" in out
        assert "gpt-6.2-sol" in out
        lines = out.splitlines()
        assert len(lines) <= h, f"Height exceeded at {w}x{h}: got {len(lines)}"
        assert all(len(line) <= w for line in lines), f"Width exceeded at {w}x{h}"


def test_footer_line_for_reasoning_view():
    nav = NavigationState(reasoning_view=True)
    foot_80 = _footer_line(nav, None, 80)
    assert "1-4 provider" in foot_80.plain
    assert "5 quota" in foot_80.plain
    assert "U turn" in foot_80.plain
    assert "Tab detail" in foot_80.plain
    assert "W/S move" in foot_80.plain
    assert "$ cost" in foot_80.plain
    assert "Esc home" in foot_80.plain
    assert "q quit" in foot_80.plain

    nav_usd = NavigationState(reasoning_view=True, measure="usd")
    foot_usd = _footer_line(nav_usd, None, 80)
    assert "$ tokens" in foot_usd.plain
