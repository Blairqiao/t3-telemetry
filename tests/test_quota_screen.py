"""Tests for the dedicated Quota overview page, QuotaCache, and pool merging."""

from __future__ import annotations

import io
from argparse import Namespace
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from t3_telemetry.cli import _browser_frame, run_live_loop
from t3_telemetry.limits import LimitRow
from t3_telemetry.period_screen import _period_body
from t3_telemetry.quota_fit import Estimate, Headroom, ModelFit, PoolFit
from t3_telemetry.quota_report import QuotaCache, QuotaReport, format_quota_cost
from t3_telemetry.quota_screen import (
    _model_effort_cell,
    _model_effort_levels_text,
    _quota_body,
    quota_frame,
    quota_pool_entries,
)
from t3_telemetry.reasoning_report import LevelStats, ModelReasoningComparison, ReasoningReport
from t3_telemetry.store import TelemetryStore
from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter
from t3_telemetry.usage import build_store_usage_report


def _sample_report(now: datetime) -> QuotaReport:
    claude_fit = PoolFit(
        instance_id="claudeAgent",
        pool="all",
        win="weekly",
        rows=74,
        precise=False,
        lag_seconds=0,
        leak_per_hour=Estimate(0.00238, 0.0007, 0.0044),
        reference_per_dollar=0.00562,
        proportional=False,
        r2=0.623,
        models=[
            ModelFit(
                model="claude-opus-5-5",
                per_dollar=Estimate(0.00334, 0.00254, 0.0039),
                per_mtok={"cache_read": Estimate(0.00094, 0.0006, 0.0012)},
                per_mtok_mix=0.00203,
                relative=1.0,
                implied_price=None,
                solo_rows=45,
                tokens=388_121_888,
                confidence="medium",
            ),
            ModelFit(
                model="claude-fable-5-2",
                per_dollar=Estimate(0.00791, 0.00714, 0.00859),
                per_mtok={"cache_write": Estimate(0.0941, 0.0699, 0.116)},
                per_mtok_mix=0.00813,
                relative=4.0,
                implied_price=None,
                solo_rows=24,
                tokens=53_000_000,
                confidence="medium",
            ),
            ModelFit(
                model="claude-haiku-5-5",
                per_dollar=Estimate(0.005, 0.001, 0.01),
                per_mtok={},
                per_mtok_mix=0.0005,
                relative=0.25,
                implied_price=None,
                solo_rows=1,
                tokens=50_000,
                confidence="low",
            ),
        ],
        cross=[],
    )
    agy_5h_fit = PoolFit(
        instance_id="antigravity_gemini_main",
        pool="gemini",
        win="5h",
        rows=30,
        precise=True,
        lag_seconds=15,
        leak_per_hour=Estimate(0.0, 0.0, 0.001),
        reference_per_dollar=0.033,
        proportional=True,
        r2=0.98,
        models=[
            ModelFit(
                model="gemini-4-hydrogen",
                per_dollar=Estimate(0.0345, 0.03, 0.04),
                per_mtok={"input": Estimate(0.008, 0.007, 0.009)},
                per_mtok_mix=0.00843,
                relative=1.0,
                implied_price=None,
                solo_rows=18,
                tokens=32_000_000,
                confidence="high",
            ),
            ModelFit(
                model="gemini-4-neon",
                per_dollar=Estimate(0.0328, 0.028, 0.038),
                per_mtok={"input": Estimate(0.016, 0.014, 0.018)},
                per_mtok_mix=0.016,
                relative=1.9,
                implied_price=None,
                solo_rows=10,
                tokens=16_000_000,
                confidence="medium",
            ),
        ],
        cross=[],
    )
    weak_fit = PoolFit(
        instance_id="codex",
        pool="all",
        win="weekly",
        rows=20,
        precise=False,
        lag_seconds=0,
        leak_per_hour=Estimate(0.0, 0.0, 0.001),
        reference_per_dollar=None,
        proportional=None,
        r2=-0.5,
        models=[
            ModelFit(
                model="gpt-6.1-sol",
                per_dollar=None,
                per_mtok={},
                per_mtok_mix=0.01,
                relative=1.0,
                implied_price=None,
                solo_rows=8,
                tokens=50_000_000,
                confidence="medium",
            ),
        ],
        cross=[],
    )
    headrooms = [
        Headroom(
            instance_id="claudeAgent",
            pool="all",
            win="weekly",
            used=0.78,
            resets_at=now + timedelta(days=3, hours=11),
            observed_at=now,
            burn_per_hour=0.0403,
            blocks_at=now + timedelta(hours=5),
            left={"claude-opus-5-5": (65.8, 108_200_000), "claude-fable-5-2": (27.8, 27_100_000)},
        ),
        Headroom(
            instance_id="antigravity_gemini_main",
            pool="gemini",
            win="5h",
            used=0.121,
            resets_at=now + timedelta(hours=3, minutes=30),
            observed_at=now,
            burn_per_hour=0.03,
            blocks_at=None,
            left={"gemini-4-hydrogen": (25.5, 104_300_000), "gemini-4-neon": (26.8, 54_900_000)},
        ),
        Headroom(
            instance_id="codex",
            pool="all",
            win="weekly",
            used=0.36,
            resets_at=now + timedelta(days=4),
            observed_at=now,
            burn_per_hour=None,
            blocks_at=None,
            left={},
        ),
    ]
    collecting = [("codex", "all", "5h", 2)]
    return QuotaReport(
        generated_at=now,
        days=14,
        fits=[claude_fit, agy_5h_fit, weak_fit],
        collecting=collecting,
        headroom=headrooms,
        unmapped_steps=17,
    )


def _render(renderable, width: int, height: int) -> str:
    buf = io.StringIO()
    Console(file=buf, width=width, height=height, color_system=None).print(renderable)
    return buf.getvalue()


def test_quota_cache_sync_and_force(tmp_path: Path):
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    calls = 0
    tick = 100.0

    def reader(_dir: Path) -> QuotaReport:
        nonlocal calls
        calls += 1
        return QuotaReport(now + timedelta(seconds=calls), 14, [], [], [], 0)

    cache = QuotaCache(max_age=15.0, clock=lambda: tick, reader=reader, background=False)
    r1 = cache.get(tmp_path)
    assert calls == 1 and r1 is not None
    r2 = cache.get(tmp_path)
    assert calls == 1 and r2 == r1
    tick += 10.0
    assert cache.get(tmp_path, force=True) != r1
    assert calls == 2
    tick += 20.0
    cache.get(tmp_path)
    assert calls == 3


@pytest.mark.parametrize("width", [52, 70, 120])
def test_quota_page_shows_capacity_cost_left_and_relative_without_burn_reset_blocks(width: int):
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    nav = NavigationState(quota_view=True)
    limits = [
        LimitRow("antigravity_gemini_main", "antigravity", "Gemini - Main"),
        LimitRow("claudeAgent", "claude", "Claude"),
        LimitRow("codex", "codex", "Codex"),
    ]
    header, panel = quota_frame(report, nav, 40, width, now=now, limits=limits)
    assert header.cell_len == width
    body = _quota_body(report, nav, 36, width - 4, now, limits=limits)
    assert len(body) == 36
    assert all(line.cell_len == width - 4 for line in body)
    text = "\n".join(line.plain for line in body)

    # Providers each have their own panels.
    assert "● Antigravity" in text and "● Claude" in text and "● Codex" in text

    # Both 5h and weekly sections appear with active-unit capacity, remaining, and relative usage.
    assert "5-hour quota" in text and "Weekly quota" in text
    assert "Gemini - Main" in text and "Claude" in text
    assert "118.6M" in text and "104.3M" in text and "1.00×" in text
    assert "$29" not in text and "$299" not in text
    assert "1.90×" in text and "4.00×" in text
    assert "492.6M" in text and "108.4M" in text
    # Weak fit pool is marked cleanly without fake token estimates.
    assert "Codex" in text and "weak fit" in text
    # Burn/h, reset countdown, and blocks forecast are intentionally omitted.
    assert "resets" not in text and "blocks" not in text and "%/h" not in text
    # Used column and used percentages/progress bars are omitted so quota doesn't look bad.
    assert "12.1%" not in text and "78%" not in text and "36%" not in text
    if width >= 70:
        assert "Used" not in text
    # Low-confidence model and collecting pool are hidden by default.
    assert "haiku" not in text and "collecting" not in text
    assert "M to show" in text


def test_quota_page_expanded_and_filters():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)

    # Expanded shows low-confidence models and collecting pools; Codex has both 5h and weekly sections in its panel.
    nav_exp = NavigationState(quota_view=True, quota_expanded=True)
    exp_text = "\n".join(line.plain for line in _quota_body(report, nav_exp, 40, 116, now))
    assert "claude-haiku-5-5" in exp_text and "(low)" in exp_text
    assert "collecting (2/5)" in exp_text
    assert "● Codex" in exp_text
    # Within Codex's panel, both 5h collecting and weekly weak fit are separated
    codex_panel_section = exp_text.split("● Codex", 1)[1]
    assert "5-hour quota" in codex_panel_section and "Weekly quota" in codex_panel_section

    # Window filter: 5h only vs weekly only.
    nav_5h = NavigationState(quota_view=True, quota_win="5h")
    text_5h = "\n".join(line.plain for line in _quota_body(report, nav_5h, 30, 116, now))
    assert "5-hour quota" in text_5h and "Weekly quota" not in text_5h
    assert "gemini-4-hydrogen" in text_5h and "claude-opus-5-5" not in text_5h

    nav_wk = NavigationState(quota_view=True, quota_win="weekly")
    text_wk = "\n".join(line.plain for line in _quota_body(report, nav_wk, 30, 116, now))
    assert "Weekly quota" in text_wk and "5-hour quota" not in text_wk
    assert "claude-opus-5-5" in text_wk and "gemini-4-hydrogen" not in text_wk

    # Provider filter: Claude only.
    nav_claude = NavigationState(quota_view=True, home_provider="claude")
    text_claude = "\n".join(line.plain for line in _quota_body(report, nav_claude, 30, 116, now))
    assert "claude-opus-5-5" in text_claude and "gemini-4-hydrogen" not in text_claude and "Codex" not in text_claude


def test_quota_page_navigation_keys_and_scrolling():
    nav = NavigationState()
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    # 5 opens Quota page from Home, Esc closes it.
    browser.handle_key("5")
    assert nav.quota_view is True
    browser.handle_key("d")
    assert nav.quota_win == "5h"
    browser.handle_key("d")
    assert nav.quota_win == "weekly"
    browser.handle_key("a")
    assert nav.quota_win == "5h"
    browser.handle_key("a")
    assert nav.quota_win == "all"
    browser.handle_key("2")
    assert nav.home_provider == "claude" and nav.quota_view is True
    browser.handle_key("m")
    assert nav.quota_expanded is True
    browser.handle_key("r")
    assert nav.quota_refresh_requested is True
    nav.quota_max_scroll = 5
    browser.handle_key("s")
    assert nav.quota_scroll == 1
    browser.handle_key("w")
    assert nav.quota_scroll == 0
    browser.handle_key("ESC")
    assert nav.quota_view is False

    # 5 also toggles closed.
    browser.handle_key("5")
    assert nav.quota_view is True
    browser.handle_key("5")
    assert nav.quota_view is False


def test_period_page_no_longer_shows_quota_box():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    usage = build_store_usage_report(TelemetryStore(":memory:"), now)
    nav = NavigationState(period="week")
    text = "\n".join(line.plain for line in _period_body(usage, nav, 40, 116, now))
    assert "Quota" not in text
    assert "Providers & models" in text and "Top threads" in text


def test_live_loop_reads_quota_on_quota_page_and_refreshes(tmp_path: Path):
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    usage = build_store_usage_report(TelemetryStore(":memory:"), now)
    quota_reads = []

    def read_quota(directory):
        quota_reads.append(directory)
        return _sample_report(now)

    frames = []

    class FakeLive:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def update(self, frame, refresh=True):
            frames.append(_render(frame, 120, 40))

    keys = iter([None, "5", "r", "ESC", "q"])

    class FakeAdapter(TerminalAdapter):
        def read_key(self, timeout: float):
            return next(keys)

        def size(self):
            return 40, 120

    args = Namespace(interval=0.5, t3_dir=tmp_path, store=tmp_path / "store.db", no_store=True,
                     max_steps=20, thread_query=None, offline=True)
    assert run_live_loop(args, console=Console(file=io.StringIO(), width=120, height=40),
                         _adapter=FakeAdapter(), _clock=lambda: 0.0, _live_cls=FakeLive,
                         _usage_cache=SimpleNamespace(get=lambda *a, **kw: usage),
                         _quota_cache=QuotaCache(reader=read_quota, background=False)) == 0
    assert len(quota_reads) == 2
    assert any("5-hour quota" in frame and "Weekly quota" in frame and "claude-opus-5-5" in frame for frame in frames)
    # Home footer advertises 5 quota.
    assert any("5 quota" in frame for frame in frames)


def test_quota_pool_entries_filter():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    assert len(quota_pool_entries(report, "all")) == 4
    assert [e.win for e in quota_pool_entries(report, "5h")] == ["5h", "5h"]
    assert [e.win for e in quota_pool_entries(report, "weekly")] == ["weekly", "weekly"]
    assert [e.instance_id for e in quota_pool_entries(report, "all", provider="claude")] == ["claudeAgent"]


def test_quota_pool_entries_cluster_by_provider():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    base = _sample_report(now)
    extra_fits = [
        PoolFit("codex", "all", "5h", 20, False, 0, Estimate(0.0, 0.0, 0.0), None, False, 0.4, [], []),
        PoolFit("claudeAgent", "all", "5h", 20, False, 0, Estimate(0.0, 0.0, 0.0), None, False, 0.5, [], []),
        PoolFit("antigravity_gemini_main", "gemini", "weekly", 10, True, 30, Estimate(0.0, 0.0, 0.0), None, None, 0.9, [], []),
    ]
    report = QuotaReport(
        generated_at=now,
        days=14,
        fits=[*base.fits, *extra_fits],
        collecting=[("antigravity_gemini_main", "3p", "5h", 15)],
        headroom=base.headroom,
        unmapped_steps=0,
    )
    assert [e.key for e in quota_pool_entries(report, "all")] == [
        ("antigravity_gemini_main", "gemini", "5h"),
        ("antigravity_gemini_main", "gemini", "weekly"),
        ("antigravity_gemini_main", "3p", "5h"),
        ("claudeAgent", "all", "5h"),
        ("claudeAgent", "all", "weekly"),
        ("codex", "all", "5h"),
        ("codex", "all", "weekly"),
    ]


def test_format_quota_cost():
    fit_good = PoolFit("c", "p", "w", 10, False, 0, Estimate(0.0, 0.0, 0.0), None, False, 0.5, [], [])
    fit_bad_r2 = PoolFit("c", "p", "w", 10, False, 0, Estimate(0.0, 0.0, 0.0), None, False, -0.1, [], [])

    m_valid = ModelFit("m", Estimate(0.005, 0.004, 0.006), {}, None, None, None, 1, 10, "medium")
    assert format_quota_cost(fit_good, m_valid, 1.0) == "$200"

    m_large = ModelFit("m", Estimate(0.0005, 0.0004, 0.0006), {}, None, None, None, 1, 10, "medium")
    assert format_quota_cost(fit_good, m_large, 1.0) == "$2,000"

    m_none = ModelFit("m", None, {}, None, None, None, 1, 10, "low")
    assert format_quota_cost(fit_good, m_none, 1.0) == "—"

    m_zero = ModelFit("m", Estimate(0.0, 0.0, 0.0), {}, None, None, None, 1, 10, "low")
    assert format_quota_cost(fit_good, m_zero, 1.0) == "—"

    m_cross_zero = ModelFit("m", Estimate(0.005, -0.001, 0.01), {}, None, None, None, 1, 10, "low")
    assert format_quota_cost(fit_good, m_cross_zero, 1.0) == "—"

    assert format_quota_cost(fit_bad_r2, m_valid, 1.0) == "—"


def _sample_effort_report(now: datetime) -> ReasoningReport:
    opus_comparison = ModelReasoningComparison(
        provider="claudeAgent",
        family="Claude",
        model="claude-opus-5-5",
        baseline_level="low",
        has_baseline=True,
        levels=(
            LevelStats(
                level="low", samples=10, total_steps=20, avg_steps_per_sample=2.0,
                mean_thinking=100.0, median_thinking=100.0, mean_output=500.0, median_output=500.0,
                mean_total=1000.0, median_total=1000.0, mean_cost=0.01, median_cost=0.01,
                sum_thinking=1000, sum_output=5000, sum_total=10000, sum_cost=0.10,
                thinking_ratio=1.0, output_ratio=1.0, total_ratio=1.0, cost_ratio=1.0,
            ),
            LevelStats(
                level="medium", samples=10, total_steps=25, avg_steps_per_sample=2.5,
                mean_thinking=300.0, median_thinking=300.0, mean_output=700.0, median_output=700.0,
                mean_total=1450.0, median_total=1450.0, mean_cost=0.0145, median_cost=0.0145,
                sum_thinking=3000, sum_output=7000, sum_total=14500, sum_cost=0.145,
                thinking_ratio=3.0, output_ratio=1.4, total_ratio=1.45, cost_ratio=1.45,
            ),
            LevelStats(
                level="high", samples=8, total_steps=30, avg_steps_per_sample=3.75,
                mean_thinking=800.0, median_thinking=800.0, mean_output=1100.0, median_output=1100.0,
                mean_total=2100.0, median_total=2100.0, mean_cost=0.021, median_cost=0.021,
                sum_thinking=6400, sum_output=8800, sum_total=16800, sum_cost=0.168,
                thinking_ratio=8.0, output_ratio=2.2, total_ratio=2.10, cost_ratio=2.10,
            ),
        ),
    )
    return ReasoningReport(
        generated_at=now,
        days=14,
        provider_filter="all",
        baseline_level="low",
        total_steps=75,
        labeled_steps=75,
        unlabeled_steps=0,
        ungrouped_turn_steps=0,
        per_turn=(opus_comparison,),
        per_step=(opus_comparison,),
    )


def test_quota_effort_helpers():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    effort = _sample_effort_report(now)

    # Top multiplier vs baseline is max(1.45, 2.10) = 2.10
    assert _model_effort_cell(effort, "claudeAgent", "claude-opus-5-5").plain == "2.10×"
    assert _model_effort_cell(effort, "Claude", "claude-opus-5-5").plain == "2.10×"
    # Cross-pool fallback resolves 3p models using candidate with ratio data
    assert _model_effort_cell(effort, "antigravity_gemini_main", "claude-opus-5-5").plain == "2.10×"
    # Fallback when no report or unknown model
    assert _model_effort_cell(None, "claudeAgent", "claude-opus-5-5").plain == "—"
    assert _model_effort_cell(effort, "codex", "gpt-6.2").plain == "—"

    # Expanded levels text
    levels_text = _model_effort_levels_text(effort, "claudeAgent", "claude-opus-5-5")
    assert levels_text is not None
    assert "effort (tokens):" in levels_text.plain
    assert "low (base)" in levels_text.plain
    assert "medium 1.45×" in levels_text.plain
    assert "high 2.10×" in levels_text.plain

    levels_usd = _model_effort_levels_text(effort, "claudeAgent", "claude-opus-5-5", measure="usd")
    assert levels_usd is not None
    assert "effort (cost):" in levels_usd.plain

    # Distinguish absent baseline ("no base") from incomplete pricing ("unpriced") and zero-cost ("—")
    base_comp = effort.per_turn[0]
    no_base = ModelReasoningComparison(
        provider=base_comp.provider,
        family=base_comp.family,
        model="claude-no-base",
        baseline_level="low",
        has_baseline=False,
        levels=(
            replace(base_comp.levels[1], cost_ratio=None, total_ratio=None),
            replace(base_comp.levels[2], cost_ratio=None, total_ratio=None),
        ),
    )
    unpriced_base = ModelReasoningComparison(
        provider=base_comp.provider,
        family=base_comp.family,
        model="claude-unpriced",
        baseline_level="low",
        has_baseline=True,
        levels=(
            replace(base_comp.levels[0], cost_ratio=None, priced_samples=0, unpriced_samples=5),
            replace(base_comp.levels[1], cost_ratio=None, priced_samples=0, unpriced_samples=5),
        ),
    )
    free_base = ModelReasoningComparison(
        provider=base_comp.provider,
        family=base_comp.family,
        model="claude-free",
        baseline_level="low",
        has_baseline=True,
        levels=(
            replace(base_comp.levels[0], mean_cost=0.0, cost_ratio=None, priced_samples=5, unpriced_samples=0),
            replace(base_comp.levels[1], mean_cost=0.0, cost_ratio=None, priced_samples=5, unpriced_samples=0),
        ),
    )
    edge_effort = replace(effort, per_turn=(no_base, unpriced_base, free_base))
    assert _model_effort_cell(edge_effort, "claudeAgent", "claude-no-base", measure="usd").plain == "no base"
    assert _model_effort_cell(edge_effort, "claudeAgent", "claude-unpriced", measure="usd").plain == "unpriced"
    assert _model_effort_cell(edge_effort, "claudeAgent", "claude-unpriced", measure="tokens").plain == "1.45×"
    assert _model_effort_cell(edge_effort, "claudeAgent", "claude-free", measure="usd").plain == "—"

    # None when no effort or single level
    assert _model_effort_levels_text(None, "claudeAgent", "claude-opus-5-5") is None


def test_quota_screen_renders_inline_effort_and_expanded_levels():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    effort = _sample_effort_report(now)
    limits = [
        LimitRow("claudeAgent", "claude", "Claude"),
        LimitRow("antigravity_gemini_main", "antigravity", "Gemini - Main"),
    ]

    # Compact quota view (quota_expanded=False)
    nav_compact = NavigationState(quota_view=True, quota_expanded=False)
    body_compact = _quota_body(report, nav_compact, 36, 100, now, limits=limits, effort=effort)
    text_compact = "\n".join(line.plain for line in body_compact)

    assert "Effort × (tok)" in text_compact
    assert "2.10×" in text_compact
    assert "effort (" not in text_compact
    assert "Effort × compares thinking levels by tokens ($ for cost)." in text_compact

    # Expanded quota view (quota_expanded=True) shows low-confidence models/pools
    # but does NOT expand effort levels for all models automatically.
    nav_expanded = NavigationState(quota_view=True, quota_expanded=True)
    body_expanded = _quota_body(report, nav_expanded, 36, 100, now, limits=limits, effort=effort)
    text_expanded = "\n".join(line.plain for line in body_expanded)

    assert "Effort × (tok)" in text_expanded
    assert "2.10×" in text_expanded
    assert "effort (" not in text_expanded

    # Expanding effort for a specific model via toggle_quota_effort
    opus_key = ("claudeAgent", "all", "weekly", "claude-opus-5-5")
    nav_expanded.toggle_quota_effort(opus_key)
    body_effort = _quota_body(report, nav_expanded, 36, 100, now, limits=limits, effort=effort)
    text_effort = "\n".join(line.plain for line in body_effort)
    assert "effort (tokens): low (base) · medium 1.45× · high 2.10×" in text_effort

    # Measure toggle ($) switches scale to cost
    nav_expanded.toggle_measure()
    assert nav_expanded.measure == "usd"
    body_usd = _quota_body(report, nav_expanded, 36, 100, now, limits=limits, effort=effort)
    text_usd = "\n".join(line.plain for line in body_usd)
    assert "Effort × ($)" in text_usd
    assert "effort (cost): low (base) · medium 1.45× · high 2.10×" in text_usd
    assert "Effort × compares thinking levels by cost ($ for tokens)." in text_usd


def test_quota_model_selection_and_effort_toggle():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    effort = _sample_effort_report(now)
    limits = [
        LimitRow("antigravity_gemini_main", "antigravity", "Gemini - Main"),
        LimitRow("claudeAgent", "claude", "Claude"),
        LimitRow("codex", "codex", "Codex"),
    ]

    nav = NavigationState(quota_view=True)
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    # Initial render populates model keys and defaults selection to the first model
    body = _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    assert nav.quota_model_keys
    first_key = nav.quota_model_keys[0]
    assert nav.quota_model_key == first_key

    # First model has selection marker ▶
    text = "\n".join(line.plain for line in body)
    assert f"▶ {first_key[3]}" in text

    # Moving down selects second model
    browser.handle_key("s")
    second_key = nav.quota_model_keys[1]
    assert nav.quota_model_key == second_key
    body = _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    text = "\n".join(line.plain for line in body)
    assert f"▶ {second_key[3]}" in text
    assert f"▶ {first_key[3]}" not in text

    # Moving up selects first model again
    browser.handle_key("w")
    assert nav.quota_model_key == first_key

    # Navigate to claude-opus-5-5
    opus_key = ("claudeAgent", "all", "weekly", "claude-opus-5-5")
    while nav.quota_model_key != opus_key:
        browser.handle_key("s")

    # Pressing 'e' toggles effort for claude-opus-5-5 specifically
    browser.handle_key("e")
    assert opus_key in nav.quota_effort_models
    body = _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    text = "\n".join(line.plain for line in body)
    assert "effort (tokens): low (base) · medium 1.45× · high 2.10×" in text

    # Pressing 'e' again collapses effort
    browser.handle_key("e")
    assert opus_key not in nav.quota_effort_models
    body = _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    text = "\n".join(line.plain for line in body)
    assert "effort (" not in text

    # Enter also toggles effort for selected model
    browser.handle_key("ENTER")
    assert opus_key in nav.quota_effort_models
    body = _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    text = "\n".join(line.plain for line in body)
    assert "effort (tokens): low (base) · medium 1.45× · high 2.10×" in text

    # Pressing 'M' expands pools/models but does NOT expand effort for other models
    browser.handle_key("m")
    assert nav.quota_expanded is True
    body = _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    text = "\n".join(line.plain for line in body)
    assert "claude-haiku-5-5" in text
    # Only opus has effort expanded
    assert nav.quota_effort_models == {opus_key}

    # Esc closes quota view and resets selection/expanded effort
    browser.handle_key("ESC")
    assert nav.quota_view is False
    assert nav.quota_model_key is None
    assert len(nav.quota_effort_models) == 0


def test_quota_tab_switches_provider_panels():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    effort = _sample_effort_report(now)
    limits = [
        LimitRow("antigravity_gemini_main", "antigravity", "Gemini - Main"),
        LimitRow("claudeAgent", "claude", "Claude"),
        LimitRow("codex", "codex", "Codex"),
    ]

    nav = NavigationState(quota_view=True)
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    # Initial frame sets up families: Antigravity, Claude, Codex
    _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    assert nav.quota_panel_families == ["Antigravity", "Claude", "Codex"]
    assert nav.quota_panel_family == "Antigravity"
    assert nav.quota_model_key == ("antigravity_gemini_main", "gemini", "5h", "gemini-4-hydrogen")

    # TAB does NOT scroll quota_win; it switches to Claude panel
    browser.handle_key("TAB")
    assert nav.quota_win == "all"
    assert nav.quota_panel_family == "Claude"
    assert nav.quota_model_key == ("claudeAgent", "all", "weekly", "claude-opus-5-5")

    # TAB again switches to Codex panel
    browser.handle_key("TAB")
    assert nav.quota_win == "all"
    assert nav.quota_panel_family == "Codex"

    # TAB wraps back to Antigravity
    browser.handle_key("TAB")
    assert nav.quota_panel_family == "Antigravity"
    assert nav.quota_model_key == ("antigravity_gemini_main", "gemini", "5h", "gemini-4-hydrogen")

    # Shift-Tab (SHIFT_TAB) switches in reverse: Antigravity -> Codex -> Claude -> Antigravity
    browser.handle_key("SHIFT_TAB")
    assert nav.quota_panel_family == "Codex"
    browser.handle_key("SHIFT_TAB")
    assert nav.quota_panel_family == "Claude"
    assert nav.quota_model_key == ("claudeAgent", "all", "weekly", "claude-opus-5-5")

    # A and D continue to switch quota_win
    browser.handle_key("d")
    assert nav.quota_win == "5h"
    _quota_body(report, nav, 36, 100, now, limits=limits, effort=effort)
    assert nav.quota_win == "5h"
    browser.handle_key("a")
    assert nav.quota_win == "all"


@pytest.mark.parametrize("size", [(61, 110), (32, 80), (32, 52)])
def test_quota_screen_25pct_remaining_both_units_and_partial_pricing(size: tuple[int, int]):
    height, width = size
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    fit = PoolFit(
        instance_id="claudeAgent",
        pool="all",
        win="5h",
        rows=20,
        precise=True,
        lag_seconds=0,
        leak_per_hour=Estimate(0.0, 0.0, 0.0),
        reference_per_dollar=0.01,
        proportional=True,
        r2=0.92,
        models=[
            ModelFit(
                model="claude-opus-5-5",
                per_dollar=Estimate(0.01, 0.008, 0.012),
                per_mtok={},
                per_mtok_mix=0.01,
                relative=1.0,
                implied_price=None,
                solo_rows=10,
                tokens=10_000_000,
                confidence="high",
                unpriced=False,
            ),
            ModelFit(
                model="claude-unpriced-1",
                per_dollar=None,
                per_mtok={},
                per_mtok_mix=0.02,
                relative=2.0,
                implied_price=None,
                solo_rows=8,
                tokens=5_000_000,
                confidence="medium",
                unpriced=True,
            ),
        ],
        cross=[],
    )
    weak_fit = PoolFit(
        instance_id="codex",
        pool="all",
        win="weekly",
        rows=10,
        precise=False,
        lag_seconds=0,
        leak_per_hour=Estimate(0.0, 0.0, 0.0),
        reference_per_dollar=None,
        proportional=None,
        r2=-0.2,
        models=[
            ModelFit(
                model="gpt-6.1-sol",
                per_dollar=None,
                per_mtok={},
                per_mtok_mix=0.01,
                relative=1.0,
                implied_price=None,
                solo_rows=5,
                tokens=1_000_000,
                confidence="medium",
                unpriced=False,
            ),
        ],
        cross=[],
    )
    hr = Headroom(
        instance_id="claudeAgent",
        pool="all",
        win="5h",
        used=0.75,
        resets_at=now + timedelta(hours=2),
        observed_at=now,
        burn_per_hour=0.1,
        blocks_at=None,
        left={},
    )
    report = QuotaReport(now, 14, [fit, weak_fit], [], [hr], 0)
    nav = NavigationState(quota_view=True, quota_expanded=True)
    limits = [LimitRow("claudeAgent", "claude", "Claude"), LimitRow("codex", "codex", "Codex")]

    tok_text = "\n".join(line.plain for line in _quota_body(report, nav, height - 4, width - 4, now, limits=limits))
    assert "100.0M" in tok_text and "25.0M" in tok_text
    assert "50.0M" in tok_text and "12.5M" in tok_text
    assert "$100" not in tok_text and "$25" not in tok_text
    assert "weak fit" in tok_text

    nav.toggle_measure()
    assert nav.measure == "usd"
    usd_text = "\n".join(line.plain for line in _quota_body(report, nav, height - 4, width - 4, now, limits=limits))
    assert "$100" in usd_text and "$25" in usd_text
    assert "100.0M" not in usd_text and "25.0M" not in usd_text
    assert "unpriced" in usd_text
    assert "weak fit" in usd_text and "—" in usd_text

