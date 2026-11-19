"""Tests for Tab 5 (Quota) screen, QuotaCache, and navigation."""

from __future__ import annotations

import io
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from t3_telemetry.cli import _browser_frame, _footer_line, run_live_loop
from t3_telemetry.quota_fit import Estimate, Headroom, ModelFit, PoolFit
from t3_telemetry.quota_report import QuotaCache, QuotaReport, format_quota_cost
from t3_telemetry.quota_screen import quota_frame, quota_pool_entries
from t3_telemetry.tui import NavigationState, TelemetryBrowser, TerminalAdapter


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
        ],
        cross=[],
    )
    agy_fit = PoolFit(
        instance_id="antigravity_gemini_main",
        pool="gemini",
        win="5h",
        rows=18,
        precise=True,
        lag_seconds=15,
        leak_per_hour=Estimate(0.0, 0.0, 0.001),
        reference_per_dollar=0.01,
        proportional=True,
        r2=-0.12,
        models=[
            ModelFit(
                model="gemini-4-hydrogen",
                per_dollar=None,
                per_mtok={"input": Estimate(0.015, 0.012, 0.018), "output": Estimate(0.075, 0.06, 0.09)},
                per_mtok_mix=0.025,
                relative=1.0,
                implied_price={"input": 1.5, "output": 7.5},
                solo_rows=12,
                tokens=12_000_000,
                confidence="high",
            ),
        ],
        cross=[
            ModelFit(
                model="argon-fast",
                per_dollar=None,
                per_mtok={"output": Estimate(0.03, 0.02, 0.04)},
                per_mtok_mix=0.03,
                relative=1.2,
                implied_price={"output": 3.0},
                solo_rows=2,
                tokens=1_000_000,
                confidence="low",
            ),
        ],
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
            burn_per_hour=None,
            blocks_at=None,
            left={"gemini-4-hydrogen": (None, 35_000_000)},
        ),
    ]
    collecting = [("codex", "all", "5h", 2)]
    return QuotaReport(
        generated_at=now,
        days=14,
        fits=[claude_fit, agy_fit],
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


def test_home_limits_navigation_keys():
    nav = NavigationState(home_provider="antigravity", home_focus="usage")
    nav.reconcile(["thread-1"])
    nav.sync_limits(["antigravity_main", "antigravity_secondary"])
    browser = TelemetryBrowser(TerminalAdapter(), nav)

    browser.handle_key("5")
    assert not nav.quota_view
    browser.handle_key("L")
    assert nav.limits_focus
    browser.handle_key("DOWN")
    browser.handle_key("ENTER")
    assert nav.quota_view and nav.quota_account == "antigravity_secondary"
    assert nav.detail_id is None

    keys = [("antigravity_secondary", "gemini", "5h"), ("antigravity_secondary", "argon", "5h")]
    nav.sync_quota_pools(keys)
    browser.handle_key("s")
    assert nav.quota_pool_key == keys[1]
    browser.handle_key("w")
    assert nav.quota_pool_key == keys[0]

    # Tab switches focus between pools and detail
    browser.handle_key("TAB")
    assert nav.quota_focus == "detail"
    nav.quota_max_detail_scroll = 5
    browser.handle_key("s")
    assert nav.quota_detail_scroll == 1
    browser.handle_key("TAB")
    assert nav.quota_focus == "pools"

    # A/D cycles window filter
    browser.handle_key("d")
    assert nav.quota_win == "5h"
    browser.handle_key("d")
    assert nav.quota_win == "weekly"
    browser.handle_key("a")
    assert nav.quota_win == "5h"

    # M toggles details, R requests refresh
    browser.handle_key("m")
    assert nav.quota_expanded is True
    browser.handle_key("r")
    assert nav.quota_refresh_requested is True

    browser.handle_key("ESC")
    assert not nav.quota_view and nav.limits_focus
    assert nav.limit_id == "antigravity_secondary"
    browser.handle_key("ESC")
    assert not nav.limits_focus and nav.home_focus == "usage"
    assert nav.selected_id == "thread-1"
    browser.handle_key("L")
    browser.handle_key("TAB")
    assert not nav.limits_focus and nav.home_focus == "threads"


def test_quota_frame_loading_and_empty():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    nav = NavigationState(quota_view=True)

    header, panel = quota_frame(None, nav, 24, 80, now=now, refreshing=True)
    out = _render(panel, 80, 22)
    assert "Home › Limits ›" in out
    assert "Building quota efficiency report" in out
    assert "building…" in header.plain

    empty = QuotaReport(now, 14, [], [], [], 0)
    _, panel_empty = quota_frame(empty, nav, 24, 80, now=now)
    assert "No quota readings recorded yet" in _render(panel_empty, 80, 22)


def test_quota_frame_renders_fits_headroom_collecting_and_expanded():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)

    # Default wide view (Antigravity fitted pool sorts first when fitted)
    nav = NavigationState(quota_view=True)
    frame = _browser_frame([], None, nav, 36, 120, quota=report, now=now)
    out = _render(frame, 120, 36)
    assert "Home › Limits ›" in out
    assert "2 fitted · 1 collecting" in out
    assert "17 unmapped" in out
    assert "antigravity_gemini_main · gemini · 5h" in out
    assert "gemini-4-hydrogen" in out
    assert "collecting (2/5)" in out
    assert max(len(line) for line in out.splitlines()) <= 120

    # Selecting claudeAgent pool renders its models, Cost / 100%, and headroom
    nav.quota_pool_key = ("claudeAgent", "all", "weekly")
    out_claude = _render(_browser_frame([], None, nav, 36, 120, quota=report, now=now), 120, 36)
    assert "claude-opus-5-5" in out_claude
    assert "claude-fable-5-2" in out_claude
    assert "Cost / 100%" in out_claude
    assert "$299" in out_claude
    assert "$126" in out_claude
    assert "108.2M" in out_claude
    assert "tokens used" not in out_claude
    assert "solo" not in out_claude

    # Antigravity gemini 5h unexpanded hides low-confidence models (like argon-fast cross-check)
    nav.quota_pool_key = ("antigravity_gemini_main", "gemini", "5h")
    out_agy = _render(_browser_frame([], None, nav, 36, 120, quota=report, now=now), 120, 36)
    assert "gemini-4-hydrogen" in out_agy
    assert "argon-fast" not in out_agy

    # Expanded mode on antigravity pool shows cross-pool, implied $/1M, R² note, ranges, and per-kind rates
    nav.quota_expanded = True
    frame_exp = _browser_frame([], None, nav, 40, 120, quota=report, now=now)
    out_exp = _render(frame_exp, 120, 40)
    assert "Cross-pool check" in out_exp
    assert "argon-fast" in out_exp
    assert "1.5 / 7.5" in out_exp
    assert "R² < 0" in out_exp
    assert "Per-token-kind rates" in out_exp

    # Narrow 80x24 preserves blocks timestamp and footer Esc back / q quit
    nav_narrow = NavigationState(quota_view=True, quota_pool_key=("claudeAgent", "all", "weekly"))
    frame_80 = _browser_frame([], None, nav_narrow, 24, 80, quota=report, now=now)
    out_80 = _render(frame_80, 80, 24)
    assert "Cost / 100%" in out_80
    assert "$299" in out_80
    assert "108.2M" in out_80
    assert "cur. used" not in out_80
    assert "blocks" in out_80
    assert "Esc back" in out_80
    assert "q quit" in out_80
    assert max(len(line) for line in out_80.splitlines()) <= 80


def test_quota_pool_entries_filter_and_footer():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    assert len(quota_pool_entries(report, "all")) == 3
    assert {e.instance_id for e in quota_pool_entries(report, instance_id="claudeAgent")} == {"claudeAgent"}
    assert not quota_pool_entries(report, "5h", instance_id="claudeAgent")
    assert [e.win for e in quota_pool_entries(report, "5h")] == ["5h", "5h"]
    assert [e.win for e in quota_pool_entries(report, "weekly")] == ["weekly"]

    nav = NavigationState(quota_view=True, quota_win="5h")
    assert "A/D win:5h" in _footer_line(nav, None, 120).plain
    assert "R refresh" in _footer_line(nav, None, 120).plain
    assert "R refresh" not in _footer_line(nav, None, 80).plain


def test_quota_pool_entries_cluster_by_provider_and_show_idle():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    base = _sample_report(now)
    extra_fits = [
        PoolFit("codex", "all", "weekly", 20, False, 0, Estimate(0.0, 0.0, 0.0), None, False, 0.2, [], []),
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
    entries = quota_pool_entries(report, "all")
    assert [e.key for e in entries] == [
        ("antigravity_gemini_main", "gemini", "5h"),
        ("antigravity_gemini_main", "gemini", "weekly"),
        ("antigravity_gemini_main", "3p", "5h"),
        ("claudeAgent", "all", "5h"),
        ("claudeAgent", "all", "weekly"),
        ("codex", "all", "5h"),
        ("codex", "all", "weekly"),
    ]
    nav = NavigationState(quota_view=True, quota_pool_key=("antigravity_gemini_main", "3p", "5h"))
    out = _render(_browser_frame([], None, nav, 36, 120, quota=report, now=now), 120, 36)
    assert "idle (no Δ)" in out
    assert "0% quota change" in out
    assert "Antigravity" in out and "Claude" in out and "Codex" in out


def test_run_live_loop_home_limits_round_trip(tmp_path: Path):
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    quota_reads = []

    def read_quota(directory):
        quota_reads.append(directory)
        return report

    quota_cache = QuotaCache(reader=read_quota, background=False)
    usage_cache = SimpleNamespace(
        report=None,
        built_at=None,
        max_age=5.0,
        clock=lambda: 0.0,
        get=lambda *a, **kw: None,
    )
    frames: list = []

    class FakeLive:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def update(self, frame, refresh=True):
            frames.append(frame)

    keys = iter(["4", "L", "ENTER", "TAB", "S", None, "ESC", "ESC", "q"])

    class FakeAdapter(TerminalAdapter):
        def read_key(self, timeout: float):
            key = next(keys)
            if key is None:
                self.resized = True
            return key

        resized = False

        def size(self):
            return (24, 60) if self.resized else (36, 120)

    args = Namespace(
        interval=0.5,
        t3_dir=tmp_path,
        store=tmp_path / "store.db",
        no_store=True,
        max_steps=20,
        thread_query=None,
        offline=True,
    )
    code = run_live_loop(
        args,
        console=Console(file=io.StringIO(), width=120, height=36),
        _max_iterations=3,
        _adapter=FakeAdapter(),
        _live_cls=FakeLive,
        _usage_cache=usage_cache,
        _quota_cache=quota_cache,
    )
    assert code == 0
    assert quota_reads == [tmp_path]
    rendered = [_render(f, 120, 36) for f in frames]
    assert any("Home › Limits ›" in text and "gemini-4-hydrogen" in text for text in rendered)
    assert any("E/Enter quota" in text for text in rendered)
    assert "L limits" in rendered[-1]
    assert not any("claudeAgent" in text for text in rendered if "Home › Limits ›" in text)


def test_format_quota_cost():
    fit_good = PoolFit("c", "p", "w", 10, False, 0, Estimate(0.0, 0.0, 0.0), None, False, 0.5, [], [])
    fit_bad_r2 = PoolFit("c", "p", "w", 10, False, 0, Estimate(0.0, 0.0, 0.0), None, False, -0.1, [], [])

    # Valid estimate
    m_valid = ModelFit("m", Estimate(0.005, 0.004, 0.006), {}, None, None, None, 1, 10, "medium")
    assert format_quota_cost(fit_good, m_valid, 1.0) == "$200"

    # Large cost (>= 1000)
    m_large = ModelFit("m", Estimate(0.0005, 0.0004, 0.0006), {}, None, None, None, 1, 10, "medium")
    assert format_quota_cost(fit_good, m_large, 1.0) == "$2,000"

    # None per_dollar
    m_none = ModelFit("m", None, {}, None, None, None, 1, 10, "low")
    assert format_quota_cost(fit_good, m_none, 1.0) == "—"

    # Zero or negative per_dollar value
    m_zero = ModelFit("m", Estimate(0.0, 0.0, 0.0), {}, None, None, None, 1, 10, "low")
    assert format_quota_cost(fit_good, m_zero, 1.0) == "—"

    # Low bound <= 0
    m_cross_zero = ModelFit("m", Estimate(0.005, -0.001, 0.01), {}, None, None, None, 1, 10, "low")
    assert format_quota_cost(fit_good, m_cross_zero, 1.0) == "—"

    # r2 <= 0
    assert format_quota_cost(fit_bad_r2, m_valid, 1.0) == "—"


def test_narrow_account_keeps_full_model_metrics_reachable():
    from dataclasses import replace

    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    account = "antigravity_gemini_main"
    fit = next(fit for fit in report.fits if fit.instance_id == account)
    report = replace(report, fits=[*report.fits, replace(fit, pool="argon", win="weekly")])
    nav = NavigationState(quota_view=True, quota_account=account, quota_focus="detail",
                          quota_pool_key=(account, "gemini", "5h"), quota_expanded=True)
    nav.quota_account_label = account
    first = _render(_browser_frame([], None, nav, 24, 60, quota=report, now=now), 60, 24)
    assert "● gemini" in first and "● argon" in first
    assert "gemini-4-hydrogen" in first and "Tokens/100%" in first
    assert nav.quota_max_detail_scroll > 0
    nav.move(nav.quota_max_detail_scroll)
    last = _render(_browser_frame([], None, nav, 24, 60, quota=report, now=now), 60, 24)
    assert "Implied $/1M" in last and "Per-token-kind rates" in last
