"""Tests for the period page quota summary, QuotaCache, and pool merging."""

from __future__ import annotations

import io
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from t3_telemetry.cli import run_live_loop
from t3_telemetry.period_screen import _period_body
from t3_telemetry.quota_fit import Estimate, Headroom, ModelFit, PoolFit
from t3_telemetry.quota_report import QuotaCache, QuotaReport, format_quota_cost
from t3_telemetry.quota_screen import quota_pool_entries, quota_summary_lines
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


def test_quota_summary_lists_live_pools_with_forecasts():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    lines = [line.plain for line in quota_summary_lines(report, "all", 116, now)]
    # The codex pool is still collecting and has no reading, so it has no row.
    assert len(lines) == 2 and not any("codex" in line for line in lines)
    agy, claude = lines
    assert "gemini" in agy and "5h" in agy and "12.1%" in agy and "resets 3h 30m" in agy and "blocks" not in agy
    assert "claudeAgent" in claude and "wk" in claude and "78%" in claude and "4%/h" in claude
    assert "blocks Wed 17:00" in claude and "~108.2M" in claude
    # An R² <= 0 fit gives no token estimate.
    assert "35.0M" not in agy
    assert all(len(line) <= 116 for line in lines)

    only_claude = quota_summary_lines(report, "claude", 116, now)
    assert len(only_claude) == 1 and "claudeAgent" in only_claude[0].plain
    assert quota_summary_lines(report, "codex", 116, now) == []
    assert quota_summary_lines(None, "all", 116, now) == []

    narrow = [line.plain for line in quota_summary_lines(report, "all", 56, now)]
    assert len(narrow) == 2 and all(len(line) <= 56 for line in narrow)
    assert "78%" in narrow[1] and "resets" in narrow[1] and "~108.2M" not in narrow[1]


def test_period_page_shows_quota_box_and_l_no_longer_opens_limits():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    usage = build_store_usage_report(TelemetryStore(":memory:"), now)
    nav = NavigationState(period="week")
    text = "\n".join(line.plain for line in _period_body(usage, nav, 40, 116, now, _sample_report(now)))
    assert "Quota" in text and "claudeAgent" in text and "blocks" in text
    assert text.index("Providers & models") < text.index("Quota") < text.index("Top threads")
    # Too short for the quota box: Top threads keeps its rows.
    short = "\n".join(line.plain for line in _period_body(usage, nav, 18, 116, now, _sample_report(now)))
    assert "Quota" not in short and "Top threads" in short

    home = NavigationState(home_focus="usage")
    browser = TelemetryBrowser(TerminalAdapter(), home)
    browser.handle_key("L")
    assert home.period is None and home.detail_id is None and not hasattr(home, "limits_focus")


def test_live_loop_reads_quota_for_the_period_page(tmp_path: Path):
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

    keys = iter([None, "TAB", "ENTER", None, "q"])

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
    assert quota_reads
    assert not any("Quota" in frame for frame in frames if "Top threads" not in frame)
    assert any("Quota" in frame and "claudeAgent" in frame for frame in frames)


def test_quota_pool_entries_filter():
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    report = _sample_report(now)
    assert len(quota_pool_entries(report, "all")) == 3
    assert [e.win for e in quota_pool_entries(report, "5h")] == ["5h", "5h"]
    assert [e.win for e in quota_pool_entries(report, "weekly")] == ["weekly"]


def test_quota_pool_entries_cluster_by_provider():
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
