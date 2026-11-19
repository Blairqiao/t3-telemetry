from datetime import datetime, timezone

import pytest

from t3_telemetry.period_screen import _period_body, period_frame
from t3_telemetry.store import TelemetryStore
from t3_telemetry.tui import NavigationState
from t3_telemetry.ui import PROVIDER_STYLES
from t3_telemetry.usage import ThreadUsage, TokenBreakdown, build_store_usage_report


@pytest.fixture
def period_data():
    now = datetime(2026, 11, 15, 12, tzinfo=timezone.utc)
    report = build_store_usage_report(TelemetryStore(":memory:"), now)
    p = report.periods["week"]
    p.stats.add("claude-sonnet-4-5", now, 1_000_000, 2000, 300, 400, False, family="Claude", thinking=25)
    p.stats.add("o3", now, 2000, 3000, 400, 500, False, family="Codex")
    p.by_provider = {"Claude": TokenBreakdown(input_tokens=1_000_000), "Codex": TokenBreakdown(input_tokens=2000)}
    p.threads = [ThreadUsage(f"t{i}", f"Thread {i}", "idle", ["Claude", "Codex"], TokenBreakdown(input_tokens=10000 - i)) for i in range(12)]
    return report, now


@pytest.mark.parametrize("width", [80, 120])
@pytest.mark.parametrize("height", [24, 44])
def test_period_boxes_fill_body(period_data, width, height):
    report, now = period_data
    lines = _period_body(report, NavigationState(period="week"), height - 4, width - 4, now)
    assert len(lines) == height - 4
    assert all(line.cell_len == width - 4 for line in lines)
    text = "\n".join(line.plain for line in lines)
    assert all(title in text for title in ("Breakdown", "Usage over time", "Providers & models", "Top threads"))
    assert lines[-1].plain.startswith("╰")


def test_selection_scrolls_and_clamps(period_data):
    report, now = period_data
    nav = NavigationState(period="week", selected_top_id="t9", top_scroll=100)
    lines = _period_body(report, nav, 20, 76, now)
    assert any("Thread 9" in line.plain for line in lines)
    assert 0 < nav.top_scroll < 10
    nav.selected_top_id = "t0"
    lines = _period_body(report, nav, 20, 76, now)
    assert nav.top_scroll == 0
    assert any("Thread 0" in line.plain for line in lines)


def test_breakdown_shrinks_and_header_drops_segments(period_data):
    report, now = period_data
    nav = NavigationState(period="week")
    def breakdown_height(height):
        lines = _period_body(report, nav, height, 116, now)
        return next(i for i, line in enumerate(lines) if "Usage over time" in line.plain)
    assert breakdown_height(40) > breakdown_height(20)
    wide, _ = period_frame(report, nav, 44, 120, now=now)
    narrow, _ = period_frame(report, nav, 24, 60, now=now)
    assert "Total" in wide.plain and "Total" not in narrow.plain
    assert narrow.cell_len == 60 and narrow.plain.endswith("Sun 15 Nov")


def test_usd_note_and_provider_colors(period_data):
    report, now = period_data
    nav = NavigationState(period="week", measure="usd", selected_top_id="t0")
    lines = _period_body(report, nav, 40, 116, now)
    assert any("est. $" in line.plain for line in lines)
    row = next(line for line in lines if "Thread 0" in line.plain)
    for provider in ("Claude", "Codex"):
        start = row.plain.index(provider)
        assert any(span.start <= start and span.end >= start + len(provider) and span.style == PROVIDER_STYLES[provider] for span in row.spans)
    header, _ = period_frame(report, nav, 44, 120, now=now)
    assert "Total $" in header.plain


def test_period_frame_provider_filter_and_offset_history(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.ui import format_measure

    now = datetime(2026, 11, 15, 12, tzinfo=timezone.utc)
    store = TelemetryStore(tmp_path / "usage.sqlite")
    store.upsert_sessions([
        SessionRecord("claude:main", "claude", "c-main", model="claude-sonnet-4-5"),
        SessionRecord("codex:main", "codex", "x-main", model="gpt-6.1-sol"),
    ])
    store.replace_t3_graph([
        {"thread_id": "root-claude", "title": "Claude Root"},
        {"thread_id": "root-codex", "title": "Codex Root"},
    ], [
        {"session_key": "claude:main", "thread_id": "root-claude"},
        {"session_key": "codex:main", "thread_id": "root-codex"},
    ])
    store.upsert_steps([
        StepRecord("claude:main", "lw-c", utc_iso(datetime(2026, 11, 4, 10, 0, tzinfo=timezone.utc)), input_tokens=100, output_tokens=20),
        StepRecord("codex:main", "lw-x", utc_iso(datetime(2026, 11, 4, 12, 0, tzinfo=timezone.utc)), input_tokens=200, output_tokens=30),
        StepRecord("claude:main", "tw-c", utc_iso(datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc)), input_tokens=300, output_tokens=40),
        StepRecord("codex:main", "tw-x", utc_iso(datetime(2026, 11, 11, 12, 0, tzinfo=timezone.utc)), input_tokens=400, output_tokens=50),
    ])
    report = build_store_usage_report(store, now)

    # 1. Render period_frame with home_provider="claude"
    nav_claude = NavigationState(period="week", home_provider="claude")
    header_claude, panel_claude = period_frame(report, nav_claude, 44, 120, now=now)

    p_claude = report.period("week", 0, "claude")
    expected_claude_total = format_measure(p_claude.total_value(nav_claude.measure), nav_claude.measure)
    assert f"Total {expected_claude_total}" in header_claude.plain

    panel_text = "\n".join(
        line.plain if hasattr(line, "plain") else str(line)
        for line in panel_claude.renderable.renderables
    )
    pm_section = panel_text.split("Providers & models")[1].split("Top threads")[0]
    assert "Codex" not in pm_section
    assert "Claude" in pm_section
    assert "2 ● Claude" in panel_claude.title.plain

    # 2. Render with period_offset=-1 and home_provider="all"
    nav_last_week = NavigationState(period="week", period_offset=-1, home_provider="all")
    header_last, panel_last = period_frame(report, nav_last_week, 44, 120, now=now)

    assert "Last week" in header_last.plain
    assert "Mon 2 Nov" in header_last.plain

    store.close()


def test_period_screen_footer_line():
    from t3_telemetry.cli import _footer_line

    nav = NavigationState(period="week")
    foot = _footer_line(nav, None, 140).plain
    assert foot == "1-4 provider  5 quota  A/D prev/next  T now  Tab day/week/month  W/S move  E/Enter open  $ cost  M models  G split  Esc home  q quit"

    nav.measure = "usd"
    foot_usd = _footer_line(nav, None, 140).plain
    assert "1-4 provider  5 quota  A/D prev/next  T now  Tab day/week/month  W/S move  E/Enter open  $ tokens  M models  G split  Esc home  q quit" in foot_usd


def test_scope_phrase():
    from t3_telemetry.screen_common import scope_phrase

    assert scope_phrase("today", 0) == "today's"
    assert scope_phrase("week", 0) == "this week's"
    assert scope_phrase("month", 0) == "this month's"

    assert scope_phrase("today", -1) == "yesterday's"
    assert scope_phrase("week", -1) == "last week's"
    assert scope_phrase("month", -1) == "last month's"

    assert scope_phrase("today", -2) == "that day's"
    assert scope_phrase("week", -5) == "that week's"
    assert scope_phrase("month", 1) == "that month's"



