from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
from t3_telemetry.usage import (
    HEATMAP_DAYS,
    HeatmapData,
    ModelDashboardRow,
    PaceHighlights,
    SpanUsageRow,
    UsageDashboardData,
    WindowSummary,
    build_store_usage_report,
)
from t3_telemetry.usage_screen import render_usage_body, usage_dashboard_lines

ZONE = ZoneInfo("America/Los_Angeles")
NOW = datetime(2026, 11, 4, 20, 0, tzinfo=ZONE)  # Wednesday -> Thu..Sun are future cells


def _sample_dashboard() -> UsageDashboardData:
    end = date(2026, 11, 4)
    daily = tuple(
        (end - timedelta(days=HEATMAP_DAYS - 1 - i), (i % 5) * 250_000 if i % 3 != 0 else 0)
        for i in range(HEATMAP_DAYS)
    )
    return UsageDashboardData(
        days=14,
        provider="all",
        today=WindowSummary(
            prompt_tokens=1_200_000,
            input_tokens=200_000,
            cache_read_tokens=900_000,
            cache_creation_tokens=100_000,
            output_tokens=150_000,
            total_tokens=1_350_000,
            cache_hit_pct=75.0,
            cost_usd=2.45,
            pricing_state="known",
        ),
        last_7d=WindowSummary(
            prompt_tokens=9_500_000,
            input_tokens=1_500_000,
            cache_read_tokens=7_000_000,
            cache_creation_tokens=1_000_000,
            output_tokens=1_200_000,
            total_tokens=10_700_000,
            cache_hit_pct=73.7,
            cost_usd=18.20,
            pricing_state="known",
        ),
        last_30d=WindowSummary(
            prompt_tokens=42_000_000,
            input_tokens=6_000_000,
            cache_read_tokens=32_000_000,
            cache_creation_tokens=4_000_000,
            output_tokens=5_000_000,
            total_tokens=47_000_000,
            cache_hit_pct=76.2,
            cost_usd=81.50,
            pricing_state="partial",
        ),
        models=(
            ModelDashboardRow("Claude", "claude-opus-5-5", 12_000_000, 60.0, 24.0, "known", True),
            ModelDashboardRow("Codex", "gpt-6.1-sol", 6_000_000, 30.0, 8.5, "known", True),
            ModelDashboardRow("Antigravity", "gemini-4-neon", 2_000_000, 10.0, 1.2, "known", True),
            ModelDashboardRow("Claude", "claude-haiku-5-5", 0, 0.0, 0.0, "known", False),
        ),
        spans=(
            SpanUsageRow(date(2026, 10, 22), date(2026, 10, 23), 2_000_000, 300_000, 2_300_000, 4.10, "known"),
            SpanUsageRow(date(2026, 10, 24), date(2026, 10, 25), 0, 0, 0, 0.0, "known"),
            SpanUsageRow(date(2026, 10, 26), date(2026, 10, 27), 3_100_000, 400_000, 3_500_000, 6.00, "known"),
            SpanUsageRow(date(2026, 10, 28), date(2026, 10, 29), 4_000_000, 500_000, 4_500_000, 7.50, "known"),
            SpanUsageRow(date(2026, 10, 30), date(2026, 10, 31), 2_500_000, 300_000, 2_800_000, 4.80, "known"),
            SpanUsageRow(date(2026, 11, 1), date(2026, 11, 2), 3_800_000, 500_000, 4_300_000, 7.00, "known"),
            SpanUsageRow(date(2026, 11, 3), date(2026, 11, 4), 2_300_000, 300_000, 2_600_000, 4.30, "known"),
        ),
        heatmap=HeatmapData(
            days=HEATMAP_DAYS,
            end_date=end,
            daily_totals=daily,
            thresholds=(250_000, 500_000, 750_000),
            current_streak=5,
            longest_streak=12,
            busiest_weekday=2,  # Wed
        ),
        pace=PaceHighlights(
            window_days=14,
            active_days=11,
            daily_avg_tokens=1_818_182,
            daily_avg_usd=3.06,
            cost_per_1m_usd=1.68,
            busiest_date=date(2026, 10, 29),
            busiest_tokens=3_200_000,
            busiest_usd=5.40,
            cache_hit_pct=74.0,
            subagent_share_pct=18.0,
        ),
        has_any_usage=True,
    )


@pytest.mark.parametrize("width", [50, 76, 96, 106, 130])
def test_usage_dashboard_exact_widths(width):
    data = _sample_dashboard()
    lines = usage_dashboard_lines(data, width)
    assert len(lines) > 0
    for line in lines:
        assert line.cell_len == width
        assert line.no_wrap is True


def test_usage_dashboard_side_by_side_at_106_and_stacked_at_76():
    data = _sample_dashboard()

    wide = usage_dashboard_lines(data, 106)
    wide_plain = [l.plain for l in wide]
    # KPI cards side by side
    assert any("Today" in p and "Last 7d" in p and "Last 30d" in p for p in wide_plain)
    # Row 2 side by side
    assert any("Models (14 days)" in p and "Usage breakdown (14 days)" in p for p in wide_plain)
    # Row 3 side by side
    assert any("Activity heatmap" in p and "Highlights" in p for p in wide_plain)
    # Fits completely in 106x56 without scrolling
    vis_wide, max_scroll_wide = render_usage_body(data, 56, 106)
    assert len(vis_wide) == 56
    assert max_scroll_wide == 0
    assert all(l.cell_len == 106 and l.no_wrap is True for l in vis_wide)

    # Stacked at width=76
    narrow = usage_dashboard_lines(data, 76)
    narrow_plain = [l.plain for l in narrow]
    assert not any("Models (14 days)" in p and "Usage breakdown (14 days)" in p for p in narrow_plain)
    assert not any("Activity heatmap" in p and "Highlights" in p for p in narrow_plain)
    assert any("Models (14 days)" in p for p in narrow_plain)
    assert any("Usage breakdown (14 days)" in p for p in narrow_plain)

    # Scrolls cleanly at 76x18 with clamping
    vis0, max_scroll = render_usage_body(data, 18, 76, scroll=0)
    assert max_scroll > 0
    assert len(vis0) == 18
    assert all(l.cell_len == 76 and l.no_wrap is True for l in vis0)

    vis_neg, _ = render_usage_body(data, 18, 76, scroll=-5)
    assert [l.plain for l in vis_neg] == [l.plain for l in vis0]

    vis_end, _ = render_usage_body(data, 18, 76, scroll=9999)
    vis_exact_end, _ = render_usage_body(data, 18, 76, scroll=max_scroll)
    assert [l.plain for l in vis_end] == [l.plain for l in vis_exact_end]


def test_usage_dashboard_content_sections_and_heatmap():
    data = _sample_dashboard()
    lines = usage_dashboard_lines(data, 106)
    full = "\n".join(l.plain for l in lines)

    # KPI values
    assert "1.35M" in full
    assert "~$2.45" in full
    assert "75% cache hit" in full
    assert "~$81.50+" in full  # partial pricing marker on 30d

    # Models card
    assert "● opus-5.5" in full
    assert "▲ sol-6.1" in full
    assert "◆ neon-4" in full
    assert "● haiku-5.5" in full  # inactive lifetime model still shown
    assert "Total" in full

    # Usage breakdown card includes In/Out at 106w and formatted spans
    assert "Dates" in full and "In" in full and "Out" in full
    assert "22–23 Oct" in full
    assert "3–4 Nov" in full

    # Heatmap weekday rows, future hollow cells (end_date is Wed -> Thu..Sun are □), and streak/busiest footer
    for wd in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"):
        assert f"{wd} " in full
    assert "■" in full
    assert "□" in full
    assert "5d streak (best 12d)" in full
    assert "busiest Wed" in full

    # Highlights pace & mix
    assert "Pace (14 days)" in full
    assert "Daily avg" in full
    assert "Cost per 1M" in full
    assert "Busiest" in full
    assert "Thu 29 Oct" in full
    assert "11/14" in full
    assert "Mix" in full
    assert "Cache hit" in full
    assert "Subagents" in full
    assert any(ch in full for ch in ("━", "╸", "─"))


def test_usage_dashboard_empty_and_loading_states():
    # Loading state
    load_lines, max_s = render_usage_body(None, 20, 80, loading=True)
    assert len(load_lines) == 20
    assert max_s == 0
    assert all(l.cell_len == 80 and l.no_wrap is True for l in load_lines)
    assert "Loading usage…" in "\n".join(l.plain for l in load_lines)

    # Empty store via UsageReport.dashboard()
    store = TelemetryStore(":memory:")
    report = build_store_usage_report(store, NOW)
    empty_data = report.dashboard(days=14, provider="claude")
    empty_lines = usage_dashboard_lines(empty_data, 106)
    empty_text = "\n".join(l.plain for l in empty_lines)
    assert "Today" in empty_text
    assert "No usage recorded for this provider yet." in empty_text
    assert "Activity heatmap" not in empty_text
    assert all(l.cell_len == 106 and l.no_wrap is True for l in empty_lines)
    store.close()


def test_usage_frame_header_flash_toast_and_scroll_clamping():
    from t3_telemetry.tui import NavigationState
    from t3_telemetry.usage_screen import usage_frame

    store = TelemetryStore(":memory:")
    store.upsert_sessions([SessionRecord(session_key="claude:s1", provider="claude", native_id="s1", title="S1", model="claude-opus-5-5")])
    steps = [
        StepRecord(
            session_key="claude:s1",
            event_id=f"ev-{i}",
            ts=utc_iso(NOW - timedelta(days=i)),
            model="claude-opus-5-5",
            input_tokens=100_000,
            cache_read_tokens=400_000,
            output_tokens=20_000,
        )
        for i in range(14)
    ]
    store.upsert_steps(steps)
    report = build_store_usage_report(store, NOW)

    nav = NavigationState(tab="usage", usage_days=30, home_provider="claude", flash_message="Usage window: last 30 days")
    header, panel = usage_frame(report, nav, height=61, width=110, now=NOW)
    assert header.cell_len == 110
    assert "Usage" in header.plain
    assert "Last 30d" in header.plain
    assert "Claude" in header.plain
    assert "✓ Usage window: last 30 days" in header.plain
    assert nav.usage_max_scroll == 0
    assert nav.usage_scroll == 0

    # Narrow 80x24 clamps scroll to usage_max_scroll
    nav_narrow = NavigationState(tab="usage", usage_days=14, usage_scroll=999)
    header_n, _ = usage_frame(report, nav_narrow, height=24, width=80, now=NOW)
    assert header_n.cell_len == 80
    assert nav_narrow.usage_max_scroll > 0
    assert nav_narrow.usage_scroll == nav_narrow.usage_max_scroll

    # Loading state when usage is None
    nav_load = NavigationState(tab="usage")
    header_l, _ = usage_frame(None, nav_load, height=40, width=100, now=NOW)
    assert header_l.cell_len == 100
    assert nav_load.usage_max_scroll == 0
    store.close()
