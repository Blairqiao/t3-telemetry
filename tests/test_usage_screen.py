from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
from t3_telemetry.tui import NavigationState
from t3_telemetry.usage import (
    HEATMAP_DAYS,
    PERIODS,
    ROLLING_PERIODS,
    HeatmapData,
    PaceHighlights,
    build_store_usage_report,
)
from t3_telemetry.usage_screen import (
    _heatmap_body,
    _highlights_body,
    _render_bottom_row,
    render_usage_body,
    usage_frame,
)

ZONE = ZoneInfo("America/Los_Angeles")
NOW = datetime(2026, 11, 4, 20, 0, tzinfo=ZONE)  # Wednesday -> Thu..Sun are future cells


def _build_multi_provider_report():
    store = TelemetryStore(":memory:")
    store.upsert_sessions([
        SessionRecord("claude:m1", "claude", "m1", title="Claude Main", model="claude-opus-5-5"),
        SessionRecord("claude:sub", "claude", "s1", parent_session_key="claude:m1", model="claude-sonnet-5-5"),
        SessionRecord("codex:m1", "codex", "x1", title="Codex Main", model="gpt-6.1-sol"),
        SessionRecord("antigravity:m1", "antigravity", "a1", title="Agy Main", model="gemini-4-neon"),
    ])
    steps = []
    for i in range(14):
        ts = utc_iso(NOW - timedelta(days=i, hours=2))
        steps.append(
            StepRecord(
                "claude:m1", f"c-{i}", ts, model="claude-opus-5-5",
                input_tokens=100_000, cache_read_tokens=400_000, cache_creation_tokens=25_000, output_tokens=20_000,
            )
        )
        if i % 2 == 0:
            steps.append(
                StepRecord(
                    "claude:sub", f"cs-{i}", ts, model="claude-sonnet-5-5",
                    input_tokens=20_000, cache_read_tokens=80_000, output_tokens=5_000,
                )
            )
        if i < 10:
            steps.append(
                StepRecord(
                    "codex:m1", f"x-{i}", ts, model="gpt-6.1-sol",
                    input_tokens=60_000, cache_read_tokens=150_000, output_tokens=15_000,
                )
            )
        if i < 6:
            steps.append(
                StepRecord(
                    "antigravity:m1", f"a-{i}", ts, model="gemini-4-neon",
                    input_tokens=40_000, cache_read_tokens=90_000, output_tokens=10_000,
                )
            )
    store.upsert_steps(steps)
    report = build_store_usage_report(store, NOW)
    store.close()
    return report


@pytest.mark.parametrize("width", [60, 80, 94, 110, 130])
def test_usage_frame_exact_widths_and_sections(width: int):
    report = _build_multi_provider_report()
    nav = NavigationState(tab="usage", selected_period="week", window_mode="calendar")
    header, _ = usage_frame(report, nav, height=61, width=width, now=NOW)
    assert header.cell_len == width
    body, _ = render_usage_body(report, nav, height=56, width=width - 4, now=NOW)
    assert len(body) == 56
    assert all(line.cell_len == width - 4 and line.no_wrap is True for line in body)


@pytest.mark.parametrize(
    "window_mode,period_key",
    [(m, k) for m, keys in (("calendar", PERIODS), ("rolling", ROLLING_PERIODS)) for k in keys],
)
def test_usage_frame_renders_all_calendar_and_rolling_periods_without_scroll_at_110x61(
    window_mode: str, period_key: str
):
    report = _build_multi_provider_report()
    nav = NavigationState(tab="usage", window_mode=window_mode, selected_period=period_key)
    header, _ = usage_frame(report, nav, height=61, width=110, now=NOW)
    body, max_scroll = render_usage_body(report, nav, height=56, width=106, now=NOW)
    full = "\n".join(line.plain for line in body)

    assert header.cell_len == 110
    mode_label = "Rolling" if window_mode == "rolling" else "Calendar"
    assert mode_label in header.plain
    assert "Total " not in header.plain

    # All four sections present, Top threads absent, fits 110x61 with zero scroll.
    assert max_scroll == 0 and nav.usage_max_scroll == 0
    for title in ("Breakdown", "Usage over time", "Providers & models", "Activity heatmap", "Highlights"):
        assert title in full
    assert "Top threads" not in full

    # Side-by-side Activity heatmap | Highlights at inner_width=106 (>= 90).
    assert any("Activity heatmap" in line.plain and "Highlights" in line.plain for line in body)
    # Providers & models rows name providers without shape markers.
    assert "Claude" in full and "Codex" in full and "Antigravity" in full
    assert not any(ch in full for ch in "◆▲○")


def test_usage_frame_graph_split_models_expanded_and_narrow_scroll():
    report = _build_multi_provider_report()

    # Graph split toggle (provider vs scope) and models_expanded toggle.
    nav = NavigationState(tab="usage", selected_period="week", graph_split="scope", models_expanded=True)
    body_scope, max_scroll = render_usage_body(report, nav, height=56, width=106, now=NOW)
    assert max_scroll == 0
    scope_text = "\n".join(line.plain for line in body_scope)
    assert "scope" in scope_text
    assert "Main" in scope_text and "Subagents" in scope_text
    assert "▾ Claude · 2 models" in scope_text
    assert "claude-opus-5-5" in scope_text and "claude-sonnet-5-5" in scope_text

    # Narrow 80x24 stacks Activity heatmap & Highlights and scrolls cleanly with clamping.
    nav_narrow = NavigationState(tab="usage", selected_period="week", usage_scroll=999)
    header_n, _ = usage_frame(report, nav_narrow, height=24, width=80, now=NOW)
    assert header_n.cell_len == 80
    assert nav_narrow.usage_max_scroll > 0
    assert nav_narrow.usage_scroll == nav_narrow.usage_max_scroll

    vis0, max_s = render_usage_body(report, NavigationState(tab="usage", selected_period="week", usage_scroll=0), 19, 76, NOW)
    assert max_s > 0
    assert len(vis0) == 19
    assert all(line.cell_len == 76 and line.no_wrap is True for line in vis0)
    # Stacked when inner_width == 76 (< 90)
    vis_all_nav = NavigationState(tab="usage", selected_period="week", usage_scroll=0)
    tall_narrow, _ = render_usage_body(report, vis_all_nav, 80, 76, NOW)
    assert not any("Activity heatmap" in l.plain and "Highlights" in l.plain for l in tall_narrow)
    assert any("Activity heatmap" in l.plain for l in tall_narrow)
    assert any("Highlights" in l.plain for l in tall_narrow)


def test_usage_frame_header_flash_toast_and_loading_empty():
    report = _build_multi_provider_report()

    nav = NavigationState(
        tab="usage",
        selected_period="30d",
        window_mode="rolling",
        home_provider="antigravity",
        flash_message="Mode: Rolling",
    )
    header, _ = usage_frame(report, nav, height=61, width=110, now=NOW)
    assert header.cell_len == 110
    assert "Rolling" in header.plain
    assert "Last 30d" in header.plain
    # Provider filter and period total live in the tab bar chip and Breakdown, not the header.
    assert "Antigravity" not in header.plain
    assert "Total" not in header.plain
    assert "✓ Mode: Rolling" in header.plain
    assert nav.usage_max_scroll == 0

    # Loading state when usage is None
    nav_load = NavigationState(tab="usage")
    header_l, _ = usage_frame(None, nav_load, height=40, width=100, now=NOW)
    assert header_l.cell_len == 100
    assert nav_load.usage_max_scroll == 0
    load_lines, max_l = render_usage_body(None, nav_load, 20, 80, NOW)
    assert len(load_lines) == 20 and max_l == 0
    assert "Loading usage…" in "\n".join(l.plain for l in load_lines)

    # Empty store renders cleanly without crashing
    empty_store = TelemetryStore(":memory:")
    empty_report = build_store_usage_report(empty_store, NOW)
    empty_store.close()
    empty_body, _ = render_usage_body(empty_report, NavigationState(tab="usage", selected_period="week"), 56, 106, NOW)
    empty_text = "\n".join(l.plain for l in empty_body)
    assert "Breakdown" in empty_text and "Providers & models" in empty_text and "No usage recorded" in empty_text


def test_heatmap_and_highlights_details():
    end = date(2026, 11, 4)
    daily = tuple(
        (end - timedelta(days=HEATMAP_DAYS - 1 - i), (i % 5) * 250_000 if i % 3 != 0 else 0)
        for i in range(HEATMAP_DAYS)
    )
    hm = HeatmapData(
        days=HEATMAP_DAYS,
        end_date=end,
        daily_totals=daily,
        thresholds=(250_000, 500_000, 750_000),
        current_streak=5,
        longest_streak=12,
        busiest_weekday=2,
    )
    pace = PaceHighlights(
        window_days=7,
        active_days=5,
        daily_avg_tokens=1_500_000,
        daily_avg_usd=3.10,
        busiest_date=date(2026, 11, 3),
        busiest_tokens=3_200_000,
        busiest_usd=5.40,
        cache_hit_pct=74.0,
        subagent_share_pct=18.0,
        window_label="This week",
    )
    row_lines = _render_bottom_row(hm, pace, 106)
    full = "\n".join(l.plain for l in row_lines)
    assert "Pace (This week)" in full
    assert "5d streak (best 12d)" in full
    assert "busiest Wed" in full
    assert "■" in full and "□" in full
    assert "5/7" in full and "Cache hit" in full and "Subagents" in full
    assert "Cost per 1M" not in full
    assert any(ch in full for ch in ("━", "╸", "─"))
    assert all(l.cell_len == 106 for l in row_lines)
