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
