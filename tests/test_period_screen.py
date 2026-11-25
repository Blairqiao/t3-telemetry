from datetime import datetime, timezone

import pytest
from rich.console import Console

from t3_telemetry.period_screen import _period_body, period_frame
from t3_telemetry.store import TelemetryStore
from t3_telemetry.tui import NavigationState
from t3_telemetry.ui import (
    KIND_STYLES,
    PROVIDER_STYLES,
    build_period_model_table,
    period_model_rows,
    renderable_lines,
)
from t3_telemetry.usage import ThreadUsage, TokenBreakdown, UsageStats, build_store_usage_report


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


@pytest.mark.parametrize("measure", ["tokens", "usd"])
@pytest.mark.parametrize("width", [60, 80, 120])
@pytest.mark.parametrize("height", [24, 44])
def test_period_boxes_fill_body(period_data, width, height, measure):
    report, now = period_data
    nav = NavigationState(period="week", measure=measure)
    lines = _period_body(report, nav, height - 4, width - 4, now)
    assert len(lines) == height - 4
    assert all(line.cell_len == width - 4 for line in lines)
    text = "\n".join(line.plain for line in lines)
    assert all(title in text for title in ("Breakdown", "Usage over time", "Providers & models", "Top threads"))
    # Mix bar comes first, with the one-line summary and speed line right under it.
    bar, summary = lines[1].plain, lines[2].plain
    assert summary.count("■") == 4 and "Hit" in summary and not summary.rstrip(" │").endswith("…")
    assert set(bar.strip("│ ")) == {"█"}
    assert "Standard" in lines[3].plain
    assert "Usage over time" in lines[5].plain
    if width >= 120:
        labels = ("Cache hit", "Cache write", "Uncached", "Output", "Hit %")
        indices = [summary.index(label) for label in labels]
        assert indices == sorted(indices)
        assert "$" in summary
    assert text.count("Thread ") >= 3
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


def test_header_drops_segments_at_narrow_width(period_data):
    report, now = period_data
    nav = NavigationState(period="week")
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


@pytest.mark.parametrize("measure", ["tokens", "usd"])
def test_summary_styles_and_cache_hit_use_prompt_tokens(period_data, measure):
    report, now = period_data
    stats = report.periods["week"].stats
    stats.add("claude-sonnet-4-5", now, 0, 1_000_000, 200_000, 0, False, family="Claude")
    stats.add("experimental-output-model", now, 0, 0, 0, 800, False, family="Other", thinking=450)
    lines = _period_body(report, NavigationState(period="week", measure=measure), 20, 140, now)
    end = next(i for i, line in enumerate(lines) if "Usage over time" in line.plain)
    summary = lines[:end]
    plain = " ".join(line.plain for line in summary)
    assert plain.count("Hit %") == 1
    assert "Hit % 46%" in plain and "6.7k tokens unpriced" in plain
    if measure == "tokens":
        assert "Output 1.7k" in plain
    styles = {
        (line.plain[span.start:span.end], span.style)
        for line in summary
        for span in line.spans
        if isinstance(span.style, str) and span.style != "dim"
    }
    assert set(KIND_STYLES.values()) <= {style for _, style in styles}
    assert ("46%", "bold bright_cyan") in styles
    assert any(value.startswith("$") and style == "bold bright_green" for value, style in styles)
    assert ("2.21M", "bold bright_white") in styles


def test_output_only_unpriced_summary_and_row(period_data):
    report, now = period_data
    period = report.periods["week"]
    period.stats = stats = UsageStats()
    stats.add("experimental-output-model", now, 0, 0, 0, 750, False, family="Other")
    period.by_provider = stats.provider_tokens
    period.cost_by_provider = stats.provider_cost
    nav = NavigationState(period="week", measure="usd")
    lines = _period_body(report, nav, 20, 120, now)
    plain = "\n".join(line.plain for line in lines)
    assert "Total cost unpriced" in plain
    assert "750 tokens" in plain and "750 tokens unpriced" in plain
    assert "Hit % —" in plain
    row = next(line.plain for line in lines if "experimental-output-model" in line.plain)
    assert "unpriced" in row and "—" in row
    header, _ = period_frame(report, nav, 40, 120, now=now)
    assert "Total unpriced" in header.plain


def test_model_keys_and_table_columns(period_data):
    report, now = period_data
    stats = report.periods["week"].stats
    stats.add("claude-haiku-3-5", now, 100, 300, 100, 400, False, family="Claude", thinking=100)
    stats.add(None, now, 0, 0, 0, 50, False, family="Other")
    collapsed = period_model_rows(stats, expanded=False)
    expanded = period_model_rows(stats, expanded=True)
    assert [row.key for row in collapsed] == [None, ("codex", "o3"), None]
    assert [row.key for row in expanded] == [
        None, ("claude", "claude-sonnet-4-5"), ("claude", "claude-haiku-3-5"),
        ("codex", "o3"), None,
    ]
    assert "unknown" in expanded[-1].label
    for width, headers in [
        (32, ["Name", "Total"]),
        (59, ["Name", "Mix", "Total", "Hit %"]),
        (112, ["Name", "Mix", "Total", "Cache hit", "Cache write", "Uncached", "Output", "Hit %"]),
    ]:
        table = build_period_model_table(expanded, "tokens", width, selected=("claude", "claude-haiku-3-5"))
        assert [col.header for col in table.columns] == headers
        lines = [line.plain for line in renderable_lines(table, width)]
        selected = [line for line in lines if "▶" in line]
        assert len(selected) == 1
        if width >= 59:
            assert "60%" in selected[0]
        # Unselected rows keep the marker column so names stay aligned.
        body = lines[1:]
        assert all(line.startswith(("▶ ", "  ")) for line in body)
        assert len({line[2:].index(next(ch for ch in line[2:] if ch in "▾├└")) for line in body
                    if any(ch in line for ch in "▾├└")}) == 2  # headings and children, each aligned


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
    assert foot == "V rolling  A/D period  [/] dates  T now  $ cost  Tab models  W/S move  Esc home  E/Enter open  1-4 provider  M/F models  G split  q quit"

    nav.measure = "usd"
    foot_usd = _footer_line(nav, None, 140).plain
    assert "V rolling  A/D period  [/] dates  T now  $ tokens  Tab models  W/S move  Esc home" in foot_usd

    foot_80 = _footer_line(nav, None, 80).plain
    for hint in ("V roll", "A/D period", "[/] win", "$ tokens"):
        assert hint in foot_80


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
    assert scope_phrase("lifetime", 0) == "lifetime"


def test_period_summary_prefixes_total_tokens_and_cost(period_data):
    from t3_telemetry.ui import period_summary_lines

    report, now = period_data
    stats = report.periods["week"].stats

    # In tokens mode, the first item must be prefixed with 'Total tokens '
    tokens_lines = period_summary_lines(stats, "tokens", 120)
    assert tokens_lines[0].plain.startswith("Total tokens ")
    tokens_style = tokens_lines[0].get_style_at_offset(Console(), len("Total tokens "))
    assert tokens_style.bold and not tokens_style.dim and not tokens_style.reverse

    # In USD mode, the first item must be prefixed with 'Total cost '
    usd_lines = period_summary_lines(stats, "usd", 120)
    assert usd_lines[0].plain.startswith("Total cost ")
    usd_style = usd_lines[0].get_style_at_offset(Console(), len("Total cost "))
    assert usd_style.bold and not usd_style.dim and not usd_style.reverse

    # Also holds at 80 cols and narrower
    assert period_summary_lines(stats, "tokens", 80)[0].plain.startswith("Total tokens ")
    assert period_summary_lines(stats, "usd", 80)[0].plain.startswith("Total cost ")


def test_lifetime_breakdown_view(period_data):
    report, now = period_data
    nav = NavigationState(period="lifetime")

    # Ensure lifetime period exists in report
    p = report.period("lifetime")
    assert p is not None
    assert p.window.key == "lifetime"
    assert p.window.label == "Lifetime"

    # Frame rendering
    header, panel = period_frame(report, nav, 44, 120, now=now)
    assert "Lifetime" in header.plain
    assert "all time" in header.plain
    assert "Total" in header.plain

    # Body sections
    lines = _period_body(report, nav, 40, 116, now)
    plain = "\n".join(line.plain for line in lines)
    assert "Breakdown" in plain
    assert "Total tokens" in plain
    assert "Usage over time" in plain
    assert "Providers & models" in plain
    assert "Top threads" in plain






@pytest.mark.parametrize("height", [24, 40])
def test_period_models_scroll_to_selection_and_leave_threads_available(period_data, height):
    from t3_telemetry.tui import TelemetryBrowser

    report, now = period_data
    stats = report.periods["week"].stats
    for i in range(25):
        stats.add(f"example-{i:02}", now, 1_000, 200, 30, 40, False, family="Other")
    nav = NavigationState(period="week", selected_top_id="t0")
    browser = TelemetryBrowser(None, nav)
    _period_body(report, nav, height - 4, 56, now)
    browser.handle_key("F")
    for _ in nav.period_model_keys:
        browser.handle_key("S")
    lines = _period_body(report, nav, height - 4, 56, now)
    assert nav.period_model_scroll > 0
    assert any("▶" in line.plain and "example-" in line.plain for line in lines)
    assert any("Thread 0" in line.plain for line in lines)
    nav.home_provider = "antigravity"
    lines = _period_body(report, nav, height - 4, 56, now)
    assert any("No model usage recorded" in line.plain for line in lines)
    assert nav.period_model_key is None and nav.period_focus == "threads"


def test_priced_unpriced_fixture_at_110x61_and_80x32_and_measure_sort_preserves_identity():
    from t3_telemetry.prices import CostBreakdown
    from t3_telemetry.tui import TelemetryBrowser

    now = datetime(2026, 11, 15, 12, tzinfo=timezone.utc)
    report = build_store_usage_report(TelemetryStore(":memory:"), now)
    p = report.periods["week"]
    # Model A: fewer tokens (10k) but expensive ($2.00) -> 2nd in tokens, 1st in usd
    p.stats.add(
        "claude-opus-5-5", now, 5000, 3000, 1000, 1000, False, family="Claude",
        cost=CostBreakdown(input=0.5, cache_read=0.1, cache_write=0.2, output=1.2),
    )
    # Model B: more tokens (50k) but cheaper ($0.50) -> 1st in tokens, 2nd in usd
    p.stats.add(
        "claude-sonnet-5-5", now, 25000, 20000, 2500, 2500, False, family="Claude",
        cost=CostBreakdown(input=0.2, cache_read=0.05, cache_write=0.05, output=0.2),
    )
    # Model C: unpriced -> last in usd mode, renders "unpriced" (never $0.00)
    p.stats.add(
        "unpriced-experimental", now, 8000, 0, 0, 2000, False, family="Claude",
        cost=CostBreakdown(unpriced_tokens=10000, unpriced_input=8000, unpriced_output=2000),
    )
    p.by_provider = p.stats.provider_tokens
    p.cost_by_provider = p.stats.provider_cost

    # 1. Selection follows identity when measure switches order
    tok_rows = period_model_rows(p.stats, expanded=True, measure="tokens")
    usd_rows = period_model_rows(p.stats, expanded=True, measure="usd")
    tok_keys = [r.key for r in tok_rows if r.key is not None]
    usd_keys = [r.key for r in usd_rows if r.key is not None]
    assert tok_keys[0] == ("claude", "claude-sonnet-5-5")
    assert usd_keys[0] == ("claude", "claude-opus-5-5")
    assert usd_keys[-1] == ("claude", "unpriced-experimental")

    nav = NavigationState(period="week", period_focus="models", models_expanded=True)
    browser = TelemetryBrowser(None, nav)
    _period_body(report, nav, 61 - 4, 110 - 4, now)
    nav.period_model_key = ("claude", "claude-opus-5-5")
    browser.handle_key("$")
    assert nav.measure == "usd"
    assert nav.period_model_key == ("claude", "claude-opus-5-5")

    # 2. Render at 110x61 and 80x32 in both measures
    for height, width in ((61, 110), (32, 80)):
        for measure in ("tokens", "usd"):
            nav_m = NavigationState(period="week", measure=measure, models_expanded=True)
            header, panel = period_frame(report, nav_m, height, width, now=now)
            assert header.cell_len == width
            buf_lines = renderable_lines(panel, width)
            assert len(buf_lines) == height - 2
            text = "\n".join(line.plain for line in buf_lines)
            assert "Total" in text
            if measure == "usd":
                assert "unpriced" in text
                assert "$2.50+" in text or "$2.50" in text
            else:
                assert "70.0k" in text
            if width >= 110:
                assert "Cache hit" in text and "Cache write" in text and "Uncached" in text and "Output" in text
            else:
                # At 80 cols, detail columns drop as a group while keeping Mix and Total
                assert "Cache write" not in text
                assert "Mix" in text and "Total" in text


def test_breakdown_speed_tiers_order_pricing_and_short_viewport(period_data):
    from t3_telemetry.prices import CostBreakdown
    from t3_telemetry.ui import period_speed_lines

    report, now = period_data
    p = report.periods["week"]
    p.stats = UsageStats()
    # Add in reverse order to verify fixed Standard / Fast / Ultrafast order.
    p.stats.add(
        "claude-opus-5-5", now, 1000, 0, 0, 500, False, family="Claude", speed="ultrafast",
        cost=CostBreakdown(unpriced_tokens=1500, unpriced_input=1000, unpriced_output=500),
    )
    p.stats.add(
        "claude-opus-5-5", now, 2000, 0, 0, 500, False, family="Claude", speed="fast",
        cost=CostBreakdown(input=0.40, output=0.60, unpriced_tokens=500),
    )
    p.stats.add(
        "claude-opus-5-5", now, 5000, 0, 0, 1000, False, family="Claude", speed="standard",
        cost=CostBreakdown(input=0.50, output=0.50),
    )
    p.by_provider = p.stats.provider_tokens
    p.cost_by_provider = p.stats.provider_cost

    # Wide tokens: single row, fixed order
    tok_wide = period_speed_lines(p.stats, "tokens", 100)
    assert len(tok_wide) == 1
    plain_tok = tok_wide[0].plain
    assert [plain_tok.index(s) for s in ("Standard", "Fast", "Ultrafast")] == sorted(
        [plain_tok.index(s) for s in ("Standard", "Fast", "Ultrafast")]
    )
    assert "6.0k" in plain_tok and "2.5k" in plain_tok and "1.5k" in plain_tok

    # USD mode: known, partial (+), and unpriced
    usd_wide = period_speed_lines(p.stats, "usd", 100)
    assert len(usd_wide) == 1
    plain_usd = usd_wide[0].plain
    assert "$1.00" in plain_usd and "$1.00+" in plain_usd and "unpriced" in plain_usd

    # Narrow width compacts to short labeled lines without truncation of tiers
    narrow_lines = period_speed_lines(p.stats, "tokens", 28)
    assert len(narrow_lines) >= 2
    assert all(line.cell_len <= 28 for line in narrow_lines)
    joined = " ".join(l.plain for l in narrow_lines)
    assert "Standard" in joined and "Fast" in joined and "Ultrafast" in joined

    # Short viewport still shows speed data and keeps Top threads navigable
    nav = NavigationState(period="week", selected_top_id="t0")
    body = _period_body(report, nav, 20, 76, now)
    body_text = "\n".join(l.plain for l in body)
    assert "Standard" in body_text and "Fast" in body_text and "Ultrafast" in body_text
    assert "Thread 0" in body_text


def test_rolling_period_headers_and_graph_buckets(tmp_path):
    from datetime import timedelta
    from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
    from t3_telemetry.ui import usage_graph_lines

    now = datetime(2026, 11, 15, 14, 30, tzinfo=timezone.utc)
    store = TelemetryStore(tmp_path / "rolling.sqlite")
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1", model="claude-sonnet-4-5")])
    store.replace_t3_graph([{"thread_id": "t1", "title": "Rolling Chat"}], [{"session_key": "claude:s1", "thread_id": "t1"}])
    store.upsert_steps([
        StepRecord("claude:s1", "e1", utc_iso(now - timedelta(hours=3)), input_tokens=500, output_tokens=100),
        StepRecord("claude:s1", "e2", utc_iso(now - timedelta(days=3)), input_tokens=900, output_tokens=100),
    ])
    report = build_store_usage_report(store, now)
    store.close()

    # 24h includes times and Rolling
    nav_24h = NavigationState(window_mode="rolling", period="24h")
    hdr_24h, _ = period_frame(report, nav_24h, 40, 120, now=now)
    assert "Rolling" in hdr_24h.plain
    assert "14:30" in hdr_24h.plain

    # 7d does not subtract a calendar day from window.end (Nov 8 - Nov 15, not Nov 14)
    nav_7d = NavigationState(window_mode="rolling", period="7d")
    hdr_7d, _ = period_frame(report, nav_7d, 40, 120, now=now)
    assert "Rolling" in hdr_7d.plain
    assert "15 Nov" in hdr_7d.plain

    # Graph by hour (24h) and day (7d) with provider and scope splits
    for key in ("24h", "7d"):
        p = report.period(key, 0, "all")
        for split in ("provider", "scope"):
            g = usage_graph_lines(p, 76, 4, now, split=split, measure="tokens")
            assert len(g) >= 5
