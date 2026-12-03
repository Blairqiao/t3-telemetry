from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import pytest
from rich.console import Console
from rich.table import Table
from rich.text import Text

from t3_telemetry.prices import CostBreakdown
from t3_telemetry.usage import TokenBreakdown, UsageStats
from t3_telemetry.ui import (
    BOX_DIM_STYLE,
    BOX_FOCUSED_STYLE,
    CHART_BLUE,
    CHART_NEUTRAL,
    MODEL_DOT,
    PROVIDER_STYLES,
    SELECTED_ROW_STYLE,
    SPARK_BLOCKS,
    UNIT_MILLIONS_STYLE,
    boxed,
    format_ago,
    hstack,
    inspector_lines,
    magnitude_text,
    model_pill,
    renderable_lines,
    short_model,
    sparkline,
    tab_title,
    usage_card_lines,
    usage_row_line,
)


def test_boxed_exact_width_and_no_wrap():
    lines = ["Line 1", "Line 2", "A very long line that exceeds ordinary bounds"]
    for w in [5, 6, 8, 12, 20, 50]:
        # Without title/note/footer
        res = boxed(lines, w)
        assert len(res) == len(lines) + 2
        for line in res:
            assert line.cell_len == w
            assert line.no_wrap is True

        # With title only
        res = boxed(lines, w, title="Title")
        for line in res:
            assert line.cell_len == w
            assert line.no_wrap is True

        # With note only
        res = boxed(lines, w, note="Note")
        for line in res:
            assert line.cell_len == w
            assert line.no_wrap is True

        # With footer only
        res = boxed(lines, w, footer="Footer")
        for line in res:
            assert line.cell_len == w
            assert line.no_wrap is True

        # With title, note, and footer
        res = boxed(lines, w, title="Title", note="Note", footer="Footer")
        for line in res:
            assert line.cell_len == w
            assert line.no_wrap is True


def test_boxed_narrow_width():
    res = boxed(["hello"], 4, height=4)
    assert len(res) == 4
    for line in res:
        assert line.cell_len == 4
        assert line.plain == "    "
        assert line.no_wrap is True


def test_boxed_height_padding_and_clipping():
    # height is None -> len(lines) + 2
    res = boxed(["a", "b"], 10, height=None)
    assert len(res) == 4

    # height pads with blank content lines
    res = boxed(["a"], 10, height=5)
    assert len(res) == 5
    assert res[0].plain.startswith("╭")
    assert res[1].plain == "│ a      │"
    assert res[2].plain == "│        │"
    assert res[3].plain == "│        │"
    assert res[4].plain.startswith("╰")

    # height clips extra content from bottom
    res = boxed(["a", "b", "c", "d"], 10, height=3)
    assert len(res) == 3
    assert res[0].plain.startswith("╭")
    assert res[1].plain == "│ a      │"
    assert res[2].plain.startswith("╰")

    # minimum height is 2
    res = boxed(["a", "b"], 10, height=1)
    assert len(res) == 2
    assert res[0].plain.startswith("╭")
    assert res[1].plain.startswith("╰")


def test_boxed_border_styles_focused_and_unfocused():
    # Focused box
    res_f = boxed(["hello"], 15, focused=True, title="Box")
    top_f = res_f[0]
    # Check that top border corner carries bold cyan
    assert any(s.style == BOX_FOCUSED_STYLE for s in top_f.spans)
    # Content line: only │ gets border style
    content_f = res_f[1]
    border_spans_f = [s for s in content_f.spans if s.style == BOX_FOCUSED_STYLE]
    assert len(border_spans_f) == 2
    # Span 0 covers first │ (offset 0..1), Span 1 covers last │ (offset 14..15)
    assert border_spans_f[0].start == 0 and border_spans_f[0].end == 1
    assert border_spans_f[1].start == 14 and border_spans_f[1].end == 15
    # Bottom line
    bot_f = res_f[2]
    assert any(s.style == BOX_FOCUSED_STYLE for s in bot_f.spans)

    # Unfocused box
    res_u = boxed(["hello"], 15, focused=False, title="Box")
    top_u = res_u[0]
    assert any(s.style == BOX_DIM_STYLE for s in top_u.spans)
    content_u = res_u[1]
    border_spans_u = [s for s in content_u.spans if s.style == BOX_DIM_STYLE]
    assert len(border_spans_u) == 2
    assert border_spans_u[0].start == 0 and border_spans_u[0].end == 1
    assert border_spans_u[1].start == 14 and border_spans_u[1].end == 15
    bot_u = res_u[2]
    assert any(s.style == BOX_DIM_STYLE for s in bot_u.spans)


def test_boxed_text_title_keeps_spans_and_styled_str():
    # Styled Text title
    title_text = Text()
    title_text.append("Custom", style="bold magenta")
    title_text.append("Title", style="underline green")
    res = boxed(["content"], 25, title=title_text)
    top = res[0]
    styles = [s.style for s in top.spans]
    assert "bold magenta" in styles
    assert "underline green" in styles

    # str title when focused
    res_f = boxed(["content"], 20, title="StrTitle", focused=True)
    assert any(s.style == "bold cyan" for s in res_f[0].spans)

    # str title when unfocused
    res_u = boxed(["content"], 20, title="StrTitle", focused=False)
    assert any(s.style == "bold" for s in res_u[0].spans)


def test_boxed_note_dropped_before_title_and_truncation():
    # Width 22: title="MyLongTitle" (11), note="ExtraNote" (9).
    # Both need 11 + 9 + 9 = 29.
    # At width 24, avail_note = 24 - 9 - 11 = 4 >= 4: note truncated to 4 cells ("Ext…")
    res_trunc_note = boxed([], 24, title="MyLongTitle", note="ExtraNote")
    top_plain = res_trunc_note[0].plain
    assert "MyLongTitle" in top_plain
    assert "Ext…" in top_plain
    assert res_trunc_note[0].cell_len == 24

    # At width 20, avail_note = 20 - 9 - 11 = 0 < 4: note is dropped, title fits (11 + 6 = 17 <= 20)
    res_dropped_note = boxed([], 20, title="MyLongTitle", note="ExtraNote")
    top_plain2 = res_dropped_note[0].plain
    assert "MyLongTitle" in top_plain2
    assert "ExtraNote" not in top_plain2
    assert "Ext" not in top_plain2
    assert res_dropped_note[0].cell_len == 20

    # At width 14, note is dropped and title is truncated with ellipsis (14 - 6 = 8 -> "MyLongT…")
    res_trunc_title = boxed([], 14, title="MyLongTitle", note="ExtraNote")
    top_plain3 = res_trunc_title[0].plain
    assert "MyLongT…" in top_plain3
    assert "ExtraNote" not in top_plain3
    assert res_trunc_title[0].cell_len == 14


def test_boxed_wide_characters_and_symbols():
    title = "● 日本語"  # 1 + 1 + 2 + 2 + 2 = 8 cells
    res = boxed(["● 項目一", "ASCII"], 20, title=title, footer="● 終了")
    for line in res:
        assert line.cell_len == 20


def test_hstack():
    col1 = ["A1", "A2", "A3"]
    col2 = ["B1"]
    col3 = ["C1", "C2"]
    widths = [6, 8, 10]
    gap = 2

    res = hstack([col1, col2, col3], widths, gap=gap)
    # Result length is max column length = 3
    assert len(res) == 3
    expected_width = 6 + 8 + 10 + 2 * (3 - 1)  # 24 + 4 = 28
    for line in res:
        assert line.cell_len == expected_width
        assert line.no_wrap is True

    assert res[0].plain == "A1      B1        C1        "
    assert res[1].plain == "A2                C2        "
    assert res[2].plain == "A3                          "

    # Edge cases
    assert hstack([], []) == []
    assert hstack([[], []], [5, 5]) == []

    # Single column
    res_single = hstack([["x", "yy"]], [5])
    assert len(res_single) == 2
    assert res_single[0].cell_len == 5
    assert res_single[1].cell_len == 5


def test_sparkline():
    # 1. Resampling 24 -> 12
    values_24 = list(range(24))
    res_resample = sparkline(values_24, 12)
    assert res_resample.cell_len == 12
    # The max value group gets the full block █
    assert res_resample.plain[-1] == "█"

    # Resampling with None: group is None only if all members are None
    values_with_none = [None, None, 10, None]
    res_none_group = sparkline(values_with_none, 2)
    assert res_none_group.cell_len == 2
    assert res_none_group.plain[0] == " "  # both were None
    assert res_none_group.plain[1] == "█"  # group sum 10 is max

    # 2. A short series stretches across the width instead of leaving a blank run
    res_stretched = sparkline([1, 2, 3], 10)
    assert res_stretched.cell_len == 10
    assert " " not in res_stretched.plain
    assert res_stretched.plain.endswith("█")
    assert res_stretched.plain[0] == res_stretched.plain[3]  # value 1 covers cells 0-3
    assert sparkline([], 4).plain == "    "

    # 3. None cells blank
    res_none = sparkline([None, 5], 2)
    assert res_none.cell_len == 2
    assert res_none.plain == " █"

    # 4. Zeros dim
    res_zero = sparkline([0, 10], 2)
    assert res_zero.cell_len == 2
    assert res_zero.plain == "▁█"
    styles = [s.style for s in res_zero.spans]
    assert "dim" in styles
    assert CHART_BLUE in styles

    # 5. All values None or 0: every non-None cell is dim ▁
    res_all_zeros = sparkline([0, None, 0], 3)
    assert res_all_zeros.cell_len == 3
    assert res_all_zeros.plain == "▁ ▁"
    for s in res_all_zeros.spans:
        assert s.style == "dim"

    # 6. Width <= 0
    assert sparkline([1, 2, 3], 0).cell_len == 0


def test_format_ago():
    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)

    # ts is None -> "—"
    assert format_ago(None, now) == "—"

    # Clamped at 0 (future datetime)
    future = now + timedelta(seconds=120)
    assert format_ago(future, now) == "now"

    # <60s -> "now"
    assert format_ago(now, now) == "now"
    assert format_ago(now - timedelta(seconds=59), now) == "now"

    # <3600s -> "{m}m ago"
    assert format_ago(now - timedelta(seconds=60), now) == "1m ago"
    assert format_ago(now - timedelta(seconds=119), now) == "1m ago"
    assert format_ago(now - timedelta(seconds=120), now) == "2m ago"
    assert format_ago(now - timedelta(seconds=3599), now) == "59m ago"

    # <86400s -> "{h}h ago"
    assert format_ago(now - timedelta(seconds=3600), now) == "1h ago"
    assert format_ago(now - timedelta(seconds=7199), now) == "1h ago"
    assert format_ago(now - timedelta(seconds=7200), now) == "2h ago"
    assert format_ago(now - timedelta(seconds=86399), now) == "23h ago"

    # <30 days -> "{d}d ago"
    assert format_ago(now - timedelta(days=1), now) == "1d ago"
    assert format_ago(now - timedelta(days=29), now) == "29d ago"

    # >=30 days -> "%b %d"
    assert format_ago(now - timedelta(days=30), now) == "Oct 15"
    assert format_ago(now - timedelta(days=60), now) == "Sep 15"

    # Naive ts with aware now
    naive_ts = datetime(2026, 11, 14, 11, 55, 0)
    assert format_ago(naive_ts, now) == "5m ago"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5-5", "opus-5.5"),
        ("claude-sonnet-5-5-20261001", "sonnet-5.5"),
        ("gemini-3.8-flash", "flash-3.8"),
        ("gemini-4-hydrogen", "hydrogen-4"),
        ("gpt-6.1-terra", "terra-6.1"),
        ("gpt-6-astra", "astra-6"),
        ("Claude Opus 5.5", "opus-5.5"),
        ("m", "m"),
        (None, "unknown"),
    ],
)
def test_short_model_examples(model, expected):
    assert short_model(model) == expected


def test_magnitude_text_unit_colored():
    # M: digits bold, unit letter UNIT_MILLIONS_STYLE
    m = magnitude_text("116.1M")
    assert m.plain == "116.1M"
    assert [(s.start, s.end, s.style) for s in m.spans] == [(0, 5, "bold"), (5, 6, "bold #ffd75f")]

    # B: digits bold, unit letter UNIT_MILLIONS_STYLE
    b = magnitude_text("2.50B")
    assert b.plain == "2.50B"
    assert [(s.start, s.end, s.style) for s in b.spans] == [(0, 4, "bold"), (4, 5, "bold #ffd75f")]

    # k: plain digits, dim k
    k = magnitude_text("202k")
    assert k.plain == "202k"
    assert [(s.start, s.end, s.style) for s in k.spans] == [(3, 4, "dim")]

    # integer: dim digits
    num = magnitude_text("850")
    assert num.plain == "850"
    assert [(s.start, s.end, s.style) for s in num.spans] == [(0, 3, "dim")]

    # $1.20: unstyled
    usd = magnitude_text("$1.20")
    assert usd.plain == "$1.20"
    assert not usd.spans

    # 3.1M~: trailing ~ kept unstyled
    approx = magnitude_text("3.1M~")
    assert approx.plain == "3.1M~"
    assert [(s.start, s.end, s.style) for s in approx.spans] == [(0, 3, "bold"), (3, 4, "bold #ffd75f")]


def test_magnitude_text_is_total_and_cache_read_subdued():
    # is_total=True for $ amounts: bold bright_green
    usd_tot = magnitude_text("$12.50", is_total=True)
    assert usd_tot.plain == "$12.50"
    assert [(s.start, s.end, s.style) for s in usd_tot.spans] == [(0, 6, "bold bright_green")]

    # is_total=True for millions/billions: digits bold bright_white, unit bold bright_cyan
    m_tot = magnitude_text("14.2M", is_total=True)
    assert m_tot.plain == "14.2M"
    assert [(s.start, s.end, s.style) for s in m_tot.spans] == [(0, 4, "bold bright_white"), (4, 5, "bold bright_cyan")]

    # is_total=True for thousands: digits bold, unit bold bright_cyan
    k_tot = magnitude_text("350k", is_total=True)
    assert k_tot.plain == "350k"
    assert [(s.start, s.end, s.style) for s in k_tot.spans] == [(0, 3, "bold"), (3, 4, "bold bright_cyan")]

    # is_total=True for integers: bold
    int_tot = magnitude_text("780", is_total=True)
    assert int_tot.plain == "780"
    assert [(s.start, s.end, s.style) for s in int_tot.spans] == [(0, 3, "bold")]

    # is_total=True for unpriced / syncing: dim
    assert magnitude_text("unpriced", is_total=True).spans[0].style == "dim"
    assert magnitude_text("syncing…", is_total=True).spans[0].style == "dim"

    # kind="cache_read": M drops bold digits and colored yellow unit -> plain digits, dim unit
    cache_m = magnitude_text("24.5M", kind="cache_read")
    assert cache_m.plain == "24.5M"
    assert [(s.start, s.end, s.style) for s in cache_m.spans] == [(4, 5, "dim")]

    # kind="cache_read": thousands and integers are dim
    cache_k = magnitude_text("85k", kind="cache_read")
    assert cache_k.plain == "85k"
    assert [(s.start, s.end, s.style) for s in cache_k.spans] == [(0, 2, "dim"), (2, 3, "dim")]


def test_kind_legend_lines_and_kpi_lines_hierarchy_rebalance():
    from t3_telemetry.insights import Kpi
    from t3_telemetry.ui import kind_legend_lines, kpi_lines
    from t3_telemetry.usage import UsageStats

    stats = UsageStats()
    stats.add("claude-sonnet-4-5", None, input=1000, cache_read=50_000, cache_write=2000, output=1500, subagent=False)

    # Compact legend: starts with Total item prominently
    compact = kind_legend_lines(stats, "tokens", 80, detailed=False)
    assert len(compact) >= 1
    assert "Total" in compact[0].plain
    # Cache hit in compact legend has dim styling
    assert any("Cache hit" in line.plain for line in compact)

    # Detailed legend: Total column header has bold bright_white
    detailed = kind_legend_lines(stats, "usd", 100, detailed=True)
    head_line = detailed[0]
    total_spans = [s for s in head_line.spans if s.style == "bold bright_white"]
    assert len(total_spans) >= 1

    # KPI lines: Cost has bold bright_green, Cache hit has dim or normal
    kpi_items = [
        Kpi("$4.20", "est. cost", "Cost"),
        Kpi("92%", "from cache", "Cache hit"),
    ]
    lines = kpi_lines(kpi_items, 100)
    assert any(s.style == "bold bright_green" for s in lines[0].spans)
    assert any(s.style == "dim" for s in lines[0].spans if lines[0].plain[s.start:s.end].strip() == "92%")


def test_model_pill():
    pill = model_pill("claude-opus-5-5", "Claude")
    assert "[" not in pill.plain and "]" not in pill.plain
    assert pill.plain == f"{MODEL_DOT} opus-5.5"
    assert pill.style == PROVIDER_STYLES["Claude"]

    pill_codex = model_pill("gpt-6-astra", "Codex")
    assert "[" not in pill_codex.plain and "]" not in pill_codex.plain
    assert pill_codex.plain == f"{MODEL_DOT} astra-6"
    assert pill_codex.style == PROVIDER_STYLES["Codex"]

    pill_none = model_pill(None, "Other")
    assert "[" not in pill_none.plain and "]" not in pill_none.plain
    assert pill_none.plain == f"{MODEL_DOT} unknown"
    assert pill_none.style == PROVIDER_STYLES["Other"]

    pill_unknown_family = model_pill("m", "nonexistent")
    assert "[" not in pill_unknown_family.plain and "]" not in pill_unknown_family.plain
    assert pill_unknown_family.plain == f"{MODEL_DOT} m"
    assert pill_unknown_family.style == CHART_NEUTRAL


def test_usage_card_lines():
    spark = [1.0, 2.0, 3.0, 4.0]

    # 1. returns 5 lines of width
    stats = SimpleNamespace(
        cost=CostBreakdown(input=1.0, output=2.0),
        tokens=TokenBreakdown(input_tokens=1000, cache_read_tokens=2000, cache_creation_tokens=500, output_tokens=1500),
        thinking_tokens=300,
    )
    for w in [20, 40, 60]:
        lines = usage_card_lines(stats, "tokens", w, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=False)
        assert len(lines) == 6
        for l in lines:
            assert l.cell_len == w
            assert l.no_wrap is True

    # 2. shows ▶ Today when selected
    card_sel = usage_card_lines(stats, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=True)
    assert "▶ Today" in card_sel[0].plain
    card_unsel = usage_card_lines(stats, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=False)
    assert "▶ Today" not in card_unsel[0].plain
    assert "Today" in card_unsel[0].plain

    # 3. uses a bold cyan border only when selected and focused
    card_sel_foc = usage_card_lines(stats, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=True, selected=True)
    assert any(s.style == BOX_FOCUSED_STYLE for s in card_sel_foc[0].spans)

    card_sel_unfoc = usage_card_lines(stats, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=True)
    assert not any(s.style == BOX_FOCUSED_STYLE for s in card_sel_unfoc[0].spans)
    assert any(s.style == BOX_DIM_STYLE for s in card_sel_unfoc[0].spans)

    card_unsel_foc = usage_card_lines(stats, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=True, selected=False)
    assert not any(s.style == BOX_FOCUSED_STYLE for s in card_unsel_foc[0].spans)

    card_unsel_unfoc = usage_card_lines(stats, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=False)
    assert not any(s.style == BOX_FOCUSED_STYLE for s in card_unsel_unfoc[0].spans)

    # 4. Mix comes before total, and no numeric thinking count is shown
    card_think = usage_card_lines(stats, "tokens", 40, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=False)
    assert set(card_think[1].plain.strip("│ ")) == {"█"}
    assert "5.0k" in card_think[2].plain
    assert "think" not in "\n".join(l.plain for l in card_think)

    # 5. stats=None shows …
    card_none = usage_card_lines(None, "tokens", 30, title="Today", date_label="Nov 14", spark=spark, focused=False, selected=False)
    assert len(card_none) == 6
    assert "░" in card_none[1].plain
    assert "…" in card_none[2].plain


def test_usage_row_line():
    stats = SimpleNamespace(
        cost=CostBreakdown(input=1.0, output=2.0),
        tokens=TokenBreakdown(input_tokens=1000, cache_read_tokens=2000, cache_creation_tokens=500, output_tokens=1500),
    )

    # 1. exactly width cells at 60 and 100 columns
    row_60 = usage_row_line("Today", "Nov 14", stats, "tokens", 60, pointed=False, focused=False)
    assert row_60.cell_len == 60
    assert row_60.no_wrap is True

    row_100 = usage_row_line("Today", "Nov 14", stats, "tokens", 100, pointed=False, focused=False)
    assert row_100.cell_len == 100
    assert row_100.no_wrap is True

    # 2. includes bar glyphs at 100
    assert any(g in row_100.plain for g in ["█", "▓", "▒", "░"])

    # 3. omits the bar when narrow
    row_narrow = usage_row_line("Today", "Nov 14", stats, "tokens", 20, pointed=False, focused=False)
    assert row_narrow.cell_len == 20
    assert not any(g in row_narrow.plain for g in ["█", "▓", "▒"])

    # 4. pointed and focused styling
    row_pf = usage_row_line("Today", "Nov 14", stats, "tokens", 60, pointed=True, focused=True)
    assert row_pf.plain.startswith("▶ ")
    assert any(s.style == SELECTED_ROW_STYLE and s.start == 0 and s.end == len(row_pf.plain) for s in row_pf.spans)

    row_p_unf = usage_row_line("Today", "Nov 14", stats, "tokens", 60, pointed=True, focused=False)
    assert row_p_unf.plain.startswith("▶ ")
    assert not any(s.style == SELECTED_ROW_STYLE and s.start == 0 and s.end == len(row_p_unf.plain) for s in row_p_unf.spans)

    row_unp_f = usage_row_line("Today", "Nov 14", stats, "tokens", 60, pointed=False, focused=True)
    assert row_unp_f.plain.startswith("  ")
    assert not any(s.style == SELECTED_ROW_STYLE and s.start == 0 and s.end == len(row_unp_f.plain) for s in row_unp_f.spans)

    # 5. stats=None
    row_none = usage_row_line("Today", "Nov 14", None, "tokens", 60, pointed=False, focused=False)
    assert row_none.cell_len == 60
    assert "…" in row_none.plain


def test_inspector_lines():
    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
    usage = SimpleNamespace(
        thread_id="t-12345678",
        title="Test thread",
        status="running",
        providers=["Claude"],
        tokens=SimpleNamespace(
            input_tokens=1000,
            cache_read_tokens=2000,
            cache_creation_tokens=500,
            output_tokens=800,
            total=4300,
        ),
        cost=SimpleNamespace(
            input=0.003,
            cache_read=0.001,
            cache_write=0.002,
            output=0.015,
            total=0.021,
            unpriced_tokens=0,
        ),
        thinking_tokens=300,
        steps=1204,
        first_ts=datetime(2026, 11, 1, tzinfo=timezone.utc),
        last_ts=datetime(2026, 11, 14, 11, 55, tzinfo=timezone.utc),
        recent_days=[100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400],
    )

    # 1. Uses its content height and keeps each line within the requested width.
    lines = inspector_lines(
        title="My Thread",
        status="running",
        model="claude-opus-5-5",
        family="Claude",
        reasoning="high",
        created_at="2026-11-14T10:00:00Z",
        usage=usage,
        measure="tokens",
        width=60,
        height=18,
        now=now,
    )
    # Reasoning shares the model row when it fits.
    assert len(lines) == 9
    assert any("Claude" in l.plain and "reasoning: high" in l.plain for l in lines)
    for l in lines:
        assert l.cell_len == 60
        assert l.no_wrap is True

    # 2. The Inspector shows one bar, a square-marked legend, and both totals on one line.
    full_text = "\n".join(l.plain for l in lines)
    assert "Inspector" in full_text
    assert "opus-5.5" in full_text
    assert "Cache hit" in full_text
    assert "Total" in full_text
    assert "created Nov 14 · active now · steps 1,204" in full_text
    assert "Model history" not in full_text and "thinking tokens" not in full_text
    assert "Last 14 days" not in full_text
    assert "■ Cache hit" in full_text
    assert sum(set(line.plain.strip("│ ")) == {"█"} for line in lines) == 1
    total = next(line for line in lines if "Total tokens" in line.plain)
    assert "Total tokens 4.3k / est. $0.02" in total.plain
    style = total.get_style_at_offset(Console(), total.plain.index("4.3k"))
    assert style.bold and not style.dim and not style.reverse

    # 3. height=6 clips without error
    lines_clipped = inspector_lines(
        title="My Thread",
        status="running",
        model="claude-opus-5-5",
        family="Claude",
        reasoning=None,
        created_at="2026-11-14T10:00:00Z",
        usage=usage,
        measure="tokens",
        width=50,
        height=6,
        now=now,
    )
    assert len(lines_clipped) == 6
    for l in lines_clipped:
        assert l.cell_len == 50

    # 4. usage=None shows No usage recorded
    lines_none = inspector_lines(
        title="My Thread",
        status="running",
        model="claude-opus-5-5",
        family="Claude",
        reasoning=None,
        created_at="2026-11-14T10:00:00Z",
        usage=None,
        measure="tokens",
        width=50,
        height=10,
        now=now,
    )
    assert len(lines_none) == 6
    full_none = "\n".join(l.plain for l in lines_none)
    assert "No usage recorded" in full_none

    # 5. measure="usd"
    lines_usd = inspector_lines(
        title="My Thread",
        status="running",
        model="claude-opus-5-5",
        family="Claude",
        reasoning=None,
        created_at="2026-11-14T10:00:00Z",
        usage=usage,
        measure="usd",
        width=60,
        height=18,
        now=now,
    )
    assert len(lines_usd) == 9
    full_usd = "\n".join(l.plain for l in lines_usd)
    assert "$0.02" in full_usd or "$0.021" in full_usd
    total = next(line for line in lines_usd if "Total cost" in line.plain)
    assert "4.3k tokens" in total.plain
    style = total.get_style_at_offset(Console(), total.plain.index("$"))
    assert style.bold and not style.dim and not style.reverse


def test_short_inspector_keeps_all_four_kinds_beside_the_live_line():
    """At 80 columns the legend wraps; the live line must not push Output out of the box."""
    from t3_telemetry.live_activity import LiveActivity

    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
    usage = SimpleNamespace(
        tokens=TokenBreakdown(2_600, 156_000, 7_800, 2_900),
        cost=CostBreakdown(),
        steps=5,
        last_ts=now,
    )
    act = LiveActivity("running", "Bash", now - timedelta(seconds=9), 50.0, "interval")
    common = dict(
        title="Busy", status="running", model="claude-opus-5-5", family="Claude", reasoning=None,
        created_at="2026-11-14T10:00:00Z", usage=usage, measure="tokens", width=76, now=now,
        live_activity=act,
    )
    roomy = "\n".join(line.plain for line in inspector_lines(**common, height=20))
    assert "reasoning" in roomy and "created Nov 14" in roomy

    # Eight content rows plus borders need 10; one row short, the created/steps row goes.
    # Reasoning rides on the model row, so it stays.
    lines = inspector_lines(**common, height=9)
    text = "\n".join(line.plain for line in lines)
    assert len(lines) == 9
    for kind in ("Cache hit", "Cache write", "Uncached", "Output"):
        assert kind in text
    assert "Bash" in text and "Total tokens" in text
    assert "reasoning" in text and "created Nov 14" not in text


def test_inspector_lines_cache_estimate():
    from t3_telemetry.cache_cost import CacheEstimate

    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
    usage = SimpleNamespace(
        thread_id="t-1",
        title="Test thread",
        status="running",
        providers=["Claude"],
        tokens=SimpleNamespace(input_tokens=1000, cache_read_tokens=2000, cache_creation_tokens=500, output_tokens=800, total=4300),
        cost=SimpleNamespace(input=0.003, cache_read=0.001, cache_write=0.002, output=0.015, total=0.021, unpriced_tokens=0),
        thinking_tokens=300,
        steps=10,
        first_ts=now,
        last_ts=now,
        recent_days=[],
    )
    est = CacheEstimate(
        family="Claude",
        model="claude-opus-5-5",
        context_tokens=100_000,
        last_step_ts=now - timedelta(minutes=55),
        idle_minutes=55.0,
        ttl_minutes=60,
        ttl_estimated=False,
        remaining_minutes=5.0,
        status="expiring",
        warm_turn_usd=0.15,
        cold_turn_usd=3.75,
    )
    with_cache = inspector_lines(
        title="Thread with cache",
        status="idle",
        model="claude-opus-5-5",
        family="Claude",
        reasoning=None,
        created_at="2026-11-14T10:00:00Z",
        usage=usage,
        measure="tokens",
        width=60,
        height=18,
        now=now,
        cache_estimate=est,
    )
    without_cache = inspector_lines(
        title="Thread without cache",
        status="idle",
        model="claude-opus-5-5",
        family="Claude",
        reasoning=None,
        created_at="2026-11-14T10:00:00Z",
        usage=usage,
        measure="tokens",
        width=60,
        height=18,
        now=now,
        cache_estimate=None,
    )
    assert len(with_cache) == len(without_cache) + 1
    assert any("Cache expiring 5m" in line.plain for line in with_cache)
    assert not any("Cache expiring" in line.plain for line in without_cache)

    unknown_est = CacheEstimate(
        family="Other",
        model="unknown-model",
        context_tokens=0,
        last_step_ts=now,
        idle_minutes=0.0,
        ttl_minutes=None,
        ttl_estimated=True,
        remaining_minutes=None,
        status="unknown",
        warm_turn_usd=None,
        cold_turn_usd=None,
    )
    with_unknown = inspector_lines(
        title="Thread unknown",
        status="idle",
        model="unknown-model",
        family="Other",
        reasoning=None,
        created_at="2026-11-14T10:00:00Z",
        usage=usage,
        measure="tokens",
        width=60,
        height=18,
        now=now,
        cache_estimate=unknown_est,
    )
    assert len(with_unknown) == len(without_cache)


def test_tab_title():
    # Empty tabs
    assert tab_title([], "overview").plain == ""
    assert len(tab_title([], "overview").spans) == 0

    # 2 tabs
    tabs2 = [("overview", "Overview"), ("activity", "Activity")]
    res2_active0 = tab_title(tabs2, "overview")
    assert res2_active0.plain == " 1 ● Overview │ 2 Activity "
    spans2_0 = [(res2_active0.plain[s.start:s.end], s.style) for s in res2_active0.spans]
    assert spans2_0 == [
        ("1 ● Overview", "bold cyan"),
        (" │ ", "dim"),
        ("2 Activity", "dim"),
    ]

    res2_active1 = tab_title(tabs2, "activity")
    assert res2_active1.plain == " 1 Overview │ 2 ● Activity "
    spans2_1 = [(res2_active1.plain[s.start:s.end], s.style) for s in res2_active1.spans]
    assert spans2_1 == [
        ("1 Overview", "dim"),
        (" │ ", "dim"),
        ("2 ● Activity", "bold cyan"),
    ]

    # 3 tabs
    tabs3 = [("overview", "Overview"), ("activity", "Activity 23"), ("subagents", "Subagents 3")]
    res3 = tab_title(tabs3, "activity")
    assert res3.plain == " 1 Overview │ 2 ● Activity 23 │ 3 Subagents 3 "
    spans3 = [(res3.plain[s.start:s.end], s.style) for s in res3.spans]
    assert spans3 == [
        ("1 Overview", "dim"),
        (" │ ", "dim"),
        ("2 ● Activity 23", "bold cyan"),
        (" │ ", "dim"),
        ("3 Subagents 3", "dim"),
    ]

    # 3 tabs with active on first
    res3_first = tab_title(tabs3, "overview")
    assert res3_first.plain == " 1 ● Overview │ 2 Activity 23 │ 3 Subagents 3 "
    spans3_first = [(res3_first.plain[s.start:s.end], s.style) for s in res3_first.spans]
    assert spans3_first == [
        ("1 ● Overview", "bold cyan"),
        (" │ ", "dim"),
        ("2 Activity 23", "dim"),
        (" │ ", "dim"),
        ("3 Subagents 3", "dim"),
    ]

    # No active tab match
    res_none = tab_title(tabs2, "none")
    assert res_none.plain == " 1 Overview │ 2 Activity "
    spans_none = [(res_none.plain[s.start:s.end], s.style) for s in res_none.spans]
    assert spans_none == [
        ("1 Overview", "dim"),
        (" │ ", "dim"),
        ("2 Activity", "dim"),
    ]


def test_renderable_lines():
    # 2-column rich.table.Table at width 30
    table = Table(show_header=True)
    table.add_column("Col A")
    table.add_column("Col B")
    table.add_row(Text("styled_a", style="bold red"), Text("styled_b", style="italic green"))

    lines = renderable_lines(table, 30)
    assert len(lines) > 0
    for l in lines:
        assert l.cell_len == 30
        assert l.no_wrap is True

    # Cell styles are preserved in the text
    content_line = next(l for l in lines if "styled_a" in l.plain)
    assert any("red" in str(s.style) and "bold" in str(s.style) for s in content_line.spans)
    assert any("green" in str(s.style) and "italic" in str(s.style) for s in content_line.spans)

    # Empty renderable or plain text
    empty_lines = renderable_lines(Text(""), 20)
    assert len(empty_lines) == 1
    assert empty_lines[0].cell_len == 20
    assert empty_lines[0].no_wrap is True

    text_lines = renderable_lines(Text("short", style="cyan"), 15)
    assert len(text_lines) == 1
    assert text_lines[0].cell_len == 15
    assert text_lines[0].no_wrap is True
    assert any("cyan" in str(s.style) for s in text_lines[0].spans)



def test_usage_row_line_bars_start_in_the_same_column():
    from t3_telemetry.usage import UsageStats
    from t3_telemetry.ui import usage_row_line
    from datetime import datetime, timezone

    stats = UsageStats()
    stats.add("claude-sonnet-4", datetime(2026, 11, 4, tzinfo=timezone.utc), 100, 900, 0, 20, False, family="Claude")
    today = usage_row_line("Today", "Nov 15", stats, "tokens", 70, pointed=True, focused=True)
    week = usage_row_line("This week", "Nov 09–Nov 15", stats, "tokens", 70, pointed=False, focused=True)
    first_bar = lambda line: min(i for i, ch in enumerate(line.plain) if ch in "█▓▒░")
    assert first_bar(today) == first_bar(week)
    assert today.cell_len == week.cell_len == 70


def _session_node():
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode, TokenMetricsSummary
    descendant = ThreadTelemetryNode("nested", "Nested", "claude", None, "claude-sonnet-4",
        steps=[ModelStep(2, input_tokens=2000, output_tokens=200, thinking_tokens=20)])
    return ThreadTelemetryNode("id", "Child", "claude", None, "claude-sonnet-4", status="running",
        thinking_level="high", steps=[ModelStep(1, input_tokens=1000, output_tokens=100, thinking_tokens=10)],
        subagents=[descendant], rollup_metrics=TokenMetricsSummary(step_count=2, duration_seconds=65,
        input_tokens=3000, output_tokens=300))


def test_session_header_segments_and_unicode_truncation():
    from datetime import datetime
    from t3_telemetry.ui import session_header
    node = _session_node()
    now = datetime(2026, 11, 15)
    for width in (40, 60, 120):
        header = session_header(node, ["Parent", "Child"], "tokens", width, now)
        assert header.cell_len == width and header.plain.endswith("Sun 15 Nov")
    wide = session_header(node, ["Parent", "Child"], "tokens", 120, now)
    assert all(x in wide.plain for x in ("RUNNING", "Total 3.3k", "sonnet-4"))
    assert any(span.style == "bold cyan" for span in wide.spans)
    assert any(span.style == "bold bright_green" for span in wide.spans)
    short = session_header(node, ["Parent", "Child"], "tokens", 40, now).plain
    assert "Parent" in short and "Total" not in short and "sonnet" not in short
    long = session_header(node, ["長い親の名前", "子供の名前"], "tokens", 39, now)
    assert "t3-top  ·  " in long.plain  # the page headers' shared separator
    assert long.cell_len == 39 and "… " in long.plain and "子供の名前" in long.plain
    # The fixture's steps carry no timestamp, so they have no list price: 'unpriced', never '$0.00'.
    assert "Total unpriced" in session_header(node, ["Child"], "usd", 120, now).plain
    from t3_telemetry.models import ModelStep, ThreadTelemetryNode
    priced = ThreadTelemetryNode("p", "Priced", "claude", None, "claude-sonnet-4-5", status="completed",
        steps=[ModelStep(1, input_tokens=500_000, output_tokens=50_000, started_at="2026-11-01T00:00:00+00:00")])
    usd = session_header(priced, ["Priced"], "usd", 120, now).plain
    assert "Total $" in usd and "$0.00" not in usd


def test_activity_preview_content_and_truncated_tools():
    from t3_telemetry.activity import ActivityEntry
    from t3_telemetry.models import ModelStep
    from t3_telemetry.ui import activity_preview_lines
    empty = activity_preview_lines(None, "tokens", 36, 8)
    assert len(empty) == 8 and all(line.cell_len == 36 for line in empty)
    assert "Nothing selected" in empty[1].plain
    entry = ActivityEntry("id", "Action", "model", "completed", 0, 1, "inference step")
    assert any("No token usage" in line.plain for line in activity_preview_lines(entry, "tokens", 36, 12))
    step = ModelStep(1, input_tokens=100, output_tokens=40, thinking_tokens=12,
                     tool_calls=[f"tool{i}" for i in range(12)])
    entry = ActivityEntry("id", "Action", "model", "completed", 140, 1, "inference step", detail=step)
    preview = activity_preview_lines(entry, "tokens", 36, 15)
    assert len(preview) == 15 and all(line.cell_len == 36 for line in preview)
    assert not any("thinking" in line.plain for line in preview)
    assert any("Total" in line.plain and "140" in line.plain for line in preview)
    assert sum(line.plain.count("■") for line in preview) == 2  # the shared legend, one key per kind
    assert sum(1 for line in preview if "█" in line.plain) == 1
    assert "+7 more" in preview[-2].plain


def test_subagent_inspector_uses_descendant_rollup():
    from t3_telemetry.ui import subagent_inspector_lines
    inspector = subagent_inspector_lines(_session_node(), "tokens", 36, 14)
    assert len(inspector) == 14 and all(line.cell_len == 36 for line in inspector)
    assert "Child" in inspector[1].plain and "steps 2" in inspector[3].plain
    assert any("Total" in line.plain and "3.3k" in line.plain for line in inspector)
    assert not any("thinking tokens" in line.plain for line in inspector)
    usd = subagent_inspector_lines(_session_node(), "usd", 36, 14)
    assert any("Total cost unpriced" in line.plain for line in usd)


def test_sparkline_distinguishes_gap_zero_unpriced_and_partial():
    from t3_telemetry.ui import CHART_YELLOW
    sp = sparkline([None, 0.0, 0.0, 5.0, 10.0], 5, states=["known", "known", "all_unpriced", "partial", "known"])
    assert sp.plain[0] == " "
    assert sp.plain[1] == "▁"
    assert sp.plain[2] == "?"
    assert sp.plain[3] in SPARK_BLOCKS
    assert sp.plain[4] == "█"
    assert any(s.start == 3 and s.style == CHART_YELLOW for s in sp.spans)


def test_pace_runout_seconds():
    from t3_telemetry.limits import WINDOW
    from t3_telemetry.ui import pace_runout_seconds

    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
    # 25% elapsed (1.25h elapsed, 3.75h remaining): 50% used -> ~1.25h (4500s) until 100%
    resets_25 = now + timedelta(hours=3, minutes=45)
    eta = pace_runout_seconds(0.50, resets_25, now, WINDOW)
    assert eta == pytest.approx(4500.0)

    # Under pace (20% used at 25% elapsed) -> None
    assert pace_runout_seconds(0.20, resets_25, now, WINDOW) is None
    # On pace (25% used at 25% elapsed) -> None
    assert pace_runout_seconds(0.25, resets_25, now, WINDOW) is None
    # Exhausted (100% used) -> None
    assert pace_runout_seconds(1.0, resets_25, now, WINDOW) is None
    # Zero used -> None
    assert pace_runout_seconds(0.0, resets_25, now, WINDOW) is None
    # Very early (1% elapsed = 3m into 5h window) -> None
    resets_early = now + timedelta(hours=4, minutes=57)
    assert pace_runout_seconds(0.20, resets_early, now, WINDOW) is None
    # Expired window -> None
    assert pace_runout_seconds(0.50, now - timedelta(minutes=1), now, WINDOW) is None


def test_limit_bar_pace_marker_and_backward_compat():
    from t3_telemetry.ui import limit_bar

    # Backward compatible without elapsed
    plain_bar = limit_bar(0.5, 10)
    assert plain_bar.cell_len == 10
    assert plain_bar.plain == "█████░░░░░"
    assert "│" not in plain_bar.plain

    # elapsed=0.0, 0.5, 1.0 behind pace -> bold bright_white marker
    for elapsed, expected_idx in ((0.0, 0), (0.5, 4), (1.0, 9)):
        bar = limit_bar(0.2, 10, elapsed=elapsed)
        assert bar.cell_len == 10
        assert bar.plain[expected_idx] == "│"
        if elapsed >= 0.5:
            assert any(s.start == expected_idx and s.style == "bold bright_white" for s in bar.spans)

    # Over pace: 80% used at 30% elapsed -> marker inside filled region is bold bright_red
    over = limit_bar(0.8, 10, elapsed=0.3)
    assert over.cell_len == 10
    marker_pos = round(0.3 * 9)  # 3
    assert over.plain[marker_pos] == "│"
    assert any(s.start == marker_pos and s.style == "bold bright_red" for s in over.spans)


def test_limit_lines_embedded_marker_and_runout_forecast():
    from t3_telemetry.limits import LimitRow
    from t3_telemetry.ui import limit_lines

    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
    # 50% used at 25% of 5h window -> over pace, run-out in 1h 15m
    row = LimitRow(
        "claudeAgent", "claude", "Claude",
        used=0.50, resets_at=now + timedelta(hours=3, minutes=45), observed_at=now,
        weekly_used=0.20, weekly_resets_at=now + timedelta(days=4),
    )
    wide = limit_lines([row], now, 110)[0]
    assert wide.cell_len <= 110
    assert "│" in wide.plain
    assert "out in 1h 15m" in wide.plain
    assert any(s.style == "yellow" and "out in" in wide.plain[s.start:s.end] for s in wide.spans)

    # Narrower width drops forecast cleanly without clipping
    narrow = limit_lines([row], now, 60)[0]
    assert narrow.cell_len <= 60
    assert "out in" not in narrow.plain
    assert "│" in narrow.plain

    # High usage (>85%) styles forecast red
    hot_row = LimitRow(
        "codex", "codex", "Codex",
        used=0.90, resets_at=now + timedelta(hours=3, minutes=45), observed_at=now,
    )
    hot_line = limit_lines([hot_row], now, 110)[0]
    assert "out in" in hot_line.plain
    assert any(s.style == "red" and "out in" in hot_line.plain[s.start:s.end] for s in hot_line.spans)
