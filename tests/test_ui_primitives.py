from datetime import datetime, timedelta, timezone
import pytest
from rich.text import Text

from t3_telemetry.ui import (
    BOX_DIM_STYLE,
    BOX_FOCUSED_STYLE,
    CHART_BLUE,
    CHART_NEUTRAL,
    MODEL_DOT,
    PROVIDER_STYLES,
    SPARK_BLOCKS,
    UNIT_MILLIONS_STYLE,
    boxed,
    format_ago,
    hstack,
    magnitude_text,
    model_pill,
    short_model,
    sparkline,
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

    # 2. Padding 3 -> 10
    res_padded = sparkline([1, 2, 3], 10)
    assert res_padded.cell_len == 10
    assert res_padded.plain.startswith(" " * 7)
    assert res_padded.plain.endswith("█")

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

