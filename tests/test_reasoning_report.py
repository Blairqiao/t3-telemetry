from datetime import datetime, timedelta, timezone
import io
import json
from zoneinfo import ZoneInfo

import pytest
from rich.console import Console

from t3_telemetry.prices import RateCatalog, step_cost, use_catalog
from t3_telemetry.reasoning_report import (
    ReasoningScope,
    build_period_reasoning_report,
    build_reasoning_report,
    render_reasoning_report,
)
from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso
from t3_telemetry.usage import build_store_usage_report

NOW = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
MODEL = "gpt-6.2-sol"


@pytest.fixture
def store(tmp_path):
    db = TelemetryStore(tmp_path / "store.db")
    db.upsert_sessions([
        SessionRecord("claude", "claude", "claude"),
        SessionRecord("codex", "codex", "codex"),
        SessionRecord("codex2", "codex", "codex2"),
        SessionRecord("agy", "antigravity", "agy"),
        SessionRecord("other", "other", "other"),
    ])
    try:
        yield db
    finally:
        db.close()


def step(event, level, output, *, session="codex", turn="turn:1", model=MODEL, days_ago=1, **fields):
    return StepRecord(
        session, event, utc_iso(NOW - timedelta(days=days_ago)), model,
        output_tokens=output, reasoning_level=level, turn_id=turn, **fields,
    )


def test_reasoning_report_groups_levels_and_compares_per_turn_and_per_step(store):
    store.upsert_steps([
        step("low", "low", 10, thinking_tokens=2),
        step("medium1", " MED ", 10, turn="step:1", user_turn_id="turn:1", thinking_tokens=2),
        step("medium2", "medium", 10, turn="step:2", user_turn_id="turn:1", thinking_tokens=2),
        step("medium3", "medium", 20, session="codex2", thinking_tokens=4),
        step("high1", None, 20, model=f"{MODEL}-high", thinking_tokens=4),
        step("high2", "high", 40, turn="turn:2", thinking_tokens=8),
        step("high3", "high", 20, turn="turn:2", thinking_tokens=4),
        step("xhigh", "extra_high", 80, model=f"{MODEL}-high", thinking_tokens=16),
        step("claude", "medium", 40, session="claude", model="claude-sonnet-5.5"),
        step("astra", "high", 100, model="gpt-6.2-astra"),
    ])

    report = build_reasoning_report(store, NOW)
    assert (report.total_steps, report.labeled_steps, report.unlabeled_steps) == (10, 10, 0)
    assert [model.model for model in report.per_turn] == ["claude-sonnet-5-5", MODEL, "gpt-6.2-astra"]
    _, turns, _ = report.per_turn
    _, steps, _ = report.per_step
    assert (turns.provider, turns.family, turns.baseline_level, turns.has_baseline) == (
        "codex", "Codex", "medium", True,
    )
    low, medium, high, xhigh = turns.levels
    assert [level.level for level in turns.levels] == ["low", "medium", "high", "xhigh"]
    assert (medium.samples, medium.total_steps, medium.avg_steps_per_sample) == (2, 3, 1.5)
    assert (medium.mean_thinking, medium.median_thinking, medium.sum_thinking) == (4, 4, 8)
    assert (medium.mean_output, medium.median_output, medium.sum_output) == (20, 20, 40)
    assert (medium.mean_total, medium.median_total, medium.sum_total) == (20, 20, 40)
    assert medium.mean_cost == pytest.approx(0.0002)
    assert medium.median_cost == pytest.approx(0.0002)
    assert medium.sum_cost == pytest.approx(0.0004)
    for level, ratio in [(low, 0.5), (medium, 1), (high, 2), (xhigh, 4)]:
        assert level.thinking_ratio == level.output_ratio == level.total_ratio == ratio
        assert level.median_output_ratio == level.median_total_ratio == ratio
        assert level.cost_ratio == pytest.approx(ratio)
    assert (steps.levels[1].samples, steps.levels[1].avg_steps_per_sample) == (3, 1)
    assert steps.levels[0].output_ratio == pytest.approx(0.75)
    assert steps.levels[3].output_ratio == pytest.approx(6)

    custom = build_reasoning_report(store, NOW, baseline=" LOW ", provider="codex")
    assert custom.baseline_level == "low"
    assert custom.per_turn[0].levels[1].output_ratio == 2


def test_reasoning_report_preserves_medians_and_counts_cache_in_total(store):
    store.upsert_steps([
        step("base1", "medium", 10, turn="1"),
        step("base2", "medium", 20, turn="2"),
        step("base3", "medium", 300, turn="3"),
        step("high", "high", 40, turn="4", thinking_tokens=12, input_tokens=100,
             cache_read_tokens=200, cache_creation_tokens=300),
    ])

    model, = build_reasoning_report(store, NOW).per_turn
    medium, high = model.levels
    assert (medium.mean_output, medium.median_output) == (110, 20)
    assert high.output_ratio == pytest.approx(40 / 110)
    assert high.median_output_ratio == 2
    assert high.median_total_ratio == 32
    assert high.thinking_ratio is None
    assert high.sum_total == 640
    assert high.mean_cost == pytest.approx((2 * 100 + 0.1 * 200 + 2.5 * 300 + 10 * 40) / 1e6)


def test_reasoning_report_missing_baselines_and_unlabeled_steps_serialize(store):
    store.upsert_steps([
        step("high", "high", 100),
        step("unknown-medium", "medium", 10, model=" new-model ", session="other"),
        step("unknown-high", "high", 20, model="new-model", session="other"),
        step("no-evidence", None, 50),
        step("no-model", "medium", 50, model=None),
        step("blank-model", "medium", 50, model=" "),
        step("placeholder", "medium", 50, model=" <unknown>"),
    ])

    report = build_reasoning_report(store, NOW)
    assert (report.total_steps, report.labeled_steps, report.unlabeled_steps) == (7, 3, 4)
    codex, other = report.per_step
    assert not codex.has_baseline
    assert codex.levels[0].total_ratio is None
    assert (other.provider, other.family, other.model, other.has_baseline) == ("other", "Other", "new-model", True)
    assert other.levels[1].output_ratio == 2
    assert other.levels[1].cost_ratio is None
    assert other.levels[1].mean_cost == 0

    payload = report.to_dict()
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert payload["generated_at"] == utc_iso(NOW)
    assert payload["per_step"][0]["levels"][0]["total_ratio"] is None


def test_reasoning_report_requires_antigravity_user_turn_and_filters_rows(store):
    def agy(event, user_turn_id, days_ago=1):
        return step(event, None, 10, session="agy", turn=f"step:{event}",
                    model="gemini-4-hydrogen-medium", days_ago=days_ago, user_turn_id=user_turn_id)

    store.upsert_steps([
        agy("1", "turn:1"),
        agy("2", "turn:1"),
        agy("3", None),
        agy("4", " ", days_ago=14),
        agy("5", "turn:2", days_ago=15),
        agy("6", "turn:3", days_ago=0),
        step("other-provider", "high", 100),
    ])

    report = build_reasoning_report(store, NOW, days=14, provider="antigravity")
    assert (report.days, report.provider_filter) == (14, "antigravity")
    assert (report.total_steps, report.labeled_steps, report.ungrouped_turn_steps) == (4, 4, 2)
    turns, = report.per_turn
    steps, = report.per_step
    assert turns.model == steps.model == "gemini-4-hydrogen"
    per_turn, = turns.levels
    per_step, = steps.levels
    assert (per_turn.samples, per_turn.total_steps, per_turn.mean_output) == (1, 2, 20)
    assert (per_step.samples, per_step.total_steps, per_step.mean_output) == (4, 4, 10)
    assert per_turn.output_ratio == per_step.output_ratio == 1


def test_period_reasoning_report_matches_historical_model_row_and_clips_crossing_turn(store):
    now = NOW.astimezone(ZoneInfo("America/Chicago"))
    start = datetime(2026, 11, 1, tzinfo=now.tzinfo)
    end = start + timedelta(days=1)
    last_hour = end - timedelta(minutes=30)
    model = "gpt-6.1-sol"

    def at(event, when, level, output, *, session="codex", step_model=model, turn="turn:1"):
        return StepRecord(session, event, utc_iso(when), step_model,
                          output_tokens=output, reasoning_level=level, turn_id=turn)

    store.upsert_sessions([SessionRecord("alias", "codex-custom", "alias", model="sol-high")])
    store.upsert_steps([
        at("before", start - timedelta(microseconds=1), "high", 100),
        at("start", start, None, 10, step_model="sol-high"),
        at("late", last_hour, "high", 20),
        at("end", end, "high", 200),
        at("today", now, "medium", 100),
        at("other-provider", start, "medium", 100, session="claude"),
        at("other-model", start, "medium", 100, step_model="gpt-6.2-astra"),
        at("unlabeled", start, None, 5),
        at("ungrouped", start, None, 40, session="alias", step_model=None, turn=None),
    ])
    period = build_store_usage_report(store, now).period("today", offset=-18)
    assert len(period.window.bucket_starts) == 25
    scope = ReasoningScope(period.window.start, period.window.end, "codex", model)
    report = build_period_reasoning_report(store, now, scope, baseline=" MED ")

    assert (report.generated_at, report.days, report.provider_filter, report.baseline_level) == (
        now, None, "codex", "medium",
    )
    usage = period.stats.provider_models["Codex"][model]
    assert report.total_steps == usage.steps == 4
    assert (report.labeled_steps, report.unlabeled_steps, report.ungrouped_turn_steps) == (3, 1, 1)
    for models, sample_count, step_count, output in [(report.per_turn, 1, 2, 30), (report.per_step, 3, 3, 70)]:
        comparison, = models
        assert (comparison.provider, comparison.model) == ("codex", model)
        assert not comparison.has_baseline
        high, = comparison.levels
        assert (high.level, high.samples, high.total_steps, high.sum_output) == ("high", sample_count, step_count, output)
        assert high.output_ratio is None
        assert high.cost_ratio is None
    assert report.per_step[0].levels[0].sum_output + 5 == usage.tokens.output_tokens

    rolling = build_reasoning_report(store, now, days=30, provider="codex")
    codex, = [comparison for comparison in rolling.per_step if comparison.model == model]
    high, = codex.levels
    assert (rolling.total_steps, rolling.unlabeled_steps, high.sum_output) == (6, 1, 330)


def render(report, width, unit, *, measure="tokens"):
    out = io.StringIO()
    console = Console(file=out, width=width)
    for item in render_reasoning_report(report, width, unit=unit, measure=measure):
        console.print(item)
    return out.getvalue()


@pytest.mark.parametrize("unit", ["turn", "step", "both"])
@pytest.mark.parametrize("width", [80, 100, 140, 180])
def test_reasoning_report_renders_selected_units_and_adapts_columns(store, width, unit):
    store.upsert_steps([
        step("base", "medium", 50, thinking_tokens=10),
        step("high", "high", 100, thinking_tokens=20),
        step("ungrouped", "high", 100, turn=None),
        step("unlabeled", None, 10),
        step("other-model", "high", 40, model="gpt-6.2-astra"),
    ])
    output = render(build_reasoning_report(store, NOW, days=14, provider="codex"), width, unit)
    assert max(map(len, output.splitlines())) <= width
    assert "baseline: medium = 1.00×" in output
    assert "last 14 days · Codex" in output
    assert ("Per turn" in output) == (unit in ("turn", "both"))
    assert ("Per step" in output) == (unit in ("step", "both"))
    assert ("Steps/t" in output) == (width >= 92 and unit in ("turn", "both"))
    assert ("Med. Out" in output) == (width >= 115)
    assert "2.00×" in output
    if width >= 180:
        assert "+100%" in output
    elif width < 100:
        assert "+100%" not in output
    assert "(base)" in output and "(—)" in output
    assert output.count(MODEL) == (2 if unit == "both" else 1)
    assert "* fewer than 5 samples (noisy)" in output
    assert "Unlabeled steps excluded: 1" in output
    assert ("Steps without a turn ID excluded from per-turn totals: 1" in output) == (unit != "step")


@pytest.mark.parametrize("width", [100, 140])
def test_reasoning_report_keeps_each_row_on_one_line(store, width):
    store.upsert_steps([
        step("base", "medium", 1_200, thinking_tokens=84, input_tokens=70_000),
        step("high", "high", 46_100, thinking_tokens=19_000, input_tokens=3_400_000),
        step("low", "low", 13_100, thinking_tokens=3_000, input_tokens=880_000),
    ])
    output = render(build_reasoning_report(store, NOW), width, "turn")
    assert "Think" not in output and "Est. $" not in output
    rows = [line for line in output.splitlines()[1:] if "×" in line or "(base)" in line]
    assert len(rows) == 3
    assert all(line.count("×") in (0, 2 if width < 115 else 3) for line in rows)
    assert "Steps/t" in output


def test_reasoning_report_empty_and_ungrouped_messages(store):
    assert "No labeled steps were found." in render(build_reasoning_report(store, NOW), 100, "turn")
    store.upsert_steps([step("unlabeled", None, 10)])
    output = render(build_reasoning_report(store, NOW), 100, "turn")
    assert "No labeled steps were found." in output and "t3-top --sync" in output
    store.upsert_steps([step("ungrouped", "high", 10, turn=None)])
    output = render(build_reasoning_report(store, NOW), 100, "both")
    assert "No labeled steps with a turn ID were found." in output
    assert MODEL in output


def test_reasoning_report_prices_fast_1h_free_absent_and_mixed_samples(store):
    catalog = RateCatalog.from_document({
        "hand-paid": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
            "cache_creation_input_token_cost_above_1hr": 5e-6,
            "provider_specific_entry": {"fast": 2.0},
        },
        "hand-free": {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        },
    })
    store.upsert_steps([
        # Fast request with 1h cache writes:
        # input=1000*$4/M + cr=2000*$0.4/M + cw5m=1000*$5/M + cw1h=1000*$10/M + out=500*$20/M
        step("paid-med", "medium", 500, model="hand-paid", turn="t1",
             input_tokens=1000, cache_read_tokens=2000, cache_creation_tokens=2000,
             speed="fast", cache_write_1h=1000),
        step("paid-high-1", "high", 1000, model="hand-paid", turn="t2"),
        step("paid-high-2", "high", 2000, model="hand-paid", turn="t3"),
        step("paid-high-3", "high", 5000, model="hand-paid", turn="t4"),
        # Free model
        step("free-med", "medium", 100, model="hand-free", turn="tf1"),
        step("free-high", "high", 300, model="hand-free", turn="tf2"),
        # Absent model
        step("abs-med", "medium", 100, model="hand-absent", turn="ta1"),
        step("abs-high", "high", 200, model="hand-absent", turn="ta2"),
    ])

    with use_catalog(catalog):
        report = build_reasoning_report(store, NOW, provider="codex")
        expected_paid_med = step_cost(
            "hand-paid", NOW, 1000, 2000, 2000, 500, speed="fast", cache_write_1h=1000,
        )

    by_model = {m.model: m for m in report.per_turn}
    paid = by_model["hand-paid"]
    paid_med, paid_high = paid.levels
    expected_med_usd = (1000 * 4.0 + 2000 * 0.4 + 1000 * 5.0 + 1000 * 10.0 + 500 * 20.0) / 1e6
    expected_med_out_usd = 500 * 20.0 / 1e6
    assert paid_med.mean_cost == pytest.approx(expected_paid_med.total)
    assert paid_med.mean_cost == pytest.approx(expected_med_usd)
    assert paid_med.mean_output_cost == pytest.approx(expected_paid_med.output)
    assert paid_med.mean_output_cost == pytest.approx(expected_med_out_usd)
    assert paid_med.median_output_cost == pytest.approx(expected_med_out_usd)
    assert paid_med.priced_samples == 1 and paid_med.unpriced_samples == 0
    assert paid_high.median_output_cost == pytest.approx(2000 * 10.0 / 1e6)
    assert paid_high.mean_output_cost == pytest.approx(((1000 + 2000 + 5000) / 3) * 10.0 / 1e6)
    assert paid_high.cost_ratio == pytest.approx(paid_high.mean_cost / expected_med_usd)

    free = by_model["hand-free"]
    free_med, free_high = free.levels
    assert free_med.unpriced_samples == 0 and free_high.unpriced_samples == 0
    assert free_med.mean_cost == 0.0 and free_high.mean_cost == 0.0
    assert free_high.cost_ratio is None
    assert free_high.output_ratio == pytest.approx(3.0)

    absent = by_model["hand-absent"]
    abs_med, abs_high = absent.levels
    assert abs_med.priced_samples == 0 and abs_med.unpriced_samples == 1
    assert abs_med.unpriced_tokens == 100
    assert abs_high.cost_ratio is None
    assert abs_high.output_ratio == pytest.approx(2.0)

    rendered = render(report, 140, "turn")
    assert "Think" not in rendered and "Est. $" not in rendered
    rendered_usd = render(report, 140, "turn", measure="usd")
    assert "unpriced" in rendered_usd


def test_reasoning_report_mixed_pricing_excludes_cost_ratio_and_marks_partial(store):
    catalog = RateCatalog.from_document({
        "hand-paid-20260101": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
        },
    })
    store.upsert_steps([
        step("base", "medium", 100, model="hand-paid-20260101", turn="t1"),
        step("mixed-paid", "high", 200, model="hand-paid-20260101", turn="t2"),
        step("mixed-unpriced", "high", 400, model="hand-paid", turn="t3"),
    ])

    with use_catalog(catalog):
        report = build_reasoning_report(store, NOW, provider="codex")
        usage_report = build_store_usage_report(store, NOW)

    comp, = report.per_turn
    assert comp.model == "hand-paid"
    med, high = comp.levels
    assert med.mean_cost == pytest.approx(100 * 10.0 / 1e6)
    assert high.samples == 2
    assert high.priced_samples == 1
    assert high.unpriced_samples == 1
    assert high.unpriced_tokens == 400
    assert high.mean_output == 300.0
    assert high.output_ratio == pytest.approx(3.0)
    assert high.mean_cost == pytest.approx(200 * 10.0 / 1e6)
    assert high.sum_cost == pytest.approx(200 * 10.0 / 1e6)
    assert high.cost_ratio is None

    assert med.sum_cost + high.sum_cost == pytest.approx(usage_report.lifetime_stats.cost.total)
    assert med.unpriced_tokens + high.unpriced_tokens == usage_report.lifetime_stats.cost.unpriced_tokens

    rendered = render(report, 140, "turn")
    assert "Think" not in rendered and "Est. $" not in rendered
    rendered_usd = render(report, 140, "turn", measure="usd")
    assert "$0.002+" in rendered_usd
