from dataclasses import replace
from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from t3_telemetry.prices import RateCatalog, rate_for, step_cost, use_catalog
from t3_telemetry.quota_fit import Estimate, ModelFit, fit_pool, headroom, nnls, rows_for_fit
from t3_telemetry.quota_intervals import Interval

NOW = datetime(2026, 11, 18, tzinfo=timezone.utc)
HYDROGEN = "gemini-4-hydrogen"
FLASH = "gemini-3.8-flash"
UNPRICED = "gemini-test-unpriced"
ARGON = "gemini-4-argon"


def synthetic_fit(*, flash=0.002, leak=0.0, unpriced=False, cross=False):
    rng = Random(241)
    models = [HYDROGEN, FLASH]
    if unpriced:
        models.append(UNPRICED)
    if cross:
        models.append(ARGON)
    intervals = []
    for i in range(64):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=rng.randint(10, 25))
        model = models[i % len(models)]
        output = rng.randrange(8_000, 300_000)
        delta = leak * (end - start).total_seconds() / 3600
        tokens = {(model, "output"): output}
        costs = {}
        if model == UNPRICED:
            delta += 0.002 * 3 * rate_for(HYDROGEN, NOW).output * output / 1e6
        else:
            input_tokens = rng.randrange(2_000, 150_000)
            cache = rng.randrange(10_000, 2_000_000)
            tokens.update({(model, "input"): input_tokens, (model, "cache_read"): cache})
            costs[model] = step_cost(model, NOW, input_tokens, cache, 0, output).total
            delta += costs[model] * {HYDROGEN: 0.002, FLASH: flash, ARGON: 0.0}[model]
        intervals.append(Interval("agy", "gemini", "5h", start, end, delta, tokens, costs,
                                  frozenset({UNPRICED} if model == UNPRICED else ()), True))
    return fit_pool(intervals, instance_id="agy", pool="gemini", win="5h", lag_seconds=15,
                    extra_models=(ARGON,) if cross else (), now=NOW)


def test_nnls_clips_negative_coefficients_and_ignores_empty_columns():
    assert nnls([[1, 0.5, 0], [0.5, 1, 0], [0, 0, 0]], [-1, 2, 0]) == [0, 2, 0]


def test_pool_is_proportional_when_models_use_same_quota_per_dollar():
    fit = synthetic_fit()
    assert fit.proportional is True
    assert fit.rows == 64
    assert fit.lag_seconds == 15
    assert fit.r2 == pytest.approx(1)
    for model in fit.models:
        assert model.per_dollar.value == pytest.approx(0.002, rel=0.02)
        assert model.per_dollar.low == pytest.approx(0.002, rel=0.02)
        assert model.per_dollar.high == pytest.approx(0.002, rel=0.02)
        assert model.confidence == "high"


def test_pool_detects_nonproportional_quota():
    fit = synthetic_fit(flash=0.004)
    assert fit.proportional is False
    models = {model.model: model for model in fit.models}
    assert models[FLASH].relative > models[HYDROGEN].relative


def test_unpriced_model_has_implied_output_price():
    fit = synthetic_fit(unpriced=True)
    model = next(m for m in fit.models if m.model == UNPRICED)
    assert model.per_dollar is None
    assert model.implied_price["output"] == pytest.approx(3 * rate_for(HYDROGEN, NOW).output, rel=0.05)


def test_fit_recovers_leak():
    fit = synthetic_fit(leak=0.001)
    assert fit.leak_per_hour.value == pytest.approx(0.001, rel=0.1)


def test_token_quota_estimates_require_a_supported_positive_rate():
    fit = synthetic_fit()
    model = replace(fit.models[0], per_mtok_mix=0.02)
    assert fit.tokens_for_quota(model, 0.01) == 500_000
    assert fit.tokens_for_quota(model, 1.0) == 50_000_000
    assert fit.tokens_for_quota(model, 0.0) == 0
    assert replace(fit, r2=-0.1).tokens_for_quota(model, 0.01) is None
    assert fit.tokens_for_quota(replace(model, per_mtok_mix=0), 0.01) is None
    uncertain = replace(model, per_dollar=Estimate(0.002, 0, 0.004))
    assert fit.tokens_for_quota(uncertain, 0.01) is None


def test_argon_cross_check_does_not_change_comparison_baseline():
    fit_no_cross = synthetic_fit(cross=False)
    fit = synthetic_fit(cross=True)
    argon, = fit.cross
    assert argon.model == ARGON
    assert argon.per_dollar.value < 1e-6
    assert fit.proportional is True
    hydrogen = next(m for m in fit.models if m.model == HYDROGEN)
    hydrogen_no_cross = next(m for m in fit_no_cross.models if m.model == HYDROGEN)
    assert hydrogen.relative == pytest.approx(1)
    assert hydrogen.relative == pytest.approx(hydrogen_no_cross.relative)


def test_rows_combine_precise_intervals_and_drop_long_gaps():
    intervals = [
        Interval("agy", "gemini", "5h", NOW, NOW + timedelta(minutes=minute), 0.01,
                 {(HYDROGEN, "input"): 100}, {HYDROGEN: 0.001}, frozenset(), True)
        for minute in (5, 10, 30, 400)
    ]
    rows = rows_for_fit(intervals)
    assert len(rows) == 2
    assert rows[0].delta == pytest.approx(0.02)
    assert rows[0].hours == pytest.approx(0.25)
    assert rows[0].tokens[HYDROGEN, "input"] == 200
    assert rows[0].cost[HYDROGEN] == pytest.approx(0.002)
    assert fit_pool(intervals, instance_id="agy", pool="gemini", win="5h", lag_seconds=0) is None


@pytest.mark.parametrize(("reset_hours", "blocks_hours"), [(5, 4), (2, None)])
def test_headroom_projects_block_and_converts_remaining_quota(reset_hours, blocks_hours):
    reset = NOW + timedelta(hours=reset_hours)
    readings = [
        {"instance_id": "agy", "pool": "gemini", "win": "5h", "source": "agy_poll",
         "used": used, "resets_at": resets.isoformat(), "observed_at": ts.isoformat()}
        for used, resets, ts in [(0.9, NOW, NOW - timedelta(minutes=50)),
                                 (0.5, reset, NOW - timedelta(hours=1)), (0.6, reset, NOW)]
    ]
    model = ModelFit(HYDROGEN, Estimate(0.01, 0.01, 0.01), {}, 0.01, 1.0, None, 12, 10000, "high")
    fit = replace(synthetic_fit(), models=[model])
    row, = headroom(readings, [fit], [], NOW)

    assert row.used == 0.6
    assert row.burn_per_hour == pytest.approx(0.1)
    assert row.blocks_at == (NOW + timedelta(hours=blocks_hours) if blocks_hours is not None else None)
    assert row.left == {HYDROGEN: (40.0, 40_000_000)}


def test_headroom_burn_spans_sources_with_slightly_different_reset_times():
    reset = NOW + timedelta(hours=3)
    readings = [
        {"instance_id": "claudeAgent", "pool": "all", "win": "5h", "source": source,
         "used": used, "resets_at": resets.isoformat(), "observed_at": ts.isoformat()}
        for source, used, resets, ts in [
            ("t3_log", 0.4, reset, NOW - timedelta(minutes=30)),
            ("live", 0.45, reset + timedelta(seconds=0.27), NOW),
        ]
    ]
    row, = headroom(readings, [], [], NOW)
    assert row.burn_per_hour == pytest.approx(0.1)


def test_headroom_ignores_expired_windows_and_short_or_stale_burn_samples():
    readings = []
    # Weekly burn looks back a day, so the 3p sample is stale only once it is over a day old.
    for pool, reset, minutes in [("argon", 0, (60, 0)), ("gemini", 120, (9, 0)), ("3p", 120, (26 * 60, 25 * 60))]:
        readings.extend(
            {"instance_id": "agy", "pool": pool, "win": "weekly", "source": "agy_poll",
             "used": used, "resets_at": (NOW + timedelta(minutes=reset)).isoformat(),
             "observed_at": (NOW - timedelta(minutes=minute)).isoformat()}
            for used, minute in zip((0.5, 0.6), minutes)
        )
    rows = headroom(readings, [], [], NOW)
    assert {row.pool for row in rows} == {"gemini", "3p"}
    assert all(row.burn_per_hour is None and row.blocks_at is None and row.left == {} for row in rows)


def test_headroom_ignores_oscillating_dips_in_active_window():
    reset = NOW + timedelta(hours=3)
    readings = [
        {"instance_id": "agy", "pool": "gemini", "win": "5h", "source": "agy_poll",
         "used": used, "resets_at": reset.isoformat(),
         "observed_at": (NOW - timedelta(minutes=minute)).isoformat()}
        for used, minute in [(0.228, 50), (0.222, 40), (0.228, 20), (0.222, 0)]
    ]
    row, = headroom(readings, [], [], NOW)
    assert row.used == pytest.approx(0.228)
    assert row.burn_per_hour == pytest.approx(0.0)
    assert row.blocks_at is None


def test_headroom_burn_starts_from_zero_when_the_window_opened_inside_the_lookback():
    reset = NOW + timedelta(hours=4, minutes=30)  # opened 30 minutes ago
    readings = [
        {"instance_id": "claudeAgent", "pool": "all", "win": "5h", "source": "live",
         "used": used, "resets_at": reset.isoformat(), "observed_at": (NOW - timedelta(minutes=minute)).isoformat()}
        for used, minute in [(0.04, 20), (0.05, 0)]
    ]
    row, = headroom(readings, [], [], NOW)
    assert row.burn_per_hour == pytest.approx(0.1)


def test_weekly_burn_uses_a_day_so_the_projection_holds_between_refreshes():
    reset = NOW + timedelta(days=3)
    # Steady 1%/h for a day, then a burst of 3% in the last ten minutes.
    readings = [
        {"instance_id": "claudeAgent", "pool": "all", "win": "weekly", "source": "live",
         "used": used, "resets_at": reset.isoformat(), "observed_at": ts.isoformat()}
        for used, ts in [*((0.2 + 0.01 * h, NOW - timedelta(hours=24 - h)) for h in range(24)),
                         (0.44, NOW - timedelta(minutes=10)), (0.47, NOW)]
    ]
    later = [*readings[:-1], {**readings[-1], "used": 0.47,
                              "observed_at": (NOW + timedelta(minutes=2)).isoformat()}]
    row, = headroom(readings, [], [], NOW)
    shifted, = headroom(later, [], [], NOW + timedelta(minutes=2))
    assert row.burn_per_hour == pytest.approx(0.27 / 24)
    assert abs(shifted.blocks_at - row.blocks_at) < timedelta(minutes=30)


def test_tiny_exposure_or_zero_lower_bound_stays_low_confidence():
    intervals = []
    for i in range(4):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=15)
        cost = step_cost(HYDROGEN, NOW, 50_000, 1_000_000, 0, 20_000).total
        intervals.append(Interval("agy", "gemini", "weekly", start, end, cost * 0.01,
                                  {(HYDROGEN, "input"): 50_000, (HYDROGEN, "cache_read"): 1_000_000,
                                   (HYDROGEN, "output"): 20_000},
                                  {HYDROGEN: cost}, frozenset(), True))
    for i in range(3):
        start = NOW + timedelta(minutes=30 * (4 + i))
        end = start + timedelta(minutes=15)
        cost = step_cost(FLASH, NOW, 10_000, 0, 0, 1).total
        delta = 0.004 if i == 0 else 0.0
        intervals.append(Interval("agy", "gemini", "weekly", start, end, delta,
                                  {(FLASH, "input"): 10_000, (FLASH, "output"): 1},
                                  {FLASH: cost}, frozenset(), True))
    fit = fit_pool(intervals, instance_id="agy", pool="gemini", win="weekly", lag_seconds=15, now=NOW)
    assert fit is not None
    by_model = {m.model: m for m in fit.models}
    assert by_model[HYDROGEN].confidence == "medium"
    assert by_model[FLASH].solo_rows == 3
    assert by_model[FLASH].confidence == "low"


def test_imprecise_weekly_buckets_quantized_deltas_and_prunes_outlier_models():
    intervals = []
    for i in range(6):
        start = NOW + timedelta(minutes=10 * i)
        end = start + timedelta(minutes=8)
        cost = 1.0 + 0.1 * (i % 2)
        intervals.append(Interval("codex", "all", "weekly", start, end, 0.02,
                                  {("gpt-6.1-sol", "input"): 400_000, ("gpt-6.1-sol", "output"): 20_000},
                                  {"gpt-6.1-sol": cost}, frozenset(), False))
    for i in range(6, 10):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=12)
        intervals.append(Interval("codex", "all", "weekly", start, end, 0.02,
                                  {("gpt-6.2-sol", "input"): 500_000, ("gpt-6.2-sol", "output"): 25_000},
                                  {"gpt-6.2-sol": 1.35}, frozenset(), False))
    # Outlier co-occurring model with <3 solo rows and an anomalous spike
    intervals.append(Interval("codex", "all", "weekly", NOW + timedelta(hours=6),
                              NOW + timedelta(hours=6, minutes=10), 0.02,
                              {("gpt-6.1-terra", "input"): 300_000, ("gpt-6.1-sol", "input"): 100_000},
                              {"gpt-6.1-terra": 1.5, "gpt-6.1-sol": 0.4}, frozenset(), False))
    intervals.append(Interval("codex", "all", "weekly", NOW + timedelta(hours=7),
                              NOW + timedelta(hours=7, minutes=10), 0.02,
                              {("gpt-6.2-astra", "input"): 20_000, ("gpt-6.1-sol", "input"): 200_000},
                              {"gpt-6.2-astra": 0.2, "gpt-6.1-sol": 0.8}, frozenset(), False))

    fit = fit_pool(intervals, instance_id="codex", pool="all", win="weekly", lag_seconds=0, now=NOW)
    assert fit is not None
    assert fit.r2 > 0.9
    by_model = {m.model: m for m in fit.models}
    assert "gpt-6.1-sol" in by_model and "gpt-6.2-sol" in by_model
    assert by_model["gpt-6.1-sol"].solo_rows >= 3 and by_model["gpt-6.2-sol"].solo_rows >= 3
    # Low-solo models are kept out of the primary fit (R² stays high) but still
    # surfaced as low-confidence estimates so new models are visible under M/all.
    assert by_model["gpt-6.1-terra"].confidence == "low"
    assert by_model["gpt-6.2-astra"].confidence == "low"




def test_recency_weighting_follows_a_limit_change():
    intervals = []
    for i in range(64):
        start = NOW - timedelta(days=14) + timedelta(hours=5 * i)
        end = start + timedelta(minutes=20)
        cost = step_cost(HYDROGEN, NOW, 50_000, 500_000, 0, 100_000).total
        rate = 0.001 if i < 32 else 0.003  # the limit tightened halfway through
        intervals.append(Interval("agy", "gemini", "weekly", start, end, cost * rate,
                                  {(HYDROGEN, "output"): 100_000, (HYDROGEN, "input"): 50_000,
                                   (HYDROGEN, "cache_read"): 500_000}, {HYDROGEN: cost}, frozenset(), True))
    kwargs = dict(instance_id="agy", pool="gemini", win="weekly", lag_seconds=0, now=NOW)
    flat, = fit_pool(intervals, **kwargs).models
    faded, = fit_pool(intervals, half_life_days=7, **kwargs).models
    assert flat.per_dollar.value == pytest.approx(0.002, rel=0.05)
    assert faded.per_dollar.value > flat.per_dollar.value * 1.15


def test_absent_and_free_models_contribute_tokens_without_anchoring_usd_ratios():
    catalog = RateCatalog.from_document({
        "paid-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
        },
        "free-model": {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        },
    })
    rng = Random(99)
    intervals = []
    for i in range(30):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=15)
        model = ("paid-model", "free-model", "absent-model")[i % 3]
        output = rng.randrange(50_000, 150_000)
        tokens = {(model, "output"): output}
        costs = {}
        unpriced = frozenset()
        if model == "paid-model":
            cost = output * 10.0 / 1e6
            costs[model] = cost
            delta = cost * 0.01
        elif model == "free-model":
            delta = output * 0.00001 / 1e6
        else:
            delta = output * 0.00002 / 1e6
            unpriced = frozenset({model})
        intervals.append(Interval("agy", "gemini", "5h", start, end, delta, tokens, costs, unpriced, True))

    with use_catalog(catalog):
        fit = fit_pool(intervals, instance_id="agy", pool="gemini", win="5h", lag_seconds=0, now=NOW)
    assert fit is not None
    by_model = {m.model: m for m in fit.models}
    assert by_model["paid-model"].unpriced is False
    assert by_model["paid-model"].per_dollar.value == pytest.approx(0.01, rel=0.05)
    assert fit.reference_per_dollar == pytest.approx(by_model["paid-model"].per_dollar.value)
    assert by_model["free-model"].unpriced is False
    assert by_model["free-model"].per_dollar is None
    assert by_model["free-model"].tokens > 0
    assert by_model["absent-model"].unpriced is True
    assert by_model["absent-model"].per_dollar is None
    assert by_model["absent-model"].tokens > 0


def test_mixed_evidence_model_cannot_anchor_usd_reference_or_proportionality():
    from t3_telemetry.quota_report import format_quota_cost

    catalog = RateCatalog.from_document({
        "paid-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
        },
        "mixed-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
        },
    })
    rng = Random(123)
    intervals = []
    for i in range(10):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=15)
        output = rng.randrange(50_000, 150_000)
        cost = output * 10.0 / 1e6
        intervals.append(Interval(
            "agy", "gemini", "5h", start, end, cost * 0.01,
            {("paid-model", "output"): output}, {"paid-model": cost}, frozenset(), True,
        ))
    for i in range(10, 20):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=15)
        output = rng.randrange(50_000, 150_000)
        cost = output * 10.0 / 1e6
        intervals.append(Interval(
            "agy", "gemini", "5h", start, end, cost * 0.05,
            {("mixed-model", "output"): output}, {"mixed-model": cost}, frozenset(), True,
        ))
    for i in range(20, 23):
        start = NOW + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=15)
        output = rng.randrange(50_000, 150_000)
        intervals.append(Interval(
            "agy", "gemini", "5h", start, end, output * 0.0005 / 1e6,
            {("mixed-model", "output"): output}, {}, frozenset({"mixed-model"}), True,
        ))

    with use_catalog(catalog):
        fit = fit_pool(intervals, instance_id="agy", pool="gemini", win="5h", lag_seconds=0, now=NOW)
    assert fit is not None
    by_model = {m.model: m for m in fit.models}
    assert by_model["paid-model"].unpriced is False
    assert by_model["paid-model"].per_dollar.value == pytest.approx(0.01, rel=0.05)
    assert by_model["mixed-model"].unpriced is True
    assert by_model["mixed-model"].tokens > 0
    assert by_model["mixed-model"].per_mtok_mix is not None
    assert fit.reference_per_dollar == pytest.approx(by_model["paid-model"].per_dollar.value)
    assert fit.proportional is None
    assert format_quota_cost(fit, by_model["mixed-model"], 1.0) == "unpriced"
