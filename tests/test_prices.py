from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
import json
import math

import pytest

from t3_telemetry.prices import (
    CostBreakdown,
    RATES_FILENAME,
    Rate,
    RateCatalog,
    antigravity_rate_model,
    clear_rate_cache,
    load_rate_catalog,
    model_key,
    rate_for,
    set_active_catalog,
    step_cost,
    use_catalog,
)


@pytest.mark.parametrize(("model", "expected"), [
    ("gemini-3.8-flash-high", "gemini-3.8-flash"),
    ("claude-opus-5-5", "claude-opus-5-5"),
    ("claude-opus-5-20260101", "claude-opus-5"),
    ("claude-fable-5-2", "claude-fable-5-2"),
    ("claude-fable-5-2-20261101", "claude-fable-5-2"),
    ("claude-fable-5-1", "claude-fable-5-1"),
    ("<synthetic>", None), ("synthetic", None), (None, None), ("", None),
    ("codex-auto-review", "codex-auto-review"),
    ("gpt-6.1-astra", "gpt-6.1-astra"),
    ("gpt-6-sol", "gpt-6-sol"),
    ("gemini-9-unknown-high", "gemini-9-unknown"),
    ("GPT-6.2-SOL-high", "gpt-6.2-sol"), ("gpt-6.2-astra-high", "gpt-6.2-astra"),
    ("gpt-6.2-sol", "gpt-6.2-sol"), ("gpt-6.2-astra", "gpt-6.2-astra"),
    ("GPT-6.1-SOL-high", "gpt-6.1-sol"), ("gpt-6-astra-high", "gpt-6-astra"),
    ("claude-sonnet", "claude-sonnet-5-5"),
    ("claude sonnet", "claude-sonnet-5-5"),
    ("sonnet", "claude-sonnet-5-5"),
    ("sonnet-4-6", "claude-sonnet-4-6"),
    ("opus", "claude-opus-5-5"),
    ("haiku", "claude-haiku-5-5"),
    ("fable", "claude-fable-5-2"),
    ("argon", "gemini-4-argon"),
    ("flash", "gemini-3.8-flash"),
    ("carbon", "gemini-4-carbon"),
    ("hydrogen", "gemini-4-hydrogen"),
    ("gemini-carbon", "gemini-4-carbon"),
    ("gemini-hydrogen", "gemini-4-hydrogen"),
    ("gemini-4-carbon-high", "gemini-4-carbon"),
    ("gemini-4-hydrogen-medium", "gemini-4-hydrogen"),
    ("neon", "gemini-4-neon"), ("gemini-neon", "gemini-4-neon"),
    ("gemini-4-neon-high", "gemini-4-neon"), ("Gemini 4 Neon", "gemini-4-neon"),
    ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
    ("gemini-3.6-flash", "gemini-3.6-flash"),
    ("gemini-3.1-pro-preview", "gemini-3.1-pro-preview"),
    ("sol", "gpt-6.1-sol"),
    ("terra", "gpt-6.1-terra"),
    ("astra", "gpt-6.3-astra"),
    ("luna", "gpt-6-luna"),
    ("gemini-argon", "gemini-4-argon"),
    ("gemini argon", "gemini-4-argon"),
    ("gemini-argon-medium", "gemini-4-argon"),
    ("gemini-4-argon-medium", "gemini-4-argon"),
    ("gemini-4-argon-trial", "gemini-4-argon"),
    ("claude-sonnet-5-5-high", "claude-sonnet-5-5"),
    ("claude-sonnet-5-5[1m]", "claude-sonnet-5-5"),
    ("claude-sonnet-5.5", "claude-sonnet-5-5"),
    ("Claude Sonnet 5.5 (High)", "claude-sonnet-5-5"),
    ("Gemini 4 Argon (Medium)", "gemini-4-argon"),
])
def test_model_key(model, expected):
    assert model_key(model) == expected


def test_model_key_independent_of_rate_availability():
    with use_catalog(RateCatalog.empty()):
        assert model_key("gemini-9-future-high") == "gemini-9-future"
        assert model_key("claude-sonnet-5.5") == "claude-sonnet-5-5"
        assert model_key("Claude Sonnet 5.5 (High)") == "claude-sonnet-5-5"
        assert rate_for("gemini-9-future-high", None) is None
        assert rate_for("claude-sonnet-5.5", None) is None


def test_two_dollar_fixture_and_immutability():
    catalog = RateCatalog.from_payload({
        "fetchedAtMs": 1_795_568_601_123,
        "document": {
            "test-model": {
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 10e-6,
            },
        },
    })
    assert catalog.fetched_at_ms == 1_795_568_601_123
    rate = catalog.rate_for("test-model")
    assert rate == Rate(2.0, 10.0, 2.0, 2.0)  # missing cache rates fall back to input
    cost = catalog.step_cost("test-model", 1_000_000, 0, 0, 0)
    assert cost.input == pytest.approx(2.0)
    assert cost.total == pytest.approx(2.0)
    assert cost.unpriced_tokens == 0

    with pytest.raises(FrozenInstanceError):
        catalog.fetched_at_ms = 0  # type: ignore[misc]
    with pytest.raises(TypeError):
        catalog._table["other"] = None  # type: ignore[index]


def test_catalog_selection_replaces_effective_dates(tmp_path, monkeypatch):
    dir_a = tmp_path / "t3-a"
    dir_b = tmp_path / "t3-b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / RATES_FILENAME).write_text(
        json.dumps({
            "fetchedAtMs": 1000,
            "document": {
                "gemini-4-argon": {
                    "input_cost_per_token": 2e-6,
                    "output_cost_per_token": 10e-6,
                    "cache_read_input_token_cost": 0.1e-6,
                    "cache_creation_input_token_cost": 2.5e-6,
                },
            },
        }),
        encoding="utf-8",
    )
    (dir_b / RATES_FILENAME).write_text(
        json.dumps({
            "fetchedAtMs": 2000,
            "document": {
                "gemini-4-argon": {
                    "input_cost_per_token": 4e-6,
                    "output_cost_per_token": 20e-6,
                    "cache_read_input_token_cost": 0.2e-6,
                    "cache_creation_input_token_cost": 5e-6,
                },
            },
        }),
        encoding="utf-8",
    )

    set_active_catalog(None)
    clear_rate_cache()
    monkeypatch.setenv("T3_TELEMETRY_T3_DIR", str(dir_a))
    # Date no longer changes prices; catalog content governs the selected rate.
    assert rate_for("gemini-4-argon", datetime(2026, 11, 30, 12, tzinfo=timezone.utc)).input == pytest.approx(2.0)
    assert rate_for("gemini-4-argon", datetime(2026, 12, 1, 12, tzinfo=timezone.utc)).input == pytest.approx(2.0)

    monkeypatch.setenv("T3_TELEMETRY_T3_DIR", str(dir_b))
    assert rate_for("gemini-4-argon", datetime(2026, 11, 30, 12, tzinfo=timezone.utc)).input == pytest.approx(4.0)
    assert rate_for("gemini-4-argon", None).input == pytest.approx(4.0)
    assert load_rate_catalog(dir_b).fetched_at_ms == 2000


def _rate_tuple(rate: Rate | None) -> tuple[float, float, float, float]:
    assert rate is not None
    return (rate.input, rate.output, rate.cache_read, rate.cache_write)


def test_context_tier_threshold_and_ratio_fallback():
    catalog = RateCatalog.from_document({
        "tiered-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
            "cache_creation_input_token_cost_above_1hr": 5e-6,
            # Above 100k: omit output & cache rates -> output falls back to base, cache scales by base ratio
            "input_cost_per_token_above_100k_tokens": 4e-6,
            # Above 200k: explicit rates
            "input_cost_per_token_above_200k_tokens": 8e-6,
            "output_cost_per_token_above_200k_tokens": 30e-6,
            "cache_read_input_token_cost_above_200k_tokens": 0.5e-6,
            "cache_creation_input_token_cost_above_200k_tokens": 9e-6,
        },
    })
    # Exactly at 100k stays in base tier
    assert _rate_tuple(catalog.rate_for("tiered-model", 100_000)) == pytest.approx((2.0, 10.0, 0.2, 2.5))
    # 100k + 1 strictly exceeds 100k -> scaled cache rates (2x input => 2x cache_read/write/1h), base output
    assert _rate_tuple(catalog.rate_for("tiered-model", 100_001)) == pytest.approx((4.0, 10.0, 0.4, 5.0))
    # Total prompt = 50k + 100k = 150k -> stays in 100k tier; 100k 1h writes at 5 * (4 / 2) = $10/M => $1.00
    cost_100 = catalog.step_cost("tiered-model", 50_000, 0, 100_000, 0, cache_write_1h=100_000)
    assert cost_100.cache_write == pytest.approx(1.0)

    # Exactly at 200k stays in 100k tier; 200k + 1 selects greatest strictly exceeded tier (200k)
    assert _rate_tuple(catalog.rate_for("tiered-model", 200_000)) == pytest.approx((4.0, 10.0, 0.4, 5.0))
    assert _rate_tuple(catalog.rate_for("tiered-model", 200_001)) == pytest.approx((8.0, 30.0, 0.5, 9.0))


def test_speed_priority_multiplier_ultrafast_and_fallback():
    catalog = RateCatalog.from_document({
        "priority-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
            "input_cost_per_token_priority": 3e-6,
            "output_cost_per_token_priority": 15e-6,
            "input_cost_per_token_ultrafast": 6e-6,
            "output_cost_per_token_ultrafast": 30e-6,
            "input_cost_per_token_above_200k_tokens": 4e-6,
            "output_cost_per_token_above_200k_tokens": 20e-6,
            "input_cost_per_token_above_200k_tokens_priority": 7e-6,
            "output_cost_per_token_above_200k_tokens_priority": 35e-6,
        },
        "multiplier-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
            "provider_specific_entry": {"fast": 1.5},
            "input_cost_per_token_priority": 99e-6,  # ignored when valid fast multiplier present
            "output_cost_per_token_priority": 99e-6,
            "input_cost_per_token_above_200k_tokens": 4e-6,
            "output_cost_per_token_above_200k_tokens": 20e-6,
        },
        "bad-multiplier-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "provider_specific_entry": {"fast": 0},  # invalid -> falls back to _priority
            "input_cost_per_token_priority": 3e-6,
            "output_cost_per_token_priority": 15e-6,
        },
        "tier-no-speed-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "input_cost_per_token_above_200k_tokens": 4e-6,
            "output_cost_per_token_above_200k_tokens": 20e-6,
        },
    })

    # Tier-speed -> base-speed -> tier-standard -> base-standard
    assert _rate_tuple(catalog.rate_for("priority-model", 10_000, speed="fast")) == pytest.approx((3.0, 15.0, 0.3, 3.75))
    assert _rate_tuple(catalog.rate_for("priority-model", 250_000, speed="fast")) == pytest.approx((7.0, 35.0, 0.7, 8.75))
    # No tier ultrafast -> falls back to base ultrafast
    assert _rate_tuple(catalog.rate_for("priority-model", 10_000, speed="ultrafast")) == pytest.approx((6.0, 30.0, 0.6, 7.5))
    assert _rate_tuple(catalog.rate_for("priority-model", 250_000, speed="ultrafast")) == pytest.approx((6.0, 30.0, 0.6, 7.5))

    # Multiplier scales standard rates (including tier standard rates)
    assert _rate_tuple(catalog.rate_for("multiplier-model", 10_000, speed="fast")) == pytest.approx((3.0, 15.0, 0.3, 3.75))
    assert _rate_tuple(catalog.rate_for("multiplier-model", 250_000, speed="fast")) == pytest.approx((6.0, 30.0, 0.6, 7.5))

    # Invalid multiplier (<= 0) falls back to _priority
    assert _rate_tuple(catalog.rate_for("bad-multiplier-model", 10_000, speed="fast")) == pytest.approx((3.0, 15.0, 3.0, 3.0))

    # No tier-speed and no base-speed -> falls back to tier-standard, then base-standard
    assert _rate_tuple(catalog.rate_for("tier-no-speed-model", 250_000, speed="fast")) == pytest.approx((4.0, 20.0, 4.0, 4.0))
    assert _rate_tuple(catalog.rate_for("tier-no-speed-model", 10_000, speed="fast")) == pytest.approx((2.0, 10.0, 2.0, 2.0))


def test_aliases_first_party_and_conflicting_vendors():
    catalog = RateCatalog.from_document({
        # Conflicting third-party vendors -> bare alias rejected
        "azure/conflict-model": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
        "vertex_ai/conflict-model": {"input_cost_per_token": 5e-6, "output_cost_per_token": 10e-6},
        # Identical third-party vendors -> bare alias merged
        "azure/agree-model": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
        "vertex_ai/agree-model": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
        # First-party wins over third-party for bare alias
        "bedrock/fp-model": {"input_cost_per_token": 9e-6, "output_cost_per_token": 18e-6},
        "anthropic/fp-model": {"input_cost_per_token": 3e-6, "output_cost_per_token": 15e-6},
        # Conflicting first-party vendors -> bare alias rejected
        "openai/fp-conflict": {"input_cost_per_token": 2e-6, "output_cost_per_token": 4e-6},
        "anthropic/fp-conflict": {"input_cost_per_token": 3e-6, "output_cost_per_token": 6e-6},
        # Bedrock anthropic. prefix -> bare alias
        "anthropic.claude-bedrock-test": {"input_cost_per_token": 4e-6, "output_cost_per_token": 20e-6},
    })

    assert catalog.rate_for("conflict-model") is None
    assert catalog.rate_for("azure/conflict-model").input == pytest.approx(1.0)
    assert catalog.rate_for("vertex_ai/conflict-model").input == pytest.approx(5.0)
    assert catalog.rate_for("other-vendor/conflict-model") is None

    assert catalog.rate_for("agree-model").input == pytest.approx(1.0)

    assert catalog.rate_for("fp-model").input == pytest.approx(3.0)
    assert catalog.rate_for("anthropic/fp-model").input == pytest.approx(3.0)
    assert catalog.rate_for("bedrock/fp-model").input == pytest.approx(9.0)
    assert catalog.rate_for("unknown-vendor/fp-model") is None

    assert catalog.rate_for("fp-conflict") is None
    assert catalog.rate_for("openai/fp-conflict").input == pytest.approx(2.0)

    assert catalog.rate_for("claude-bedrock-test").input == pytest.approx(4.0)


def test_exact_name_first_antigravity_and_bracket_variants():
    catalog = RateCatalog.from_document({
        "claude-opus-5-20260101": {"input_cost_per_token": 9e-6, "output_cost_per_token": 45e-6},
        "claude-opus-5": {"input_cost_per_token": 5e-6, "output_cost_per_token": 25e-6},
        "gemini-4-neon": {"input_cost_per_token": 3e-6, "output_cost_per_token": 15e-6},
        "gemini-4-argon": {"input_cost_per_token": 2e-6, "output_cost_per_token": 10e-6},
        "gemini-3.5-flash": {"input_cost_per_token": 0.5e-6, "output_cost_per_token": 2.5e-6},
        "gemini-3.7-flash": {"input_cost_per_token": 0.6e-6, "output_cost_per_token": 3e-6},
        "gemini-3-flash-preview": {"input_cost_per_token": 0.4e-6, "output_cost_per_token": 2e-6},
    })

    # Exact dated key beats undated base key
    assert catalog.rate_for("claude-opus-5-20260101").input == pytest.approx(9.0)
    assert catalog.rate_for("claude-opus-5-20260101[1m]").input == pytest.approx(9.0)
    # Different dated key falls back to undated base key
    assert catalog.rate_for("claude-opus-5-20260202").input == pytest.approx(5.0)

    # Antigravity rate-model aliases
    assert antigravity_rate_model("gemini-pro-orchestrator-neon") == "gemini-4-neon"
    assert antigravity_rate_model("gemini-pro-orchestrator-g1-pro") == "gemini-4-argon"
    assert antigravity_rate_model("gemini-3-flash-agent-a") == "gemini-3.5-flash"
    assert antigravity_rate_model("gemini-3.7-flash-safety-le") == "gemini-3.7-flash"
    assert antigravity_rate_model("gemini-3-flash-high") == "gemini-3-flash-preview"

    assert catalog.rate_for("gemini-pro-orchestrator-neon").input == pytest.approx(3.0)
    assert catalog.rate_for("gemini-pro-orchestrator-g1-pro").input == pytest.approx(2.0)
    assert catalog.rate_for("gemini-3-flash-agent-a").input == pytest.approx(0.5)
    assert catalog.rate_for("gemini-3.7-flash-safety-le").input == pytest.approx(0.6)
    assert catalog.rate_for("gemini-3-flash-high").input == pytest.approx(0.4)


def test_zero_free_vs_missing_and_per_kind_unpriced():
    catalog = RateCatalog.from_document({
        "free-model": {
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
        },
        "paid-model": {
            "input_cost_per_token": 4e-6,
            "output_cost_per_token": 20e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 5e-6,
        },
    })

    # Valid zero rate is NOT unknown
    free_rate = catalog.rate_for("free-model")
    assert free_rate == Rate(0.0, 0.0, 0.0, 0.0)
    free_cost = catalog.step_cost("free-model", 100, 200, 300, 400)
    assert free_cost.total == 0.0
    assert free_cost.unpriced_tokens == 0
    assert (
        free_cost.unpriced_input,
        free_cost.unpriced_cache_read,
        free_cost.unpriced_cache_write,
        free_cost.unpriced_output,
    ) == (0, 0, 0, 0)

    # Missing model records all per-kind missing counts and total unpriced_tokens
    assert catalog.rate_for("absent-model") is None
    missing_cost = catalog.step_cost("absent-model", 10, 20, 30, 40)
    assert missing_cost.total == 0.0
    assert missing_cost.unpriced_tokens == 100
    assert missing_cost.unpriced_input == 10
    assert missing_cost.unpriced_cache_read == 20
    assert missing_cost.unpriced_cache_write == 30
    assert missing_cost.unpriced_output == 40
    assert missing_cost.unpriced_for("input") == 10
    assert missing_cost.unpriced_for("cache_read") == 20
    assert missing_cost.unpriced_for("cache_write") == 30
    assert missing_cost.unpriced_for("output") == 40

    # Mixed priced + unpriced aggregation preserves both USD and per-kind missing tokens
    combined = catalog.step_cost("paid-model", 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    combined.add(missing_cost)
    combined.add(catalog.step_cost("absent-model", 1, 2, 3, 4))
    assert (combined.input, combined.cache_read, combined.cache_write, combined.output) == pytest.approx(
        (4.0, 0.2, 5.0, 20.0)
    )
    assert combined.total == pytest.approx(29.2)
    assert combined.unpriced_tokens == 110
    assert (
        combined.unpriced_input,
        combined.unpriced_cache_read,
        combined.unpriced_cache_write,
        combined.unpriced_output,
    ) == (11, 22, 33, 44)


def test_cache_write_1h_clamping_and_single_charge():
    catalog = RateCatalog.from_document({
        "cw-model": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
            "cache_creation_input_token_cost_above_1hr": 4e-6,
        },
        "cw-default-1h": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_creation_input_token_cost": 2.5e-6,
        },
    })

    # Subset: 400k 1h writes + 600k standard writes = 400k * 4 + 600k * 2.5 = 1.6 + 1.5 = $3.10
    cost = catalog.step_cost("cw-model", 0, 0, 1_000_000, 0, cache_write_1h=400_000)
    assert cost.cache_write == pytest.approx(3.1)
    assert cost.total == pytest.approx(3.1)

    # Clamped above cache_write: 2M 1h writes against 1M total cache_write -> 1M * 4 = $4.00
    clamped_hi = catalog.step_cost("cw-model", 0, 0, 1_000_000, 0, cache_write_1h=2_000_000)
    assert clamped_hi.cache_write == pytest.approx(4.0)

    # Clamped below 0 -> 1M * 2.5 = $2.50
    clamped_lo = catalog.step_cost("cw-model", 0, 0, 1_000_000, 0, cache_write_1h=-500)
    assert clamped_lo.cache_write == pytest.approx(2.5)

    # Missing 1hr key falls back to standard cache_write rate
    default_1h = catalog.step_cost("cw-default-1h", 0, 0, 1_000_000, 0, cache_write_1h=500_000)
    assert default_1h.cache_write == pytest.approx(2.5)


def test_malformed_documents_and_entries(tmp_path):
    assert RateCatalog.from_payload(None).is_empty
    assert RateCatalog.from_payload("not-a-dict").is_empty
    assert RateCatalog.from_payload({"fetchedAtMs": "bad", "document": []}).is_empty
    assert RateCatalog.from_payload({"fetchedAtMs": True, "document": {}}).fetched_at_ms is None
    assert RateCatalog.from_payload({"fetchedAtMs": -5, "document": {}}).fetched_at_ms is None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert RateCatalog.from_file(bad_json).is_empty
    assert RateCatalog.from_file(tmp_path / "missing.json").is_empty

    catalog = RateCatalog.from_document({
        "missing-output": {"input_cost_per_token": 1e-6},
        "missing-input": {"output_cost_per_token": 2e-6},
        "negative-input": {"input_cost_per_token": -1e-6, "output_cost_per_token": 2e-6},
        "nan-output": {"input_cost_per_token": 1e-6, "output_cost_per_token": math.nan},
        "inf-input": {"input_cost_per_token": math.inf, "output_cost_per_token": 2e-6},
        "bool-input": {"input_cost_per_token": True, "output_cost_per_token": 2e-6},
        "str-input": {"input_cost_per_token": "0.000001", "output_cost_per_token": 2e-6},
        "non-dict": "bad",
        "valid-with-bad-cache": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": -1e-6,
            "cache_creation_input_token_cost": math.nan,
        },
    })
    for bad in ("missing-output", "missing-input", "negative-input", "nan-output", "inf-input", "bool-input", "str-input", "non-dict"):
        assert catalog.rate_for(bad) is None
    # Invalid optional cache rates fall back to input rather than dropping the valid model
    assert catalog.rate_for("valid-with-bad-cache") == Rate(2.0, 10.0, 2.0, 2.0)


def test_overflow_integers_and_nonfinite_derived_rates(tmp_path):
    huge_int = 10**400
    payload = {
        "fetchedAtMs": huge_int,
        "document": {
            "sibling-valid": {
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 10e-6,
            },
            "huge-input": {
                "input_cost_per_token": huge_int,
                "output_cost_per_token": 10e-6,
            },
            "huge-output": {
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": huge_int,
            },
            "per-million-overflow": {
                "input_cost_per_token": 1e305,
                "output_cost_per_token": 10e-6,
            },
            "bad-optional-cache-and-fast": {
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 10e-6,
                "cache_read_input_token_cost": huge_int,
                "cache_creation_input_token_cost": 1e305,
                "provider_specific_entry": {"fast": huge_int},
                "input_cost_per_token_priority": 3e-6,
                "output_cost_per_token_priority": 15e-6,
            },
            "tier-ratio-overflow": {
                "input_cost_per_token": 1e-300,
                "output_cost_per_token": 10e-6,
                "cache_read_input_token_cost": 1e100,
                "cache_creation_input_token_cost": 1e100,
                "input_cost_per_token_above_200k_tokens": 1e100,
                "input_cost_per_token_above_300k_tokens": 0,
            },
            "fast-scale-overflow-fallback-priority": {
                "input_cost_per_token": 1e200,
                "output_cost_per_token": 1e200,
                "provider_specific_entry": {"fast": 1e200},
                "input_cost_per_token_priority": 3e-6,
                "output_cost_per_token_priority": 15e-6,
            },
            "fast-scale-overflow-fallback-standard": {
                "input_cost_per_token": 1e200,
                "output_cost_per_token": 1e200,
                "provider_specific_entry": {"fast": 1e200},
            },
        },
    }
    rates_file = tmp_path / RATES_FILENAME
    rates_file.write_text(json.dumps(payload), encoding="utf-8")

    catalog = RateCatalog.from_file(rates_file)
    assert catalog.fetched_at_ms is None
    assert catalog.rate_for("sibling-valid") == Rate(2.0, 10.0, 2.0, 2.0)

    for rejected in ("huge-input", "huge-output", "per-million-overflow"):
        assert catalog.rate_for(rejected) is None

    # Huge optional cache rates fall back to input; huge fast multiplier falls back to _priority.
    assert catalog.rate_for("bad-optional-cache-and-fast") == Rate(2.0, 10.0, 2.0, 2.0)
    assert catalog.rate_for("bad-optional-cache-and-fast", speed="fast") == Rate(3.0, 15.0, 3.0, 3.0)

    # Overflowing tier cache ratio falls back to tier input (including 0 without emitting NaN).
    tier_200k = catalog.rate_for("tier-ratio-overflow", 250_000)
    assert tier_200k is not None
    assert all(math.isfinite(v) for v in _rate_tuple(tier_200k))
    assert tier_200k == Rate(1e106, 10.0, 1e106, 1e106)

    tier_300k = catalog.rate_for("tier-ratio-overflow", 350_000)
    assert tier_300k is not None
    assert all(math.isfinite(v) for v in _rate_tuple(tier_300k))
    assert tier_300k == Rate(0.0, 10.0, 0.0, 0.0)

    # Overflowing fast multiplier scaling falls back to _priority, then standard.
    fast_prio = catalog.rate_for("fast-scale-overflow-fallback-priority", speed="fast")
    assert fast_prio == Rate(3.0, 15.0, 3.0, 3.0)

    fast_std = catalog.rate_for("fast-scale-overflow-fallback-standard", speed="fast")
    assert fast_std is not None
    assert all(math.isfinite(v) for v in _rate_tuple(fast_std))
    assert fast_std == Rate(1e206, 1e206, 1e206, 1e206)


def test_authored_default_catalog_smoke():
    rate_52 = rate_for("claude-fable-5-2", None)
    assert rate_52 == Rate(8.0, 40.0, 0.2, 10.0)
    assert rate_for("claude-haiku-5-5", None, 100_000).input == pytest.approx(0.1)
    assert rate_for("claude-haiku-5-5", None, 100_001).input == pytest.approx(0.5)
    assert rate_for("gpt-6.2-astra", None, 300_000) == Rate(16.0, 60.0, 0.8, 10.0)
    assert rate_for("gpt-6.2-sol", None, 300_000) == Rate(4.0, 15.0, 0.2, 5.0)
    assert rate_for("codex-auto-review", None) is None
    assert CostBreakdown().total == 0


def test_stream_rate_file_edge_cases_and_interning(tmp_path):
    # fetchedAtMs after document, plus identical rates that should be interned.
    p = tmp_path / "rates.json"
    p.write_text(
        '{"document": {"a": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}, '
        '"b": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}}, '
        '"fetchedAtMs": 1700000000000}',
        encoding="utf-8",
    )
    cat = RateCatalog.from_file(p)
    assert cat.fetched_at_ms == 1700000000000
    assert cat.resolve("a") is cat.resolve("b")

    # Trailing garbage and non-object roots fall back cleanly to empty catalog.
    bad = tmp_path / "bad.json"
    bad.write_text('{"document": {}} trailing', encoding="utf-8")
    assert RateCatalog.from_file(bad).is_empty

    arr = tmp_path / "arr.json"
    arr.write_text('[1, 2, 3]', encoding="utf-8")
    assert RateCatalog.from_file(arr).is_empty
