from datetime import datetime

import pytest

from t3_telemetry.prices import CostBreakdown, Rate, model_key, rate_for, step_cost


@pytest.mark.parametrize(("model", "expected"), [
    ("gemini-3.8-flash-high", "gemini-3.8-flash"),
    ("claude-opus-5-5", "claude-opus-5-5"),
    ("claude-opus-5-20260101", "claude-opus-5"),
    ("claude-fable-5-2", "claude-fable-5-2"),
    ("claude-fable-5-2-20261101", "claude-fable-5-2"),
    ("claude-fable-5-1", "claude-fable-5-1"),
    ("codex-auto-review", None), ("<synthetic>", None), (None, None),
    ("GPT-6.2-SOL-high", "gpt-6.2-sol"), ("gpt-6.2-astra-high", "gpt-6.2-astra"),
    ("gpt-6.2-sol", "gpt-6.2-sol"), ("gpt-6.2-astra", "gpt-6.2-astra"),
    ("GPT-6.1-SOL-high", "gpt-6.1-sol"), ("gpt-6-astra-high", "gpt-6-astra"),
    ("gpt-6.1-astra", None), ("gpt-6-sol", None),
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
    ("astra", "gpt-6-astra"),
    ("luna", "gpt-6-luna"),
    ("gemini-argon", "gemini-4-argon"),
    ("gemini argon", "gemini-4-argon"),
    ("gemini-argon-medium", "gemini-4-argon"),
    ("gemini-4-argon-medium", "gemini-4-argon"),
    ("gemini-4-argon-trial", "gemini-4-argon"),
    ("claude-sonnet-5-5-high", "claude-sonnet-5-5"),
    ("Claude Sonnet 5.5 (High)", "claude-sonnet-5-5"),
    ("Gemini 4 Argon (Medium)", "gemini-4-argon"),
])
def test_model_key(model, expected):
    assert model_key(model) == expected


def test_fable_rates():
    rate_52 = rate_for("claude-fable-5-2", None)
    assert rate_52 is not None
    assert (rate_52.input, rate_52.output, rate_52.cache_read, rate_52.cache_write) == (8, 40, 0.2, 10)
    rate_51 = rate_for("claude-fable-5-1", None)
    assert rate_51 is not None
    assert (rate_51.input, rate_51.output, rate_51.cache_read, rate_51.cache_write) == (10, 50, 0.25, 12.5)
    cost = step_cost("claude-fable-5-2", None, 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert (cost.input, cost.cache_read, cost.cache_write, cost.output, cost.total) == pytest.approx((8, 0.2, 10, 40, 58.2))


def test_effective_date():
    assert rate_for("gemini-4-argon", datetime(2026, 11, 30, 12)).input == 2
    assert rate_for("gemini-4-argon", datetime(2026, 12, 1, 12)).input == 4
    assert rate_for("gemini-4-argon", None).input == 2
    assert rate_for("gemini-4-carbon", datetime(2026, 11, 30, 12)).input == 2
    assert rate_for("gemini-4-carbon", datetime(2026, 12, 1, 12)).input == 4
    assert rate_for("gemini-4-hydrogen", None).input == 1.5
    assert rate_for("gemini-4-neon", None) == Rate(3, 15, 0.15, 3.75)
    assert rate_for("gemini-3.5-flash-lite", None).output == 2.5


def test_long_tier():
    assert rate_for("claude-haiku-5-5", None, 100_000).input == pytest.approx(0.1)
    assert rate_for("claude-haiku-5-5", None, 100_001).input == pytest.approx(0.5)


def test_step_cost_and_add():
    cost = step_cost("claude-opus-5-5", None, 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert (cost.input, cost.cache_read, cost.cache_write, cost.output, cost.total) == pytest.approx((4, 0.2, 5, 20, 29.2))
    other = step_cost("unknown", None, 1, 2, 3, 4)
    assert other.unpriced_tokens == 10
    assert other.total == 0
    cost.add(other)
    assert cost.unpriced_tokens == 10
    assert cost.total == pytest.approx(29.2)
    assert CostBreakdown().total == 0


def test_gpt_6_2_rates():
    astra = rate_for("gpt-6.2-astra", None)
    assert astra is not None
    assert (astra.input, astra.output, astra.cache_read, astra.cache_write) == (8, 40, 0.4, 10)
    astra_long = rate_for("gpt-6.2-astra", None, 300_000)
    assert astra_long is not None
    assert (astra_long.input, astra_long.output, astra_long.cache_read, astra_long.cache_write) == (16, 60, 0.8, 10)

    sol = rate_for("gpt-6.2-sol", None)
    assert sol is not None
    assert (sol.input, sol.output, sol.cache_read, sol.cache_write) == (2, 10, 0.1, 2.5)
    sol_long = rate_for("gpt-6.2-sol", None, 300_000)
    assert sol_long is not None
    assert (sol_long.input, sol_long.output, sol_long.cache_read, sol_long.cache_write) == (4, 15, 0.2, 5)
