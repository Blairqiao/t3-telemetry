import pytest

from t3_telemetry.reasoning import (
    REASONING_LEVEL_ORDER,
    extract_model_reasoning_level,
    normalize_reasoning_level,
    reasoning_level_sort_key,
    split_model_reasoning,
)


@pytest.mark.parametrize(("raw", "expected"), [
    (" Med ", "medium"), ("extra_high", "xhigh"), ("Extra-High", "xhigh"),
    ("very_high", "xhigh"), ("very-high", "xhigh"), ("OFF", "none"),
    (" Future-Level ", "future-level"), (" ", None), (None, None), (3, None),
])
def test_normalize_reasoning_level(raw, expected):
    assert normalize_reasoning_level(raw) == expected


@pytest.mark.parametrize(("model", "level"), [
    ("gemini-3.8-flash-high", "high"), (" Gemini 3.8_flash_TIERED (thinking) ", "tiered"),
    ("flash-low-3.8", "low"),
    ("gemini-3.5-flash-lite", None), ("gemini-3.1-pro-preview", None),
    ("gemini-mini", None), ("gemini-pro", None), ("<synthetic>-high", None),
    ("-high", None), ("high", None), (" ", None), (None, None),
])
def test_extract_model_reasoning_level(model, level):
    assert extract_model_reasoning_level(model) == level


@pytest.mark.parametrize(("model", "expected"), [
    ("gemini-3.8-flash-low", ("gemini-3.8-flash", "low")),
    ("flash-low-3.8", ("flash-3.8", "low")),
    ("gemini-3.8-flash-lite", ("gemini-3.8-flash-lite", None)),
])
def test_split_preserves_model_version(model, expected):
    assert split_model_reasoning(model) == expected


def test_reasoning_level_sort_key():
    levels = ["z", "off", " MED ", "a", *reversed(REASONING_LEVEL_ORDER[1:3]),
              *reversed(REASONING_LEVEL_ORDER[4:])]
    assert sorted(levels, key=reasoning_level_sort_key) == [
        "off", "minimal", "low", " MED ", "high", "xhigh", "max", "tiered", "a", "z",
    ]
