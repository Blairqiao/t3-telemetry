"""Normalize reasoning levels recorded by provider logs."""

import re

REASONING_LEVEL_ORDER: tuple[str, ...] = (
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "tiered",
)
DEFAULT_BASELINE_LEVEL: str = "medium"

_ALIASES = {
    "med": "medium",
    "extra_high": "xhigh",
    "extra-high": "xhigh",
    "very_high": "xhigh",
    "very-high": "xhigh",
    "off": "none",
}
_MODEL_LEVEL_RE = re.compile(
    r"^(.+?)[\s_-]+(" + "|".join(REASONING_LEVEL_ORDER) + r")((?:-\d+(?:[.-]\d+)*)?)$",
    re.IGNORECASE,
)


def normalize_reasoning_level(raw: object) -> str | None:
    """Return a lowercase level name, or None for blank or non-string inputs."""
    if not isinstance(raw, str):
        return None
    level = raw.strip().lower()
    return _ALIASES.get(level, level) if level else None


def split_model_reasoning(model: str | None) -> tuple[str | None, str | None]:
    """Separate a known level from a model name, preserving its version."""
    if not isinstance(model, str):
        return model, None
    cleaned = re.sub(r"\s*\([^)]*\)", "", model).strip()
    match = _MODEL_LEVEL_RE.fullmatch(cleaned) if not cleaned.startswith("<") else None
    if match is None:
        return model, None
    base, level, version = match.groups()
    return base + version, level.lower()


def extract_model_reasoning_level(model: str | None) -> str | None:
    """Extract a known reasoning level embedded in a model name."""
    return split_model_reasoning(model)[1]


def display_reasoning_level(model: str | None, level: str | None) -> str:
    """Use the recorded level, the model's embedded level, or an unknown label."""
    return normalize_reasoning_level(level) or extract_model_reasoning_level(model) or "unknown"


def reasoning_level_sort_key(level: str) -> tuple[int, str]:
    """Order known levels first, followed by unknown levels alphabetically."""
    level = normalize_reasoning_level(level) or ""
    try:
        return REASONING_LEVEL_ORDER.index(level), level
    except ValueError:
        return len(REASONING_LEVEL_ORDER), level
