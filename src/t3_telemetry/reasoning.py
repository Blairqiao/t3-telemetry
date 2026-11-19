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
_SUFFIX_RE = re.compile(r"^.+-(" + "|".join(REASONING_LEVEL_ORDER) + r")$")


def normalize_reasoning_level(raw: object) -> str | None:
    """Return a lowercase level name, or None for blank or non-string inputs."""
    if not isinstance(raw, str):
        return None
    level = raw.strip().lower()
    return _ALIASES.get(level, level) if level else None


def extract_model_reasoning_level(model: str | None) -> str | None:
    """Extract a known trailing reasoning-level suffix from a model name."""
    if not isinstance(model, str):
        return None
    model = model.strip()
    if not model or model.startswith("<"):
        return None
    model = re.sub(r"\s*\([^)]*\)", "", model).strip()
    match = _SUFFIX_RE.fullmatch(re.sub(r"[\s_]+", "-", model.lower()))
    return match.group(1) if match else None


def reasoning_level_sort_key(level: str) -> tuple[int, str]:
    """Order known levels first, followed by unknown levels alphabetically."""
    level = normalize_reasoning_level(level) or ""
    try:
        return REASONING_LEVEL_ORDER.index(level), level
    except ValueError:
        return len(REASONING_LEVEL_ORDER), level
