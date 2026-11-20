# PRICES_CHECKED: 2026-11-13
# Sources: https://github.com/rsaryev/tokendoctor/blob/main/lib/prices.mjs (lib/prices.mjs; Claude checked
# 2026-11-10 against https://platform.claude.com/docs/en/about-claude/pricing),
# https://ai.google.dev/gemini-api/docs/pricing (Gemini checked 2026-11-13; Neon 2026-11-18),
# https://aistudio.google.com/docs/pricing, https://openai.com/index/gpt-6-1-sol/,
# https://aitokenprice.com/pricing/gpt-6 (third-party, verify).
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
import re

# Display order everywhere (bars, legends, tables): the prompt kinds, then output.
KINDS: tuple[str, ...] = ("cache_read", "cache_write", "input", "output")
PRICES_CHECKED: str = "2026-11-13"


@dataclass(frozen=True, slots=True)
class Rate:
    input: float
    output: float
    cache_read: float
    cache_write: float


@dataclass(slots=True)
class CostBreakdown:
    input: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0
    output: float = 0.0
    unpriced_tokens: int = 0

    @property
    def total(self) -> float:
        return self.input + self.cache_read + self.cache_write + self.output

    def add(self, other: "CostBreakdown") -> None:
        self.input += other.input
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write
        self.output += other.output
        self.unpriced_tokens += other.unpriced_tokens


_TABLE: dict[str, list[tuple[date | None, Rate]]] = {
    "claude-fable-5-2": [(None, Rate(8, 40, 0.2, 10))],
    "claude-fable-5-1": [(None, Rate(10, 50, 0.25, 12.5))],
    "claude-fable-5": [(None, Rate(10, 50, 0.25, 12.5))],
    "claude-opus-5-5": [(None, Rate(4, 20, 0.2, 5))],
    "claude-opus-5": [(None, Rate(5, 25, 0.5, 6.25))],
    **{f"claude-opus-4-{n}": [(None, Rate(5, 25, 0.5, 6.25))] for n in (5, 6, 7, 8)},
    "claude-sonnet-5-5": [(None, Rate(2, 10, 0.1, 2.5))],
    "claude-sonnet-5": [(None, Rate(2, 10, 0.2, 2.5))],
    **{f"claude-sonnet-4-{n}": [(None, Rate(3, 15, 0.3, 3.75))] for n in (5, 6)},
    "claude-haiku-5-5": [(None, Rate(0.1, 0.5, 0.01, 0.125))],
    "claude-haiku-4-5": [(None, Rate(1, 5, 0.1, 1.25))],
    "gpt-6.2-astra": [(None, Rate(8, 40, 0.4, 10))],
    "gpt-6-astra": [(None, Rate(10, 50, 1, 12.5))],  # third-party, verify
    "gpt-6.2-sol": [(None, Rate(2, 10, 0.1, 2.5))],
    "gpt-6.1-sol": [(None, Rate(2, 10, 0.1, 2.5))],
    "gpt-6.1-terra": [(None, Rate(1, 5, 0.05, 1.25))],  # third-party, verify
    "gpt-6-luna": [(None, Rate(0.1, 0.5, 0.01, 0.125))],  # third-party, verify
    "gemini-4-carbon": [(None, Rate(2, 10, 0.1, 2.5)), (date(2026, 12, 1), Rate(4, 20, 0.2, 5))],
    "gemini-4-argon": [(None, Rate(2, 10, 0.1, 2.5)), (date(2026, 12, 1), Rate(4, 20, 0.2, 5))],
    "gemini-4-neon": [(None, Rate(3, 15, 0.15, 3.75))],
    "gemini-4-hydrogen": [(None, Rate(1.5, 7.5, 0.075, 1.875))],
    "gemini-3.8-flash": [(None, Rate(0.75, 3.75, 0.075, 0.9375)), (date(2027, 1, 1), Rate(1.5, 7.5, 0.15, 1.875))],
    "gemini-3.6-flash": [(None, Rate(0.75, 3.75, 0.075, 0.9375)), (date(2027, 1, 1), Rate(1.5, 7.5, 0.15, 1.875))],
    "gemini-3.5-flash-lite": [(None, Rate(0.3, 2.5, 0.03, 0.375))],
    "gemini-3.1-pro-preview": [(None, Rate(2, 12, 0.2, 2.5))],
    "gemini-3.1-flash-lite": [(None, Rate(0.25, 1.5, 0.025, 0.3125))],
    "gemini-3-flash-preview": [(None, Rate(0.5, 3, 0.05, 0.625))],
    "gemini-2.5-pro": [(None, Rate(1.25, 10, 0.125, 1.5625))],
    "gemini-2.5-flash": [(None, Rate(0.3, 2.5, 0.03, 0.375))],
}
_LONG: dict[str, tuple[int, Rate]] = {
    "claude-haiku-5-5": (100_000, Rate(0.5, 2.5, 0.05, 0.625)),
    "gpt-6.2-astra": (272_000, Rate(16, 60, 0.8, 10)),
    "gpt-6-astra": (272_000, Rate(20, 75, 1, 12.5)),  # third-party, verify
    "gpt-6.2-sol": (272_000, Rate(4, 15, 0.2, 5)),
    "gpt-6.1-sol": (272_000, Rate(4, 15, 0.2, 5)),
    "gpt-6.1-terra": (272_000, Rate(2, 7.5, 0.05, 1.25)),  # third-party, verify
    "gpt-6-luna": (272_000, Rate(0.2, 0.75, 0.01, 0.125)),  # third-party, verify
    "gemini-3.1-pro-preview": (200_000, Rate(4, 18, 0.4, 5)),
    "gemini-2.5-pro": (200_000, Rate(2.5, 15, 0.25, 3.125)),
}

_MODEL_ALIASES: dict[str, str] = {
    "claude-sonnet": "claude-sonnet-5-5",
    "sonnet": "claude-sonnet-5-5",
    "claude-opus": "claude-opus-5-5",
    "opus": "claude-opus-5-5",
    "claude-haiku": "claude-haiku-5-5",
    "haiku": "claude-haiku-5-5",
    "claude-fable": "claude-fable-5-2",
    "fable": "claude-fable-5-2",
    "gemini-carbon": "gemini-4-carbon",
    "carbon": "gemini-4-carbon",
    "gemini-argon": "gemini-4-argon",
    "argon": "gemini-4-argon",
    "gemini-neon": "gemini-4-neon",
    "neon": "gemini-4-neon",
    "gemini-hydrogen": "gemini-4-hydrogen",
    "hydrogen": "gemini-4-hydrogen",
    "gemini-flash": "gemini-3.8-flash",
    "flash": "gemini-3.8-flash",
    "gemini-flash-lite": "gemini-3.5-flash-lite",
    "flash-lite": "gemini-3.5-flash-lite",
    "gemini-pro": "gemini-3.1-pro-preview",
    "pro": "gemini-3.1-pro-preview",
    "gpt-sol": "gpt-6.1-sol",
    "sol": "gpt-6.1-sol",
    "gpt-terra": "gpt-6.1-terra",
    "terra": "gpt-6.1-terra",
    "gpt-astra": "gpt-6-astra",
    "astra": "gpt-6-astra",
    "gpt-luna": "gpt-6-luna",
    "luna": "gpt-6-luna",
}


@lru_cache(maxsize=512)
def model_key(model: str | None) -> str | None:
    if not model or model.startswith("<"):
        return None
    cleaned = re.sub(r"\s*\([^)]*\)", "", model.strip()).strip()
    normalized = re.sub(r"[\s_]+", "-", cleaned).lower()
    normalized = re.sub(r"-\d{8}$", "", normalized)

    # 1. Direct or prefix match against _TABLE
    match = max((key for key in _TABLE if normalized == key or normalized.startswith(key + "-")), key=len, default=None)
    if match is not None:
        return match

    # 2. Check if normalized with dots replaced matches _TABLE (e.g. claude-sonnet-5.5 -> claude-sonnet-5-5)
    alt = normalized.replace(".", "-")
    match = max((key for key in _TABLE if alt == key or alt.startswith(key + "-")), key=len, default=None)
    if match is not None:
        return match

    # 3. Check aliases (e.g. claude-sonnet -> claude-sonnet-5-5, gemini-argon -> gemini-4-argon)
    candidate = normalized
    for alias, target in _MODEL_ALIASES.items():
        if candidate == alias:
            candidate = target
            break
        if candidate.startswith(alias + "-"):
            suffix = candidate[len(alias):]
            if not re.match(r"^-\d", suffix):
                candidate = target + suffix
                break
            if alias in ("sonnet", "opus", "haiku", "fable"):
                candidate = f"claude-{alias}{suffix}"
                break
            if alias in ("argon", "flash", "carbon", "hydrogen", "neon", "flash-lite", "pro"):
                candidate = f"gemini-{alias}{suffix}"
                break
            if alias in ("sol", "terra", "astra", "luna"):
                candidate = f"gpt-{alias}{suffix}"
                break
    match = max((key for key in _TABLE if candidate == key or candidate.startswith(key + "-")), key=len, default=None)
    if match is not None:
        return match
    alt_cand = candidate.replace(".", "-")
    return max((key for key in _TABLE if alt_cand == key or alt_cand.startswith(key + "-")), key=len, default=None)


def rate_for(model: str | None, when: datetime | None, prompt_tokens: int = 0) -> Rate | None:
    key = model_key(model)
    if key is None:
        return None
    if key in _LONG and prompt_tokens > _LONG[key][0]:
        return _LONG[key][1]
    entries = _TABLE[key]
    if when is None:
        return entries[0][1]
    local_date = when.astimezone().date()
    return next((rate for effective, rate in reversed(entries) if effective is None or effective <= local_date), None)


def step_cost(model: str | None, when: datetime | None, input: int, cache_read: int, cache_write: int, output: int) -> CostBreakdown:
    rate = rate_for(model, when, input + cache_read + cache_write)
    if rate is None:
        return CostBreakdown(unpriced_tokens=input + cache_read + cache_write + output)
    return CostBreakdown(input=input * rate.input / 1_000_000, cache_read=cache_read * rate.cache_read / 1_000_000, cache_write=cache_write * rate.cache_write / 1_000_000, output=output * rate.output / 1_000_000)
