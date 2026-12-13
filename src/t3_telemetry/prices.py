from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import threading
from types import MappingProxyType
from typing import Any

from .paths import t3_rates_path

# Display order everywhere (bars, legends, tables): the prompt kinds, then output.
KINDS: tuple[str, ...] = ("cache_read", "cache_write", "input", "output")
RATES_FILENAME: str = "usage-model-rates.json"

FIRST_PARTY_PROVIDERS: frozenset[str] = frozenset({
    "anthropic",
    "deepseek",
    "gemini",
    "meta",
    "mistral",
    "openai",
    "xai",
})

UNPRICEABLE_MODELS: frozenset[str] = frozenset({
    "<synthetic>",
    "synthetic",
})

_CONTEXT_TIER_INPUT_KEY = re.compile(
    r"^input_cost_per_token_above_(\d{1,7})k_tokens(?:_priority|_ultrafast)?$"
)
_ANTIGRAVITY_SUFFIX_RE = re.compile(
    r"-(?:extra-low|low|medium|high|tiered|control|thinking|agent|orchestrator)$"
)
_ANTIGRAVITY_FLASH_AGENT_RE = re.compile(r"^gemini-3-flash-(?:agent(?:-[ab])?|[ab])$")
_EFFORT_SUFFIX_RE = re.compile(
    r"-(?:extra-low|xhigh|low|medium|high|max|minimal|tiered|control|thinking|trial|agent|orchestrator)$"
)
_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")
_PARENS_RE = re.compile(r"\s*\([^)]*\)")
_WS_UNDERSCORE_RE = re.compile(r"[\s_]+")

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
    "gpt-astra": "gpt-6.3-astra",
    "astra": "gpt-6.3-astra",
    "gpt-luna": "gpt-6-luna",
    "luna": "gpt-6-luna",
}

_VERSIONED_PREFIX_FAMILIES: dict[str, str] = {
    "sonnet": "claude",
    "opus": "claude",
    "haiku": "claude",
    "fable": "claude",
    "argon": "gemini",
    "flash": "gemini",
    "carbon": "gemini",
    "hydrogen": "gemini",
    "neon": "gemini",
    "flash-lite": "gemini",
    "pro": "gemini",
    "sol": "gpt",
    "terra": "gpt",
    "astra": "gpt",
    "luna": "gpt",
}


@dataclass(frozen=True, slots=True)
class Rate:
    """USD per million tokens for each token kind."""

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
    unpriced_input: int = 0
    unpriced_cache_read: int = 0
    unpriced_cache_write: int = 0
    unpriced_output: int = 0

    @property
    def total(self) -> float:
        return self.input + self.cache_read + self.cache_write + self.output

    def unpriced_for(self, kind: str) -> int:
        return getattr(self, f"unpriced_{kind}")

    def add(self, other: "CostBreakdown") -> None:
        self.input += other.input
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write
        self.output += other.output
        self.unpriced_tokens += other.unpriced_tokens
        self.unpriced_input += other.unpriced_input
        self.unpriced_cache_read += other.unpriced_cache_read
        self.unpriced_cache_write += other.unpriced_cache_write
        self.unpriced_output += other.unpriced_output


@dataclass(frozen=True, slots=True)
class _TokenRates:
    """Per-million-token USD rates normalized once from LiteLLM per-token numbers."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    cache_write_1h: float

    def to_rate(self) -> Rate:
        return Rate(self.input, self.output, self.cache_read, self.cache_write)


@dataclass(frozen=True, slots=True)
class _SpeedRates:
    standard: _TokenRates
    fast: _TokenRates | None = None
    ultrafast: _TokenRates | None = None


@dataclass(frozen=True, slots=True)
class _ContextTier:
    threshold_tokens: int
    rate: _SpeedRates


@dataclass(frozen=True, slots=True)
class _ModelRates:
    speed: _SpeedRates
    context_tiers: tuple[_ContextTier, ...] = ()


def _finite_nonnegative(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except OverflowError:
        return None
    return f if math.isfinite(f) and f >= 0.0 else None


def _read_per_million(entry: Mapping[str, Any], key: str) -> float | None:
    raw = _finite_nonnegative(entry.get(key))
    if raw is None:
        return None
    per_million = raw * 1_000_000.0
    return per_million if math.isfinite(per_million) else None


def _read_token_rates(
    entry: Mapping[str, Any],
    suffix: str = "",
    standard: _TokenRates | None = None,
    output_fallback: float | None = None,
) -> _TokenRates | None:
    inp = _read_per_million(entry, f"input_cost_per_token{suffix}")
    out = _read_per_million(entry, f"output_cost_per_token{suffix}")
    if out is None:
        out = output_fallback
    if inp is None or out is None:
        return None

    def cache_rate(name: str, field: str, fallback: float) -> float:
        explicit = _read_per_million(entry, f"{name}{suffix}")
        if explicit is not None:
            return explicit
        if standard is not None and standard.input > 0.0:
            derived = getattr(standard, field) / standard.input * inp
            if math.isfinite(derived) and derived >= 0.0:
                return derived
        return fallback

    cache_write = cache_rate("cache_creation_input_token_cost", "cache_write", inp)
    return _TokenRates(
        input=inp,
        output=out,
        cache_read=cache_rate("cache_read_input_token_cost", "cache_read", inp),
        cache_write=cache_write,
        cache_write_1h=cache_rate("cache_creation_input_token_cost_above_1hr", "cache_write_1h", cache_write),
    )


def _scale_token_rates(rates: _TokenRates, multiple: float) -> _TokenRates | None:
    scaled = (
        rates.input * multiple,
        rates.output * multiple,
        rates.cache_read * multiple,
        rates.cache_write * multiple,
        rates.cache_write_1h * multiple,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in scaled):
        return None
    return _TokenRates(*scaled)


def _fast_multiplier(entry: Mapping[str, Any]) -> float | None:
    specific = entry.get("provider_specific_entry")
    if not isinstance(specific, Mapping):
        return None
    fast = _finite_nonnegative(specific.get("fast"))
    return fast if fast is not None and fast > 0.0 else None


def _read_speed_rates(entry: Mapping[str, Any], standard: _TokenRates, suffix: str = "") -> _SpeedRates:
    multiple = _fast_multiplier(entry)
    fast = _scale_token_rates(standard, multiple) if multiple is not None else None
    if fast is None:
        fast = _read_token_rates(entry, f"{suffix}_priority", standard)
    ultrafast = _read_token_rates(entry, f"{suffix}_ultrafast", standard)
    return _SpeedRates(standard=standard, fast=fast, ultrafast=ultrafast)


def _read_context_tiers(entry: Mapping[str, Any], base: _TokenRates) -> tuple[_ContextTier, ...]:
    thresholds: set[str] = set()
    for key in entry:
        if not isinstance(key, str):
            continue
        match = _CONTEXT_TIER_INPUT_KEY.match(key)
        if match is not None:
            thresholds.add(match.group(1))
    tiers: list[_ContextTier] = []
    for threshold in thresholds:
        suffix = f"_above_{threshold}k_tokens"
        standard = _read_token_rates(entry, suffix, base, base.output) or base
        tiers.append(
            _ContextTier(
                threshold_tokens=int(threshold) * 1_000,
                rate=_read_speed_rates(entry, standard, suffix),
            )
        )
    tiers.sort(key=lambda t: t.threshold_tokens, reverse=True)
    return tuple(tiers)


def _same_token_rates(a: _TokenRates | None, b: _TokenRates | None) -> bool:
    if a is None or b is None:
        return a is b
    return (
        a.input == b.input
        and a.output == b.output
        and a.cache_read == b.cache_read
        and a.cache_write == b.cache_write
        and a.cache_write_1h == b.cache_write_1h
    )


def _merge_speed_rates(a: _SpeedRates, b: _SpeedRates) -> _SpeedRates | None:
    fast = a.fast if a.fast is not None else b.fast
    ultrafast = a.ultrafast if a.ultrafast is not None else b.ultrafast
    if (
        not _same_token_rates(a.standard, b.standard)
        or not _same_token_rates(fast, b.fast if b.fast is not None else fast)
        or not _same_token_rates(ultrafast, b.ultrafast if b.ultrafast is not None else ultrafast)
    ):
        return None
    return _SpeedRates(standard=a.standard, fast=fast, ultrafast=ultrafast)


def _merge_context_tiers(
    a: tuple[_ContextTier, ...],
    b: tuple[_ContextTier, ...],
) -> tuple[_ContextTier, ...] | None:
    if not a:
        return b
    if not b:
        return a
    if len(a) != len(b):
        return None
    merged: list[_ContextTier] = []
    for tier, other in zip(a, b):
        if tier.threshold_tokens != other.threshold_tokens:
            return None
        rate = _merge_speed_rates(tier.rate, other.rate)
        if rate is None:
            return None
        merged.append(_ContextTier(threshold_tokens=tier.threshold_tokens, rate=rate))
    return tuple(merged)


def _merge_alias_rate(a: _ModelRates, b: _ModelRates) -> _ModelRates | None:
    speed = _merge_speed_rates(a.speed, b.speed)
    if speed is None:
        return None
    tiers = _merge_context_tiers(a.context_tiers, b.context_tiers)
    if tiers is None:
        return None
    return _ModelRates(speed=speed, context_tiers=tiers)


def normalize_rate_key(model: str) -> str:
    return model.strip().lower()


def _bare_model_name(key: str) -> str:
    slash = key.rfind("/")
    return key if slash == -1 else key[slash + 1 :]


def _bedrock_base_model_name(key: str) -> str:
    return key[10:] if key.startswith("anthropic.") else key


def _strip_variant_suffix(key: str) -> str:
    bracket = key.find("[")
    return key if bracket == -1 else key[:bracket]


def antigravity_rate_model(model: str) -> str:
    base = _ANTIGRAVITY_SUFFIX_RE.sub("", model)
    if _ANTIGRAVITY_FLASH_AGENT_RE.match(model):
        return "gemini-3.5-flash"
    if model == "gemini-3.7-flash-safety-le":
        return "gemini-3.7-flash"
    if model == "gemini-pro-orchestrator-neon":
        return "gemini-4-neon"
    if model == "gemini-pro-orchestrator-g1-pro":
        return "gemini-4-argon"
    if base == "gemini-3-flash":
        return "gemini-3-flash-preview"
    return base


def _intern_model_rates(
    rates: _ModelRates,
    intern_tr: dict[_TokenRates, _TokenRates],
    intern_sr: dict[_SpeedRates, _SpeedRates],
    intern_mr: dict[_ModelRates, _ModelRates],
) -> _ModelRates:
    def intern_speed(sr: _SpeedRates) -> _SpeedRates:
        std = intern_tr.setdefault(sr.standard, sr.standard)
        fast = intern_tr.setdefault(sr.fast, sr.fast) if sr.fast is not None else None
        uf = intern_tr.setdefault(sr.ultrafast, sr.ultrafast) if sr.ultrafast is not None else None
        cand = _SpeedRates(standard=std, fast=fast, ultrafast=uf)
        return intern_sr.setdefault(cand, cand)

    speed = intern_speed(rates.speed)
    tiers = (
        tuple(_ContextTier(threshold_tokens=t.threshold_tokens, rate=intern_speed(t.rate)) for t in rates.context_tiers)
        if rates.context_tiers
        else ()
    )
    cand = _ModelRates(speed=speed, context_tiers=tiers)
    return intern_mr.setdefault(cand, cand)


def _add_bare_aliases(table: dict[str, _ModelRates]) -> dict[str, _ModelRates]:
    alias_candidates: dict[str, tuple[_ModelRates | None, bool]] = {}
    for key, rate in table.items():
        slash = key.find("/")
        alias = _bedrock_base_model_name(key) if slash == -1 else _bare_model_name(key)
        if not alias or alias == key or alias in table:
            continue
        first_party = slash != -1 and key[:slash] in FIRST_PARTY_PROVIDERS
        held = alias_candidates.get(alias)
        if held is None or (first_party and not held[1]):
            alias_candidates[alias] = (rate, first_party)
        elif held[0] is not None and first_party == held[1]:
            alias_candidates[alias] = (_merge_alias_rate(held[0], rate), first_party)

    for alias, (rate, _) in alias_candidates.items():
        if rate is not None:
            table[alias] = rate
    return table


def _parse_fetched_at_ms(raw_fetched: Any) -> int | None:
    if not isinstance(raw_fetched, bool) and isinstance(raw_fetched, (int, float)):
        try:
            is_valid = math.isfinite(raw_fetched) and raw_fetched >= 0
        except OverflowError:
            is_valid = False
        if is_valid:
            return int(raw_fetched)
    return None


def _stream_rate_file(file_path: Path) -> tuple[int | None, dict[str, _ModelRates]]:
    """Stream-parse a T3 usage-model-rates.json file one model entry at a time.

    Avoids materializing the entire raw multi-MB LiteLLM JSON dict tree in memory.
    """
    dec = json.JSONDecoder()
    chunk_size = 65536
    buf = ""
    pos = 0
    eof = False

    with file_path.open("r", encoding="utf-8") as fp:
        def refill(min_avail: int = 16384) -> None:
            nonlocal buf, pos, eof
            if eof or len(buf) - pos >= min_avail:
                return
            if pos > 0:
                buf = buf[pos:]
                pos = 0
            while len(buf) < min_avail:
                chunk = fp.read(chunk_size)
                if not chunk:
                    eof = True
                    break
                buf += chunk

        def skip_ws() -> None:
            nonlocal pos
            while True:
                refill(1)
                while pos < len(buf) and buf[pos] in " \t\r\n":
                    pos += 1
                if pos < len(buf) or eof:
                    return

        def decode_next() -> Any:
            nonlocal pos
            while True:
                skip_ws()
                if pos >= len(buf):
                    raise json.JSONDecodeError("Unexpected EOF", buf, pos)
                try:
                    val, end = dec.raw_decode(buf, pos)
                    pos = end
                    return val
                except json.JSONDecodeError:
                    if eof:
                        raise
                    old_len = len(buf)
                    refill(len(buf) - pos + chunk_size)
                    if len(buf) == old_len and eof:
                        raise

        skip_ws()
        if pos >= len(buf) or buf[pos] != "{":
            # Validate non-object JSON or raise JSONDecodeError if invalid.
            decode_next()
            skip_ws()
            if pos < len(buf) or not eof:
                raise json.JSONDecodeError("Extra data", buf, pos)
            return None, {}

        pos += 1
        fetched_at_ms: int | None = None
        table: dict[str, _ModelRates] = {}
        intern_tr: dict[_TokenRates, _TokenRates] = {}
        intern_sr: dict[_SpeedRates, _SpeedRates] = {}
        intern_mr: dict[_ModelRates, _ModelRates] = {}
        first_top = True
        while True:
            skip_ws()
            if pos >= len(buf):
                raise json.JSONDecodeError("Unexpected EOF", buf, pos)
            if buf[pos] == "}":
                pos += 1
                break
            if not first_top:
                if buf[pos] != ",":
                    raise json.JSONDecodeError("Expected ','", buf, pos)
                pos += 1
                skip_ws()
            first_top = False
            top_key = decode_next()
            if not isinstance(top_key, str):
                raise json.JSONDecodeError("Expected string key", buf, pos)
            skip_ws()
            if pos >= len(buf) or buf[pos] != ":":
                raise json.JSONDecodeError("Expected ':'", buf, pos)
            pos += 1
            skip_ws()
            if top_key == "document" and pos < len(buf) and buf[pos] == "{":
                pos += 1
                table.clear()
                first_doc = True
                while True:
                    skip_ws()
                    if pos >= len(buf):
                        raise json.JSONDecodeError("Unexpected EOF", buf, pos)
                    if buf[pos] == "}":
                        pos += 1
                        break
                    if not first_doc:
                        if buf[pos] != ",":
                            raise json.JSONDecodeError("Expected ','", buf, pos)
                        pos += 1
                        skip_ws()
                    first_doc = False
                    name = decode_next()
                    if not isinstance(name, str):
                        raise json.JSONDecodeError("Expected string key", buf, pos)
                    skip_ws()
                    if pos >= len(buf) or buf[pos] != ":":
                        raise json.JSONDecodeError("Expected ':'", buf, pos)
                    pos += 1
                    raw = decode_next()
                    if isinstance(raw, Mapping):
                        standard = _read_token_rates(raw, "")
                        if standard is not None:
                            key = normalize_rate_key(name)
                            if key:
                                mr = _ModelRates(
                                    speed=_read_speed_rates(raw, standard),
                                    context_tiers=_read_context_tiers(raw, standard),
                                )
                                table[key] = _intern_model_rates(mr, intern_tr, intern_sr, intern_mr)
            else:
                val = decode_next()
                if top_key == "fetchedAtMs":
                    fetched_at_ms = _parse_fetched_at_ms(val)
                elif top_key == "document":
                    table.clear()
        skip_ws()
        if pos < len(buf) or not eof:
            raise json.JSONDecodeError("Extra data", buf, pos)
    return fetched_at_ms, _add_bare_aliases(table)


def parse_rate_table(document: Any) -> dict[str, _ModelRates]:
    """Parse a LiteLLM rate document into normalized keys + deterministic bare aliases."""
    table: dict[str, _ModelRates] = {}
    if not isinstance(document, Mapping):
        return table
    intern_tr: dict[_TokenRates, _TokenRates] = {}
    intern_sr: dict[_SpeedRates, _SpeedRates] = {}
    intern_mr: dict[_ModelRates, _ModelRates] = {}
    for name, raw in document.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            continue
        standard = _read_token_rates(raw, "")
        if standard is None:
            continue
        key = normalize_rate_key(name)
        if not key:
            continue
        mr = _ModelRates(
            speed=_read_speed_rates(raw, standard),
            context_tiers=_read_context_tiers(raw, standard),
        )
        table[key] = _intern_model_rates(mr, intern_tr, intern_sr, intern_mr)

    return _add_bare_aliases(table)


def _rates_at(model_rates: _ModelRates, speed: str, prompt_tokens: int) -> _TokenRates:
    tier = next(
        (t.rate for t in model_rates.context_tiers if prompt_tokens > t.threshold_tokens),
        None,
    )
    if speed == "fast":
        if tier is not None and tier.fast is not None:
            return tier.fast
        if model_rates.speed.fast is not None:
            return model_rates.speed.fast
        return tier.standard if tier is not None else model_rates.speed.standard
    if speed == "ultrafast":
        if tier is not None and tier.ultrafast is not None:
            return tier.ultrafast
        if model_rates.speed.ultrafast is not None:
            return model_rates.speed.ultrafast
        return tier.standard if tier is not None else model_rates.speed.standard
    return tier.standard if tier is not None else model_rates.speed.standard


@lru_cache(maxsize=1024)
def model_key(model: str | None) -> str | None:
    """Normalize a model name for grouping/filtering, independent of rate availability."""
    if not model:
        return None
    raw = model.strip()
    if not raw or raw.startswith("<"):
        return None
    cleaned = _PARENS_RE.sub("", raw).strip()
    cleaned = _strip_variant_suffix(cleaned).strip()
    if not cleaned or cleaned.startswith("<"):
        return None
    normalized = _WS_UNDERSCORE_RE.sub("-", cleaned).lower()
    if not normalized or normalized in UNPRICEABLE_MODELS:
        return None

    # Preserve provider prefix if present, normalizing only the leaf model name.
    prefix = ""
    leaf = normalized
    if "/" in normalized:
        prefix, leaf = normalized.rsplit("/", 1)
        if not leaf or leaf in UNPRICEABLE_MODELS:
            return None

    # Apply explicit Antigravity aliases before generic suffix stripping.
    ag = antigravity_rate_model(leaf)
    if ag != leaf and leaf.startswith("gemini-"):
        leaf = ag

    # Strip trailing date and effort/variant suffixes repeatedly.
    while True:
        prev = leaf
        leaf = _DATE_SUFFIX_RE.sub("", leaf)
        leaf = _EFFORT_SUFFIX_RE.sub("", leaf)
        if leaf == prev or not leaf:
            break
    if not leaf or leaf in UNPRICEABLE_MODELS:
        return None

    # Re-apply Antigravity alias in case stripping left e.g. "gemini-3-flash".
    if leaf.startswith("gemini-"):
        leaf = antigravity_rate_model(leaf)

    # Claude version dots normalize to dashes (e.g. claude-sonnet-5.5 -> claude-sonnet-5-5).
    if leaf.startswith("claude-"):
        leaf = leaf.replace(".", "-")

    # Apply explicit shorthand mappings only.
    if leaf in _MODEL_ALIASES:
        leaf = _MODEL_ALIASES[leaf]
    else:
        for alias, target in _MODEL_ALIASES.items():
            if leaf.startswith(alias + "-"):
                suffix = leaf[len(alias) :]
                if re.match(r"^-\d", suffix):
                    family = _VERSIONED_PREFIX_FAMILIES.get(alias)
                    if family is not None:
                        leaf = f"{family}-{alias}{suffix}"
                        if family == "claude":
                            leaf = leaf.replace(".", "-")
                        break
                else:
                    leaf = target + suffix
                    break

    return f"{prefix}/{leaf}" if prefix else leaf


def _resolve_candidates(model: str) -> tuple[str, ...]:
    raw = normalize_rate_key(model)
    if not raw or raw.startswith("<"):
        return ()
    stripped = _strip_variant_suffix(raw)
    bare = _bare_model_name(stripped)
    if not bare or bare in UNPRICEABLE_MODELS:
        return ()

    candidates: list[str] = []

    def add(key: str | None) -> None:
        if key and key not in candidates:
            candidates.append(key)

    add(raw)
    add(stripped)

    if "/" in stripped:
        prefix, leaf = stripped.rsplit("/", 1)
        ag_leaf = antigravity_rate_model(leaf)
        add(f"{prefix}/{ag_leaf}")
        norm_leaf = model_key(leaf)
        if norm_leaf:
            add(f"{prefix}/{norm_leaf}")
            add(f"{prefix}/{antigravity_rate_model(norm_leaf)}")
        if prefix in FIRST_PARTY_PROVIDERS:
            add(leaf)
            add(ag_leaf)
            if norm_leaf:
                add(norm_leaf)
                add(antigravity_rate_model(norm_leaf))
    else:
        ag = antigravity_rate_model(stripped)
        add(ag)
        norm = model_key(model)
        if norm:
            add(norm)
            add(antigravity_rate_model(norm))

    return tuple(candidates)


_MISSING = object()


@dataclass(frozen=True, slots=True)
class RateCatalog:
    """Immutable catalog of model rates parsed from T3's usage-model-rates.json."""

    fetched_at_ms: int | None
    _table: Mapping[str, _ModelRates]
    source_path: Path | None = None
    _resolve_cache: dict[str, _ModelRates | None] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def empty(cls, *, source_path: Path | None = None) -> "RateCatalog":
        return cls(fetched_at_ms=None, _table=MappingProxyType({}), source_path=source_path)

    @classmethod
    def from_document(
        cls,
        document: Any,
        *,
        fetched_at_ms: int | None = None,
        source_path: Path | None = None,
    ) -> "RateCatalog":
        return cls(
            fetched_at_ms=fetched_at_ms,
            _table=MappingProxyType(parse_rate_table(document)),
            source_path=source_path,
        )

    @classmethod
    def from_payload(cls, payload: Any, *, source_path: Path | None = None) -> "RateCatalog":
        if not isinstance(payload, Mapping):
            return cls.empty(source_path=source_path)
        fetched_at_ms = _parse_fetched_at_ms(payload.get("fetchedAtMs"))
        document = payload.get("document")
        if not isinstance(document, Mapping):
            return cls(
                fetched_at_ms=fetched_at_ms,
                _table=MappingProxyType({}),
                source_path=source_path,
            )
        return cls.from_document(document, fetched_at_ms=fetched_at_ms, source_path=source_path)

    @classmethod
    def from_file(cls, path: Path) -> "RateCatalog":
        file_path = Path(path)
        try:
            fetched_at_ms, table = _stream_rate_file(file_path)
        except (OSError, ValueError, TypeError):
            return cls.empty(source_path=file_path)
        return cls(
            fetched_at_ms=fetched_at_ms,
            _table=MappingProxyType(table),
            source_path=file_path,
        )

    @classmethod
    def from_t3_dir(cls, t3_userdata: Path | None = None) -> "RateCatalog":
        return cls.from_file(rates_path(t3_userdata))

    def __len__(self) -> int:
        return len(self._table)

    def __contains__(self, key: object) -> bool:
        return key in self._table

    @property
    def is_empty(self) -> bool:
        return not self._table

    def resolve(self, model: str | None) -> _ModelRates | None:
        if not model or not self._table:
            return None
        cached = self._resolve_cache.get(model, _MISSING)
        if cached is not _MISSING:
            return cached  # type: ignore[return-value]
        found: _ModelRates | None = None
        for candidate in _resolve_candidates(model):
            match = self._table.get(candidate)
            if match is not None:
                found = match
                break
        if len(self._resolve_cache) < 4096:
            self._resolve_cache[model] = found
        return found

    def rate_for(
        self,
        model: str | None,
        prompt_tokens: int = 0,
        *,
        speed: str = "standard",
    ) -> Rate | None:
        rates = self.resolve(model)
        if rates is None:
            return None
        return _rates_at(rates, speed, prompt_tokens).to_rate()

    def step_cost(
        self,
        model: str | None,
        input: int,
        cache_read: int,
        cache_write: int,
        output: int,
        *,
        speed: str = "standard",
        cache_write_1h: int = 0,
    ) -> CostBreakdown:
        rates = self.resolve(model)
        if rates is None:
            return CostBreakdown(
                unpriced_tokens=input + cache_read + cache_write + output,
                unpriced_input=input,
                unpriced_cache_read=cache_read,
                unpriced_cache_write=cache_write,
                unpriced_output=output,
            )
        selected = _rates_at(rates, speed, input + cache_read + cache_write)
        one_hour = max(0, min(cache_write_1h, cache_write))
        cache_write_cost = (
            (cache_write - one_hour) * selected.cache_write
            + one_hour * selected.cache_write_1h
        ) / 1_000_000.0
        return CostBreakdown(
            input=input * selected.input / 1_000_000.0,
            cache_read=cache_read * selected.cache_read / 1_000_000.0,
            cache_write=cache_write_cost,
            output=output * selected.output / 1_000_000.0,
        )


_CACHE_LOCK = threading.Lock()
_FILE_CACHE: dict[Path, tuple[tuple[int, int, int] | None, RateCatalog]] = {}
_ACTIVE_CATALOG: RateCatalog | None = None


def rates_path(t3_userdata: Path | None = None) -> Path:
    """Path to T3's downloaded ``usage-model-rates.json`` alongside the selected T3 state DB."""
    return t3_rates_path(t3_userdata)


def catalog_checked_date(catalog: RateCatalog) -> str | None:
    """Format ``catalog.fetched_at_ms`` as ``YYYY-MM-DD`` (UTC), or ``None`` if absent/invalid."""
    ms = catalog.fetched_at_ms
    if ms is None:
        return None
    try:
        dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    return dt.strftime("%Y-%m-%d")


def configure_rate_catalog(t3_userdata: Path | None = None) -> RateCatalog:
    """Load and pin the immutable process-lifetime RateCatalog for ``t3_userdata``."""
    catalog = RateCatalog.from_t3_dir(t3_userdata)
    set_active_catalog(catalog)
    return catalog


def load_rate_catalog(t3_userdata: Path | None = None) -> RateCatalog:
    """Load and cache the RateCatalog for ``t3_userdata`` (invalidating on file stat change)."""
    path = rates_path(t3_userdata)
    try:
        st = path.stat()
        sig: tuple[int, int, int] | None = (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        sig = None
    with _CACHE_LOCK:
        cached = _FILE_CACHE.get(path)
        if cached is not None and cached[0] == sig:
            return cached[1]
    catalog = RateCatalog.empty(source_path=path) if sig is None else RateCatalog.from_file(path)
    with _CACHE_LOCK:
        _FILE_CACHE[path] = (sig, catalog)
    return catalog


def get_active_catalog() -> RateCatalog:
    """Return the active override catalog, or load the catalog for the configured T3 userdata."""
    with _CACHE_LOCK:
        active = _ACTIVE_CATALOG
    if active is not None:
        return active
    return load_rate_catalog()


def set_active_catalog(catalog: RateCatalog | None) -> None:
    """Set or clear the process-wide active RateCatalog override."""
    global _ACTIVE_CATALOG
    with _CACHE_LOCK:
        _ACTIVE_CATALOG = catalog


@contextmanager
def use_catalog(catalog: RateCatalog | None) -> Iterator[RateCatalog]:
    """Temporarily activate a RateCatalog for module-level rate_for/step_cost calls."""
    global _ACTIVE_CATALOG
    with _CACHE_LOCK:
        previous = _ACTIVE_CATALOG
        _ACTIVE_CATALOG = catalog
    try:
        yield get_active_catalog()
    finally:
        with _CACHE_LOCK:
            _ACTIVE_CATALOG = previous


def clear_rate_cache() -> None:
    """Clear the cached file-backed RateCatalog entries."""
    with _CACHE_LOCK:
        _FILE_CACHE.clear()


def rate_for(
    model: str | None,
    when: datetime | None = None,
    prompt_tokens: int = 0,
    *,
    speed: str = "standard",
    catalog: RateCatalog | None = None,
) -> Rate | None:
    """Return the USD-per-million Rate for ``model`` at ``prompt_tokens`` and ``speed``."""
    del when  # Effective dates retired with the hardcoded table.
    active = catalog if catalog is not None else get_active_catalog()
    return active.rate_for(model, prompt_tokens, speed=speed)


def step_cost(
    model: str | None,
    when: datetime | None,
    input: int,
    cache_read: int,
    cache_write: int,
    output: int,
    *,
    speed: str = "standard",
    cache_write_1h: int = 0,
    catalog: RateCatalog | None = None,
) -> CostBreakdown:
    """Price one model step using the active or provided RateCatalog."""
    del when  # Effective dates retired with the hardcoded table.
    active = catalog if catalog is not None else get_active_catalog()
    return active.step_cost(
        model,
        input,
        cache_read,
        cache_write,
        output,
        speed=speed,
        cache_write_1h=cache_write_1h,
    )
