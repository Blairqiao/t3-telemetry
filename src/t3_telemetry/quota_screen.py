"""Compact account quota summary for the period breakdown page."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rich.table import Table
from rich.text import Text

from t3_telemetry.quota_fit import Headroom, PoolFit
from t3_telemetry.quota_report import QuotaReport
from t3_telemetry.ui import (
    PROVIDER_STYLES,
    _limit_color,
    format_countdown,
    format_tokens,
    limit_bar,
    renderable_lines,
    short_model,
)

PoolKey = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class QuotaPoolEntry:
    key: PoolKey
    instance_id: str
    pool: str
    win: str
    fit: PoolFit | None = None
    collecting_rows: int | None = None
    headroom: Headroom | None = None


def _provider_family(instance_id: str, model: str | None = None) -> str:
    low = (instance_id or "").lower()
    if low.startswith("claude"):
        return "Claude"
    if low.startswith("codex"):
        return "Codex"
    if model:
        m = model.lower()
        if m.startswith("claude-"):
            return "Claude"
        if m.startswith("gpt-"):
            return "Codex"
    return "Antigravity"


def _pool_base_label(instance_id: str, pool: str, compact: bool = False, *, omit_all: bool = False) -> str:
    inst = instance_id
    if compact and inst.startswith("antigravity_gemini_"):
        inst = "agy_" + inst.removeprefix("antigravity_gemini_")
    elif compact and inst.startswith("antigravity_"):
        inst = "agy_" + inst.removeprefix("antigravity_")
    if omit_all and pool == "all":
        return inst
    return f"{inst} · {pool}"


def quota_pool_entries(report: QuotaReport | None, win_filter: str = "all") -> list[QuotaPoolEntry]:
    """Merge fits, collecting pools, and headroom into provider-clustered rows."""
    if report is None:
        return []
    fits_by_key = {(f.instance_id, f.pool, f.win): f for f in report.fits}
    collecting_by_key = {(inst, pool, win): rows for inst, pool, win, rows in report.collecting}
    headroom_by_key = {(h.instance_id, h.pool, h.win): h for h in report.headroom}

    all_keys = set(fits_by_key) | set(collecting_by_key) | set(headroom_by_key)
    if win_filter in ("5h", "weekly"):
        all_keys = {k for k in all_keys if k[2] == win_filter}

    pool_ranks = {"gemini": 0, "all": 0, "argon": 1, "3p": 2}

    def sort_key(key: PoolKey) -> tuple[int, int, str, int, int, str]:
        inst, pool, win = key
        fam = _provider_family(inst)
        provider_rank = 0 if fam == "Antigravity" else 1 if fam == "Claude" else 2
        has_fit = 0 if key in fits_by_key else 1
        return (provider_rank, has_fit, inst, pool_ranks.get(pool, 3), 0 if win == "5h" else 1, pool)

    entries: list[QuotaPoolEntry] = []
    for key in sorted(all_keys, key=sort_key):
        entries.append(
            QuotaPoolEntry(
                key=key,
                instance_id=key[0],
                pool=key[1],
                win=key[2],
                fit=fits_by_key.get(key),
                collecting_rows=collecting_by_key.get(key),
                headroom=headroom_by_key.get(key),
            )
        )
    return entries


def _blocks_style(blocks_at: datetime, now: datetime) -> str:
    delta = (blocks_at - now).total_seconds()
    return "bold red" if delta < 7200 else "bold yellow"


def _left_cell(entry: QuotaPoolEntry) -> Text:
    """Estimated tokens left for the busiest well-fitted model in the pool."""
    hr, fit = entry.headroom, entry.fit
    if hr is None or fit is None or fit.r2 <= 0:
        return Text("—", style="dim")
    for model in sorted(fit.models, key=lambda m: m.tokens, reverse=True):
        _dollars, tokens = hr.left.get(model.model, (None, None))
        if model.confidence in ("medium", "high") and tokens is not None:
            cell = Text(f"~{format_tokens(tokens)} ")
            cell.append(short_model(model.model), style="dim")
            return cell
    return Text("—", style="dim")


def quota_summary_lines(report: QuotaReport | None, provider: str, width: int, now: datetime) -> list[Text]:
    """One row per pool with a live reading: used share, reset, burn rate, forecast block, tokens left.

    Columns drop from the right (left, burn, blocks) until the table fits ``width``.
    """
    # Pools with nothing used and no burn add rows without telling anything.
    entries = [entry for entry in quota_pool_entries(report)
               if entry.headroom is not None and entry.headroom.resets_at > now
               and (entry.headroom.used > 0 or entry.headroom.burn_per_hour)
               and (provider == "all" or _provider_family(entry.instance_id).lower() == provider)]
    if not entries:
        return []
    labels = [_pool_base_label(e.instance_id, e.pool, compact=True, omit_all=True) for e in entries]
    name_w = min(28, max(len(label) for label in labels) + 2)
    left = [_left_cell(e) for e in entries]
    show_left = any(cell.plain != "—" for cell in left)
    for show_burn, show_blocks, show_left in ((True, True, show_left), (True, True, False),
                                               (False, True, False), (False, False, False)):
        need = name_w + 4 + 13 + 9 + (9 if show_burn else 0) + (13 if show_blocks else 0)
        need += (max(cell.cell_len for cell in left) + 2) if show_left else 0
        if need <= width:
            break
    table = Table(box=None, expand=True, padding=(0, 1), pad_edge=False, show_edge=False,
                  header_style="dim", show_header=False)
    table.add_column("Pool", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Win", no_wrap=True)
    table.add_column("Used", no_wrap=True)
    table.add_column("Resets", justify="right", no_wrap=True)
    if show_burn:
        table.add_column("Burn", justify="right", no_wrap=True)
    if show_blocks:
        table.add_column("Blocks", justify="right", no_wrap=True)
    if show_left:
        table.add_column("Left", justify="right", no_wrap=True)
    for entry, label, left_cell in zip(entries, labels, left):
        hr: Headroom = entry.headroom
        family = _provider_family(entry.instance_id)
        name = Text("● ", style=PROVIDER_STYLES.get(family, "dim"))
        name.append(label, style="bold")
        used = Text(f"{hr.used * 100:.3g}%".rjust(5), style=_limit_color(hr.used))
        used.append(" ")
        used.append_text(limit_bar(hr.used, 6))
        resets = Text(f"resets {format_countdown((hr.resets_at - now).total_seconds())}", style="dim")
        cells = [name, Text("wk" if entry.win == "weekly" else entry.win, style="cyan" if entry.win == "5h" else "dim"),
                 used, resets]
        if show_burn:
            cells.append(Text(f"{hr.burn_per_hour * 100:.2g}%/h") if hr.burn_per_hour is not None
                         else Text("—", style="dim"))
        if show_blocks:
            cells.append(Text(f"blocks {hr.blocks_at.astimezone(now.tzinfo):%a %H:%M}",
                              style=_blocks_style(hr.blocks_at, now))
                         if hr.blocks_at is not None and now < hr.blocks_at < hr.resets_at
                         else Text(""))
        if show_left:
            cells.append(left_cell)
        table.add_row(*cells)
    return renderable_lines(table, width)
