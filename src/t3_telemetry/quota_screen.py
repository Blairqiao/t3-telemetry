"""Account quota report body and frame."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.quota_fit import Headroom, ModelFit, PoolFit
from t3_telemetry.quota_report import QuotaReport, format_quota_cost, format_quota_tokens
from t3_telemetry.screen_common import _fit
from t3_telemetry.tui import NavigationState, table_geometry, window_start
from t3_telemetry.ui import (
    PROVIDER_STYLES,
    SELECTED_ROW_STYLE,
    _limit_color,
    activity_range_label,
    boxed,
    format_countdown,
    format_tokens,
    limit_bar,
    magnitude_text,
    renderable_lines,
    section_rule,
    short_model,
    wrap_cells,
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


def _percent(fraction: float | None) -> str:
    return "—" if fraction is None else f"{fraction * 100:.3g}%"


def _pool_base_label(instance_id: str, pool: str, compact: bool = False, *, omit_all: bool = False) -> str:
    inst = instance_id
    if compact and inst.startswith("antigravity_gemini_"):
        inst = "agy_" + inst.removeprefix("antigravity_gemini_")
    elif compact and inst.startswith("antigravity_"):
        inst = "agy_" + inst.removeprefix("antigravity_")
    if omit_all and pool == "all":
        return inst
    return f"{inst} · {pool}"


def _pool_label(instance_id: str, pool: str, win: str, compact: bool = False) -> str:
    return f"{_pool_base_label(instance_id, pool, compact=compact)} · {win}"


def quota_pool_entries(report: QuotaReport | None, win_filter: str = "all", *, instance_id: str | None = None) -> list[QuotaPoolEntry]:
    """Merge fits, collecting pools, and headroom into provider-clustered rows."""
    if report is None:
        return []
    fits_by_key = {(f.instance_id, f.pool, f.win): f for f in report.fits}
    collecting_by_key = {(inst, pool, win): rows for inst, pool, win, rows in report.collecting}
    headroom_by_key = {(h.instance_id, h.pool, h.win): h for h in report.headroom}

    all_keys = set(fits_by_key) | set(collecting_by_key) | set(headroom_by_key)
    if instance_id is not None:
        all_keys = {k for k in all_keys if k[0] == instance_id}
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


def _proportional_text(proportional: bool | None, *, short: bool = False) -> Text:
    if proportional is True:
        return Text("yes" if not short else "=API$", style="bold green")
    if proportional is False:
        return Text("no (tiered)" if not short else "≠API$", style="bold yellow")
    return Text("— (need ≥2 models)" if not short else "", style="dim")


def _r2_style(r2: float) -> str:
    if r2 < 0:
        return "bold red"
    if r2 >= 0.7:
        return "green"
    return ""


def _r2_label(r2: float) -> str:
    if r2 >= 0.7:
        return "good"
    if r2 >= 0.3:
        return "fair"
    return "noisy"


def _blocks_style(blocks_at: datetime, now: datetime) -> str:
    delta = (blocks_at - now).total_seconds()
    return "bold red" if delta < 7200 else "bold yellow"


def _local_stamp(stamp: datetime | None, now: datetime) -> str:
    if stamp is None:
        return "—"
    return stamp.astimezone(now.tzinfo).strftime("%m-%d %H:%M")


def _build_pools_table(
    entries: list[QuotaPoolEntry],
    selected_key: PoolKey | None,
    focused: bool,
    show_header: bool,
    width: int,
    now: datetime,
    *,
    account_scoped: bool = False,
) -> Table:
    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        show_header=show_header,
        pad_edge=False,
        show_edge=False,
        header_style="dim",
    )
    show_provider = width >= 92 and not account_scoped
    show_burn = width >= 92
    show_blocks = width >= 76
    bar_w = 8 if width >= 126 else 4 if account_scoped and width < 66 else 6
    compact_names = width < 130

    if show_provider:
        table.add_column("Provider", no_wrap=True)
    table.add_column("Pool", ratio=2, min_width=10 if account_scoped else None,
                     no_wrap=True, overflow="ellipsis")
    table.add_column("Win", justify="left", no_wrap=True)
    table.add_column("Used", justify="left", no_wrap=True)
    table.add_column("Resets", justify="right", no_wrap=True)
    if show_burn:
        table.add_column("Burn/h", justify="right", no_wrap=True)
    if show_blocks:
        table.add_column("Blocks", justify="right", no_wrap=True)
    table.add_column("Fit", justify="right", no_wrap=True)

    last_fam: str | None = None
    for entry in entries:
        is_sel = entry.key == selected_key
        highlighted = is_sel and focused
        fam = _provider_family(entry.instance_id)
        fam_style = PROVIDER_STYLES.get(fam, "dim")
        dot_style = "" if highlighted else fam_style

        prov_cell = Text(no_wrap=True)
        if fam != last_fam:
            prov_cell.append(fam, style="" if highlighted else f"bold {fam_style}")
            last_fam = fam

        name = Text(no_wrap=True)
        name.append("▶ " if is_sel else "  ", style="bold" if highlighted else "bold cyan")
        name.append("● ", style=dot_style)
        label = (entry.pool if account_scoped else
                 _pool_base_label(entry.instance_id, entry.pool, compact=compact_names, omit_all=show_provider))
        name.append(label, style="" if highlighted else ("bold" if entry.fit else "dim"))

        win_label = "wk" if entry.win == "weekly" and width < 126 else entry.win
        win_cell = Text(win_label, style="" if highlighted else ("cyan" if entry.win == "5h" else "dim"))

        hr = entry.headroom
        if hr is not None:
            pct = f"{hr.used * 100:.3g}%".rjust(5)
            used_cell = Text(no_wrap=True)
            used_cell.append(pct, style="" if highlighted else _limit_color(hr.used))
            used_cell.append(" ")
            bar = limit_bar(hr.used, bar_w)
            if highlighted:
                used_cell.append(bar.plain)
            else:
                used_cell.append_text(bar)

            secs = (hr.resets_at - now).total_seconds()
            resets_cell = Text(format_countdown(secs) if secs > 0 else "reset", style="" if highlighted else "dim")

            if hr.burn_per_hour is not None:
                burn_cell = Text(f"{hr.burn_per_hour * 100:.3g}%/h")
            else:
                burn_cell = Text("—", style="" if highlighted else "dim")

            if hr.blocks_at is not None:
                blocks_cell = Text(
                    _local_stamp(hr.blocks_at, now),
                    style="" if highlighted else _blocks_style(hr.blocks_at, now),
                )
            else:
                blocks_cell = Text("—", style="" if highlighted else "dim")
        else:
            used_cell = Text("  —  " + "░" * bar_w, style="" if highlighted else "dim")
            resets_cell = Text("—", style="" if highlighted else "dim")
            burn_cell = Text("—", style="" if highlighted else "dim")
            blocks_cell = Text("—", style="" if highlighted else "dim")

        if entry.fit is not None:
            fit = entry.fit
            fit_cell = Text(no_wrap=True)
            fit_cell.append(f"{fit.rows}r")
            if width >= 84:
                fit_cell.append(" · ", style="" if highlighted else "dim")
                fit_cell.append(f"R² {fit.r2:.2g}", style="" if highlighted else _r2_style(fit.r2))
            prop = _proportional_text(fit.proportional, short=True)
            if prop.plain:
                fit_cell.append(" · ", style="" if highlighted else "dim")
                if highlighted:
                    fit_cell.append(prop.plain)
                else:
                    fit_cell.append_text(prop)
        else:
            rows = entry.collecting_rows or 0
            fit_text = "idle (no Δ)" if rows >= 5 else f"collecting ({rows}/5)"
            if account_scoped and width < 66:
                fit_text = "idle" if rows >= 5 else f"{rows}/5 rows"
            fit_cell = Text(fit_text, style="" if highlighted else "dim")

        cells: list[Text] = (
            [prov_cell, name, win_cell, used_cell, resets_cell]
            if show_provider
            else [name, win_cell, used_cell, resets_cell]
        )
        if show_burn:
            cells.append(burn_cell)
        if show_blocks:
            cells.append(blocks_cell)
        cells.append(fit_cell)
        table.add_row(*cells, style=SELECTED_ROW_STYLE if highlighted else "")
    return table


def _conf_style(confidence: str) -> str:
    if confidence == "high":
        return "bold green"
    if confidence == "medium":
        return "cyan"
    return "dim"


def _relative_style(relative: float | None) -> str:
    if relative is None:
        return "dim"
    if abs(relative - 1.0) < 0.005:
        return "bold cyan"
    if relative >= 3.0:
        return "yellow"
    return ""


def _build_models_table(
    fit: PoolFit,
    models: list[ModelFit],
    headroom: Headroom | None,
    instance_id: str,
    width: int,
    expanded: bool,
) -> Table:
    visible_models = [m for m in models if expanded or m.confidence in ("medium", "high")]
    show_implied = expanded and any(m.implied_price for m in visible_models)
    use_short_names = width < 82

    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        show_header=True,
        pad_edge=False,
        show_edge=False,
        header_style="dim",
    )
    table.add_column("Model", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Tok / 1%", justify="right", no_wrap=True)
    table.add_column("Tok / 100%", justify="right", no_wrap=True)
    table.add_column("Cost / 100%", justify="right", no_wrap=True)
    table.add_column("rel/tok", justify="right", no_wrap=True)
    if expanded:
        table.add_column("quota/$1", justify="right", no_wrap=True)
    if show_implied:
        table.add_column("$/1M in/out", justify="right", no_wrap=True)
    table.add_column("est. left", justify="right", no_wrap=True)
    table.add_column("conf.", justify="right", no_wrap=True)

    for model in visible_models:
        fam = _provider_family(instance_id, model.model)
        m_name = Text(no_wrap=True)
        m_name.append("● ", style=PROVIDER_STYLES.get(fam, "dim"))
        label = short_model(model.model) if use_short_names else model.model
        m_name.append(label, style="dim" if model.confidence == "low" else "bold")

        rel_str = "—" if model.relative is None else f"{model.relative:.3g}×"
        rel_cell = Text(rel_str, style=_relative_style(model.relative))

        per_dollar_cell = Text(
            _percent(model.per_dollar.value if model.per_dollar else None),
            style="dim" if model.per_dollar is None else "",
        )
        cost_str = format_quota_cost(fit, model, 1.0)
        cost_cell = Text(cost_str, style="dim" if cost_str == "—" else "")

        left_cell = Text("—", style="dim")
        if headroom is not None and model.model in headroom.left:
            _dollars, tokens = headroom.left[model.model]
            if tokens is not None:
                left_cell = Text(no_wrap=True)
                left_cell.append_text(magnitude_text(format_tokens(tokens)))

        row_cells = [
            m_name,
            Text(format_quota_tokens(fit, model, 0.01)),
            Text(format_quota_tokens(fit, model, 1.0)),
            cost_cell,
            rel_cell,
        ]
        if expanded:
            row_cells.append(per_dollar_cell)
        if show_implied:
            price = model.implied_price or {}
            imp = " / ".join(f"{price[k]:.3g}" if k in price else "—" for k in ("input", "output")) if price else "—"
            row_cells.append(Text(imp, style="" if price else "dim"))
        row_cells.append(left_cell)
        row_cells.append(Text(model.confidence, style=_conf_style(model.confidence)))
        table.add_row(*row_cells)

        if expanded and model.confidence != "high" and model.per_dollar is not None:
            table.add_row(
                Text("  10–90% range", style="dim"),
                "",
                "",
                "",
                "",
                Text(f"{_percent(model.per_dollar.low)}–{_percent(model.per_dollar.high)}", style="dim"),
            )

    return table


def _model_fit_lines(
    fit: PoolFit, models: list[ModelFit], headroom: Headroom | None,
    instance: str, width: int, expanded: bool,
) -> list[Text]:
    if width >= 66:
        return renderable_lines(_build_models_table(fit, models, headroom, instance, width, expanded), width)
    lines = []
    for model in models:
        if not expanded and model.confidence not in ("medium", "high"):
            continue
        relative = f"{model.relative:.3g}×" if model.relative is not None else "—"
        lines.append(Text(f"{model.model} · {model.confidence} confidence", style="bold"))
        metrics = [
            f"Tokens/1% {format_quota_tokens(fit, model, 0.01)} · Tokens/100% {format_quota_tokens(fit, model, 1.0)}",
            f"Cost/100% {format_quota_cost(fit, model, 1.0)} · Relative/token {relative}",
        ]
        if headroom and model.model in headroom.left:
            dollars, tokens = headroom.left[model.model]
            left_tokens = format_tokens(tokens) if tokens is not None else "—"
            left_cost = f"${dollars:,.2f}" if dollars is not None else "—"
            metrics.append(f"Est. left {left_tokens} tokens · {left_cost} API")
        if expanded:
            rate = model.per_dollar
            if rate is not None:
                metrics.append(f"Quota/$1 {_percent(rate.value)} · 10–90% {_percent(rate.low)}–{_percent(rate.high)}")
            if model.implied_price:
                prices = " · ".join(f"{kind} ${price:.3g}" for kind, price in model.implied_price.items())
                metrics.append(f"Implied $/1M {prices}")
        for metric in metrics:
            lines.extend(Text(part, style="dim") for part in wrap_cells(metric, width))
    return lines


def _pool_detail_lines(entry: QuotaPoolEntry, width: int, expanded: bool, now: datetime) -> list[Text]:
    lines: list[Text] = []
    hr = entry.headroom
    if hr is not None:
        secs = (hr.resets_at - now).total_seconds()
        countdown = format_countdown(secs) if secs > 0 else "reset"

        def _make_hr(full_reset: bool) -> Text:
            h_line = Text(no_wrap=True)
            h_line.append("Headroom  ", style="dim")
            h_line.append(f"{hr.used * 100:.3g}% ", style=_limit_color(hr.used))
            h_line.append_text(limit_bar(hr.used, 10))
            if full_reset:
                h_line.append(f"  resets {_local_stamp(hr.resets_at, now)} ({countdown})", style="dim")
            else:
                h_line.append(f"  resets {countdown}", style="dim")
            if hr.burn_per_hour is not None and width >= 66:
                h_line.append("  burn ", style="dim")
                h_line.append(f"{hr.burn_per_hour * 100:.3g}%/h")
            if hr.blocks_at is not None and width >= 66:
                h_line.append("  blocks ", style="dim")
                h_line.append(_local_stamp(hr.blocks_at, now), style=_blocks_style(hr.blocks_at, now))
            return h_line

        h_line = _make_hr(True)
        if h_line.cell_len > width:
            h_line = _make_hr(False)
        lines.append(_fit(h_line, width))
        if width < 66:
            projection = []
            if hr.burn_per_hour is not None:
                projection.append(f"Burn {hr.burn_per_hour:.2%}/h")
            if hr.blocks_at is not None:
                projection.append(f"Blocks {_local_stamp(hr.blocks_at, now)}")
            if projection:
                lines.extend(Text(part) for part in wrap_cells(" · ".join(projection), width))
    else:
        lines.append(_fit(Text("Headroom  no active quota reading", style="dim"), width))

    fit = entry.fit
    if fit is None:
        rows = entry.collecting_rows or 0
        if rows >= 5:
            lines.append(
                _fit(
                    Text(f"Fit       idle — {rows} intervals recorded with 0% quota change", style="dim"),
                    width,
                )
            )
            lines.append(Text())
            lines.append(
                _fit(
                    Text("A model fit appears once this pool records non-zero quota usage.", style="dim italic"),
                    width,
                )
            )
        else:
            lines.append(
                _fit(
                    Text(f"Fit       collecting ({rows} of 5 intervals with usage deltas)", style="dim"),
                    width,
                )
            )
            lines.append(Text())
            lines.append(
                _fit(
                    Text("Keep t3-top open or run t3-top --quota-poll to record quota readings.", style="dim italic"),
                    width,
                )
            )
        return lines

    f_line = Text(no_wrap=True)
    f_line.append("Fit       ", style="dim")
    f_line.append(f"{fit.rows} intervals · ")
    f_line.append(f"R² {fit.r2:.3g} ({_r2_label(fit.r2)})", style=_r2_style(fit.r2))
    f_line.append(" · matches API price: ", style="dim")
    f_line.append_text(_proportional_text(fit.proportional))
    if fit.reference_per_dollar is not None and width >= 104:
        f_line.append(f" · ref {_percent(fit.reference_per_dollar)}/$1", style="dim")
    if width < 66:
        lines.extend(Text(part) for part in wrap_cells(f_line.plain, width))
    else:
        lines.append(_fit(f_line, width))
    if fit.r2 <= 0:
        score = "R² < 0" if fit.r2 < 0 else "R² = 0"
        lines.append(
            _fit(
                Text(f"Token estimates unavailable · {score}. A flat average fits as well or better.", style="dim"),
                width,
            )
        )

    lines.append(Text())
    has_models = any(expanded or m.confidence in ("medium", "high") for m in fit.models)
    if has_models:
        lines.extend(_model_fit_lines(fit, fit.models, hr, entry.instance_id, width, expanded))
        lines.append(Text())
        lines.append(
            _fit(
                Text("Token estimates use this window’s observed mix, including cached tokens.", style="dim"),
                width,
            )
        )
    else:
        lines.append(Text("No models with medium/high confidence. Press M for details.", style="dim italic"))

    has_cross = any(expanded or m.confidence in ("medium", "high") for m in fit.cross)
    if has_cross:
        lines.append(Text())
        lines.append(section_rule("Cross-pool check", width))
        lines.extend(_model_fit_lines(fit, fit.cross, hr, entry.instance_id, width, expanded))

    if expanded and (fit.models or fit.cross):
        lines.append(Text())
        lines.append(section_rule("Per-token-kind rates (quota / 1M tok)", width))
        kind_labels = (
            ("input", "in"),
            ("cache_read", "cache_r"),
            ("cache_write", "cache_w"),
            ("output", "out"),
        )
        for model in [*fit.models, *fit.cross]:
            fam = _provider_family(entry.instance_id, model.model)
            row = Text(no_wrap=True)
            row.append("● ", style=PROVIDER_STYLES.get(fam, "dim"))
            row.append(short_model(model.model), style="bold")
            row.append(f" ({format_tokens(model.tokens)} tok)", style="dim")
            parts = [
                f"{label} {_percent(model.per_mtok[k].value)}"
                for k, label in kind_labels
                if k in model.per_mtok
            ]
            if parts:
                row.append("  " + " · ".join(parts))
            else:
                row.append("  no per-kind split", style="dim")
            if row.cell_len > width:
                lines.extend(Text(part) for part in wrap_cells(row.plain, width))
            else:
                lines.append(row)

    return lines


def _quota_body(
    report: QuotaReport | None,
    nav: NavigationState,
    inner_height: int,
    inner_width: int,
    now: datetime,
    *,
    refreshing: bool = False,
) -> list[Text]:
    def finish(lines: list[Text]) -> list[Text]:
        result = list(lines[:inner_height])
        result.extend(Text() for _ in range(max(0, inner_height - len(result))))
        for line in result:
            _fit(line, inner_width)
            line.pad_right(max(0, inner_width - line.cell_len))
        return result

    if report is None:
        message = "Building quota efficiency report…" if refreshing else "Quota report unavailable"
        return finish(boxed([Text(message, style="italic")], inner_width, title="Quota",
                            focused=True, height=inner_height))

    entries = quota_pool_entries(report, nav.quota_win, instance_id=nav.quota_account)
    if not entries:
        all_entries = quota_pool_entries(report, "all", instance_id=nav.quota_account)
        if all_entries and nav.quota_win != "all":
            msg = [
                Text(f"No {nav.quota_win} pools recorded.", style="italic"),
                Text("Press A/D to switch back to all windows.", style="dim"),
            ]
            nav.sync_quota_pools([])
            return finish(boxed(msg, inner_width, title="Pools", note=nav.quota_win, focused=True, height=inner_height))
        empty = [
            Text("No quota readings recorded yet.", style="italic"),
            Text("Keep t3-top open or run t3-top --quota-poll to start collecting.", style="dim"),
        ]
        nav.sync_quota_pools([])
        return finish(boxed(empty, inner_width, title="Quota", focused=True, height=inner_height))

    nav.sync_quota_pools([e.key for e in entries])
    keys = [e.key for e in entries]
    sel_idx = keys.index(nav.quota_pool_key) if nav.quota_pool_key in keys else 0
    selected_entry = entries[sel_idx]

    pools_target = min(max(5, len(entries) + 3), max(6, inner_height * 3 // 5))
    pools_height = min(pools_target, max(5, inner_height - 10))
    detail_height = max(2, inner_height - pools_height)

    pools_inner_w = max(1, inner_width - 4)
    header_rows, data_rows = table_geometry(max(0, pools_height - 2))
    start = window_start(len(entries), sel_idx, nav.quota_pool_scroll, max(1, data_rows))
    nav.quota_pool_scroll = start
    window = entries[start : start + data_rows]

    pools_focused = nav.quota_focus == "pools"
    table = _build_pools_table(
        window,
        selected_entry.key,
        pools_focused,
        header_rows > 0,
        pools_inner_w,
        now,
        account_scoped=nav.quota_account is not None,
    )
    pools_lines = renderable_lines(table, pools_inner_w)

    fitted_count = sum(1 for e in entries if e.fit is not None)
    collecting_count = len(entries) - fitted_count
    pools_note = f"{activity_range_label(start, len(window), len(entries))} · {nav.quota_win}"
    if refreshing:
        pools_note += " · refreshing…"
    pools_footer = f"{fitted_count} fitted · {collecting_count} collecting"
    if report.unmapped_steps:
        pools_footer += f" · {report.unmapped_steps:,} unmapped steps"

    top_box = boxed(
        pools_lines,
        inner_width,
        title="Pools",
        note=pools_note,
        footer=pools_footer,
        focused=pools_focused,
        height=pools_height,
    )

    detail_inner_w = max(1, inner_width - 4)
    detail_body_h = max(0, detail_height - 2)
    detail_all = _pool_detail_lines(selected_entry, detail_inner_w, nav.quota_expanded, now)
    max_scroll = max(0, len(detail_all) - detail_body_h)
    nav.quota_max_detail_scroll = max_scroll
    scroll = min(nav.quota_detail_scroll, max_scroll)
    nav.quota_detail_scroll = scroll
    visible_detail = detail_all[scroll : scroll + detail_body_h]

    detail_title = (f"{selected_entry.pool} · {selected_entry.win}" if nav.quota_account else
                    _pool_label(selected_entry.instance_id, selected_entry.pool, selected_entry.win))
    if selected_entry.fit is not None:
        fit = selected_entry.fit
        detail_note = f"lag {fit.lag_seconds:g}s · leak {_percent(fit.leak_per_hour.value)}/h"
        if fit.precise:
            detail_note += " · precise"
    else:
        rows = selected_entry.collecting_rows or 0
        detail_note = "idle · 0% delta" if rows >= 5 else f"collecting · {rows}/5 rows"

    detail_footer = ""
    if max_scroll > 0:
        detail_footer = f"lines {scroll + 1}–{scroll + len(visible_detail)} of {len(detail_all)}"
    elif nav.quota_expanded:
        detail_footer = "expanded · M compact"
    else:
        detail_footer = "M details"

    bot_box = boxed(
        visible_detail,
        inner_width,
        title=detail_title,
        note=detail_note,
        footer=detail_footer,
        focused=not pools_focused,
        height=detail_height,
    )

    return finish([*top_box, *bot_box])


def quota_frame(
    report: QuotaReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    *,
    now: datetime | None = None,
    refreshing: bool = False,
) -> tuple[Text, Panel]:
    inner_height = max(1, height - 4)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()

    body_panel = Panel(
        Group(*_quota_body(report, nav, inner_height, inner_width, today, refreshing=refreshing)),
        title=Text(f" Home › Limits › {nav.quota_account_label or 'Quota'} ", style="bold cyan"),
        title_align="left",
        box=box.ROUNDED,
        expand=True,
    )

    suffix = f"{today:%a} {today.day} {today:%b}"
    parts: list[Text] = [Text("t3-top", style="bold cyan"), Text("Quota", style="bold")]
    if report is not None:
        entries = quota_pool_entries(report, instance_id=nav.quota_account)
        parts.append(Text(f"{report.days}d lookback", style="dim"))
        parts.append(Text(f"{sum(e.fit is not None for e in entries)} fitted · {sum(e.fit is None for e in entries)} collecting"))
        if report.unmapped_steps:
            parts.append(Text(f"{report.unmapped_steps:,} unmapped", style="dim"))
        parts.append(Text(f"as of {report.generated_at.astimezone(today.tzinfo):%H:%M:%S}", style="dim"))
    elif refreshing:
        parts.append(Text("building…", style="dim italic"))

    while True:
        header = Text(no_wrap=True)
        for i, part in enumerate(parts):
            if i:
                header.append("  ·  ", style="dim")
            header.append_text(part)
        if header.cell_len + 2 + len(suffix) <= width or len(parts) <= 1:
            break
        parts.pop()
    if header.cell_len + 2 + len(suffix) <= width:
        header.append(" " * (width - header.cell_len - len(suffix)))
        header.append(suffix, style="dim")
    else:
        header.truncate(width, overflow="ellipsis")
        header.pad_right(max(0, width - header.cell_len))
    return header, body_panel
