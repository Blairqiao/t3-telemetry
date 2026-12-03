"""Dedicated Quota overview page: 5-hour and weekly quota capacity, cost, tokens left, and relative model usage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from t3_telemetry.limits import LimitRow
from t3_telemetry.providers import provider_family
from t3_telemetry.quota_fit import Headroom, ModelFit, PoolFit
from t3_telemetry.quota_report import QuotaReport, format_quota_cost, format_quota_tokens
from t3_telemetry.reasoning_report import ReasoningReport
from t3_telemetry.screen_common import _fit
from t3_telemetry.tui import NavigationState
from t3_telemetry.ui import (
    HEADER_SEP,
    PROVIDER_STYLES,
    ROW_POINTER,
    _PERIOD_COST_STYLE,
    SELECTED_ROW_STYLE,
    boxed,
    format_tokens,
    header_right_badge,
    magnitude_text,
    provider_shape,
    renderable_lines,
    section_rule,
    short_model,
)

PoolKey = tuple[str, str, str]
QuotaModelKey = tuple[str, str, str, str]  # (instance_id, pool, win, model)

_WIN_TITLES = {"5h": "5-hour quota", "weekly": "Weekly quota"}
_WIN_LABELS = {"all": "5h · weekly", "5h": "5-hour", "weekly": "weekly"}


@dataclass(frozen=True, slots=True)
class QuotaPoolEntry:
    key: PoolKey
    instance_id: str
    pool: str
    win: str
    fit: PoolFit | None = None
    collecting_rows: int | None = None
    headroom: Headroom | None = None


_provider_family = provider_family


def _pool_base_label(
    instance_id: str,
    pool: str,
    compact: bool = False,
    *,
    omit_all: bool = False,
    account_labels: Mapping[str, str] | None = None,
) -> str:
    if account_labels and instance_id in account_labels:
        inst = account_labels[instance_id]
    elif instance_id == "claudeAgent":
        inst = "Claude"
    elif instance_id == "codex":
        inst = "Codex"
    elif compact and instance_id.startswith("antigravity_gemini_"):
        inst = "agy_" + instance_id.removeprefix("antigravity_gemini_")
    elif compact and instance_id.startswith("antigravity_"):
        inst = "agy_" + instance_id.removeprefix("antigravity_")
    elif instance_id.startswith("antigravity_gemini_"):
        inst = "Gemini - " + instance_id.removeprefix("antigravity_gemini_").replace("_", " ").title()
    else:
        inst = instance_id
    if omit_all and pool == "all":
        return inst
    return f"{inst} · {pool}"


def quota_pool_entries(
    report: QuotaReport | None,
    win_filter: str = "all",
    *,
    provider: str = "all",
) -> list[QuotaPoolEntry]:
    """Merge fits, collecting pools, and headroom into provider-clustered rows."""
    if report is None:
        return []
    fits_by_key = {(f.instance_id, f.pool, f.win): f for f in report.fits}
    collecting_by_key = {(inst, pool, win): rows for inst, pool, win, rows in report.collecting}
    headroom_by_key = {(h.instance_id, h.pool, h.win): h for h in report.headroom}

    all_keys = set(fits_by_key) | set(collecting_by_key) | set(headroom_by_key)
    if win_filter in ("5h", "weekly"):
        all_keys = {k for k in all_keys if k[2] == win_filter}
    if provider != "all":
        all_keys = {k for k in all_keys if _provider_family(k[0]).lower() == provider}

    pool_ranks = {"gemini": 0, "all": 0, "3p": 1}

    def sort_key(key: PoolKey) -> tuple[int, int, str, int, int, str]:
        inst, pool, win = key
        fam = _provider_family(inst)
        provider_rank = 0 if fam == "Antigravity" else 1 if fam == "Claude" else 2
        has_fit = 0 if key in fits_by_key else 1
        return (provider_rank, has_fit, inst, pool_ranks.get(pool, 2), 0 if win == "5h" else 1, pool)

    return [
        QuotaPoolEntry(
            key=key,
            instance_id=key[0],
            pool=key[1],
            win=key[2],
            fit=fits_by_key.get(key),
            collecting_rows=collecting_by_key.get(key),
            headroom=headroom_by_key.get(key),
        )
        for key in sorted(all_keys, key=sort_key)
    ]


def quota_model_keys_for_entries(
    entries: list[QuotaPoolEntry],
    windows: Sequence[str],
    *,
    expanded: bool,
) -> list[QuotaModelKey]:
    provider_ranks = {"Antigravity": 0, "Claude": 1, "Codex": 2}
    families_present = {_provider_family(e.instance_id) for e in entries}
    ordered_families = sorted(families_present, key=lambda f: (provider_ranks.get(f, 99), f))
    keys: list[QuotaModelKey] = []
    for family in ordered_families:
        fam_entries = [e for e in entries if _provider_family(e.instance_id) == family]
        for win in windows:
            win_entries = [e for e in fam_entries if e.win == win]
            for entry in win_entries:
                fit = entry.fit
                if fit is not None and fit.r2 > 0:
                    models = list(fit.models) if expanded else [m for m in fit.models if m.confidence in ("medium", "high")]
                elif fit is not None and expanded:
                    models = list(fit.models)
                else:
                    models = []
                for m in models:
                    keys.append((entry.instance_id, entry.pool, entry.win, m.model))
    return keys


def _relative_text(relative: float | None, *, dimmed: bool = False) -> Text:
    if relative is None:
        return Text("—", style="dim")
    label = f"{relative:.2f}×"
    if dimmed:
        return Text(label, style="dim")
    if abs(relative - 1.0) < 0.005:
        style = "bold cyan"
    elif relative < 0.95:
        style = "green"
    elif relative >= 3.0:
        style = "red"
    elif relative >= 1.5:
        style = "yellow"
    else:
        style = ""
    return Text(label, style=style)


def _cost_text(cost_str: str, *, dimmed: bool = False) -> Text:
    if cost_str in ("—", "unpriced"):
        return Text(cost_str, style="dim")
    return Text(cost_str, style="dim" if dimmed else _PERIOD_COST_STYLE)


def _tokens_text(tok_str: str, *, dimmed: bool = False) -> Text:
    if tok_str == "—":
        return Text("—", style="dim")
    if dimmed:
        return Text(tok_str, style="dim")
    return magnitude_text(tok_str)


def _remaining_str(entry: QuotaPoolEntry, model: ModelFit, now: datetime, *, measure: str) -> str:
    hr, fit = entry.headroom, entry.fit
    if hr is None or fit is None or hr.resets_at <= now:
        return "—"
    remaining = max(0.0, 1.0 - hr.used)
    if measure == "usd":
        return format_quota_cost(fit, model, remaining)
    return format_quota_tokens(fit, model, remaining)


def _relative_usd(fit: PoolFit | None, model: ModelFit) -> float | None:
    if fit is None or fit.r2 <= 0 or model.unpriced or model.per_dollar is None or model.per_dollar.value <= 0:
        return None
    if model.per_dollar.low is not None and model.per_dollar.low <= 0:
        return None
    base_per_dollar = next(
        (
            m.per_dollar.value
            for m in fit.models
            if m.confidence != "low"
            and not m.unpriced
            and m.per_dollar is not None
            and m.per_dollar.value > 0
            and (m.per_dollar.low is None or m.per_dollar.low > 0)
            and m.relative is not None
            and abs(m.relative - 1.0) < 0.005
        ),
        fit.reference_per_dollar,
    )
    if base_per_dollar is None or base_per_dollar <= 0:
        return None
    return model.per_dollar.value / base_per_dollar


def _find_effort_entry(
    effort: ReasoningReport | None,
    provider: str,
    model_name: str,
    unit: str = "turn",
) -> ModelReasoningComparison | None:
    if effort is None:
        return None
    comparisons = effort.per_turn if unit == "turn" else effort.per_step
    candidates = [
        c for c in comparisons
        if (c.model == model_name or c.model.lower() == model_name.lower() or short_model(c.model) == short_model(model_name))
    ]
    if not candidates:
        return None
    fam_candidates = [c for c in candidates if _provider_family(c.provider) == _provider_family(provider)]
    for c in fam_candidates:
        if any(level.level != c.baseline_level and (level.cost_ratio is not None or level.total_ratio is not None) for level in c.levels):
            return c
    for c in candidates:
        if any(level.level != c.baseline_level and (level.cost_ratio is not None or level.total_ratio is not None) for level in c.levels):
            return c
    return fam_candidates[0] if fam_candidates else candidates[0]


def _effort_ratio_text(ratio: float) -> Text:
    color = "green" if ratio < 0.95 else "red" if ratio >= 1.5 else "yellow" if ratio > 1.05 else "grey70"
    return Text(f"{ratio:.2f}×", style=color)


def _model_effort_cell(
    effort: ReasoningReport | None,
    provider: str,
    model_name: str,
    *,
    measure: str = "tokens",
    unit: str = "turn",
) -> Text:
    entry = _find_effort_entry(effort, provider, model_name, unit=unit)
    if entry is None:
        return Text("—", style="dim")
    ratios = [
        ratio for level in entry.levels
        if level.level != entry.baseline_level
        and (ratio := level.cost_ratio if measure == "usd" else level.total_ratio) is not None
    ]
    if ratios:
        return _effort_ratio_text(max(ratios))
    if len(entry.levels) == 1:
        return Text(entry.levels[0].level, style="bold bright_white")
    if not entry.levels:
        return Text("—", style="dim")
    if not entry.has_baseline:
        return Text("no base", style="dim")
    if measure == "usd" and any(level.unpriced_samples > 0 for level in entry.levels):
        return Text("unpriced", style="dim")
    return Text("—", style="dim")


def _model_effort_levels_text(
    effort: ReasoningReport | None,
    provider: str,
    model_name: str,
    *,
    measure: str = "tokens",
    unit: str = "turn",
) -> Text | None:
    entry = _find_effort_entry(effort, provider, model_name, unit=unit)
    if entry is None or not entry.levels or len(entry.levels) <= 1:
        return None
    scale_label = "cost" if measure == "usd" else "tokens"
    scale_style = "dim green" if measure == "usd" else "dim cyan"
    parts = Text()
    parts.append("    effort (", style="dim")
    parts.append(scale_label, style=scale_style)
    parts.append("): ", style="dim")
    for i, level in enumerate(entry.levels):
        if i:
            parts.append(" · ", style="dim")
        is_base = level.level == entry.baseline_level
        ratio = level.cost_ratio if measure == "usd" else level.total_ratio
        parts.append(level.level, style="bold cyan" if is_base else "bold bright_white")
        if is_base:
            parts.append(" (base)", style="dim cyan")
        elif ratio is not None:
            parts.append(" ")
            parts.append_text(_effort_ratio_text(ratio))
    return parts


def _window_section_lines(
    entries: list[QuotaPoolEntry],
    width: int,
    now: datetime,
    *,
    expanded: bool,
    account_labels: Mapping[str, str] | None = None,
    effort: ReasoningReport | None = None,
    measure: str = "tokens",
    unit: str = "turn",
    selected_model_key: QuotaModelKey | None = None,
    expanded_model_keys: set[QuotaModelKey] | None = None,
) -> tuple[list[Text], int, int, dict[QuotaModelKey, int]]:
    """Build lines for one quota window (5h or weekly).

    Returns ``(lines, hidden_models, hidden_pools, model_line_indices)``.
    """
    hidden_models = 0
    hidden_pools = 0
    rows_to_render: list[tuple[QuotaPoolEntry, list[ModelFit], str | None]] = []

    for entry in entries:
        fit = entry.fit
        hr = entry.headroom
        live = hr is not None and hr.resets_at > now
        if fit is not None and fit.r2 > 0:
            if expanded:
                models = list(fit.models)
            else:
                models = [m for m in fit.models if m.confidence in ("medium", "high")]
            if models:
                if not expanded:
                    hidden_models += len(fit.models) - len(models)
                rows_to_render.append((entry, models, None))
            elif expanded:
                rows_to_render.append((entry, [], "no fitted models"))
            else:
                hidden_pools += 1
        elif fit is not None:
            # Weak fit (R² <= 0): show pool status when active or expanded.
            if expanded:
                rows_to_render.append((entry, list(fit.models), "weak fit"))
            elif live and hr.used > 0:
                rows_to_render.append((entry, [], "weak fit"))
            else:
                hidden_pools += 1
        else:
            if expanded:
                count = entry.collecting_rows or 0
                note = "idle" if count >= 5 else f"collecting ({count}/5)"
                rows_to_render.append((entry, [], note))
            else:
                hidden_pools += 1

    if not rows_to_render:
        return [], hidden_models, hidden_pools, {}

    compact_names = width < 76
    if width < 56:
        lines: list[Text] = []
        model_line_indices: dict[QuotaModelKey, int] = {}
        for entry, models, status_note in rows_to_render:
            fam = _provider_family(entry.instance_id)
            label = _pool_base_label(
                entry.instance_id, entry.pool, compact=True, omit_all=True, account_labels=account_labels
            )
            header = Text(no_wrap=True)
            header.append(f"{provider_shape(fam)} ", style=PROVIDER_STYLES.get(fam, "dim"))
            header.append(label, style="bold")
            if status_note:
                header.append(f"  ({status_note})", style="dim")
            lines.append(_fit(header, width))
            for model in models:
                m_key = (entry.instance_id, entry.pool, entry.win, model.model)
                is_selected = selected_model_key is not None and m_key == selected_model_key
                is_expanded = expanded_model_keys is not None and m_key in expanded_model_keys
                low = model.confidence == "low"
                rel = _relative_usd(entry.fit, model) if measure == "usd" else model.relative
                m_line = Text(f"{ROW_POINTER} " if is_selected else "  ", style="bold cyan" if is_selected else "", no_wrap=True)
                m_line.append(short_model(model.model), style="dim" if low else "bold")
                if low:
                    m_line.append(" (low)", style="dim")
                m_line.append("  ")
                m_line.append_text(_relative_text(rel, dimmed=low))
                fitted_m_line = _fit(m_line, width)
                if is_selected:
                    fitted_m_line.stylize(SELECTED_ROW_STYLE)
                model_line_indices[m_key] = len(lines)
                lines.append(fitted_m_line)

                cap_str = (
                    (format_quota_cost(entry.fit, model, 1.0) if measure == "usd" else format_quota_tokens(entry.fit, model, 1.0))
                    if entry.fit is not None else "—"
                )
                left_str = _remaining_str(entry, model, now, measure=measure)
                cap_text = _cost_text(cap_str, dimmed=low) if measure == "usd" else _tokens_text(cap_str, dimmed=low)
                left_text = _cost_text(left_str, dimmed=low) if measure == "usd" else _tokens_text(left_str, dimmed=low)

                stats = Text("    ", no_wrap=True)
                stats.append("100% ", style="dim")
                stats.append_text(cap_text)
                stats.append(" · left ", style="dim")
                stats.append_text(left_text)
                eff_cell = _model_effort_cell(effort, fam, model.model, measure=measure, unit=unit)
                if eff_cell.plain != "—":
                    scale_tag = "$" if measure == "usd" else "tok"
                    stats.append(" · eff", style="dim")
                    stats.append(f"({scale_tag}) ", style="dim green" if measure == "usd" else "dim cyan")
                    stats.append_text(eff_cell)
                fitted_stats = _fit(stats, width)
                if is_selected:
                    fitted_stats.stylize(SELECTED_ROW_STYLE)
                lines.append(fitted_stats)
                if is_expanded:
                    levels_line = _model_effort_levels_text(effort, fam, model.model, measure=measure, unit=unit)
                    if levels_line is None:
                        scale_label = "cost" if measure == "usd" else "tokens"
                        scale_style = "dim green" if measure == "usd" else "dim cyan"
                        levels_line = Text("    effort (", style="dim")
                        levels_line.append(scale_label, style=scale_style)
                        levels_line.append("): (no reasoning levels to compare)", style="dim")
                    lines.append(_fit(levels_line, width))
        return lines, hidden_models, hidden_pools, model_line_indices

    show_effort = width >= 66
    table = Table(
        box=None,
        expand=True,
        padding=(0, 1),
        pad_edge=False,
        show_edge=False,
        header_style="dim",
    )
    table.add_column("Pool / Model", ratio=2, no_wrap=True, overflow="ellipsis")
    if measure == "usd":
        table.add_column("Quota (100%)" if width >= 76 else "100% $", justify="right", no_wrap=True)
        table.add_column("Cost left" if width >= 76 else "Left", justify="right", no_wrap=True)
        table.add_column("Rel / $" if width >= 76 else "Rel", justify="right", no_wrap=True)
    else:
        table.add_column("Quota (100%)" if width >= 76 else "100% tok", justify="right", no_wrap=True)
        table.add_column("Tokens left" if width >= 76 else "Left", justify="right", no_wrap=True)
        table.add_column("Rel / tok" if width >= 76 else "Rel", justify="right", no_wrap=True)
    if show_effort:
        scale_tag = "$" if measure == "usd" else "tok"
        scale_style = "dim green" if measure == "usd" else "dim cyan"
        eff_hdr = Text("Effort ×" if width >= 80 else "Effort")
        eff_hdr.append(f" ({scale_tag})", style=scale_style)
        table.add_column(eff_hdr, justify="right", no_wrap=True)

    pad_cols = ("", "", "", "") if show_effort else ("", "", "")
    post_row_lines: dict[int, Text] = {}
    row_to_model_key: dict[int, QuotaModelKey] = {}
    row_index = 0
    for entry, models, status_note in rows_to_render:
        fam = _provider_family(entry.instance_id)
        label = _pool_base_label(
            entry.instance_id, entry.pool, compact=compact_names, omit_all=True, account_labels=account_labels
        )
        pool_cell = Text(no_wrap=True)
        pool_cell.append(f"{provider_shape(fam)} ", style=PROVIDER_STYLES.get(fam, "dim"))
        pool_cell.append(label, style="bold")
        if status_note:
            pool_cell.append(f"  ({status_note})", style="dim")
        table.add_row(pool_cell, *pad_cols)
        row_index += 1

        fit = entry.fit
        for model in models:
            m_key = (entry.instance_id, entry.pool, entry.win, model.model)
            is_selected = selected_model_key is not None and m_key == selected_model_key
            is_expanded = expanded_model_keys is not None and m_key in expanded_model_keys
            low = model.confidence == "low"
            m_name = Text(f"{ROW_POINTER} " if is_selected else "  ", style="bold cyan" if is_selected else "", no_wrap=True)
            m_name.append(short_model(model.model) if compact_names else model.model, style="dim" if low else "")
            if low:
                m_name.append(" (low)", style="dim")
            cap_str = (
                (format_quota_cost(fit, model, 1.0) if measure == "usd" else format_quota_tokens(fit, model, 1.0))
                if fit is not None else "—"
            )
            left_str = _remaining_str(entry, model, now, measure=measure)
            rel = _relative_usd(fit, model) if measure == "usd" else model.relative
            cap_cell = _cost_text(cap_str, dimmed=low) if measure == "usd" else _tokens_text(cap_str, dimmed=low)
            left_cell = _cost_text(left_str, dimmed=low) if measure == "usd" else _tokens_text(left_str, dimmed=low)
            row_cells = [
                m_name,
                cap_cell,
                left_cell,
                _relative_text(rel, dimmed=low),
            ]
            if show_effort:
                row_cells.append(_model_effort_cell(effort, fam, model.model, measure=measure, unit=unit))
            table.add_row(*row_cells, style=SELECTED_ROW_STYLE if is_selected else None)
            row_to_model_key[row_index] = m_key
            if is_expanded:
                levels_line = _model_effort_levels_text(effort, fam, model.model, measure=measure, unit=unit)
                if levels_line is None:
                    scale_label = "cost" if measure == "usd" else "tokens"
                    scale_style = "dim green" if measure == "usd" else "dim cyan"
                    levels_line = Text("    effort (", style="dim")
                    levels_line.append(scale_label, style=scale_style)
                    levels_line.append("): (no reasoning levels to compare)", style="dim")
                post_row_lines[row_index] = _fit(levels_line, width)
            row_index += 1

    rendered = renderable_lines(table, width)
    out_lines: list[Text] = []
    model_line_indices: dict[QuotaModelKey, int] = {}
    if rendered:
        out_lines.append(rendered[0])
    for i in range(row_index):
        if i in row_to_model_key:
            model_line_indices[row_to_model_key[i]] = len(out_lines)
        if 1 + i < len(rendered):
            out_lines.append(rendered[1 + i])
        if i in post_row_lines:
            out_lines.append(post_row_lines[i])

    return out_lines, hidden_models, hidden_pools, model_line_indices


def _quota_body(
    report: QuotaReport | None,
    nav: NavigationState,
    inner_height: int,
    inner_width: int,
    now: datetime,
    *,
    refreshing: bool = False,
    limits: list[LimitRow] | None = None,
    effort: ReasoningReport | None = None,
) -> list[Text]:
    account_labels = {row.instance_id: row.label for row in limits or () if row.label}
    entries = quota_pool_entries(report, nav.quota_win, provider=nav.home_provider)
    windows = ("5h", "weekly") if nav.quota_win == "all" else (nav.quota_win,)
    content_width = max(1, inner_width - 4)

    visible_keys = quota_model_keys_for_entries(entries, windows, expanded=nav.quota_expanded)
    nav.sync_quota_models(visible_keys)

    body: list[Text] = []
    total_hidden_models = 0
    total_hidden_pools = 0
    all_model_line_indices: dict[QuotaModelKey, int] = {}

    # Group entries by provider family
    provider_ranks = {"Antigravity": 0, "Claude": 1, "Codex": 2}
    families_present = {_provider_family(e.instance_id) for e in entries}
    ordered_families = sorted(families_present, key=lambda f: (provider_ranks.get(f, 99), f))
    nav.quota_panel_families = list(ordered_families)

    if not nav.quota_panel_family or nav.quota_panel_family not in ordered_families:
        if nav.quota_model_key:
            fam = _provider_family(nav.quota_model_key[0])
            nav.quota_panel_family = fam if fam in ordered_families else (ordered_families[0] if ordered_families else None)
        else:
            nav.quota_panel_family = ordered_families[0] if ordered_families else None

    panel_start_lines: dict[str, int] = {}
    panel_end_lines: dict[str, int] = {}

    for family in ordered_families:
        fam_entries = [e for e in entries if _provider_family(e.instance_id) == family]
        provider_lines: list[Text] = []
        panel_model_indices: dict[QuotaModelKey, int] = {}
        for win in windows:
            win_entries = [e for e in fam_entries if e.win == win]
            if not win_entries:
                continue
            section_lines, h_models, h_pools, sec_indices = _window_section_lines(
                win_entries,
                content_width,
                now,
                expanded=nav.quota_expanded,
                account_labels=account_labels,
                effort=effort,
                measure=nav.measure,
                unit=nav.reasoning_unit,
                selected_model_key=nav.quota_model_key,
                expanded_model_keys=nav.quota_effort_models,
            )
            total_hidden_models += h_models
            total_hidden_pools += h_pools
            if section_lines:
                if provider_lines:
                    provider_lines.append(Text())
                provider_lines.append(section_rule(_WIN_TITLES[win], content_width))
                rule_idx = len(provider_lines)
                for k, idx in sec_indices.items():
                    panel_model_indices[k] = rule_idx + idx
                provider_lines.extend(section_lines)

        if provider_lines:
            note = "all models" if nav.quota_expanded else "confident fits"
            title = Text.assemble(
                (f"{provider_shape(family)} ", PROVIDER_STYLES.get(family, "dim")),
                (family, f"bold {PROVIDER_STYLES.get(family, 'cyan')}"),
            )
            current_body_len = len(body)
            for k, idx in panel_model_indices.items():
                all_model_line_indices[k] = current_body_len + 1 + idx
            is_panel_focused = (family == nav.quota_panel_family)
            p_start = len(body)
            panel_start_lines[family] = p_start
            body.extend(boxed(provider_lines, inner_width, title=title, note=note, focused=is_panel_focused))
            panel_end_lines[family] = len(body)

    selected_line_idx = all_model_line_indices.get(nav.quota_model_key) if nav.quota_model_key else None

    def finish(lines: list[Text]) -> list[Text]:
        nav.quota_max_scroll = max(0, len(lines) - inner_height)
        active_fam = nav.quota_panel_family
        if active_fam and active_fam in panel_start_lines:
            p_start = panel_start_lines[active_fam]
            p_end = panel_end_lines[active_fam]
            if selected_line_idx is not None:
                is_exp = nav.quota_model_key in nav.quota_effort_models
                needed_bottom = selected_line_idx + (1 if is_exp else 0)
                if p_end - p_start <= inner_height:
                    if p_start < nav.quota_scroll:
                        nav.quota_scroll = p_start
                    elif p_end > nav.quota_scroll + inner_height:
                        nav.quota_scroll = p_end - inner_height
                else:
                    if selected_line_idx < nav.quota_scroll:
                        nav.quota_scroll = max(p_start, selected_line_idx - 1)
                    elif needed_bottom >= nav.quota_scroll + inner_height:
                        nav.quota_scroll = needed_bottom - inner_height + 1
            else:
                if p_start < nav.quota_scroll:
                    nav.quota_scroll = p_start
                elif p_end > nav.quota_scroll + inner_height:
                    nav.quota_scroll = max(0, p_end - inner_height)
        elif selected_line_idx is not None:
            is_exp = nav.quota_model_key in nav.quota_effort_models
            needed_bottom = selected_line_idx + (1 if is_exp else 0)
            if selected_line_idx < nav.quota_scroll:
                nav.quota_scroll = selected_line_idx
            elif needed_bottom >= nav.quota_scroll + inner_height:
                nav.quota_scroll = needed_bottom - inner_height + 1
        nav.quota_scroll = max(0, min(nav.quota_scroll, nav.quota_max_scroll))
        visible = list(lines[nav.quota_scroll:nav.quota_scroll + inner_height])
        visible.extend(Text() for _ in range(max(0, inner_height - len(visible))))
        for line in visible:
            _fit(line, inner_width)
            line.pad_right(max(0, inner_width - line.cell_len))
        return visible

    if report is None:
        msg = "Loading quota…" if refreshing else "No quota data yet — keep t3-top open or run t3-top --quota-poll."
        return finish([Text(msg, style="italic" if refreshing else "dim italic")])

    if not body:
        if total_hidden_models or total_hidden_pools:
            body.append(Text("No confident quota fits for this filter yet. Press M to show all pools and models.", style="dim italic"))
        else:
            body.append(Text("No quota data for this provider/window.", style="dim italic"))
    else:
        hidden_parts: list[str] = []
        if total_hidden_models:
            noun = "model" if total_hidden_models == 1 else "models"
            hidden_parts.append(f"{total_hidden_models} {noun}" if inner_width < 68 else f"{total_hidden_models} low-confidence {noun}")
        if total_hidden_pools:
            noun = "pool" if total_hidden_pools == 1 else "pools"
            hidden_parts.append(f"{total_hidden_pools} {noun}" if inner_width < 68 else f"{total_hidden_pools} unfitted {noun}")
        if hidden_parts:
            suffix = "(M to show)" if inner_width < 68 else "(M to show all)"
            body.append(Text(f"  {' · '.join(hidden_parts)} hidden  {suffix}", style="dim"))
        eff_scale_note = "by cost ($ for tokens)" if nav.measure == "usd" else "by tokens ($ for cost)"
        if inner_width >= 115:
            body.append(Text(f"  100% quota and left estimates use each window's observed token mix.  Effort × compares thinking levels {eff_scale_note}.", style="dim"))
        elif inner_width >= 80:
            body.append(Text(f"  100% quota uses observed mix.  Effort × compares thinking levels {eff_scale_note}.", style="dim"))
        else:
            body.append(Text(f"  Effort × compares thinking levels {eff_scale_note}.", style="dim"))

    return finish(body)


def quota_frame(
    report: QuotaReport | None,
    nav: NavigationState,
    height: int,
    width: int,
    *,
    now: datetime | None = None,
    refreshing: bool = False,
    limits: list[LimitRow] | None = None,
    effort: ReasoningReport | None = None,
) -> tuple[Text, Panel]:
    """Render the dedicated Quota overview screen."""
    inner_height = max(1, height - 5)
    inner_width = max(10, width - 4)
    today = now or datetime.now().astimezone()

    win_tag = "Quota" if nav.quota_win == "all" else f"Quota ({_WIN_LABELS[nav.quota_win]})"
    panel_title = Text(f" {win_tag} ", style="bold cyan")

    body_panel = Panel(
        Group(*_quota_body(report, nav, inner_height, inner_width, today, refreshing=refreshing, limits=limits, effort=effort)),
        title=panel_title,
        title_align="left",
        border_style="dim",
        box=box.ROUNDED,
        expand=True,
    )

    right = header_right_badge(today, nav.flash_message)
    # The active tab already names the page, so the header shows only the window.
    parts = [Text("t3-top", style="bold cyan"), Text(_WIN_LABELS.get(nav.quota_win, nav.quota_win), style="cyan")]
    if refreshing:
        parts.append(Text("refreshing…", style="dim"))
    while True:
        header = Text(no_wrap=True)
        for i, part in enumerate(parts):
            if i:
                header.append(HEADER_SEP, style="dim")
            header.append_text(part)
        if header.cell_len + 2 + right.cell_len <= width or len(parts) <= 1:
            break
        parts.pop()
    if header.cell_len + 2 + right.cell_len <= width:
        header.append(" " * (width - header.cell_len - right.cell_len))
        header.append_text(right)
    else:
        header.truncate(width, overflow="ellipsis")
        header.pad_right(max(0, width - header.cell_len))

    return header, body_panel
