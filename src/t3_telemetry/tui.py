"""Navigation state and injectable browser driver."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from t3_telemetry.context_history import ContextHistoryStore
from t3_telemetry.providers import provider_family, provider_key
from t3_telemetry.reasoning import DEFAULT_BASELINE_LEVEL
from t3_telemetry.usage import (
    PERIOD_LABELS,
    ChatModelHistory,
    offset_for,
    period_keys,
    period_window,
)


HOME_PROVIDERS = ("all", "claude", "codex", "antigravity")
HOME_CHAT_SCOPES = ("t3", "all")

TOP_TABS: tuple[tuple[str, str, str], ...] = (
    ("overview", "Overview", "1"),
    ("usage", "Usage", "2"),
    ("quota", "Quota", "3"),
)
_TOP_TAB_IDS: tuple[str, ...] = tuple(tab_id for tab_id, _, _ in TOP_TABS)
_TOP_TAB_KEYS: dict[str, str] = {key: tab_id for tab_id, _, key in TOP_TABS}
TAB_OF_SCREEN: dict[str, str] = {
    "overview": "overview",
    "session": "overview",
    "usage": "usage",
    "quota": "quota",
}

_QUOTA_WIN_LABELS: dict[str, str] = {
    "all": "5h & weekly",
    "5h": "5-hour",
    "weekly": "weekly",
}


@dataclass(slots=True)
class HomeChat:
    thread_id: str            # T3 thread id, or "session:<key>" for chats outside T3
    title: str
    model: str | None
    provider: str | None      # canonical key: "claude" | "codex" | "antigravity" | None
    origin: str               # "T3" | "CLI" | "SDK" | "unknown"
    last_active: str | None   # ISO timestamp, used for sorting
    created_at: str | None = None   # for the inspector
    reasoning: str | None = None    # T3 thinking_level, for the inspector
    history: ChatModelHistory | None = None
    settled: bool = False           # settled, archived, or snoozed in T3
    host: str | None = None

    @property
    def providers(self) -> tuple[str, ...]:
        if self.history:
            if self.history.providers:
                return self.history.providers
            if self.history.starting_provider:
                return (self.history.starting_provider,)
        return (self.provider or "other",)


def home_chats(
    roots,
    external=(),
    history: Mapping[str, ChatModelHistory] | None = None,
    *,
    now: datetime | None = None,
) -> list[HomeChat]:
    chats: list[HomeChat] = []
    for r in roots:
        title = getattr(r, "title", None) or r.thread_id
        drv = getattr(r, "driver", None) or getattr(r, "default_provider", None)
        inst = getattr(r, "provider_instance_id", None)
        provider = provider_key(drv, inst)
        last_active = getattr(r, "updated_at", None) or getattr(r, "created_at", None)
        chats.append(
            HomeChat(
                thread_id=r.thread_id,
                title=title,
                model=getattr(r, "model", None),
                provider=provider,
                origin="T3",
                last_active=last_active,
                created_at=getattr(r, "created_at", None),
                reasoning=getattr(r, "thinking_level", None),
                settled=bool(r.is_inactive(now)) if hasattr(r, "is_inactive") else bool(getattr(r, "settled", False)),
                host=getattr(r, "host", None),
            )
        )
    for c in external:
        provider = c.provider.lower() if getattr(c, "provider", None) and c.provider != "Other" else None
        chats.append(
            HomeChat(
                thread_id=c.thread_id,
                title=c.title,
                model=c.model,
                provider=provider,
                origin=c.origin,
                last_active=c.last_active,
                host=getattr(c, "host", None),
            )
        )

    def _ts(value: str | None) -> datetime:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        except (AttributeError, ValueError):
            return datetime.min.replace(tzinfo=timezone.utc)

    if history:
        for chat in chats:
            chat.history = history.get(chat.thread_id)
    chats.sort(key=lambda c: _ts(c.last_active), reverse=True)
    return chats


def home_roots(chats: list[HomeChat], provider: str, scope: str = "all") -> list[HomeChat]:
    return [
        c for c in chats
        if (provider == "all" or provider in c.providers)
        and (scope == "all" or c.origin == "T3")
    ]


@dataclass(slots=True)
class ScreenState:
    node_id: str
    title: str = ""
    focus: str = "overview"  # "overview" or "subagents"
    child_ids: list[str] = field(default_factory=list)
    selected_child_id: str | None = None
    child_scroll: int = 0


@dataclass(slots=True)
class NavigationState:
    ids: list[str] = field(default_factory=list)
    selected_id: str | None = None
    tab: str = "overview"               # "overview" | "usage" | "quota"
    stack: list[ScreenState] = field(default_factory=list)
    show_help: bool = False
    flash_message: str | None = None
    list_scroll: int = 0
    notice: str | None = None
    home_provider: str = "all"
    home_chat_scope: str = "t3"         # "t3" (T3 threads only) or "all" (T3 + external CLI/SDK)
    provider_ids: dict[str, list[str]] = field(default_factory=dict)
    scope_provider_ids: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    measure: str = "tokens"
    models_expanded: bool = False       # provider/model tables show per-model rows
    inspector: bool = True
    selected_period: str = "today"      # "today"|"week"|"month"|"lifetime" or "24h"|"7d"|"30d"|"90d"
    window_mode: str = "calendar"       # "calendar" | "rolling"
    period_offset: int = 0              # shifted by [ / ] on Usage, reset by t on Usage
    period_min_offsets: dict[str, int] = field(default_factory=dict)
    graph_split: str = "provider"       # "provider" | "scope" (toggled by g on Usage)
    usage_scroll: int = 0
    usage_max_scroll: int = 0
    usage_refresh_requested: bool = False
    quota_win: str = "all"              # "all", "5h", or "weekly"
    quota_scroll: int = 0
    quota_max_scroll: int = 0
    quota_expanded: bool = False
    quota_refresh_requested: bool = False
    quota_model_keys: list[tuple[str, str, str, str]] = field(default_factory=list)
    quota_model_key: tuple[str, str, str, str] | None = None
    quota_panel_families: list[str] = field(default_factory=list)
    quota_panel_family: str | None = None
    quota_effort_models: set[tuple[str, str, str, str]] = field(default_factory=set)
    reasoning_unit: str = "turn"        # "turn" or "step" (used by Quota effort analysis)
    reasoning_baseline: str = DEFAULT_BASELINE_LEVEL

    @property
    def route(self) -> str:
        return "session" if self.stack else self.tab

    @property
    def active_tab(self) -> str:
        return TAB_OF_SCREEN.get(self.route, "overview")

    @property
    def detail_id(self) -> str | None:
        if self.stack:
            return self.stack[-1].node_id
        return None

    @detail_id.setter
    def detail_id(self, val: str | None) -> None:
        if val is None:
            self.stack.clear()
        else:
            if self.stack and self.stack[-1].node_id == val:
                return
            self.stack = [ScreenState(node_id=val)]

    @property
    def current_screen(self) -> ScreenState | None:
        return self.stack[-1] if self.stack else None

    def select_tab(self, tab_id: str) -> None:
        if tab_id not in _TOP_TAB_IDS:
            return
        changed = bool(self.stack) or self.tab != tab_id
        self.stack.clear()
        self.tab = tab_id
        if changed:
            if tab_id == "usage":
                self.usage_scroll = 0
            elif tab_id == "quota":
                self.quota_scroll = 0

    def cycle_tab(self, delta: int = 1) -> None:
        idx = _TOP_TAB_IDS.index(self.tab) if self.tab in _TOP_TAB_IDS else 0
        self.select_tab(_TOP_TAB_IDS[(idx + delta) % len(_TOP_TAB_IDS)])

    def cycle_provider(self, delta: int = 1) -> None:
        idx = HOME_PROVIDERS.index(self.home_provider) if self.home_provider in HOME_PROVIDERS else 0
        self.home_provider = HOME_PROVIDERS[(idx + delta) % len(HOME_PROVIDERS)]
        self.list_scroll = 0
        self.selected_id = None
        self.usage_scroll = 0
        self.quota_scroll = 0
        self.quota_model_key = None
        self.quota_panel_family = None
        if self.scope_provider_ids:
            self.provider_ids = {p: self.scope_provider_ids[(self.home_chat_scope, p)] for p in HOME_PROVIDERS}
            self.reconcile(self.scope_provider_ids.get(("all", "all"), self.ids))
        elif self.provider_ids:
            self.reconcile(self.provider_ids.get("all", self.ids))
        else:
            self.reconcile(self.ids)
        self.flash_message = f"Provider: {self.home_provider.capitalize()}"

    def _clamp_offset(self, key: str, offset: int) -> int:
        if key == "lifetime":
            return 0
        clamped = min(0, offset)
        min_bound = self.period_min_offsets.get(key)
        if min_bound is not None:
            clamped = max(min_bound, clamped)
        return clamped

    def toggle_window_mode(self) -> None:
        old_keys = period_keys(self.window_mode)
        new_mode = "rolling" if self.window_mode == "calendar" else "calendar"
        new_keys = period_keys(new_mode)
        if self.selected_period in old_keys:
            self.selected_period = new_keys[old_keys.index(self.selected_period)]
        elif self.selected_period not in new_keys:
            self.selected_period = new_keys[0]
        self.window_mode = new_mode
        self.period_offset = 0
        self.usage_scroll = 0
        mode_label = "Rolling" if new_mode == "rolling" else "Calendar"
        self.flash_message = f"Mode: {mode_label}"

    def cycle_period(self, now: datetime, reverse: bool = False) -> None:
        keys = period_keys(self.window_mode)
        curr = self.selected_period if self.selected_period in keys else keys[0]
        curr_idx = keys.index(curr)
        step = -1 if reverse else 1
        new_key = keys[(curr_idx + step) % len(keys)]
        w = period_window(curr, now, self.period_offset)
        anchor = now if (w.start <= now < w.end) else w.start
        new_offset = self._clamp_offset(new_key, offset_for(new_key, anchor, now))
        self.selected_period = new_key
        self.period_offset = new_offset
        self.usage_scroll = 0
        self.flash_message = f"Period: {PERIOD_LABELS.get(new_key, new_key)}"

    def shift_period(self, delta: int) -> None:
        new_offset = self._clamp_offset(self.selected_period, self.period_offset + delta)
        if new_offset != self.period_offset:
            self.period_offset = new_offset
            self.usage_scroll = 0
            self.flash_message = "Current period" if new_offset == 0 else f"Shifted {new_offset:+d}"

    def reset_period_offset(self) -> None:
        self.period_offset = 0
        self.usage_scroll = 0
        self.flash_message = "Current period"

    def sync_period_bounds(self, bounds: dict[str, int]) -> None:
        self.period_min_offsets = dict(bounds)
        clamped = self._clamp_offset(self.selected_period, self.period_offset)
        if clamped != self.period_offset:
            self.period_offset = clamped
            self.usage_scroll = 0

    def toggle_graph_split(self) -> None:
        self.graph_split = "scope" if self.graph_split == "provider" else "provider"
        self.usage_scroll = 0
        self.flash_message = f"Graph: {self.graph_split}"

    def reconcile_roots(self, roots, external=(), history: Mapping[str, ChatModelHistory] | None = None) -> None:
        chats = home_chats(roots, external, history)
        self.scope_provider_ids = {
            (scope, p): [c.thread_id for c in home_roots(chats, p, scope=scope)]
            for scope in HOME_CHAT_SCOPES
            for p in HOME_PROVIDERS
        }
        self.provider_ids = {p: self.scope_provider_ids[(self.home_chat_scope, p)] for p in HOME_PROVIDERS}
        self.reconcile(self.scope_provider_ids[("all", "all")])

    def cycle_home_chat_scope(self, delta: int = 1) -> None:
        idx = HOME_CHAT_SCOPES.index(self.home_chat_scope) if self.home_chat_scope in HOME_CHAT_SCOPES else 0
        self.home_chat_scope = HOME_CHAT_SCOPES[(idx + delta) % len(HOME_CHAT_SCOPES)]
        self.list_scroll = 0
        if self.scope_provider_ids:
            self.selected_id = None
            self.provider_ids = {p: self.scope_provider_ids[(self.home_chat_scope, p)] for p in HOME_PROVIDERS}
            self.reconcile(self.scope_provider_ids.get(("all", "all"), self.ids))
        self.flash_message = "Chats: T3 only" if self.home_chat_scope == "t3" else "Chats: All origins"

    def reconcile(self, ids: list[str]) -> None:
        available_ids = ids
        if self.provider_ids:
            visible_ids = set(self.provider_ids[self.home_provider])
            ids = [i for i in ids if i in visible_ids]
        prior = self.selected_id
        old_index = self.ids.index(prior) if (prior and prior in self.ids) else 0
        self.ids = list(ids)
        if prior in ids:
            self.selected_id = prior
        elif ids:
            self.selected_id = ids[min(old_index, len(ids) - 1)]
        else:
            self.selected_id = None

        if self.stack and not self.stack[0].node_id.startswith("session:") and self.stack[0].node_id not in available_ids:
            disappeared = self.stack[0].title or self.stack[0].node_id[:8]
            self.notice = f"Thread '{disappeared}' is no longer available"
            self.stack.clear()

    def drop_missing_root(self) -> None:
        """The open chat's sessions are gone from the store: close it and say so."""
        if self.stack:
            disappeared = self.stack[0].title or self.stack[0].node_id[:8]
            self.notice = f"Chat '{disappeared}' is no longer available"
            self.stack.clear()

    def reconcile_tree(self, available_ids: set[str], titles: dict[str, str] | None = None) -> None:
        if not self.stack:
            return
        titles = titles or {}
        new_stack = [self.stack[0]]
        for screen in self.stack[1:]:
            if screen.node_id in available_ids:
                if screen.node_id in titles and titles[screen.node_id]:
                    screen.title = titles[screen.node_id]
                new_stack.append(screen)
            else:
                disappeared = screen.title or screen.node_id[:8]
                ancestor = new_stack[-1].title or new_stack[-1].node_id[:8]
                self.notice = f"'{disappeared}' disappeared; returned to '{ancestor}'"
                break
        self.stack = new_stack

    def sync_children(self, ids: list[str]) -> None:
        """Reconcile the current screen's subagent list."""
        screen = self.current_screen
        if screen is None:
            return
        screen.child_ids = list(ids)
        if not screen.child_ids:
            screen.selected_child_id = None
            screen.child_scroll = 0
            if screen.focus == "subagents":
                screen.focus = "overview"
        if screen.child_ids and screen.selected_child_id not in screen.child_ids:
            screen.selected_child_id = screen.child_ids[0]

    @property
    def quota_effort_model(self) -> tuple[str, str, str, str] | None:
        return next(iter(self.quota_effort_models)) if self.quota_effort_models else None

    @quota_effort_model.setter
    def quota_effort_model(self, key: tuple[str, str, str, str] | None) -> None:
        self.quota_effort_models.clear()
        if key is not None:
            self.quota_effort_models.add(key)

    def sync_quota_models(self, keys: list[tuple[str, str, str, str]]) -> None:
        self.quota_model_keys = keys
        if self.quota_model_key not in keys:
            self.quota_model_key = keys[0] if keys else None
        self.quota_effort_models = {k for k in self.quota_effort_models if k in keys}

    def toggle_quota_effort(self, key: tuple[str, str, str, str] | None = None) -> None:
        target = key or self.quota_model_key
        if not target:
            return
        if target in self.quota_effort_models:
            self.quota_effort_models.remove(target)
        else:
            self.quota_effort_models.add(target)

    def move(self, delta: int) -> None:
        route = self.route
        if route == "session":
            screen = self.stack[-1]
            if screen.focus == "subagents" and screen.child_ids:
                curr_idx = (
                    screen.child_ids.index(screen.selected_child_id)
                    if (screen.selected_child_id and screen.selected_child_id in screen.child_ids)
                    else 0
                )
                new_idx = max(0, min(len(screen.child_ids) - 1, curr_idx + delta))
                screen.selected_child_id = screen.child_ids[new_idx]
        elif route == "usage":
            self.usage_scroll = max(0, min(self.usage_max_scroll, self.usage_scroll + delta))
        elif route == "quota":
            if self.quota_model_keys:
                idx = (
                    self.quota_model_keys.index(self.quota_model_key)
                    if (self.quota_model_key and self.quota_model_key in self.quota_model_keys)
                    else 0
                )
                new_idx = max(0, min(len(self.quota_model_keys) - 1, idx + delta))
                if new_idx != idx:
                    self.quota_model_key = self.quota_model_keys[new_idx]
                    self.quota_panel_family = provider_family(self.quota_model_key[0])
                else:
                    self.quota_scroll = max(0, min(self.quota_max_scroll, self.quota_scroll + delta))
            else:
                self.quota_scroll = max(0, min(self.quota_max_scroll, self.quota_scroll + delta))
        elif self.ids:
            i = self.ids.index(self.selected_id) if (self.selected_id and self.selected_id in self.ids) else 0
            self.selected_id = self.ids[max(0, min(len(self.ids) - 1, i + delta))]

    def cycle_quota_win(self, delta: int = 1) -> None:
        windows = ("all", "5h", "weekly")
        idx = windows.index(self.quota_win) if self.quota_win in windows else 0
        self.quota_win = windows[(idx + delta) % len(windows)]
        self.quota_scroll = 0
        self.quota_model_key = None
        self.quota_panel_family = None
        self.flash_message = f"Quota window: {_QUOTA_WIN_LABELS[self.quota_win]}"

    def toggle_quota_expanded(self) -> None:
        self.quota_expanded = not self.quota_expanded
        self.quota_scroll = 0

    def cycle_reasoning_unit(self) -> None:
        self.reasoning_unit = "step" if self.reasoning_unit == "turn" else "turn"

    def cycle_reasoning_baseline(self) -> None:
        baselines = ("medium", "low", "high", "none")
        idx = baselines.index(self.reasoning_baseline) if self.reasoning_baseline in baselines else 0
        self.reasoning_baseline = baselines[(idx + 1) % len(baselines)]

    def toggle_session_tab(self, target: str | None = None) -> None:
        if not self.stack:
            return
        screen = self.stack[-1]
        if not screen.child_ids:
            screen.focus = "overview"
            return
        if target == "overview":
            screen.focus = "overview"
        elif target == "subagents":
            screen.focus = "subagents"
            if screen.selected_child_id not in screen.child_ids:
                screen.selected_child_id = screen.child_ids[0]
        elif screen.focus == "subagents":
            screen.focus = "overview"
        else:
            screen.focus = "subagents"
            if screen.selected_child_id not in screen.child_ids:
                screen.selected_child_id = screen.child_ids[0]

    def enter(self) -> None:
        route = self.route
        if route == "session":
            screen = self.stack[-1]
            if screen.focus == "subagents":
                target = screen.selected_child_id
                if target and target in screen.child_ids:
                    self.stack.append(ScreenState(node_id=target))
        elif route == "usage":
            return
        elif route == "quota":
            self.toggle_quota_effort()
        elif self.selected_id:
            self.stack = [ScreenState(node_id=self.selected_id)]

    def escape(self) -> None:
        if self.show_help:
            self.show_help = False
            return
        if self.stack:
            self.stack.pop()
            if self.stack:
                self.stack[-1].focus = "subagents"
        elif self.tab == "quota":
            self.tab = "overview"
            self.quota_scroll = 0
            self.quota_model_key = None
            self.quota_panel_family = None
            self.quota_effort_models.clear()
        elif self.tab == "usage":
            self.tab = "overview"
            self.usage_scroll = 0

    def toggle_measure(self) -> None:
        self.measure = "usd" if self.measure == "tokens" else "tokens"

    def toggle_models(self) -> None:
        self.models_expanded = not self.models_expanded

    def toggle_inspector(self) -> None:
        self.inspector = not self.inspector


def table_header_lines(rows: int) -> int:
    """Interactive lists reserve one column-header line; the section rule above is counted separately."""
    return 1


def table_geometry(lines: int) -> tuple[int, int]:
    """Split the budget into a column header and visible data rows."""
    if lines <= 0:
        return 0, 0
    return min(1, lines), max(0, lines - 1)


def window_start(total: int, selected_index: int, offset: int, rows: int) -> int:
    """First visible index for a list window of ``rows`` that keeps the selection visible."""
    rows = max(1, rows)
    start = min(max(0, offset), selected_index)
    if selected_index >= start + rows:
        start = selected_index - rows + 1
    return max(0, min(start, max(0, total - rows)))


class TerminalAdapter:
    """Input and terminal lifecycle boundary; Rich Live owns all drawing."""

    def begin(self) -> None:
        pass

    def end(self) -> None:
        pass

    def wake(self) -> None:
        pass

    def read_key(self, timeout: float) -> str | None:
        return None

    def size(self) -> tuple[int, int]:
        return (24, 80)


def _handle_overview(nav: NavigationState, key: str, _clock: Callable[[], datetime]) -> None:
    if key in ("UP", "k", "w", "W"):
        nav.move(-1)
    elif key in ("DOWN", "j", "s", "S"):
        nav.move(1)
    elif key in ("ENTER", "e", "E", chr(13), chr(10)):
        nav.enter()
    elif key in ("t", "T"):
        nav.cycle_home_chat_scope(1)
    elif key in ("v", "V"):
        nav.toggle_window_mode()
    elif key in ("i", "I"):
        nav.toggle_inspector()
    elif key in ("$", "c", "C"):
        nav.toggle_measure()
    elif key in ("ESC", chr(27)):
        nav.escape()


def _handle_usage(nav: NavigationState, key: str, clock: Callable[[], datetime]) -> None:
    if key in ("a", "A"):
        nav.cycle_period(clock(), reverse=True)
    elif key in ("d", "D"):
        nav.cycle_period(clock(), reverse=False)
    elif key in ("v", "V"):
        nav.toggle_window_mode()
    elif key == "[":
        nav.shift_period(-1)
    elif key == "]":
        nav.shift_period(1)
    elif key in ("t", "T"):
        nav.reset_period_offset()
    elif key in ("g", "G"):
        nav.toggle_graph_split()
    elif key in ("m", "M"):
        nav.toggle_models()
    elif key in ("$", "c", "C"):
        nav.toggle_measure()
    elif key in ("UP", "k", "w", "W"):
        nav.move(-1)
    elif key in ("DOWN", "j", "s", "S"):
        nav.move(1)
    elif key in ("r", "R"):
        nav.usage_refresh_requested = True
        nav.flash_message = "Refreshed usage"
    elif key in ("ESC", chr(27)):
        nav.escape()


def _handle_quota(nav: NavigationState, key: str, _clock: Callable[[], datetime]) -> None:
    if key in ("UP", "k", "w", "W"):
        nav.move(-1)
    elif key in ("DOWN", "j", "s", "S"):
        nav.move(1)
    elif key in ("ENTER", "e", "E", chr(13), chr(10)):
        nav.toggle_quota_effort()
    elif key == "v":
        nav.cycle_quota_win(1)
    elif key == "V":
        nav.cycle_quota_win(-1)
    elif key in ("u", "U"):
        nav.cycle_reasoning_unit()
    elif key in ("b", "B"):
        nav.cycle_reasoning_baseline()
    elif key in ("m", "M"):
        nav.toggle_quota_expanded()
    elif key in ("$", "c", "C"):
        nav.toggle_measure()
    elif key in ("r", "R"):
        nav.quota_refresh_requested = True
        nav.flash_message = "Refreshed quota"
    elif key in ("ESC", chr(27)):
        nav.escape()


def _handle_session(nav: NavigationState, key: str, _clock: Callable[[], datetime]) -> None:
    screen = nav.current_screen
    if key == "1":
        nav.toggle_session_tab("overview")
    elif key == "2":
        nav.toggle_session_tab("subagents")
    elif key in ("TAB", "\t", "SHIFT_TAB", "shift_tab", "LEFT", "RIGHT", "h", "l"):
        nav.toggle_session_tab()
    elif key in ("UP", "k", "w", "W"):
        nav.move(-1)
    elif key in ("DOWN", "j", "s", "S"):
        nav.move(1)
    elif key in ("ENTER", "e", "E", chr(13), chr(10)):
        nav.enter()
    elif key in ("i", "I"):
        if screen is not None and screen.focus == "subagents":
            nav.toggle_inspector()
    elif key in ("m", "M"):
        if screen is not None and screen.focus == "overview":
            nav.toggle_models()
    elif key in ("$", "c", "C"):
        nav.toggle_measure()
    elif key in ("ESC", chr(27)):
        nav.escape()


_HANDLERS: dict[str, Callable[[NavigationState, str, Callable[[], datetime]], None]] = {
    "overview": _handle_overview,
    "usage": _handle_usage,
    "quota": _handle_quota,
    "session": _handle_session,
}


class TelemetryBrowser:
    def __init__(
        self,
        adapter: TerminalAdapter,
        navigation: NavigationState | None = None,
        history_store: ContextHistoryStore | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.adapter = adapter
        self.navigation = navigation or NavigationState()
        self.history_store = history_store or ContextHistoryStore()
        self.clock = clock if clock is not None else (lambda: datetime.now().astimezone())
        self.last_signature: Any = None

    def handle_key(self, key: str) -> bool:
        if key in ("FOCUS_IN", "FOCUS_OUT"):
            return True
        if key in ("q", chr(3)):
            return False

        nav = self.navigation
        if nav.show_help:
            nav.show_help = False
            return True
        if key == "?":
            nav.show_help = True
            return True

        nav.notice = None
        nav.flash_message = None

        route = nav.route
        if route != "session":
            if key in _TOP_TAB_KEYS:
                nav.select_tab(_TOP_TAB_KEYS[key])
                return True
            if key in ("TAB", "\t", "RIGHT", "l"):
                nav.cycle_tab(1)
                return True
            if key in ("SHIFT_TAB", "shift_tab", "LEFT", "h"):
                nav.cycle_tab(-1)
                return True
            if key == "f":
                nav.cycle_provider(1)
                return True
            if key == "F":
                nav.cycle_provider(-1)
                return True

        handler = _HANDLERS.get(route)
        if handler is not None:
            handler(nav, key, self.clock)
        return True


class Viewport:
    """Bounded viewport renderable that clips content to height and supports vertical scrolling."""

    def __init__(
        self,
        renderable: object,
        height: int,
        scroll: int = 0,
        width: int | None = None,
        on_max_scroll: Callable[[int], None] | None = None,
    ) -> None:
        self.renderable = renderable
        self.height = max(1, height)
        self.scroll = max(0, scroll)
        self.width = width
        self.on_max_scroll = on_max_scroll

    def __rich_console__(self, console: Any, options: Any):
        from rich.segment import Segment

        target_width = self.width or options.max_width
        opts = options.update(width=target_width, height=None)
        segments = console.render(self.renderable, opts)
        lines = list(Segment.split_lines(segments))
        max_scroll = max(0, len(lines) - self.height)
        if self.on_max_scroll is not None:
            self.on_max_scroll(max_scroll)
        scroll = min(self.scroll, max_scroll)
        visible_lines = lines[scroll : scroll + self.height]
        for line in visible_lines:
            yield from line
            yield Segment.line()
