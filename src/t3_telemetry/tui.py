"""Navigation state and injectable browser driver."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable, Mapping

from t3_telemetry.context_history import ContextHistoryStore
from t3_telemetry.providers import provider_family, provider_key
from t3_telemetry.reasoning import DEFAULT_BASELINE_LEVEL
from t3_telemetry.usage import ChatModelHistory, PeriodWindow, offset_for, period_keys, period_window


if TYPE_CHECKING:
    from t3_telemetry.reasoning_report import ReasoningScope


HOME_PROVIDERS = ("all", "claude", "codex", "antigravity")
HOME_PROVIDER_KEYS = dict(zip("1234", HOME_PROVIDERS))
HOME_CHAT_SCOPES = ("t3", "all")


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
    focus: str = "overview"  # session tab
    child_ids: list[str] = field(default_factory=list)
    selected_child_id: str | None = None
    child_scroll: int = 0
    # Activity identity is separate from node identity: an activity is never a stack entry.
    activity_ids: list[str] = field(default_factory=list)
    selected_activity_id: str | None = None
    activity_offset: int = 0
    detail_activity_id: str | None = None
    detail_scroll: int = 0
    max_detail_scroll: int = 0
    detail_prompt_expanded: bool = False
    # Deprecated dual-focus state: unified vertical scrolling navigates the entire page.
    detail_focus: str = "actions"
    detail_item: int = 0
    detail_item_scroll: int = 0
    detail_item_count: int = 0
    action_positions: list[int] = field(default_factory=list)
    view_height: int = 0
    # Full-text page for the highlighted action (E/Enter opens, Esc closes).
    action_open: bool = False
    action_scroll: int = 0
    max_action_scroll: int = 0
    # Launch entry ID -> child node ID, only for launches whose child is present.
    activity_targets: dict[str, str] = field(default_factory=dict)

    def reset_detail(self) -> None:
        self.detail_scroll = 0
        self.detail_prompt_expanded = False
        self.detail_focus = "actions"
        self.detail_item = 0
        self.detail_item_scroll = 0
        self.detail_item_count = 0
        self.action_positions = []
        self.view_height = 0
        self.close_action()

    def close_action(self) -> None:
        self.action_open = False
        self.action_scroll = 0
        self.max_action_scroll = 0


@dataclass(slots=True)
class NavigationState:
    ids: list[str] = field(default_factory=list)
    selected_id: str | None = None
    stack: list[ScreenState] = field(default_factory=list)
    list_scroll: int = 0
    notice: str | None = None
    home_focus: str = "threads"  # "usage" or "threads" (the chats section)
    home_provider: str = "all"
    home_chat_scope: str = "t3"  # "t3" (T3 threads only) or "all" (T3 + external CLI/SDK)
    provider_ids: dict[str, list[str]] = field(default_factory=dict)
    scope_provider_ids: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    selected_period: str = "today"
    window_mode: str = "calendar"
    period: str | None = None
    period_offset: int = 0
    period_min_offsets: dict[str, int] = field(default_factory=dict)
    period_focus: str = "threads"
    period_model_keys: list[tuple[str, str]] = field(default_factory=list)
    period_model_key: tuple[str, str] | None = None
    period_model_scroll: int = 0
    current_period_window: PeriodWindow | None = None
    top_ids: list[str] = field(default_factory=list)
    selected_top_id: str | None = None
    top_scroll: int = 0
    measure: str = "tokens"
    graph_split: str = "provider"
    models_expanded: bool = False  # provider/model tables show per-model rows
    inspector: bool = True
    quota_view: bool = False
    quota_win: str = "all"  # "all", "5h", or "weekly"
    quota_scroll: int = 0
    quota_max_scroll: int = 0
    quota_expanded: bool = False
    quota_refresh_requested: bool = False
    quota_model_keys: list[tuple[str, str, str, str]] = field(default_factory=list)
    quota_model_key: tuple[str, str, str, str] | None = None
    quota_panel_families: list[str] = field(default_factory=list)
    quota_panel_family: str | None = None
    quota_effort_models: set[tuple[str, str, str, str]] = field(default_factory=set)
    reasoning_view: bool = False
    reasoning_scope: ReasoningScope | None = None
    reasoning_window_label: str = ""
    reasoning_parent_measure: str = "tokens"
    reasoning_detail_scroll: int = 0
    reasoning_max_detail_scroll: int = 0
    reasoning_unit: str = "turn"  # "turn" or "step"
    reasoning_baseline: str = DEFAULT_BASELINE_LEVEL
    reasoning_expanded: bool = False
    reasoning_refresh_requested: bool = False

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

    def sync_activities(self, ids: list[str], targets: dict[str, str] | None = None) -> None:
        """Reconcile the current screen's activity selection with the latest entry IDs.

        ``targets`` maps launch entries to the child they open.
        """
        screen = self.current_screen
        if screen is None:
            return
        screen.activity_targets = dict(targets or {})
        prior_ids = screen.activity_ids
        screen.activity_ids = list(ids)
        selected = screen.selected_activity_id
        if not ids:
            screen.selected_activity_id = None
        elif selected in ids:
            pass
        elif selected is None:
            screen.selected_activity_id = ids[-1]  # default to the most recent entry
        else:
            old_index = prior_ids.index(selected) if selected in prior_ids else len(ids) - 1
            screen.selected_activity_id = ids[min(old_index, len(ids) - 1)]
        if screen.detail_activity_id and screen.detail_activity_id not in ids:
            screen.detail_activity_id = None
            screen.reset_detail()
            self.notice = "Activity is no longer available"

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

    def sync_top(self, ids: list[str]) -> None:
        prior = self.selected_top_id
        old_index = self.top_ids.index(prior) if prior in self.top_ids else 0
        self.top_ids = list(ids)
        if prior in ids:
            self.selected_top_id = prior
        elif ids:
            self.selected_top_id = ids[min(old_index, len(ids) - 1)]
        else:
            self.selected_top_id = None

    def sync_period_models(self, keys: list[tuple[str, str]], window: PeriodWindow | None) -> None:
        self.current_period_window = window
        self.period_model_keys = keys
        if self.period_model_key not in keys:
            self.period_model_key = keys[0] if keys else None
            self.period_model_scroll = 0
        if not keys:
            self.period_focus = "threads"

    def open_reasoning(self) -> None:
        from t3_telemetry.reasoning_report import ReasoningScope

        window = self.current_period_window
        if window is None or self.period_model_key not in self.period_model_keys:
            return
        provider, model = self.period_model_key
        self.reasoning_scope = ReasoningScope(window.start, window.end, provider, model)
        self.reasoning_window_label = window.label
        self.reasoning_parent_measure = self.measure
        self.reasoning_detail_scroll = 0
        self.reasoning_view = True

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

    def _clamp_offset(self, key: str, offset: int) -> int:
        clamped = min(0, offset)
        min_bound = self.period_min_offsets.get(key)
        if min_bound is not None:
            clamped = max(min_bound, clamped)
        return clamped

    def shift_period(self, delta: int) -> None:
        if not self.period:
            return
        new_offset = self._clamp_offset(self.period, self.period_offset + delta)
        if new_offset != self.period_offset:
            self.period_offset = new_offset
            self.selected_top_id = None
            self.top_scroll = 0

    def reset_period_offset(self) -> None:
        self.period_offset = 0
        self.selected_top_id = None
        self.top_scroll = 0

    def toggle_window_mode(self) -> None:
        old_keys = period_keys(self.window_mode)
        new_mode = "rolling" if self.window_mode == "calendar" else "calendar"
        new_keys = period_keys(new_mode)
        if self.selected_period in old_keys:
            self.selected_period = new_keys[old_keys.index(self.selected_period)]
        elif self.selected_period not in new_keys:
            self.selected_period = new_keys[0]
        if self.period:
            if self.period in old_keys:
                self.period = new_keys[old_keys.index(self.period)]
            elif self.period not in new_keys:
                self.period = new_keys[0]
            self.selected_period = self.period
            self.period_offset = 0
            self.selected_top_id = None
            self.top_scroll = 0
        self.window_mode = new_mode

    def cycle_period(self, now: datetime, reverse: bool = False) -> None:
        keys = period_keys(self.window_mode)
        if not self.period or self.period not in keys:
            return
        curr_idx = keys.index(self.period)
        step = -1 if reverse else 1
        new_key = keys[(curr_idx + step) % len(keys)]
        w = period_window(self.period, now, self.period_offset)
        anchor = now if (w.start <= now < w.end) else w.start
        new_offset = self._clamp_offset(new_key, offset_for(new_key, anchor, now))
        self.period = new_key
        self.selected_period = new_key
        self.period_offset = new_offset
        self.selected_top_id = None
        self.top_scroll = 0

    def sync_period_bounds(self, bounds: dict[str, int]) -> None:
        self.period_min_offsets = dict(bounds)
        if self.period:
            clamped = self._clamp_offset(self.period, self.period_offset)
            if clamped != self.period_offset:
                self.period_offset = clamped
                self.selected_top_id = None
                self.top_scroll = 0

    def move(self, delta: int) -> None:
        if self.stack:
            screen = self.stack[-1]
            if screen.detail_activity_id and screen.action_open:
                screen.action_scroll = max(0, min(screen.max_action_scroll, screen.action_scroll + delta))
            elif screen.detail_activity_id:
                screen.detail_scroll = max(0, min(screen.max_detail_scroll, screen.detail_scroll + delta))
                if screen.action_positions:
                    vh = screen.view_height if screen.view_height > 0 else 18
                    center = screen.detail_scroll + min(screen.action_positions[0], vh / 2)
                    screen.detail_item = min(
                        range(len(screen.action_positions)),
                        key=lambda i: (abs(screen.action_positions[i] - center), i),
                    )
            elif screen.focus == "activity":
                if screen.activity_ids:
                    ids = screen.activity_ids
                    curr_idx = ids.index(screen.selected_activity_id) if screen.selected_activity_id in ids else len(ids) - 1
                    screen.selected_activity_id = ids[max(0, min(len(ids) - 1, curr_idx + delta))]
            elif screen.focus == "subagents":
                if screen.child_ids:
                    curr_idx = (
                        screen.child_ids.index(screen.selected_child_id)
                        if (screen.selected_child_id and screen.selected_child_id in screen.child_ids)
                        else 0
                    )
                    new_idx = max(0, min(len(screen.child_ids) - 1, curr_idx + delta))
                    screen.selected_child_id = screen.child_ids[new_idx]
        elif self.reasoning_view:
            self.reasoning_detail_scroll = max(0, min(self.reasoning_max_detail_scroll, self.reasoning_detail_scroll + delta))
        elif self.quota_view:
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
        elif self.period:
            if self.period_focus == "models" and self.period_model_keys:
                i = self.period_model_keys.index(self.period_model_key)
                self.period_model_key = self.period_model_keys[max(0, min(len(self.period_model_keys) - 1, i + delta))]
            elif self.top_ids:
                i = self.top_ids.index(self.selected_top_id) if self.selected_top_id in self.top_ids else 0
                self.selected_top_id = self.top_ids[max(0, min(len(self.top_ids) - 1, i + delta))]
        elif self.home_focus == "usage":
            keys = period_keys(self.window_mode)
            i = keys.index(self.selected_period) if self.selected_period in keys else 0
            self.selected_period = keys[max(0, min(len(keys) - 1, i + delta))]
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

    def cycle_quota_panel(self, delta: int = 1) -> None:
        if self.home_provider != "all":
            providers = ("all", "claude", "codex", "antigravity")
            idx = providers.index(self.home_provider) if self.home_provider in providers else 0
            self.home_provider = providers[(idx + delta) % len(providers)]
            self.quota_scroll = 0
            self.quota_model_key = None
            self.quota_panel_family = None
            return

        if not self.quota_panel_families:
            return

        cur_fam = self.quota_panel_family
        if cur_fam not in self.quota_panel_families:
            if self.quota_model_key:
                fam = provider_family(self.quota_model_key[0])
                cur_fam = fam if fam in self.quota_panel_families else self.quota_panel_families[0]
            else:
                cur_fam = self.quota_panel_families[0]

        idx = self.quota_panel_families.index(cur_fam)
        new_fam = self.quota_panel_families[(idx + delta) % len(self.quota_panel_families)]
        self.quota_panel_family = new_fam

        matching_models = [k for k in self.quota_model_keys if provider_family(k[0]) == new_fam]
        if matching_models:
            self.quota_model_key = matching_models[0]
        else:
            self.quota_model_key = None

    def toggle_quota_expanded(self) -> None:
        self.quota_expanded = not self.quota_expanded
        self.quota_scroll = 0

    def cycle_reasoning_unit(self) -> None:
        self.reasoning_unit = "step" if self.reasoning_unit == "turn" else "turn"
        self.reasoning_detail_scroll = 0

    def cycle_reasoning_baseline(self) -> None:
        baselines = ("medium", "low", "high", "none")
        idx = baselines.index(self.reasoning_baseline) if self.reasoning_baseline in baselines else 0
        self.reasoning_baseline = baselines[(idx + 1) % len(baselines)]
        self.reasoning_detail_scroll = 0

    def toggle_reasoning_expanded(self) -> None:
        self.reasoning_expanded = not self.reasoning_expanded
        self.reasoning_detail_scroll = 0

    def tab(self, reverse: bool = False) -> None:
        if self.stack:
            screen = self.stack[-1]
            if screen.detail_activity_id:
                if not screen.action_open:
                    self.toggle_prompt()
                return
            if screen.child_ids:
                if reverse:
                    if screen.focus == "overview":
                        screen.focus = "subagents"
                        if screen.child_ids and screen.selected_child_id not in screen.child_ids:
                            screen.selected_child_id = screen.child_ids[0]
                    elif screen.focus == "subagents":
                        screen.focus = "activity"
                    else:
                        screen.focus = "overview"
                else:
                    if screen.focus == "overview":
                        screen.focus = "activity"
                    elif screen.focus == "activity":
                        screen.focus = "subagents"
                        if screen.child_ids and screen.selected_child_id not in screen.child_ids:
                            screen.selected_child_id = screen.child_ids[0]
                    else:
                        screen.focus = "overview"
            else:
                if screen.focus == "activity":
                    screen.focus = "overview"
                else:
                    screen.focus = "activity"

        elif self.reasoning_view:
            return
        elif self.quota_view:
            self.cycle_quota_panel(-1 if reverse else 1)
        elif self.period:
            if self.period_model_keys:
                if self.period_focus == "models":
                    self.period_focus = "threads"
                else:
                    self.period_focus = "models"
                    self.models_expanded = True
            else:
                self.period_focus = "threads"
        elif not self.period:
            self.home_focus = "threads" if self.home_focus == "usage" else "usage"

    def enter(self) -> None:
        if not self.stack:
            if self.reasoning_view:
                return
            if self.quota_view:
                self.toggle_quota_effort()
                return
            if self.period:
                if self.selected_top_id:
                    self.stack = [ScreenState(node_id=self.selected_top_id)]
            elif self.home_focus == "usage":
                self.period_focus = "threads"
                self.period = self.selected_period
                self.period_offset = 0
                self.selected_top_id = None
                self.top_scroll = 0
            elif self.selected_id:
                self.stack = [ScreenState(node_id=self.selected_id)]
        else:
            screen = self.stack[-1]
            if screen.detail_activity_id:
                # Open subagent from a launch detail; the parent keeps its detail for Escape.
                target = screen.activity_targets.get(screen.detail_activity_id)
                if target and target in screen.child_ids:
                    self.stack.append(ScreenState(node_id=target))
                elif not screen.action_open and screen.detail_item_count > 0:
                    screen.action_open = True
                    screen.action_scroll = 0
                return
            if screen.focus == "subagents":
                target = screen.selected_child_id
                if target and target in screen.child_ids:
                    self.stack.append(ScreenState(node_id=target))
            elif screen.focus == "activity":
                target = screen.selected_activity_id
                if target and target in screen.activity_ids:
                    screen.detail_activity_id = target
                    screen.reset_detail()

    def escape(self) -> None:
        if self.stack:
            screen = self.stack[-1]
            if screen.detail_activity_id and screen.action_open:
                screen.close_action()  # back to the list, highlight unchanged
            elif screen.detail_activity_id:
                screen.detail_activity_id = None
                screen.reset_detail()
            else:
                self.stack.pop()
                if self.stack and not self.stack[-1].detail_activity_id:
                    self.stack[-1].focus = "subagents"
        elif self.reasoning_view:
            self.reasoning_view = False
            self.reasoning_scope = None
            self.measure = self.reasoning_parent_measure
        elif self.quota_view:
            self.quota_view = False
            self.quota_scroll = 0
            self.quota_model_key = None
            self.quota_panel_family = None
            self.quota_effort_models.clear()
        elif self.period:
            self.selected_period = self.period
            self.period_offset = 0
            self.period = None

    def toggle_prompt(self) -> None:
        screen = self.current_screen
        if screen is not None and screen.detail_activity_id and not screen.action_open and screen.detail_activity_id not in screen.activity_targets:
            screen.detail_prompt_expanded = not screen.detail_prompt_expanded

    def toggle_measure(self) -> None:
        self.measure = "usd" if self.measure == "tokens" else "tokens"

    def toggle_models(self) -> None:
        self.models_expanded = not self.models_expanded

    def toggle_period_models(self) -> None:
        """Expand the period's model rows and focus them for W/S, or collapse back to threads."""
        if self.period_focus == "models":
            self.period_focus = "threads"
            self.models_expanded = False
        elif self.period_model_keys:
            self.period_focus = "models"
            self.models_expanded = True
        else:
            self.models_expanded = not self.models_expanded

    def toggle_inspector(self) -> None:
        self.inspector = not self.inspector

    def toggle_graph_split(self) -> None:
        if self.period and not (self.stack or self.reasoning_view):
            self.graph_split = "scope" if self.graph_split == "provider" else "provider"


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
        if self.navigation.notice:
            self.navigation.notice = None
        nav = self.navigation
        if key == "5" and not (nav.stack or nav.period or nav.reasoning_view):
            nav.quota_view = not nav.quota_view
            nav.quota_scroll = 0
        elif key in HOME_PROVIDER_KEYS and not (nav.stack or nav.reasoning_view):
            nav.home_provider = HOME_PROVIDER_KEYS[key]
            nav.list_scroll = 0
            nav.selected_id = None
            nav.reconcile(nav.provider_ids.get("all", nav.ids))
            if nav.period:
                nav.selected_top_id = None
                nav.top_scroll = 0
            if nav.quota_view:
                nav.quota_scroll = 0
        elif nav.stack and not nav.stack[-1].detail_activity_id and key in ("1", "2", "3"):
            screen = nav.stack[-1]
            if key == "1":
                screen.focus = "overview"
            elif key == "2":
                screen.focus = "activity"
            elif screen.child_ids:
                screen.focus = "subagents"
                if screen.selected_child_id not in screen.child_ids:
                    screen.selected_child_id = screen.child_ids[0]
        elif nav.stack and not nav.stack[-1].detail_activity_id and key in ("i", "I"):
            nav.toggle_inspector()
        elif not nav.stack and not nav.period and key in ("LEFT", "a", "A", "h"):
            if nav.quota_view:
                nav.cycle_quota_win(-1)
            elif nav.home_focus == "usage":
                nav.move(-1)
            elif not nav.reasoning_view and nav.home_focus == "threads":
                nav.cycle_home_chat_scope(-1)
        elif not nav.stack and not nav.period and key in ("RIGHT", "d", "D", "l"):
            if nav.quota_view:
                nav.cycle_quota_win(1)
            elif nav.home_focus == "usage":
                nav.move(1)
            elif not nav.reasoning_view and nav.home_focus == "threads":
                nav.cycle_home_chat_scope(1)
        elif not nav.stack and not nav.period and not nav.quota_view and not nav.reasoning_view and nav.home_focus == "usage" and key in ("v", "V"):
            nav.toggle_window_mode()
        elif not nav.stack and not nav.period and not nav.quota_view and not nav.reasoning_view and key in ("i", "I"):
            nav.toggle_inspector()
        elif nav.reasoning_view and not nav.stack and key in ("r", "R"):
            nav.reasoning_refresh_requested = True
        elif nav.reasoning_view and not nav.stack and key in ("u", "U"):
            nav.cycle_reasoning_unit()
        elif nav.reasoning_view and not nav.stack and key in ("b", "B"):
            nav.cycle_reasoning_baseline()
        elif nav.quota_view and not nav.stack and not nav.reasoning_view and key in ("r", "R"):
            nav.quota_refresh_requested = True
        elif nav.quota_view and not nav.stack and not nav.reasoning_view and key in ("e", "E"):
            nav.toggle_quota_effort()
        elif nav.quota_view and not nav.stack and not nav.reasoning_view and key in ("u", "U"):
            nav.cycle_reasoning_unit()
        elif nav.quota_view and not nav.stack and not nav.reasoning_view and key in ("b", "B"):
            nav.cycle_reasoning_baseline()
        elif nav.quota_view and not nav.stack and not nav.reasoning_view and key == "$":
            nav.toggle_measure()
        elif nav.period and not (nav.stack or nav.reasoning_view) and key in ("v", "V"):
            nav.toggle_window_mode()
        elif nav.period and not (nav.stack or nav.reasoning_view) and key in ("LEFT", "a", "A", "h"):
            nav.cycle_period(self.clock(), reverse=True)
        elif nav.period and not (nav.stack or nav.reasoning_view) and key in ("RIGHT", "d", "D", "l"):
            nav.cycle_period(self.clock(), reverse=False)
        elif nav.period and not (nav.stack or nav.reasoning_view) and key == "[":
            nav.shift_period(-1)
        elif nav.period and not (nav.stack or nav.reasoning_view) and key == "]":
            nav.shift_period(1)
        elif nav.period and not (nav.stack or nav.reasoning_view) and key in ("t", "T"):
            nav.reset_period_offset()
        elif key in ("UP", "k", "w", "W"):
            self.navigation.move(-1)
        elif key in ("DOWN", "j", "s", "S"):
            self.navigation.move(1)
        elif key in ("TAB", "\t"):
            self.navigation.tab()
        elif key in ("SHIFT_TAB", "shift_tab"):
            self.navigation.tab(reverse=True)
        elif key in ("ENTER", "e", "E", chr(13), chr(10)):
            self.navigation.enter()
        elif key in ("p", "P"):
            self.navigation.toggle_prompt()
        elif key in ("$", "c", "C"):
            self.navigation.toggle_measure()
        elif key in ("g", "G"):
            self.navigation.toggle_graph_split()
        elif key in ("m", "M", "f", "F"):
            if nav.reasoning_view and not nav.stack:
                nav.toggle_reasoning_expanded()
            elif nav.quota_view and not nav.stack:
                nav.toggle_quota_expanded()
            elif nav.period and not nav.stack:
                nav.toggle_period_models()
            elif nav.stack:
                self.navigation.toggle_models()
        elif key in ("ESC", chr(27)):
            self.navigation.escape()
        elif key in ("q", chr(3)):
            return False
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
