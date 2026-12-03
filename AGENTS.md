# Agent guidelines for T3 Telemetry

## 1. Domain language and context

Always follow [.agent-docs/CONTEXT.md](/.agent-docs/CONTEXT.md) for binding definitions of domain terms:

- **App thread**: A top-level or child conversation thread managed by T3 Code (`orchestration_v2_projection_threads`). Avoid: *session*, *chat room*.
- **Provider thread**: A driver-specific execution thread (`orchestration_v2_projection_provider_threads`) linking an app thread to a native harness (e.g. Antigravity conversation UUID, Codex thread ID). Avoid: *native session*, *driver chat*.
- **Provider turn**: A single user-prompt-to-completion cycle in `orchestration_v2_projection_provider_turns`. Avoid: *message*, *round*.
- **Model step**: A single planner inference call within an Antigravity conversation (`step_type = 15` in `<nativeId>.db`, `PLANNER_RESPONSE` in `transcript.jsonl`). Avoid: *turn*, *chunk*.
- **Subagent link**: A parent-to-child relationship joining a parent app thread to a delegated child run or native subagent conversation. Avoid: *fork*, *thread branch*.
- **Rollup total**: The combined token and step metrics of a root app thread plus all descendant subagent links. Avoid: *grand total*, *global usage*.
- **Native session**: A conversation or run log produced directly by an agent harness on the local machine (`claude:<id>`, `codex:<id>`, `antigravity:<id>`).
- **Session binding**: A mapping in `t3_bindings` linking a native session key to a T3 Code app thread and provider thread.
- **Origin**: The environment where a native session was initiated (`T3`, `cli`, `sdk`, `unknown`).

## 2. TUI Architecture & Live Loop Discipline

- **Reference terminal size**: Design and verify TUI layouts at 110 columns × 61 rows. Also check a narrower terminal (80 × 24) when changing responsive layout.
- **4-row frame chrome**: Every live TUI screen uses a 4-row layout (`header: 1`, `tab_bar: 1`, `body_panel: flex`, `footer: 1`), so screen body renderers (`_browser_frame`, `session_frame`, `usage_frame`, `quota_frame`) compute `inner_height = max(1, height - 5)` to account for the header, pinned tab bar, panel borders, and footer.
- **`_browser_frame` argument compatibility**: In [/src/t3_telemetry/cli.py](/src/t3_telemetry/cli.py), `_browser_frame(...)` is invoked across multiple event loop paths (periodic deadline refresh, keypress handling, terminal resize) and across various screen states (`overview`, `usage`, `quota`, `session`, plus `show_help`).
  - `_browser_frame` MUST accept `**extra: Any` and support backward-compatible argument aliases (such as `quota_effort`, `period_effort`, `effort`, `reasoning`, and `reasoning_refreshing`).
  - Never allow strict keyword constraints on `_browser_frame` that crash the live event loop with `TypeError: _browser_frame() got an unexpected keyword argument` when screen metrics or cache parameters are modified.
  - When introducing or refactoring screen state or metrics, ensure keyword argument parity across all call sites in `run_live_loop` and the signature of `_browser_frame`.
- **Screen View Precedence**: Flat route dispatch in `_browser_frame` based on `nav.route` (`"session"` if `nav.stack` else `nav.tab`):
  1. `nav.route == "session"` and `node`: Session detail view (`session_frame` — `Overview` + conditional `Subagents`)
  2. `nav.route == "quota"`: Quota screen (`quota_frame`)
  3. `nav.route == "usage"`: Usage dashboard (`usage_frame`)
  4. Fallback (`"overview"`): Home Overview (`_home_body` — `Limits` + `Chats`)
  5. Modal overlay: When `nav.show_help` is `True`, the rendered frame is dimmed and overlaid with `help_modal_overlay(...)` (`Keyboard Shortcuts`).

## 3. Testing discipline

- Run tests using the virtual environment:
  ```bash
  .venv/bin/pytest
  ```
- Fast single-file test runs during development:
  ```bash
  .venv/bin/pytest tests/test_cli_and_ui.py
  ```
- Always verify all unit tests pass before finishing changes.

## 4. Development constraints

- Do not commit `.agent-docs/` or `.worktrees/` to git branches.
- In repository documentation, use repository-rooted links (`/src/...`, `/.agent-docs/...`), reserving host-absolute `file:///` URLs strictly for chat output.
