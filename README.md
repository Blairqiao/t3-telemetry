# t3-telemetry

`t3-top` is a terminal telemetry companion for [T3 Code](https://github.com/pingdotgg/t3code). It shows token usage, estimated cost, context-window occupancy, cache efficiency and subagent trees for the coding agents T3 drives: **Claude Code**, **Codex** and **Antigravity**. It also counts sessions you ran outside T3, such as `claude`, `codex` or `agy` in a plain terminal or through an SDK, and totals them by provider in an **Other** chats view (press `M` on Home).

Usage numbers come from each harness's own session files, which `t3-top` indexes into a small local SQLite store. Thread titles, lineage and status come from T3's own database, which is opened read-only.

## Requirements

- macOS or Linux. Live mode needs a POSIX terminal; Windows is not supported.
- [`uv`](https://docs.astral.sh/uv/). It fetches Python 3.12+ itself if needed.
- T3 Code, for thread titles and the per-thread screens. Without it, `t3-top` still shows usage from native session files and tells you where it looked for T3.

## Install

```bash
uv tool install git+https://github.com/Blairqiao/t3-telemetry
t3-top --sync   # one-time backfill of your existing history
t3-top
```

No configuration is required for basic usage; the first run indexes every session file it finds, with progress on screen, after which syncing is incremental and runs in the background.

For multi-account Antigravity setups or a custom `agy` binary location, an optional configuration file is supported at `~/.t3-telemetry/config.toml` (override with `T3_TELEMETRY_CONFIG`).

To work on it from a clone:

```bash
git clone https://github.com/Blairqiao/t3-telemetry && cd t3-telemetry
uv run t3-top
uv run pytest
```

## Where data comes from

Each location resolves in this order: CLI flag, then environment variable, then default.

| Data | Default | Override |
|---|---|---|
| Telemetry store (written by `t3-top`) | `~/.t3-telemetry/telemetry.sqlite` | `--store`, `T3_TELEMETRY_STORE` |
| T3 userdata (`statev2.sqlite`) | `$T3CODE_HOME/userdata`, else `~/.t3/userdata` | `--t3-dir`, `T3_TELEMETRY_T3_DIR` |
| Configuration file | `~/.t3-telemetry/config.toml` | `T3_TELEMETRY_CONFIG` |
| Claude Code sessions | `~/.claude/projects/*/*.jsonl` and `*/*/subagents/agent-*.jsonl` | `CLAUDE_CONFIG_DIR` |
| Codex sessions | `~/.codex/{sessions,archived_sessions}/**/rollout-*.jsonl` | `CODEX_HOME` |
| Antigravity (via T3) | `<t3-dir>/providers/antigravity/*/antigravity-acp/conversations/*.db` | follows `--t3-dir` |
| Antigravity CLI | `~/.gemini/antigravity-cli/{conversations,brain}` | `ANTIGRAVITY_CLI_DIR` |
| 5-hour and weekly limits | `<t3-dir>/logs/provider/events.*.log`, Codex rollouts, Claude transcripts, live CLIs (`agy`, `claude`, `codex`) | `--offline`, `T3_TELEMETRY_OFFLINE` |

If `statev2.sqlite` is missing or unreadable, `t3-top` prints the path it checked (live mode shows it in the footer) and carries on with usage from the session files.

## Privacy

- **Local data:** Telemetry records stay on your machine. T3's database and the Antigravity databases are opened read-only (`?mode=ro`). Harness files are only read. `t3-top` never reads T3's `secrets/`, `clerk/`, or auth tables. T3's `acp_token.json` is never read or written.
- **Live quota queries:** Provider CLIs contact their services using their existing sign-ins to retrieve rate limits. These queries run no models. To display current 5-hour and weekly windows, `t3-top` invokes:
  - Antigravity: `agy -p /usage --output-format json` per configured account (authenticating via that account's keychain).
  - Claude Code: `claude -p /usage --no-session-persistence --output-format stream-json --verbose` (reads rate limits without creating session transcripts or running models).
  - Codex: `codex app-server` over stdio JSON-RPC (`account/rateLimits/read`, matching T3's internal query).
  These checks run once every 60 s in live mode, once for `--limits`, and never otherwise. `--offline` or `T3_TELEMETRY_OFFLINE=1` disables all background CLI queries and live limits fetches.
- **Store contents:** The store keeps token counts, model names, timestamps, session titles and working directories. It also keeps short excerpts for the activity screens: each prompt and reply is cut to 2,000 characters, and each tool-call description to 300. Delete `~/.t3-telemetry/` to remove all of it.

## Supported harnesses

| Harness | Source | Status |
|---|---|---|
| Claude Code (including subagents) | native JSONL transcripts | supported |
| Codex | native rollout logs | supported |
| Antigravity | native conversation databases | supported |
| Anything else T3 drives (OpenCode, …) | T3's own per-turn usage records | totals only, shown as **Other** |

A T3 thread whose harness has no parser still counts toward usage, from the turn totals T3 recorded, labelled "Other". It has no activity detail, and sessions run outside T3 aren't counted. A real parser fixes both: see [CONTRIBUTING.md](CONTRIBUTING.md#adding-a-harness). An OpenCode parser would be very welcome.

## Estimated costs

Press `$` to switch between tokens and estimated USD. Costs are **estimates at API list prices**, taken from a static table in [`src/t3_telemetry/prices.py`](src/t3_telemetry/prices.py). The date the table was last checked is shown in the footer in cost mode. On a subscription plan, the figure is what the same work would cost on the API. Models missing from the table show as `unpriced` rather than `$0`. To add or correct a rate, see [CONTRIBUTING.md](CONTRIBUTING.md#updating-prices).

## 5-hour and weekly limits

The top header on period and session screens displays a compact limits strip across all configured providers (for example, `Claude 43% 2h 10m (wk 20%)  ·  Codex --%  ·  Gemini - Main 74% 4h 10m (wk 41%)`). On narrow screens or split panes, the 5h countdowns are dropped first, then the weekly shares, to keep the strip on a single line (`Claude 43%  ·  Codex --%  ·  Gemini - Main 74%`).

The Home screen includes a dedicated boxed **Limits** panel with one row per provider account showing the used share of the current 5-hour window, a visual bar, and when the window resets, followed by the same for the weekly window when the provider reports one. Narrow terminals drop the weekly reset time, then the weekly bar, then the weekly window, before touching the 5h countdown. When terminal height is constrained, this box is omitted to preserve space for the chats list.

Weekly windows come from the same sources as the 5h ones: Claude's `seven_day` / `weekly_all` window (per-model `weekly_scoped` caps are skipped), Codex's 10080-minute window, and agy's `weekly` buckets (only in groups that also have a 5h bucket, so a single model's own weekly cap doesn't pin the reading at 100%). `t3-top --limits` prints the same rows to standard output (combine with `--json` for machine-readable output).

| Provider | Where the reading comes from |
|---|---|
| Claude | `rate_limit_event` messages in T3's provider logs, and live `claude -p /usage --no-session-persistence`. Claude Code's own transcripts only record the window when a request is rejected, so live querying provides the current server-side window. |
| Codex | `rate_limits` in Codex rollout files (T3 and CLI sessions alike), T3's `account/rateLimits/updated` events, and live `codex app-server` (`account/rateLimits/read`). |
| Antigravity | Live `agy -p /usage --output-format json` executed per account with its own HOME directory. |

Each row shows the newest reading. `as of HH:MM` marks a reading more than two minutes old.

Readings are also polled live in parallel, every 60 s in live mode and once for `--limits`, by asking the CLIs themselves:

- `claude -p /usage --no-session-persistence --output-format stream-json --verbose`
- `codex app-server` over stdio JSON-RPC (`account/rateLimits/read`, matching T3)
- `agy -p /usage --output-format json`

These calls run no models and leave no session transcripts. This matters because the window runs on the provider's clock even when you are idle, so local files can go quiet while a window keeps counting down. The newer of a file reading and a live reading is shown.

With no reading at all (for example when `--offline` is set or when a CLI cannot be reached), the row shows `--% ░░░░░░░░░░  reset time unknown` (and the header strip shows `Provider --%`). While an initial fetch is in progress, the strip displays `…`; if an error occurs, it displays `?`.

Session and weekly usage include pace arrows: red `↑` means usage exceeds the elapsed share of the five-hour or seven-day window, green `↓` means it is below pace, and `→` means it is within half a percentage point of pace. Header countdowns use compact times such as `2h05m`.

Passing `--offline` or setting `T3_TELEMETRY_OFFLINE=1` disables all live polling and CLI limits queries.

### Antigravity configuration

`agy` keeps its sign-in in the macOS keychain under `$HOME`. Because T3's credentials are never read directly, `t3-top` executes `agy` using the account's HOME:

- **Single account:** If you have only one Antigravity account and no configuration file, the real `$HOME` is used automatically as fallback.
- **Multiple accounts:** When multiple Antigravity accounts are configured in T3, map each provider instance ID to an `agy` HOME in `~/.t3-telemetry/config.toml` (override path with `T3_TELEMETRY_CONFIG`):

```toml
[antigravity.homes]
antigravity_gemini_main = "~"
antigravity_gemini_secondary = "~/.config/agent-ping/homes/agy-2"

[antigravity]
binary = "/path/to/agy"  # optional binary path override
```

When multiple Antigravity accounts are configured, any unmapped account reports `no agy HOME configured`.

### Provider limit notes

Rows without a reading show an unknown reset time or a short status note:

- **General:**
  - `off (--offline)`: Live polling disabled via `--offline` or `T3_TELEMETRY_OFFLINE=1`.
  - `fetching…`: Initial background check in progress.
  - `reset time unknown`: No reading available.
- **Antigravity:** `no agy HOME configured`, `agy HOME missing`, `agy not installed`, `agy timed out`, `agy failed to start`, `not signed in`, `agy failed (exit n)`, `unexpected agy output`, `no 5h window reported`, or `quota fetch failed`.
- **Claude:** `claude not installed`, `claude timed out`, `claude failed to start`, `not signed in`, `claude failed (exit n)`, or `no 5h window reported`.
- **Codex:** `codex not installed`, `codex timed out`, `not signed in`, `codex refused the request`, `codex failed to start`, or `no 5h window reported`.

## Quota efficiency

Run `t3-top --quota` to estimate subscription quota used per model, compare it with
API pricing, and see how much quota is left before a reset. The report uses the last
14 days of stored telemetry. Add `--json` for per-token-kind estimates and machine-readable
output, or `--offline` to use stored quota readings and file history.

Antigravity quota history starts when you first run t3-top with live polling enabled.
Leave the dashboard open or run `t3-top --quota-poll` to keep recording readings
every minute. Pools display `collecting` until there is enough data for an estimate.

- **Tokens / 1%** and **Tokens / 100%** estimate the token count for one percentage
  point and a full quota window. Each estimate uses the model's fitted burn rate at
  the pool and window's observed mix of input, cached, and output tokens. Full-window
  values extrapolate that rate. A dash indicates an unavailable estimate, including
  when the fit performs no better than a flat average or the priced model's fitted
  rate range reaches zero.
- **tokens used** (or **cur. used** on compact displays) shows the estimated token
  count consumed so far in the active window alongside the current quota percentage
  (e.g., `384.2M (78%)`).
- **× per token** compares models at the pool's observed mix of input, cached, and output
  tokens. A model at 1.6× uses about 60% more quota per token than the cheapest model
  with enough evidence for comparison.
- **quota ∝ API price** says whether the models' fitted quota use per API-equivalent
  dollar agrees within the fit's tolerance or estimated ranges.
- **implied $/1M in/out** translates an unpriced model's fitted quota weights into
  estimated per-million-token prices using the pool's reference quota per dollar.
- **Headroom** shows the latest quota used, projected block time at the recent burn
  rate, and how many API-equivalent dollars or tokens would fit if you used one model.

Claude and Codex history is reported in whole percents, so those estimates have lower
confidence than fits from Antigravity's precise readings.

## Reasoning level comparison (`--reasoning`)

Run `t3-top --reasoning` to compare token usage and estimated API cost by provider,
model, and reasoning level. Multipliers use `medium` as the baseline by default.
Use `--baseline low` to compare against low effort, `--days 14` to restrict the
time window, or `--provider codex` to select one provider. The provider choices
are `all`, `claude`, `codex`, and `antigravity`. The report uses local telemetry.

Claude levels come from recorded request or message effort. Codex uses rollout
effort settings and T3 run metadata for backfilled steps. Antigravity uses
reasoning suffixes in model names. The report counts steps without a usable label
and excludes them from the comparisons.

`--unit turn` (the default) sums model steps within user turns, so tool calls and
follow-up requests count toward the same turn. `--unit step` compares individual
model requests, and `--unit both` shows both views. Medians help show a typical
sample when a few large turns raise the mean. `--json` always includes both views
and their means, medians, totals, and ratios. A dash in text or `null` in JSON marks
an unavailable comparison, such as a model without baseline samples.

## Command-line options

| Flag | What it does |
|---|---|
| *(none)* | Live dashboard. |
| `QUERY` | Open a thread by ID prefix, native session ID prefix, or title substring. |
| `--once` | Print one snapshot of the latest (or queried) thread and exit. |
| `--json` | Print JSON and exit. Works with thread telemetry, `--list`, `--sessions`, `--limits`, `--quota`, and `--reasoning`. |
| `--list` | List recent T3 threads with totals and exit. |
| `--sessions` | List native sessions in the store (T3, CLI and SDK) and exit. |
| `--limits` | Print each provider account's current 5-hour and weekly usage windows and exit. Combine with `--json`. |
| `--quota` | Estimate per-model subscription quota use and show headroom. Combine with `--json`. |
| `--reasoning` | Compare per-model token usage and estimated API cost by reasoning level. |
| `--days N` | Limit the reasoning report to the last N days. |
| `--unit turn\|step\|both` | Choose the aggregation unit for reasoning report text output. |
| `--baseline LEVEL` | Set the reasoning level used for comparison. Defaults to `medium`. |
| `--provider PROVIDER` | Filter the reasoning report by provider. Defaults to `all`. |
| `--quota-poll` | Record quota readings every 60 seconds without the dashboard. |
| `--offline` | Run offline: disable live 5h and weekly limits from `agy`, `claude`, or `codex` (env: `T3_TELEMETRY_OFFLINE=1`). |
| `--sync` | Sync the store once, print counts, and exit. |
| `--no-store` | Don't sync; read the store as it is. |
| `--store PATH` | Use a different store file. |
| `--t3-dir PATH` | Use a different T3 userdata directory. |
| `--interval SECONDS` | Live refresh interval (default 0.5). |
| `--max-steps N` | Recent activity entries to keep per thread (default 20). |

## Usage

### Live watch mode

Live watch mode refreshes provider limits, usage totals, and the chat list at a configurable polling interval:

Live mode opens the app-thread list. Passing a thread query opens that thread's detail screen initially.

```bash
# Open the live dashboard
t3-top

# Watch a specific thread by ID prefix or title substring
t3-top th-root-alpha
t3-top "feature implementation"

# Print provider 5-hour and weekly rate limits
t3-top --limits

# Run in offline mode (no live CLI quota polling)
t3-top --offline

# Adjust polling interval (default: 0.5s)
t3-top --interval 1.0

# Limit recent counted activity history (default: 20)
t3-top --max-steps 15
```

#### Keys

The bottom footer dynamically reflects the available keys for the current screen and focus:

- **1-4**: Switch provider filter tab on Home, Period, and Quota screens (`1-4 provider`: All, Claude, Codex, Antigravity). In a session, **1-3** (or **1-2** without subagents) directly switches session tabs (`1-3 tab` / `1-2 tab`: Overview, Activity, and Subagents when present).
- **5**: Open or close the Quota page from Home (`5 quota`). Inside Quota, each provider panel features an **Effort ×** column comparing top reasoning multipliers. Use **1-4** to filter by provider, **A/D** or **Tab** to switch windows (`all`, `5h`, `weekly`), **W/S** to scroll, **M** to toggle expanded mode (showing low-confidence models, unfitted pools, and inline thinking level breakdowns), **E** to open the full reasoning detail view, **U** to cycle effort unit (`turn`/`step`), **B** to cycle effort baseline, **$** to toggle measure, **R** to refresh, and **Esc** or **5** to return home.
- **Tab**: Switch between Usage and Chats on Home (`Tab chats` when Usage focused, `Tab usage` when Chats focused), cycle tabs in a session (`Tab activity` / `Tab subagents` / `Tab overview`), or switch between page and actions in activity details (`Tab actions` / `Tab page`). Shift-Tab cycles session tabs in reverse.
- **A / D** (or **← / →**, **h**): When Usage is focused on Home, move selection across calendar periods (`A/D period`).
- **W / S** (or **Up / Down**, **k / j**): Move selection in lists (`W/S move`), scroll details (`W/S scroll`), or select an action item (`W/S select`).
- **E / Enter**: Open selected chat thread or period (`E/Enter open`), open top thread on period screens (`E/Enter open thread`), drill into a child subagent on Subagents (`E/Enter open subagent`), open activity details on Activity tab (`E/Enter details`), or expand full action text (`E/Enter full text`).
- **$** or **c**: Toggle usage numbers between token counts and estimated USD cost (`$ tokens` / `$ cost`).
- **I**: Toggle the Inspector side pane in the chats box on Home (`I inspector`) or the preview side pane on session list tabs (`I preview` on Activity and Subagents), available when terminal inner width is at least 110 columns.
- **V**: Open the focused chat's grouped model history at any width. Scroll with **W/S** and return with **Esc**.
- **F**: Switch focus between Top threads and Providers & models on a period screen for scrolling. **Tab/Shift-Tab** cycle day/week/month and **A/D** move through calendar dates within the period screen.
- **P**: Toggle prompt expansion in activity details (`P prompt`).
- **M**: Expand or collapse per-model rows in the Providers & models tables on the session Overview and period screens (`M models` / `M fewer models`). Collapsed, a provider with several models is one row of totals (`▸ Claude · 2 models`); expanded, the provider row is a label (`▾`) and each model gets its own row, as space allows.
- **G**: Switch period chart between provider and scope splits (`G split`).
- **Esc**: Return one level back (`Esc back`) or return home from a period screen (`Esc home`).
- **q** or **Ctrl-C**: Quit `t3-top` cleanly (`q quit`).

Standalone `t3-top --quota` and `t3-top --reasoning` retain their existing options and output.

### Snapshot mode

Print a single telemetry snapshot to standard output and exit:

```bash
# Print snapshot of the latest active thread
t3-top --once

# Print snapshot of a specific thread
t3-top th-root-alpha --once
```

### List threads

List recent application threads with model, status, subagent counts, and rollup token totals:

```bash
# Formatted Rich table
t3-top --list

# Machine-readable JSON array of thread summaries
t3-top --list --json
```

### JSON export

Export detailed telemetry for a selected thread and its full subagent tree:

```bash
t3-top --json
t3-top th-root-alpha --json
```

### Terminal navigation and controls

Live watch mode provides an interactive terminal browser with full keyboard navigation across root application threads, session tabs, and subagent trees:

- 1 through 4: Switch the provider filter tab on the home screen border (`1-4 provider`: All, Claude, Codex, Antigravity). In a session, keys 1 through 3 (or 1-2 without subagents) switch tabs (`1-3 tab`).
- Up / Down, k / j, or W / S: Move selection in the home T3 chat list (`W/S move`), select top threads on a period screen (`W/S move`), select child subagents on the session Subagents tab (`W/S move`), select activity entries on the session Activity tab (`W/S move`), scroll open activity details (`W/S scroll`), or select an action item when the actions list is focused (`W/S select`).
- Left / Right, h, or A / D: Move selection across usage periods (Today, This week, This month) when the Usage section is focused on Home (`A/D period`).
- Tab: Switch between Usage and Chats sections on the home screen (`Tab chats` when Usage is focused, `Tab usage` when Chats is focused), cycle tabs in a session (Overview, Activity, Subagents), or switch focus between the page and actions list in activity details (`Tab actions` / `Tab page`). Shift-Tab cycles tabs in reverse.
- E or Enter: Open the session screen for the selected app thread or period screen for a selected usage period (`E/Enter open`), open a top thread from a period screen (`E/Enter open thread`), drill down into a highlighted child subagent on the Subagents tab (`E/Enter open subagent`), open details for the selected activity entry on the Activity tab (`E/Enter details`), drill into a linked child subagent in a launch activity detail (`E/Enter open subagent`), or open full text for a selected action item (`E/Enter full text`).
- $ or c: Toggle all usage numbers between token counts and estimated USD cost (`$ tokens` / `$ cost`).
- I: Toggle the Inspector side pane in the chats box on Home (`I inspector`) or the preview side pane on session list tabs (`I preview`), available when terminal inner width is at least 110 columns.
- M: On session and period screens, expand or collapse per-model rows in Providers & models tables (`M models` / `M fewer models`).
- P: Toggle prompt expansion in activity details (`P prompt`).
- G: Switch the period usage chart between provider and scope splits (`G split`).
- Escape: Return one level back, restoring focus, selection, and scroll position (`Esc back`). From a period screen, return home with the period selection preserved (`Esc home`). A child opened from a launch returns to that launch detail first.
- q or Ctrl-C: Exit t3-top cleanly and restore the terminal to canonical cooked mode (`q quit`).

#### Screens and breadcrumbs

The browser supports hierarchical navigation across primary view levels:

1. Home screen: Combines real-time workspace activity, aggregated token usage, and recent chats:
   - Header metrics: Top header displays `t3-top` alongside live workspace metrics: today's total usage, usage this hour, running/idle thread status, background syncing indicator, and the current date.
   - Provider tabs: Outer panel border features provider filter tabs (`1 ● All │ 2 Claude │ 3 Codex │ 4 Antigravity`) switched with keys `1`–`4` to filter both usage and chat lists.
   - Limits box: Shows measured 5-hour and weekly use and reset times when space and current readings allow. Press `5` from Home to open the dedicated Quota page, which groups each provider into its own panel with separated 5-hour and weekly quota sections. Each section lists per-model 100% quota token capacity, estimated API cost, estimated tokens left, and relative quota usage per token (`Rel / tok`). Use `1`–`4` to filter by provider, `A/D` or `Tab` to filter windows (`all`, `5h`, `weekly`), `W/S` to scroll, `M` to include low-confidence models and unfitted pools, `R` to refresh, and `Esc` or `5` to return home. Run `t3-top --quota` for the full fit diagnostics.
   - Usage cards: Displays token consumption across local calendar periods: Today, This week (starting Monday), and This month, along with each period's date range. When terminal inner width is at least 72 columns, usage is displayed as three side-by-side cards with proportional bars and sparklines; under 72 columns, it falls back to a compact row list. Pressing Tab switches focus to the Chats section (`Tab chats`). When Usage is focused, navigate periods horizontally with `A / D` (or `← / →`, `h`), and press `Enter` to open the selected period screen.
   - Chats box: T3, CLI, and SDK chats share a list ordered by recent activity. Each row shows the recorded starting model and additional provider families in first-use order, such as `argon-4+Codex+Claude`. Before activity is recorded, the current model is provisional. Mixed chats appear under each observed provider filter and keep their whole-chat lifetime totals. Where space allows, the row shows its origin. Narrow rows shorten model and provider labels to fit.
   - Inspector: Press `I` to toggle the side pane when the inner width is at least 110 columns. The Inspector shows current chat metadata and recorded models grouped by provider. Press `V` on a focused chat for the scrollable history, including groups clipped from the side pane.
2. Period screen: Detailed breakdown for a selected calendar period (Today, This week, or This month):
   - Breakdown: Total, cache hit, cache write, uncached input, and output are shown in tokens or estimated USD. Output includes stored reasoning tokens. Hit % divides cache reads by cache reads plus cache writes and uncached input in either measure. Unpriced usage is identified alongside the list-price estimates. The figures stay on one line, with a colored square before each token kind that matches its segment in the solid kind bar below; labels shorten on narrow terminals instead of wrapping.
   - Usage over time: Stacked bar chart broken into hourly buckets (Today) or daily buckets (This week and This month; merged when terminal width requires). Bars stack provider tokens with distinct glyphs and colors: Claude (`█`, dark orange), Codex (`▓`, green), Antigravity (`▒`, medium purple), and Other (`░`, grey). A legend displays each provider's color and total tokens. Axis labels are evenly spaced, each under its own bar. Future time buckets display `·`.
   - Providers & models table: Lists provider totals with compact token or USD columns and cache hit rate. When there is room, a **Max ×** column shows each model's largest total-token (or, in `$` mode, cost) multiplier over the baseline effort level within the period; a collapsed provider row shows the largest across its models. Press `F` to focus the expanded model rows and `W/S` to move. Press `E/Enter` for effort statistics scoped to that provider, model, and calendar range. The effort report shows output, total tokens, and estimated cost per level with multipliers, totals, steps per turn count, labeled and excluded samples, and the selected baseline. Press `U` for turns or steps, `B` to cycle baselines, `$` to change the emphasized measure, `M` for medians and sums, `R` to refresh, or `Esc` to return to the model row.
   - Top threads: Root threads ranked by in-period token usage, with descendant subagents rolled into the root app thread. Chats run outside T3 are ranked alongside and open the same way. Displays the root thread title, active provider families, and total tokens.
   - Navigation: Up / Down selects a thread; Enter opens the thread's detail screen with a breadcrumb starting with the period name (for example, `This week › Root Thread`). Pressing Escape returns to the period screen with the top thread selection preserved; pressing Escape again returns home with the period row still selected.
3. Session screen (Overview, Activity, and Subagents tabs): Opening an app thread or subagent provides dedicated tabs switched with `1`–`3` or Tab:
   - **Header strip**: Top line displays `t3-top`, lineage breadcrumb (`Today › Root Thread › Child Subagent`), thread status, lifetime token or estimated cost total, model pill, and date.
   - **Border tabs**: Panel top border features inline tabs (`1 ● Overview │ 2 Activity <count> │ 3 Subagents <count>`), switched with `1`–`3` or Tab / Shift-Tab.
   - **Overview tab**: A consolidated view of thread telemetry in aligned boxed panels:
     - **Usage**: A boxed grid of two scopes (`Whole chat · this agent` and `Chat + subagents`) with Tokens (or Est. $) and Time columns, followed by the token-mix breakdown bar and compact legend. When inner width is at least 110 columns, horizontally stacks with an **About** box showing model, status, step count, estimated cost, and context usage.
     - **Context**: Boxed panel with the context window occupancy history graph absorbing spare height, showing automatic token ceiling scale, limit, provenance (`Measured`, `Estimated`, or `Unknown`), and peak retention across drops.
     - **Providers & models**: Boxed panel with hierarchical table breaking down token usage by provider family (Claude, Codex, Antigravity, Other) and individual model sub-rows (press `M` to expand), reporting Cache hit, Cache write, Uncached, Output, Total, and Hit % (toggle between tokens and estimated cost via `$`).
   - **Activity tab**: Boxed stream of provider turns and model inference steps showing the token mix bar, model, cache hits, new input tokens, output tokens, total tokens or cost, and duration. Navigate entries with `W / S` and press `E / Enter` to open detailed step telemetry. When terminal inner width is at least 110 columns, pressing `I` toggles a side **Preview** pane showing status, duration, token usage, and tool names for the selected entry.
   - **Subagents tab**: Present when the thread has child subagents, providing a dedicated boxed table listing child status, model pill, step count, thinking/response tokens, total tokens or cost, and duration. Navigate with `W / S` and press `E / Enter` to drill down into a child subagent. When terminal inner width is at least 110 columns, pressing `I` toggles a side inspector pane for the selected subagent.

When drilling down into child or native subagents, pressing Escape ascends the stack one level at a time, returning from Activity detail to the Activity tab, and from subagents back to the parent session with previous cursor selections and scroll positions preserved.

#### Header and thread selection

The top header displays the 5-hour and weekly limits strip on Home and period screens, keeping current provider rate limits visible while browsing chats and periods. On session screens, the header displays the session identity strip with breadcrumbs, status, and spend.

Passing a thread query on the command line initially resolves and focuses that thread in the detail view.

#### Metric scopes and activity kinds

Token telemetry is reported across three explicit scopes:

1. Current turn: Metrics for the active or latest provider turn reconstructed from harness turn records. Claude turns start at each user prompt. If an active turn is still in-flight or token counts have not yet been recorded, current turn availability is reported as unavailable rather than inventing zero usage.
2. Whole chat · this agent: Metrics consumed directly by the inspected agent, excluding child activity.
3. Chat + subagents: Totals for the inspected agent and its descendants. Child activity stays separate from the agent's own activity.

The live session Overview shows scopes 2 and 3. The current turn appears in `--once` and `--json` output; in live mode, per-turn detail is on the Activity tab.

When the store is synchronizing or awaiting its initial sync, metric scopes, activity tokens, and thread totals report `syncing…` until incremental ingestion is ready. Telemetry rollups also report a provider split (`by_provider`) breaking down token totals across provider families (Claude, Codex, Antigravity).

Provider turns (Claude or Codex turn boundaries) and model inference steps (Antigravity steps) are tracked distinctly via `provider_turn_count` and `model_step_count`. Duration is the sum of recorded agent step and turn durations. Concurrent subagents can overlap, so this total is not wall-clock elapsed time.

Claude records uncached input directly; for Codex, uncached input is `inputTokens − cached − cache creation`, totals include cache creation, and `--json` steps and summaries include `new_input_tokens` and `context_read_tokens`.

#### Activity details and retention

Activity rows show a recorded description, total tokens, and duration. Visible ranges indicate the list window, and selection scrolls at the visible boundary. Open details to inspect the detail sections (Tokens breakdown separating cache hit, cache write, uncached, response, thinking, and cost, What it did timeline, Prompt with `P` to expand, Details footer). Provider-turn totals cover the entire turn, including any listed tools. Missing usage differs from recorded zero; approximate or partial totals are marked.

Descriptions use recorded command, path, task, or explicitly associated message fields. Name-only tools and unassociated turns report unavailable details. T3 message associations require explicit references; arbitrary provider logs are not searched. Retained text is bounded and truncation is labeled. Recorded commands are displayed as text and never executed.

`--max-steps` retains recent counted activities, with known immediate-child launch entries merged separately. Launches do not add child tokens or duration to the parent's own metrics. Unknown launch times remain undated. Launch details remain inspectable when child telemetry is unavailable; navigation requires an available child. Child internal activity appears on the child's overview.

#### Context window occupancy and history

The context graph uses an automatic token axis, separate from recorded context capacity. The ceiling is the smallest 1, 2, or 5 times a power of ten covering displayed history and current usage. Zero and ceiling are labeled, with a midpoint when space permits. A full-height bar does not mean the context window is full. Capacity is labeled separately as Limit. Chronological buckets fit retained samples to the width; range shading preserves peaks above the latest value.

- Context provenance: Labeled as `Measured` when obtained from provider thread records, `Estimated` when reconstructed from Antigravity inference steps, or `Unknown` when omitted.
- Missing and default limits: Known context limits (such as 200k for Claude or 1M for Gemini) are displayed when recorded by the provider. If the limit is unspecified, it is reported as unknown rather than displaying arbitrary defaults as measured.
- Context drops: A decrease is labeled as a context drop. The graph retains the peak within its retained history; a drop alone does not establish that compaction occurred.
- In-memory retention: Context history is retained across live polling ticks and navigation switches using an in-memory LRU store bounded to at most 256 samples per agent for up to 64 recently viewed agents. Unchanged poll samples are deduplicated, and no persistent data is written back to upstream databases.

#### Color legend and status indicators

- Green: Running thread status or context occupancy below 60%.
- Yellow: Cancelled thread titles, context drops, or context occupancy between 60% and 85%.
- Red: Failed thread status or context occupancy exceeding 85%.
- Completed titles use bright blue; idle titles use bright white. Essential titles, values, axes, and controls remain bright. Selection has a contrasting background and a marker for terminals without color. Secondary metadata may be subdued.

#### Noninteractive behavior

In headless environments, CI pipelines, or when stdout is redirected to a pipe, t3-top detects the non-TTY stream and disables raw keyboard handling, printing a single snapshot or structured JSON and exiting immediately.

### Breakdown and estimated cost

Token counts are compact, and their width grows with magnitude: `850`, `12.4k`, `146k`, `3.12M`, `41.8M`. A millions value is never narrower than a thousands value. In tables and lists, millions are bold, thousands are plain, and counts under 1,000 are dim, so large spends stand out when you scan a column.

The breakdown bar, legends, and token tables categorize usage into four token kinds, always shown in this order:

- **Cache hit** (`cache_read`): Prompt context re-read from cache, billed at discounted cache-read rates (`re-read from cache, cheap`).
- **Cache write** (`cache_write`): New prompt context stored into cache for reuse in subsequent turns, billed at cache-creation rates (`stored for reuse, premium`).
- **Uncached** (`input`): Uncached input tokens and cache misses, billed at full standard input price (`cache miss, full input price`).
- **Output** (`output`): What the model wrote, including reply text, tool calls, and thinking / reasoning tokens (`what the model wrote, incl. thinking`). In activity details, output is further detailed into **Response** (reply text and tool calls) and **Thinking** (reasoning tokens, billed as output).

Press `$` or `c` on any screen to toggle usage figures between token counts and estimated USD cost: home period totals, the lifetime total shown beside each chat, the period breakdown, chart, providers & models table and top threads (ranked by the active measure), each agent's usage lines and header total (agent plus all its subagents), and the Subagents and Activity columns. The activity detail always shows both a step's tokens and its estimated cost. The context graph stays in tokens, since it measures window occupancy rather than spend. Press `g` to switch the period chart between provider and scope splits.

Dollars are estimates at API list prices from a static table in `src/t3_telemetry/prices.py` (checked 2026-11-10). On subscription plans this is what the same work would cost on the API. Unknown models are shown as unpriced tokens.

## Ghostty terminal integration

To run `t3-top` alongside T3 Code in a dedicated side pane, add a keybinding to `~/.config/ghostty/config`:

```text
keybind = ctrl+shift+t=new_split:right
```

Then launch `t3-top` inside the split pane:

```bash
t3-top --interval 0.5

```

The interface automatically scales across narrow split panes (60+ columns) and wide multi-monitor terminals.

## The local store

The store powers the calendar usage views (Today, This week, This month), thread overviews, turn metrics and activity streams. Harness files supply token numbers and activity details. T3 supplies the thread tree, titles and status. History stays in the store even after a harness deletes its logs or T3 deletes a thread. While a sync is running or hasn't happened yet, affected metrics show `syncing…`.

### Origin detection

Sessions in the store report their execution origin:

- **T3.** The session matches a known T3 Code app thread through a mirrored session binding.
- **cli.** The transcript indicates a command-line interface.
- **sdk.** The transcript indicates an SDK or client library.
- **unknown.** The session transcript contained no origin indicator.

Origin hints remain provisional until T3 supplies a binding.

### Store commands and options

Sync the telemetry store from local sources and exit:

```bash
t3-top --sync
```

Output includes `files_seen`, `files_read`, `steps_written`, and `errors`.

List native sessions recorded in the store:

```bash
# Formatted Rich table
t3-top --sessions

# Machine-readable JSON
t3-top --sessions --json
```

Specify a custom store path:

```bash
t3-top --store /path/to/custom/telemetry.sqlite
```

Do not sync native session files in the background; read the store as it is:

```bash
t3-top --no-store
```

## Architecture

1. `protobuf.py`: Pure-Python wire parser decoding varints and packed length-delimited fields from Antigravity SQLite metadata blobs without external protobuf compilation dependencies.
2. `db_agy.py`: Reader extracting step timings, token counts, and tool names from Antigravity database files and transcript logs.
3. `db_t3.py`: Read-only SQLite client querying T3 `statev2.sqlite` projection tables for thread lineage, titles, and thread status.
4. `store.py`: Persistent SQLite store recording incremental file offsets, native sessions, step token counts, tool names, and mirrored T3 bindings.
5. `sources/`: Native file parsers for Claude JSONL transcripts, Codex rollout logs, and Antigravity databases.
6. `collector.py`: Incremental discovery and ingestion engine syncing native agent files into the local telemetry store.
7. `t3_mirror.py`: Graph synchronizer mirroring T3 app threads and provider session bindings into the store.
8. `thread_view.py`: Builder constructing thread telemetry trees, activity entries, and rollup metrics from the owned store.
9. `aggregator.py`: Subagent launch merger and thread status resolver.
10. `ui.py`: Rich terminal renderables generating context gauges, summary metric comparisons, recursive subagent trees, and step stream tables.
11. `paths.py`: Default locations for the store, T3 and each harness, with their flag and environment-variable overrides.
12. `cli.py`: Command-line interface supporting live monitoring, snapshot printing, list queries, store sync, and JSON serialization.
13. `limits.py`: Five-hour rate-limit window reader parsing provider logs, rollout files, and live CLI observations.
14. `agy_quota.py`: Background quota client executing `agy -p /usage` per configured account HOME directory.
15. `live_limits.py`: Live usage clients querying `claude` and `codex app-server` over stdio for current session limits.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), including how to add a harness and update prices.

## License

MIT. See [LICENSE](LICENSE).
