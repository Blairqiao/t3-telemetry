# t3-telemetry

`t3-top` is a terminal telemetry companion for [T3 Code](https://github.com/pingdotgg/t3code). It shows token usage, estimated cost, context-window occupancy, cache efficiency and subagent trees for the coding agents T3 drives: **Claude Code**, **Codex** and **Antigravity**. It also counts sessions you ran outside T3, such as `claude`, `codex` or `agy` in a plain terminal or through an SDK, and lists them beside T3 threads in the **All** tab of the Home Chats box (press `A`/`D` while Chats is focused).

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
| Model rates (written by T3) | `<t3-dir>/usage-model-rates.json` | follows `--t3-dir` |
| Configuration file | `~/.t3-telemetry/config.toml` | `T3_TELEMETRY_CONFIG` |
| Claude Code sessions | `~/.claude/projects/*/*.jsonl` and `*/*/subagents/agent-*.jsonl` | `CLAUDE_CONFIG_DIR` |
| Codex sessions | `~/.codex/{sessions,archived_sessions}/**/rollout-*.jsonl` | `CODEX_HOME` |
| Antigravity (via T3) | `<t3-dir>/providers/antigravity/*/antigravity-acp/conversations/*.db` | follows `--t3-dir` |
| Antigravity CLI | `~/.gemini/antigravity-cli/{conversations,brain}` | `ANTIGRAVITY_CLI_DIR` |
| 5-hour and weekly limits | `<t3-dir>/logs/provider/events.*.log`, Codex rollouts, Claude transcripts, live CLIs (`agy`, `claude`, `codex`) | `--offline`, `T3_TELEMETRY_OFFLINE` |

If `statev2.sqlite` is missing or unreadable, `t3-top` prints the path it checked (live mode shows it in the footer) and carries on with usage from the session files.

## Privacy

- **Local data:** Telemetry records stay on your machine by default. An explicit `--push` sends stored telemetry, including retained prompt, reply, and tool excerpts, to the configured SSH host. T3's database and the Antigravity databases are opened read-only (`?mode=ro`). Harness files are only read. `t3-top` never reads T3's `secrets/`, `clerk/`, or auth tables. T3's `acp_token.json` is never read or written.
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

A T3 thread whose harness has no parser still counts toward usage, from the turn totals T3 recorded, labelled "Other". It has no activity detail, and sessions run outside T3 aren't counted. A real parser fixes both: see [CONTRIBUTING.md](/CONTRIBUTING.md#adding-a-harness). An OpenCode parser would be very welcome.

## Estimated costs

Press `$` to switch between tokens and estimated USD. Costs are **estimates at API list prices**. On a subscription plan, the figure is what the same work would cost on the API.

**Where rates come from.** `t3-top` has no price table of its own. It reads the rate cache T3 Code keeps, `usage-model-rates.json`, from the same T3 userdata directory as `statev2.sqlite` (so `--t3-dir` moves both). The file holds LiteLLM per-token prices, which [`src/t3_telemetry/prices.py`](/src/t3_telemetry/prices.py) converts to USD per million tokens. In cost mode the footer shows `est. at list prices checked YYYY-MM-DD`, the UTC date T3 fetched the file.

**Restart to pick up new rates.** The rate cache is read once when `t3-top` starts, and every screen and `--json` figure in that process uses it. When T3 refreshes the file, restart `t3-top` to price with the new rates.

**Coverage.** A model is priced when its recorded name matches a cache entry, either exactly or after normalization: date and reasoning-effort suffixes are dropped, a first-party provider prefix such as `anthropic/` is removed, and known shorthands and Antigravity model names map to their catalog names. Everything else is counted as unpriced rather than `$0`:

- `no T3 rate cache` in the footer: the file is missing or unreadable, so every amount shows `unpriced`. Check that `--t3-dir` points at the userdata directory T3 actually uses and that T3 has written `usage-model-rates.json` there, then restart `t3-top`.
- `unpriced`: none of the tokens behind this figure have a rate.
- `$1.07+`: some tokens are priced and some are not; the amount covers only the priced part.
- `1.8k tokens unpriced` in a period Breakdown title: how many tokens in that window have no rate.

**Speed tiers.** Each model step is priced at its recorded speed tier: Standard, Fast or Ultrafast. Claude steps use the transcript's `usage.speed`, carrying the previous step's tier forward when a step omits it. Codex uses the session's `service_tier` (`fast` or `ultrafast`), and anything else, including no setting, is Standard. Antigravity steps default to Standard. When the cache has no Fast or Ultrafast rate for a model, the step is priced at Standard. Long-context rates apply when a step's prompt crosses the threshold in the cache, and Claude's one-hour cache writes use their own rate. The period Breakdown lists one total per tier, for example `Speed  Standard $0.10  ·  Fast $0.97`.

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
API pricing, and see how much quota is left before a reset. 5h limits are fit on the last
7 days of stored telemetry. Weekly limits use the last 14 days, with older data counting
less (a row's weight halves every 7 days) so the estimate follows limit changes. Add `--json` for per-token-kind estimates and machine-readable
output, or `--offline` to use stored quota readings and file history.

Antigravity quota history starts when you first run t3-top with live polling enabled.
Leave the dashboard open or run `t3-top --headless` to keep recording readings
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
| `--headless` | Track without the dashboard until Ctrl-C: sync session files every 5 seconds while sessions are active (every 30 when idle) and record quota readings every 60. See [Headless tracking](#headless-tracking). |
| `--view-only` | Open the dashboard without syncing or polling, reading a store that a `--headless` process keeps current. |
| `--quota-poll` | Record quota readings every 60 seconds without the dashboard or session sync. |
| `--offline` | Run offline: disable live 5h and weekly limits from `agy`, `claude`, or `codex` (env: `T3_TELEMETRY_OFFLINE=1`). |
| `--sync` | Sync the store once, print counts, and exit. |
| `--push TARGET` | Push local telemetry deltas over SSH to `TARGET` (env: `T3_TELEMETRY_PUSH_TARGET`). |
| `--push-full` | Ignore the saved push cursor and send all local host telemetry. |
| `--remote-cmd CMD` | Remote command run over SSH during `--push` (env: `T3_TELEMETRY_REMOTE_CMD`; default: `t3-top --ingest`). |
| `--ingest` | Read a gzipped or plain JSON telemetry bundle from stdin, merge it into the store, print JSON stats, and exit. |
| `--host NAME` | Host name stamped on locally synced records (env: `T3_TELEMETRY_HOST`; default: local hostname). |
| `--print-launchd shipper\|hub` | Print a ready-to-install macOS `launchd` plist for the MacBook shipper or Mac Mini hub and exit. |
| `--no-store` | Don't sync; read the store as it is. Rejected with `--sync` unless `--push` is given, since the two contradict. |
| `--store PATH` | Use a different store file. |
| `--t3-dir PATH` | Use a different T3 userdata directory. |
| `--interval SECONDS` | Live refresh interval (default 0.5). |
| `--max-steps N` | Recent activity entries to keep per thread (default 20). |

## Headless tracking

By default `t3-top` is one process: the dashboard also syncs session files and polls
quota, and tracking stops when you close it. To keep tracking without a dashboard, for
example on an always-on machine you reach over SSH, run the tracker on its own:

```bash
t3-top --headless        # or load it as a launchd agent: see Mac Mini hub setup below
```

While a `--headless` process is running, a dashboard opened against the same store
only renders: it leaves syncing and quota polls to the tracker, so closing it, or a
dropped SSH connection, loses no tracking. `--view-only` forces that behavior and never
writes to the store.

## Multi-Machine Setup (Mac Mini Hub + MacBook Shipper)

To aggregate telemetry from both a Mac Mini and a MacBook into one SQLite store on the Mac Mini (the hub), run a periodic shipper on the MacBook that streams incremental gzipped-JSON deltas over non-interactive SSH into `t3-top --ingest` on the hub.

### 1. One-time migration (optional)

If you already have history in `~/.t3-telemetry/telemetry.sqlite` on your MacBook and the Mac Mini has no telemetry store yet, you can seed it with a consistent SQLite backup. If the hub already has a store, use the shipper setup and a full push to merge existing history.

```bash
sqlite3 ~/.t3-telemetry/telemetry.sqlite ".backup /tmp/telemetry-backup.sqlite"
ssh mac-mini 'mkdir -p ~/.t3-telemetry && test ! -e ~/.t3-telemetry/telemetry.sqlite' &&
  scp /tmp/telemetry-backup.sqlite mac-mini:~/.t3-telemetry/telemetry.sqlite
rm /tmp/telemetry-backup.sqlite
```

### 2. Mac Mini hub setup

Generate and load the `launchd` agent so the Mac Mini runs `t3-top --headless` in the background, syncing its sessions and recording 5h and weekly quota readings. To replace an agent generated before `--headless`, run `launchctl unload` on the plist first, then these commands.

```bash
mkdir -p ~/Library/LaunchAgents
t3-top --print-launchd hub > ~/Library/LaunchAgents/com.t3-telemetry.hub-quota-poll.plist
launchctl load -w ~/Library/LaunchAgents/com.t3-telemetry.hub-quota-poll.plist
```

### 3. MacBook shipper setup

Verify that `ssh -o BatchMode=yes mac-mini true` succeeds first. Pass the full path to `t3-top` on the Mac Mini via `--remote-cmd` so the shipper can find it under non-interactive SSH.

```bash
mkdir -p ~/Library/LaunchAgents
t3-top --print-launchd shipper \
  --push mac-mini \
  --remote-cmd "/Users/you/.local/bin/t3-top --ingest" \
  > ~/Library/LaunchAgents/com.t3-telemetry.shipper.plist
launchctl load -w ~/Library/LaunchAgents/com.t3-telemetry.shipper.plist
```

The shipper runs `t3-top --sync --push mac-mini` every 30 seconds, skips SSH when there are no new local deltas, and advances its cursor only after the remote `--ingest` succeeds. To force a full backfill of all local host records at any time, run:

```bash
t3-top --sync --push mac-mini --push-full --remote-cmd "/Users/you/.local/bin/t3-top --ingest"
```

### 4. Viewing the unified dashboard from the MacBook

Open the hub's TUI over SSH (with optional shell alias):

```bash
ssh -t mac-mini /Users/you/.local/bin/t3-top

# Optional ~/.zshrc alias:
alias t3-hub='ssh -t mac-mini /Users/you/.local/bin/t3-top'
```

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

The footer lists the keys that work on the current screen and focus. Letter keys are case-insensitive.

| Key | Home (Usage focused) | Home (Chats focused) | Period screen | Session | Quota |
|---|---|---|---|---|---|
| `Tab` / `Shift-Tab` | focus Chats | focus Usage | toggle focus between Top threads and model rows | next / previous tab (Overview, Activity, Subagents) | next / previous provider panel |
| `W` / `S`, `↑` / `↓`, `k` / `j` | select a period card | move the chat selection | move in the focused list | move in Activity or Subagents; scroll details | move between models |
| `A` / `D`, `←` / `→`, `h` / `l` | select a period card | switch the Chats tab between **T3** and **All** | switch period kind (Today, week, month…) at the same date | | switch window (`all`, `5h`, `weekly`) |
| `V` | switch calendar and rolling windows | | switch calendar and rolling windows | | |
| `[` / `]` | | | previous / next window of the same kind | | |
| `T` | | | back to the window containing now | | |
| `E` / `Enter` | open the selected period | open the selected chat | open the selected top thread | open a subagent or activity detail | show the selected model's effort breakdown |
| `1`–`4` | provider filter (All, Claude, Codex, Antigravity) | provider filter | provider filter | `1`–`3` pick a tab (`1`–`2` without subagents) | provider filter |
| `$` or `c` | tokens ↔ estimated USD everywhere | same | same | same | same |
| `5` | open Quota | open Quota | | | back to Home |
| `I` | toggle the Inspector | toggle the Inspector | | toggle the preview pane on Activity and Subagents | |
| `M` or `F` | | | expand or collapse model rows and focus them | expand or collapse model rows on Overview | show or hide low-confidence models |
| `G` | | | switch the chart between provider and scope splits | | |
| `Esc` | | | back to Home, keeping the period selected | back one level, keeping selection and scroll | back to Home |
| `q` or `Ctrl-C` | quit | quit | quit | quit | quit |

Inside an activity detail, `W`/`S` scrolls, `Tab` or `P` expands the prompt, `E`/`Enter` opens the full text of the highlighted action (or the linked subagent of a launch), and `Esc` closes it. On Quota, `U` cycles the effort unit (`turn`/`step`), `B` the effort baseline and `R` refreshes. Standalone `t3-top --quota` and `t3-top --reasoning` keep their own options and output.

#### A walk from Home

Starting on Home with the Chats box focused (the default):

1. `Enter` opens the selected chat on its **Overview** tab. `3` (or `Tab` twice) shows **Subagents**, `2` shows **Activity**. `Esc` returns to Home with the same chat selected.
2. `Tab` focuses the **Usage** cards. `A`/`D` selects a card, and `V` switches between calendar windows (Today, This week, This month, Lifetime) and rolling windows (Last 24h, 7d, 30d, 90d). The selected slot is kept, so Today becomes Last 24h.
3. `Enter` opens the period screen for the selected card. `[` steps back one window, `]` forward, `T` returns to now, and `V` switches window style here too. `$` switches the whole screen between tokens and estimated USD. `Esc` returns to Home with the card still selected.
4. `Tab` returns focus to Chats, and `A`/`D` switches between **T3** threads only and **All** chats, including those run outside T3.
5. `5` opens Quota; `Esc` or `5` returns to Home.

Selections survive refreshes and terminal resizes. A selected chat stays selected while new chats push it down the list.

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

### Screens

Keys are listed under [Keys](#keys). Every usage table uses the same column order: the row's name, then **Mix** (the token-kind bar), the **Total** in the active measure, then **Cache hit**, **Cache write**, **Uncached**, **Output** and **Hit %**. Other numeric columns, such as Steps and Time, come after these. Narrow terminals drop the detail columns first, then Mix, then the model.

1. **Home**: live work, usage totals and recent chats.
   - **Header**: today's total, this hour's total, how many chats are running, a syncing indicator and the date.
   - **Provider tabs** on the outer border (`1 ● All │ 2 Claude │ 3 Codex │ 4 Antigravity`) filter usage and chats.
   - **Limits**: 5-hour and weekly use per provider account (see [5-hour and weekly limits](#5-hour-and-weekly-limits)). `5` opens the Quota page.
   - **Usage**: four cards, one per window, each with a Mix bar, the total and a sparkline. Calendar mode shows Today, This week (from Monday), This month and Lifetime, in local time. Rolling mode (`V`) shows Last 24h, 7d, 30d and 90d; see [Usage windows](#usage-windows). In terminals narrower than 100 columns the cards become one row per window.
   - **Chats**: one list ordered by recent activity, with two tabs. **T3** shows T3 threads only, and **All** adds CLI and SDK sessions. Each row shows the title, a status marker, the origin, the starting model (plus other provider families in first-use order, such as `argon-4+Codex+Claude`), the [live segment](#live-activity) and the chat's lifetime total. Mixed chats appear under each provider filter they used.
   - **Inspector** (`I`): the selected chat's model, reasoning level, created and active times, a live line such as `RUNNING · Bash · ≈50 output tok/s · last step 10s ago`, prompt-cache state, and the chat's total with its Mix.
2. **Period screen**: one usage window, opened with `Enter` on a Usage card.
   - **Header**: window style (`Calendar` or `Rolling`), the window's name and exact bounds, and its total.
   - **Breakdown**: the Mix bar, then Total, Cache hit, Cache write, Uncached, Output and Hit % on one line, then one total per speed tier. The box title says `tokens` or `est. $`, and how many tokens are unpriced.
   - **Usage over time**: a stacked bar chart, hourly for Today and Last 24h and daily otherwise (merged when the terminal is narrow). The provider split stacks Claude (`█`), Codex (`▓`), Antigravity (`▒`) and Other (`░`); `G` switches to the Main/Subagents split. Future buckets show `·`.
   - **Providers & models**: a row per provider, expandable to a row per model (`M`).
   - **Top threads**: root threads ranked by in-window usage in the active measure, with subagents rolled into their root. Chats run outside T3 are ranked alongside. `Enter` opens one with a breadcrumb that starts with the window name, such as `This week › Root Thread`.
3. **Session screen**: a chat or subagent, with tabs on the border (`1 ● Overview │ 2 Activity <count> │ 3 Subagents <count>`).
   - **Header strip**: breadcrumb, status, the total (marked `(rollup)` when the agent has subagents, otherwise `(this agent)`), how many subagents are running, the model and the date.
   - **Overview**: a **Usage** box with two scopes, `Whole chat · this agent` and `Chat + subagents`, with Tokens (or Est. $) and Time, then the Mix bar and legend. Beside it, the **About** box shows model, status, steps, estimated cost, context use and prompt-cache state. Below are the **Context** graph and the **Providers & models** table.
   - **Activity**: provider turns and model steps, newest last, with the shared usage columns and Time. `Enter` opens a step's details. `I` toggles a preview pane at 110 columns and wider.
   - **Subagents**: present when the agent has children. The first row, `This agent (own)`, is the agent's own usage and can't be selected. Each row below it is one direct child's whole subtree, with ` ● N running` and `(+N sub)` when the child has descendants. The pinned row plus all child rows add up to the header's rollup total in either measure, so each row's share of the total is directly comparable. The box title counts direct and total descendants and how many are running. `Enter` opens the selected child.

`Esc` goes back one level at a time: from a step's details to the Activity tab, from a subagent to its parent's Subagents tab, and from a session to the screen that opened it, keeping selection and scroll.

#### Usage windows

Calendar windows (`today`, `week`, `month`, `lifetime` in `--json` and code) follow local midnight, Monday and the first of the month. Rolling windows (`24h`, `7d`, `30d`, `90d`) end at the moment the usage report was built and reach back exactly that long. One refresh builds one report, so every card and the period screen share the same end time.

On the period screen, `[` moves to the previous window of the same kind and `]` to the next. For a rolling window, the previous one is the same length and ends where the current one starts, so windows never overlap. For example, after Last 24h comes `24h from Sun 22 Nov`. Every window includes its start instant and excludes its end instant, compared in UTC, so a step is counted in exactly one window. `T` returns to the window that contains now. `]` stops at that window, and `[` stops at the window holding the oldest recorded step.

`V` switches calendar and rolling windows on Home and on the period screen, and the choice is shared between them. The selected slot is kept (Today ↔ Last 24h, This week ↔ Last 7d, This month ↔ Last 30d, Lifetime ↔ Last 90d).

#### Live activity

Each Home chat row and the Inspector carry live information about that row's own agent. On a narrow row the rightmost parts are dropped first. Session headers and Subagents rows show the running-descendant count only.

- **`N running`**: how many distinct descendants of this agent are running right now, not counting the agent itself.
- **Current tool**, for example `Bash`: the newest tool call that has started but not finished in the agent's current turn. Shown only while the agent is running.
- **Output rate**, for example `≈50 out tok/s`: output tokens per second of the agent's current native session, measured from the previous model step (or from when the last tool finished, if one ran in between) to the newest one. Shown only while it is running. Always measured in tokens, even in cost mode.
- **Age**, for example `10s`: time since the agent's last recorded model step.

Status comes from T3 when T3 knows the thread: its provider thread and latest provider turn. For a session T3 doesn't know, status comes from the native files. A turn or tool call marked as running means running, unless nothing new has been recorded for 30 minutes. A write in the last two minutes with no running marker shows `◌` (recent).

Everything except status is computed from the native observations `t3-top` has recorded in its store, so a value appears only after the harness has written it to disk:

- **Antigravity** records each model step's start and end. The rate is the output of the latest completed step divided by its duration, shown without `≈`. While a step is still in progress, the previous completed step of the same user turn and model is used.
- **Claude and Codex** record when each request finished, not when it started. The rate is the latest request's output divided by the time since the previous request in the same turn, marked `≈` because that interval includes the time before generation began.

**Why the rate is missing.** The rate is left blank rather than guessed when any of these holds:

- the turn has only one recorded request, or its last two requests used different models;
- a tool call ran between those two requests, so the interval measures the tool, not the model;
- the agent's turn has finished, or the newest Antigravity step belongs to another turn;
- the request recorded no output, or its timestamps are missing.

**Why the tool is missing.** The tool is left blank when:

- the agent isn't running;
- the latest tool call has already returned;
- the harness hasn't written the tool call to its transcript yet (a Claude tool call appears once the model message that contains it is written);
- the running item is thinking or compaction rather than a tool.

**Why the age is missing.** No model step has been recorded for this agent yet.

`--once` and `--json` don't include live activity; they report recorded totals only.

#### Header and thread selection

The top header changes with the screen: live totals and the running count on Home, the window and its total on a period screen, and the breadcrumb, status and total on a session screen. On a period screen, the 5-hour and weekly limits strip stands in for the header while usage is still loading.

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

Activity rows show a recorded description, total tokens, and duration. Visible ranges indicate the list window, and selection scrolls at the visible boundary. Open details to inspect the detail sections (a Tokens table with one row each for Cache hit, Cache write, Uncached and Output, their share, their estimated cost and the total; What it did timeline; Prompt with `P` or `Tab` to expand; Details footer). Provider-turn totals cover the entire turn, including any listed tools. Missing usage differs from recorded zero; approximate or partial totals are marked.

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
- **Output** (`output`): Everything the model wrote, counted once: reply text, tool calls, and thinking / reasoning tokens (`what the model wrote, incl. thinking`).

**Hit %** is always cache-hit tokens divided by all prompt tokens (cache hit + cache write + uncached), in either measure, so it describes cache efficiency rather than spend. Separate Thinking and Response columns are no longer shown on any screen, because Output already includes thinking. The recorded split is kept in the store, and `--json` still reports `thinking_tokens`.

Press `$` or `c` on any screen to switch every usage figure between token counts and estimated USD: Home cards and sparklines, the lifetime total beside each chat, the period breakdown, chart, providers & models table and top threads (ranked by the active measure), each agent's usage lines and header total, and the Subagents and Activity columns. A bar and the amounts next to it always use the same measure, so a bar segment's length matches its number. A few headline totals add the other unit as a secondary figure, for example `Total cost $0.10 est. / 169k tokens`. The activity detail's Tokens table always shows both a step's tokens and its estimated cost. Three things stay in tokens whatever the measure: the context graph (it measures window occupancy), the live output rate (`tok/s`) and Hit %. Press `g` to switch the period chart between provider and scope splits.

Dollars are estimates at API list prices from T3's rate cache; see [Estimated costs](#estimated-costs) for where the rates come from, when they reload and what `unpriced` and `$x+` mean.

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

See [CONTRIBUTING.md](/CONTRIBUTING.md), including how to add a harness.

## License

MIT. See [LICENSE](LICENSE).
