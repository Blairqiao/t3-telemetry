import re
import io
import json
import os
from datetime import datetime, timedelta, timezone

import pytest
from rich.console import Console

from t3_telemetry.cli import _browser_frame, main
from t3_telemetry.limits import (
    FETCHING_NOTE,
    LimitRow,
    LimitsReader,
    Observation,
    parse_claude_transcript_line,
    parse_codex_rollout_line,
    parse_t3_log_line,
)
from t3_telemetry.tui import NavigationState
from t3_telemetry.ui import format_countdown, limit_lines, limits_strip

NOW = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)
RESET = int((NOW + timedelta(hours=2)).timestamp())


def claude_log_line(utilization=0.43, resets=RESET, ts="2026-11-09T11:50:00.000Z", instance="claudeAgent"):
    record = {
        "provider": "claudeAgent",
        "providerSessionId": f"provider-session:provider-instance:{instance}:thread:abc:def",
        "event": {"direction": "incoming", "payload": {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "allowed", "resetsAt": resets, "rateLimitType": "five_hour",
                                "unifiedWindows": {"five_hour": {"utilization": utilization, "resetsAt": resets},
                                                   "seven_day": {"utilization": 0.9, "resetsAt": resets + 99999}}},
        }},
    }
    return f"[{ts}] NTIVE: {json.dumps(record)}"


def codex_log_line(used=55, resets=RESET, emitted_ms=None, instance="codex"):
    emitted_ms = emitted_ms or int((NOW - timedelta(minutes=1)).timestamp() * 1000)
    record = {
        "provider": "codex",
        "providerSessionId": f"provider-session:provider-instance:{instance}:thread:abc",
        "event": {"payload": {"method": "account/rateLimits/updated", "params": {"rateLimits": {
            "primary": {"usedPercent": used, "windowDurationMins": 300, "resetsAt": resets},
            "secondary": {"usedPercent": 10, "windowDurationMins": 10080, "resetsAt": resets + 99999},
        }}, "emittedAtMs": emitted_ms}},
    }
    return f"[2026-11-09T11:00:00.000Z] NTIVE: {json.dumps(record)}"


def rollout_line(used=92.0, resets=RESET, ts="2026-11-09T11:58:00.000Z"):
    return json.dumps({"timestamp": ts, "type": "event_msg", "payload": {"type": "token_count", "info": None, "rate_limits": {
        "primary": {"used_percent": used, "window_minutes": 300, "resets_at": resets},
        "secondary": {"used_percent": 1.0, "window_minutes": 10080, "resets_at": resets + 99999},
    }}})


def test_parse_t3_claude_event_uses_five_hour_window():
    instance, obs = parse_t3_log_line(claude_log_line())
    assert instance == "claudeAgent"
    assert obs.used == 0.43
    assert obs.resets_at == datetime.fromtimestamp(RESET, tz=timezone.utc)
    assert obs.observed_at == datetime(2026, 11, 9, 11, 50, tzinfo=timezone.utc)


def test_parse_t3_codex_event_picks_300_minute_window_and_emitted_time():
    instance, obs = parse_t3_log_line(codex_log_line(used=55))
    assert instance == "codex"
    assert obs.used == 0.55
    assert obs.observed_at == NOW - timedelta(minutes=1)


def test_quoted_event_text_is_not_a_reading():
    # A transcript that quotes an event (e.g. a tool result) must not count.
    quoted = {"provider": "claudeAgent", "event": {"payload": {"type": "user", "message": {"content": claude_log_line()}}}}
    assert parse_t3_log_line(f"[2026-11-09T11:00:00.000Z] NTIVE: {json.dumps(quoted)}") is None
    assert parse_codex_rollout_line(json.dumps({"type": "response_item", "payload": {"text": rollout_line()}})) is None


def test_parse_codex_rollout_and_claude_rejection():
    obs = parse_codex_rollout_line(rollout_line(used=92.0))
    assert obs.used == 0.92
    rejected = json.dumps({"timestamp": "2026-11-09T11:00:00Z", "apiError": "usage_limit_reached",
                           "apiErrorParams": {"rate_limit_info": {"status": "rejected", "resetsAt": RESET, "rateLimitType": "five_hour"}}})
    assert parse_claude_transcript_line(rejected).used == 1.0
    weekly = rejected.replace('"five_hour"', '"seven_day"')
    assert parse_claude_transcript_line(weekly) is None


def make_dirs(tmp_path):
    t3 = tmp_path / "t3"
    logs = t3 / "logs" / "provider"
    logs.mkdir(parents=True)
    codex = tmp_path / "codex"
    claude = tmp_path / "claude"
    claude.mkdir()
    return t3, logs, codex, claude


def test_reader_reads_appended_lines_and_handles_rotation(tmp_path):
    t3, logs, codex, claude = make_dirs(tmp_path)
    log = logs / "events.thread-1.log"
    log.write_text(claude_log_line(0.2, ts="2026-11-09T11:00:00Z") + "\n")
    reader = LimitsReader(t3, codex_home=codex, claude_home=claude)
    rows = {r.instance_id: r for r in reader.read(NOW)}
    assert rows["claudeAgent"].used == 0.2

    with log.open("a") as fh:
        fh.write(claude_log_line(0.3, ts="2026-11-09T11:30:00Z") + "\n" + claude_log_line(0.9)[:40])  # partial line
    rows = {r.instance_id: r for r in reader.read(NOW)}
    assert rows["claudeAgent"].used == 0.3

    log.write_text(claude_log_line(0.4, ts="2026-11-09T11:55:00Z") + "\n")  # rotated: file shrank
    rows = {r.instance_id: r for r in reader.read(NOW)}
    assert rows["claudeAgent"].used == 0.4


def test_reader_skips_files_older_than_window(tmp_path):
    t3, logs, codex, claude = make_dirs(tmp_path)
    log = logs / "events.old.log"
    log.write_text(claude_log_line() + "\n")
    old = (NOW - timedelta(hours=6)).timestamp()
    os.utime(log, (old, old))
    rows = {r.instance_id: r for r in LimitsReader(t3, codex_home=codex, claude_home=claude).read(NOW)}
    assert rows["claudeAgent"].used is None


def test_reader_newest_observation_wins_across_sources(tmp_path):
    t3, logs, codex, claude = make_dirs(tmp_path)
    (logs / "events.a.log").write_text(codex_log_line(used=40, emitted_ms=int((NOW - timedelta(minutes=30)).timestamp() * 1000)) + "\n")
    day = NOW.astimezone()
    rollouts = codex / "sessions" / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
    rollouts.mkdir(parents=True)
    (rollouts / "rollout-x.jsonl").write_text(rollout_line(used=70.0, ts="2026-11-09T11:58:00Z") + "\n")
    rows = {r.instance_id: r for r in LimitsReader(t3, codex_home=codex, claude_home=claude).read(NOW)}
    assert rows["codex"].used == 0.7


def test_rows_label_accounts_from_t3_settings(tmp_path):
    t3, logs, codex, claude = make_dirs(tmp_path)
    (t3 / "settings.json").write_text(json.dumps({"providerInstances": {
        "antigravity_gemini_main": {"driver": "antigravity", "displayName": "Gemini - Main", "enabled": True},
        "antigravity_gemini_secondary": {"driver": "antigravity", "displayName": "Gemini - Secondary", "enabled": True},
        "antigravity_off": {"driver": "antigravity", "displayName": "Off", "enabled": False},
        "codex": {"driver": "codex", "enabled": True},
    }}))
    (logs / "events.b.log").write_text(codex_log_line(instance="codex_a") + "\n")
    rows = LimitsReader(t3, codex_home=codex, claude_home=claude).read(NOW)
    assert [(r.instance_id, r.label) for r in rows] == [
        ("claudeAgent", "Claude"),
        ("codex", "Codex"),
        ("codex_a", "Codex (codex_a)"),
        ("antigravity_gemini_main", "Gemini - Main"),
        ("antigravity_gemini_secondary", "Gemini - Secondary"),
    ]
    agy = rows[-1]
    assert agy.state(NOW) == "unavailable" and agy.note == "off (--offline)"


def test_limit_lines_states():
    rows = [
        LimitRow("claudeAgent", "claude", "Claude", 0.43, NOW + timedelta(hours=2, minutes=10), NOW - timedelta(minutes=5)),
        LimitRow("codex", "codex", "Codex", 0.5, NOW - timedelta(minutes=1), NOW - timedelta(hours=4)),
        LimitRow("codex_a", "codex", "Codex (codex_a)"),
        LimitRow("agy", "antigravity", "Gemini - Main", note="not available offline"),
    ]
    text = [line.plain for line in limit_lines(rows, NOW, 100)]
    # used/pace (2h 10m left of 5h -> 57% elapsed), bar, countdown.
    assert re.search(r"43% / 57%\s+█+░+\s+2h 10m", text[0]) and "as of 11:55" in text[0]
    for line in text[1:3]:  # Reset window and no reading: empty bar, no pace, reset unknown.
        assert re.search(r"--% / --\s+░+\s+reset unknown", line)
    assert "not available offline" in text[3]
    narrow = limit_lines(rows[:1], NOW, 40)[0].plain
    assert re.search(r"43% / 57%\s+█+░+\s+2h 10m", narrow) and len(narrow) <= 40


def test_format_countdown():
    assert format_countdown(30) == "<1m"
    assert format_countdown(42 * 60 + 5) == "42m"
    assert format_countdown(2 * 3600 + 5 * 60) == "2h 05m"


def test_home_frame_shows_limits_section():
    rows = [LimitRow("claudeAgent", "claude", "Claude", 0.43, NOW + timedelta(hours=1), NOW)]
    console = Console(file=io.StringIO(), width=100, height=30, color_system=None)
    console.print(_browser_frame([], None, NavigationState(), 30, 100, now=NOW, limits=rows))
    out = console.file.getvalue()
    assert "Limits" in out and "43%" in out
    assert out.index("Limits") < out.index("Chats")


def test_home_frame_drops_limits_when_short():
    rows = [LimitRow("claudeAgent", "claude", "Claude", 0.43, NOW + timedelta(hours=1), NOW)]
    console = Console(file=io.StringIO(), width=80, height=14, color_system=None)
    console.print(_browser_frame([], None, NavigationState(), 14, 80, now=NOW, limits=rows))
    assert "Limits" not in console.file.getvalue()


def no_live(monkeypatch, value="claude not installed"):
    from t3_telemetry.live_limits import ClaudeUsageClient, CodexRateLimitsClient

    monkeypatch.setattr(ClaudeUsageClient, "fetch", lambda self, instance, now: value)
    monkeypatch.setattr(CodexRateLimitsClient, "fetch", lambda self, instance, now: value)


def test_cli_limits_json(tmp_path, monkeypatch, capsys):
    no_live(monkeypatch)
    t3, logs, codex, claude = make_dirs(tmp_path)
    future = int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp())
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    (logs / "events.c.log").write_text(claude_log_line(0.25, resets=future, ts=stamp) + "\n")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    monkeypatch.setenv("CODEX_HOME", str(codex))
    assert main(["--limits", "--json", "--t3-dir", str(t3)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["label"] == "Claude" and data[0]["used_percent"] == 25.0 and data[0]["state"] == "current"


def test_antigravity_poller_rows(tmp_path):
    from t3_telemetry.agy_quota import AgyQuotaPoller
    from t3_telemetry.limits import Observation

    t3, logs, codex, claude = make_dirs(tmp_path)
    (t3 / "settings.json").write_text(json.dumps({"providerInstances": {
        "agy": {"driver": "antigravity", "displayName": "Gemini"},
    }}))
    class Client:
        def fetch(self, instance, now):
            return Observation(.43, NOW + timedelta(hours=2), NOW)
    poller = AgyQuotaPoller(t3, client=Client())
    reader = LimitsReader(t3, codex_home=codex, claude_home=claude, agy=poller)
    row = next(row for row in reader.rows() if row.instance_id == "agy")
    assert row.note == "fetching…"
    poller.poll_once()
    row = next(row for row in reader.rows() if row.instance_id == "agy")
    assert row.used == .43 and row.state(NOW) == "current" and row.note is None


def test_limits_command_polls_and_offline_skips(tmp_path, monkeypatch, capsys):
    from t3_telemetry.agy_quota import AgyQuotaClient
    from t3_telemetry.limits import Observation

    no_live(monkeypatch)
    t3, _, _, _ = make_dirs(tmp_path)
    (t3 / "settings.json").write_text(json.dumps({"providerInstances": {
        "agy": {"driver": "antigravity", "displayName": "Gemini"},
    }}))
    calls = []
    def fetch(self, instance, now):
        calls.append(instance)
        return Observation(.43, now + timedelta(hours=2), now)
    monkeypatch.setattr(AgyQuotaClient, "fetch", fetch)
    monkeypatch.delenv("T3_TELEMETRY_OFFLINE", raising=False)
    assert main(["--limits", "--json", "--t3-dir", str(t3)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert next(row for row in rows if row["instance_id"] == "agy")["state"] == "current"
    assert calls == ["agy"]
    def forbidden(*args):
        raise AssertionError("offline fetch")
    monkeypatch.setattr(AgyQuotaClient, "fetch", forbidden)
    assert main(["--limits", "--json", "--offline", "--t3-dir", str(t3)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert next(row for row in rows if row["instance_id"] == "agy")["note"] == "off (--offline)"

    # With the hub's --quota-poll stamping the store, read its readings instead of polling again.
    from t3_telemetry import paths
    from t3_telemetry.quota_log import mark_quota_poll
    from t3_telemetry.store import TelemetryStore

    store = TelemetryStore(paths.store_path(None))
    mark_quota_poll(store)
    store.close()
    assert main(["--limits", "--json", "--t3-dir", str(t3)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert next(row for row in rows if row["instance_id"] == "agy")["state"] == "current"


def test_limits_strip_widths():
    resets = NOW + timedelta(hours=2, minutes=10)
    rows = [
        LimitRow("claude", "claude", "Claude", 0.43, resets, NOW),
        LimitRow("codex", "codex", "Codex", 0.50, resets, NOW),
        LimitRow("agy", "antigravity", "Gemini - Main", 0.74, resets + timedelta(hours=2), NOW),
    ]

    # Wide (120): each label, 43% and 2h 10m present, suffix present
    wide = limits_strip(rows, NOW, 120, suffix="Mon 9 Nov")
    assert wide.cell_len <= 120
    assert "Claude" in wide.plain
    assert "Codex" in wide.plain
    assert "Gemini - Main" in wide.plain
    assert "43%" in wide.plain
    assert "2h10m" in wide.plain
    assert wide.plain.endswith("Mon 9 Nov")

    # Narrow (60): no countdown, still every percentage
    narrow = limits_strip(rows, NOW, 60, suffix="Mon 9 Nov")
    assert narrow.cell_len <= 60
    assert "Claude" in narrow.plain
    assert "Codex" in narrow.plain
    assert "Gemini - Main" in narrow.plain
    assert "43%" in narrow.plain
    assert "50%" in narrow.plain
    assert "74%" in narrow.plain
    assert "2h10m" not in narrow.plain

    # Very narrow (30): length <= 30
    very_narrow = limits_strip(rows, NOW, 30, suffix="Mon 9 Nov")
    assert very_narrow.cell_len <= 30
    assert len(very_narrow.plain) <= 30

    # Output never exceeds width across widths 30 to 200
    for width in range(30, 201):
        assert limits_strip(rows, NOW, width, suffix="Mon 9 Nov").cell_len <= width


def test_limits_strip_none_and_empty_inputs():
    res_none = limits_strip(None, NOW, 100)
    assert res_none.plain == "t3-top · reading limits…"

    res_empty = limits_strip([], NOW, 100)
    assert res_empty.plain == "t3-top · no providers found"


def test_limits_strip_fetching_antigravity_and_states():
    # A fetching Antigravity row shows …
    fetching_row = LimitRow("agy", "antigravity", "Gemini - Main", note=FETCHING_NOTE)
    strip_fetching = limits_strip([fetching_row], NOW, 100)
    assert "Gemini - Main …" in strip_fetching.plain

    # Reset or no_data shows --%, unavailable shows ?
    reset_row = LimitRow("codex", "codex", "Codex", 0.5, NOW - timedelta(minutes=1), NOW - timedelta(hours=1))
    no_data_row = LimitRow("codex_nd", "codex", "Codex ND")
    err_row = LimitRow("agy_err", "antigravity", "Gemini Err", note="not signed in")
    strip_states = limits_strip([reset_row, no_data_row, err_row], NOW, 100)
    assert "Codex --%" in strip_states.plain
    assert "Codex ND --%" in strip_states.plain
    assert "Gemini Err ?" in strip_states.plain


def test_live_reading_beats_older_file_reading(tmp_path):
    from t3_telemetry.agy_quota import AgyQuotaPoller

    t3, logs, codex, claude = make_dirs(tmp_path)
    old = int((NOW + timedelta(hours=1)).timestamp())
    (logs / "events.c.log").write_text(claude_log_line(0.25, resets=old, ts="2026-11-09T11:00:00.000Z") + "\n")
    live_reset = NOW + timedelta(hours=3)
    class Live:
        value = Observation(.6, live_reset, NOW)
        def fetch(self, instance, now):
            return self.value
    live = Live()
    poller = AgyQuotaPoller(t3, live={"claudeAgent": live, "codex": live})
    reader = LimitsReader(t3, codex_home=codex, claude_home=claude, agy=poller)
    reader.refresh(NOW)
    poller.poll_once()
    rows = {row.instance_id: row for row in reader.rows()}
    assert rows["claudeAgent"].used == .6 and rows["claudeAgent"].resets_at == live_reset
    assert rows["codex"].state(NOW) == "current"  # Live reading with no file at all.
    live.value = "codex timed out"  # A failure keeps the last live reading.
    poller.poll_once()
    assert {r.instance_id: r for r in reader.rows()}["codex"].used == .6
    stale = AgyQuotaPoller(t3, live={"claudeAgent": type("C", (), {"fetch": lambda s, i, n: Observation(
        .1, live_reset, NOW - timedelta(hours=2))})()})
    stale.poll_once()
    reader.agy = stale
    assert {r.instance_id: r for r in reader.rows()}["claudeAgent"].used == pytest.approx(.25)  # File is newer.


def test_detail_frame_shows_session_header():
    from t3_telemetry.models import ThreadTelemetryNode
    from t3_telemetry.tui import ScreenState

    rows = [LimitRow("claudeAgent", "claude", "Claude", 0.43, NOW + timedelta(hours=1), NOW)]
    node = ThreadTelemetryNode(thread_id="root", title="Chat", driver="claude", provider_instance_id="claudeAgent", model="m", status="idle")
    nav = NavigationState(stack=[ScreenState(node_id="root")])
    console = Console(file=io.StringIO(), width=100, height=30, color_system=None)
    console.print(_browser_frame([], node, nav, 30, 100, now=NOW, limits=rows))
    line0 = console.file.getvalue().splitlines()[0]
    assert "t3-top" in line0 and "Chat" in line0 and "IDLE" in line0


WEEK_RESET = datetime.fromtimestamp(RESET + 99999, tz=timezone.utc)


def test_parsers_carry_the_weekly_window():
    _, claude = parse_t3_log_line(claude_log_line())
    assert claude.weekly_used == 0.9 and claude.weekly_resets_at == WEEK_RESET
    _, codex = parse_t3_log_line(codex_log_line())
    assert codex.weekly_used == 0.10 and codex.weekly_resets_at == WEEK_RESET
    rollout = parse_codex_rollout_line(rollout_line())
    assert rollout.weekly_used == 0.01 and rollout.weekly_resets_at == WEEK_RESET


def test_newer_reading_without_weekly_keeps_the_previous_one(tmp_path):
    t3, logs, codex, claude = make_dirs(tmp_path)
    (logs / "events.c.log").write_text(claude_log_line(ts="2026-11-09T11:00:00.000Z") + "\n")
    rejected = {"timestamp": "2026-11-09T11:55:00.000Z", "apiErrorParams": {"rate_limit_info": {
        "rateLimitType": "five_hour", "status": "rejected", "resetsAt": RESET}}}
    project = claude / "projects" / "p"
    project.mkdir(parents=True, exist_ok=True)
    (project / "s.jsonl").write_text(json.dumps(rejected) + "\n")
    row = next(r for r in LimitsReader(t3, codex_home=codex, claude_home=claude).read(NOW)
               if r.instance_id == "claudeAgent")
    assert row.used == 1.0 and row.weekly_used == 0.9 and row.weekly_resets_at == WEEK_RESET
    assert row.to_dict(NOW)["weekly_used_percent"] == 90.0


def test_format_countdown_days():
    assert format_countdown((4 * 24 + 3) * 3600 + 600) == "4d 03h"


def test_limit_lines_weekly_column():
    rows = [
        LimitRow("claudeAgent", "claude", "Claude", 0.43, NOW + timedelta(hours=2, minutes=10), NOW,
                 weekly_used=0.2, weekly_resets_at=NOW + timedelta(days=4, hours=2)),
        LimitRow("codex", "codex", "Codex", 0.05, NOW + timedelta(minutes=42), NOW,
                 weekly_used=0.9, weekly_resets_at=NOW - timedelta(minutes=1)),
        LimitRow("agy", "antigravity", "Gemini", 0.1, NOW + timedelta(hours=1), NOW),
    ]
    wide = [line.plain for line in limit_lines(rows, NOW, 120)]
    assert re.search(r"│\s+20% / 42%\s+█+░+\s+4d 02h", wide[0])
    # Spare room goes to longer bars: both grow past their 10/6-cell minimum.
    assert all(len(bar) > 10 for bar in re.findall(r"[█░]+", wide[0]))
    assert wide[0].index("│") == wide[1].index("│")  # columns line up
    assert re.search(r"│\s+--% / --", wide[1])  # expired weekly window: no guess
    assert "│" not in wide[2]  # no weekly reading at all
    for width in range(20, 121):
        assert all(line.cell_len <= width for line in limit_lines(rows, NOW, width))
    narrow = limit_lines(rows, NOW, 60)[0].plain
    assert "2h 10m" in narrow and "20%" in narrow


def test_limits_strip_weekly():
    row = LimitRow("claude", "claude", "Claude", 0.43, NOW + timedelta(hours=2), NOW,
                   weekly_used=0.2, weekly_resets_at=NOW + timedelta(days=3))
    assert limits_strip([row], NOW, 100).plain.startswith("Claude 43% ↓ 2h00m (wk 20% ↓)")
    assert limits_strip([row], NOW, 24).plain == "Claude 43% ↓ (wk 20% ↓)"
    assert limits_strip([row], NOW, 12).plain == "Claude 43% ↓"


def test_limit_lines_divider_before_weekly():
    row = LimitRow("claudeAgent", "claude", "Claude", 0.43, NOW + timedelta(hours=2), NOW,
                   weekly_used=0.2, weekly_resets_at=NOW + timedelta(days=4))
    assert re.search(r"2h 00m\s+│\s+20% / 43%", limit_lines([row], NOW, 120)[0].plain)
    assert "  │" not in limit_lines([LimitRow("c", "codex", "Codex", 0.1, NOW + timedelta(hours=1), NOW)], NOW, 120)[0].plain


def test_session_pace_tracks_elapsed_window():
    # Halfway through a session: compare usage with 50%, not remaining quota.
    for used, arrow in ((0.7, "↑"), (0.3, "↓"), (0.5, "→")):
        row = LimitRow("c", "codex", "Codex", used, NOW + timedelta(hours=2.5), NOW)
        assert arrow in limits_strip([row], NOW, 80).plain
        # limit_lines shows used / on-pace % (50% of the window elapsed) instead of an arrow.
        line = limit_lines([row], NOW, 80)[0].plain
        assert re.search(rf"{round(used * 100)}% / 50%\s+█", line) and not any(a in line for a in "↑↓→")
    expired = LimitRow("c", "codex", "Codex", 0.7, NOW, NOW)
    assert not any(arrow in limits_strip([expired], NOW, 80).plain for arrow in "↑↓→")
    assert "--% / --" in limit_lines([expired], NOW, 80)[0].plain


def test_weekly_pace_tracks_seven_day_window():
    for used, arrow in ((0.7, "↑"), (0.3, "↓"), (0.5, "→")):
        row = LimitRow("c", "codex", "Codex", weekly_used=used,
                       weekly_resets_at=NOW + timedelta(days=3.5))
        assert f"(wk {round(used * 100)}% {arrow})" in limits_strip([row], NOW, 100).plain
        line = limit_lines([row], NOW, 100)[0].plain
        assert re.search(rf"│\s+{round(used * 100)}% / 50%\s+█", line) and not any(a in line for a in "↑↓→")
        assert line.count("│") == 1  # weekly divider
    expired = LimitRow("c", "codex", "Codex", weekly_used=0.7, weekly_resets_at=NOW)
    assert not any(arrow in limits_strip([expired], NOW, 100).plain for arrow in "↑↓→")
    assert re.search(r"│\s+--% / --", limit_lines([expired], NOW, 100)[0].plain)


def test_limits_reader_uses_stored_quota_readings(tmp_path):
    from t3_telemetry.quota_log import QuotaReading
    from t3_telemetry.store import TelemetryStore

    t3, _, codex, claude = make_dirs(tmp_path)
    (t3 / "settings.json").write_text(json.dumps({
        "providers": {
            "antigravity_gemini_main": {"driver": "antigravity", "displayName": "Gemini - Main"},
        }
    }))
    store = TelemetryStore(tmp_path / "telemetry.sqlite")
    store.insert_quota_readings([
        QuotaReading("claudeAgent", "all", "5h", 0.06, NOW + timedelta(hours=3), NOW - timedelta(minutes=1), "live"),
        QuotaReading("claudeAgent", "all", "weekly", 0.13, NOW + timedelta(days=6), NOW - timedelta(minutes=1), "live"),
        QuotaReading("codex", "all", "5h", 0.12, NOW + timedelta(hours=4), NOW - timedelta(minutes=2), "t3_log"),
        QuotaReading("codex", "all", "weekly", 0.62, NOW + timedelta(days=1), NOW - timedelta(minutes=2), "t3_log"),
        # Bogus epoch 3p row should be ignored in favor of the valid gemini pool row.
        QuotaReading("antigravity_gemini_main", "3p", "5h", 0.0, datetime(1970, 1, 1, tzinfo=timezone.utc), NOW - timedelta(minutes=1), "agy_poll"),
        QuotaReading("antigravity_gemini_main", "gemini", "5h", 0.228, NOW + timedelta(hours=3), NOW - timedelta(minutes=2), "agy_poll"),
        QuotaReading("antigravity_gemini_main", "gemini", "weekly", 0.596, NOW + timedelta(days=3), NOW - timedelta(minutes=2), "agy_poll"),
    ], min_gap_seconds=0)

    class _PendingPoller:
        def result(self, _instance):
            return None

    rows = {
        r.instance_id: r
        for r in LimitsReader(t3, codex_home=codex, claude_home=claude, agy=_PendingPoller(), store=store).read(NOW)
    }
    store.close()
    assert rows["claudeAgent"].used == 0.06 and rows["claudeAgent"].weekly_used == 0.13
    assert rows["codex"].used == 0.12 and rows["codex"].weekly_used == 0.62
    assert rows["antigravity_gemini_main"].used == 0.228
    assert rows["antigravity_gemini_main"].weekly_used == 0.596
    assert rows["antigravity_gemini_main"].note is None


def _held_rows(store, t3, codex, claude, now):
    class _NoPoller:
        def result(self, _instance):
            return None

    return {r.instance_id: r for r in
            LimitsReader(t3, codex_home=codex, claude_home=claude, agy=_NoPoller(), store=store).read(now)}


def test_rows_hold_the_window_peak_over_a_stale_newer_reading(tmp_path):
    """agy's server alternates between a fresh and a stale replica; the row keeps the peak."""
    from t3_telemetry.quota_log import QuotaReading
    from t3_telemetry.store import TelemetryStore

    t3, _, codex, claude = make_dirs(tmp_path)
    store = TelemetryStore(tmp_path / "telemetry.sqlite")
    reset, week = NOW + timedelta(hours=3), NOW + timedelta(days=3)
    store.insert_quota_readings([
        QuotaReading("claudeAgent", "all", "5h", 0.13, reset, NOW - timedelta(minutes=5), "live"),
        QuotaReading("claudeAgent", "all", "weekly", 0.41, week, NOW - timedelta(minutes=5), "live"),
        QuotaReading("claudeAgent", "all", "5h", 0.12, reset + timedelta(seconds=1), NOW - timedelta(minutes=1), "t3_log"),
        QuotaReading("claudeAgent", "all", "weekly", 0.40, week, NOW - timedelta(minutes=1), "t3_log"),
    ], min_gap_seconds=0)
    row = _held_rows(store, t3, codex, claude, NOW)["claudeAgent"]
    assert (row.used, row.weekly_used) == (0.13, 0.41)
    assert row.observed_at == NOW - timedelta(minutes=1)
    store.close()


def test_rows_let_a_lower_reading_through_after_the_hold_or_a_new_window(tmp_path):
    from t3_telemetry.limits import HOLD
    from t3_telemetry.quota_log import QuotaReading
    from t3_telemetry.store import TelemetryStore

    t3, _, codex, claude = make_dirs(tmp_path)
    store = TelemetryStore(tmp_path / "telemetry.sqlite")
    reset = NOW + timedelta(hours=3)
    store.insert_quota_readings([
        QuotaReading("claudeAgent", "all", "5h", 0.30, reset, NOW - HOLD - timedelta(minutes=2), "live"),
        QuotaReading("claudeAgent", "all", "5h", 0.20, reset, NOW - timedelta(minutes=1), "live"),
        QuotaReading("codex", "all", "5h", 0.90, NOW - timedelta(minutes=3), NOW - timedelta(minutes=4), "live"),
        QuotaReading("codex", "all", "5h", 0.0, NOW + timedelta(hours=5), NOW - timedelta(minutes=1), "live"),
    ], min_gap_seconds=0)
    rows = _held_rows(store, t3, codex, claude, NOW)
    assert rows["claudeAgent"].used == 0.20
    assert rows["codex"].used == 0.0
    store.close()


def test_reader_holds_peak_across_refreshes_without_a_store(tmp_path):
    t3, logs, codex, claude = make_dirs(tmp_path)
    log = logs / "events.a.log"
    log.write_text(claude_log_line(0.43, ts="2026-11-09T11:50:00.000Z") + "\n")
    reader = LimitsReader(t3, codex_home=codex, claude_home=claude)
    assert reader.read(NOW)[0].used == 0.43
    with log.open("a") as fh:
        fh.write(claude_log_line(0.42, ts="2026-11-09T11:55:00.000Z") + "\n")
    row = reader.read(NOW)[0]
    assert row.used == 0.43 and row.observed_at == datetime(2026, 11, 9, 11, 55, tzinfo=timezone.utc)


def test_rows_prefer_this_machines_readings_over_a_synced_hosts(tmp_path):
    """A spoke signed into another account syncs readings under the same instance id."""
    from t3_telemetry.quota_log import QuotaReading
    from t3_telemetry.store import TelemetryStore

    t3, _, codex, claude = make_dirs(tmp_path)
    store = TelemetryStore(tmp_path / "telemetry.sqlite")
    reset = NOW + timedelta(hours=3)
    store.insert_quota_readings([
        QuotaReading("claudeAgent", "all", "5h", 0.20, reset, NOW - timedelta(minutes=4), "live"),
        QuotaReading("claudeAgent", "all", "5h", 0.80, reset, NOW - timedelta(minutes=1), "live", host="macbook"),
        QuotaReading("codex", "all", "5h", 0.55, NOW + timedelta(hours=2), NOW - timedelta(minutes=2), "live",
                     host="macbook"),
    ], min_gap_seconds=0)

    class _NoPoller:
        def result(self, _instance):
            return None

    rows = {r.instance_id: r for r in LimitsReader(
        t3, codex_home=codex, claude_home=claude, agy=_NoPoller(), store=store, host="hub").read(NOW)}
    assert rows["claudeAgent"].used == 0.20
    # A pool only the other machine reads still shows its readings.
    assert rows["codex"].used == 0.55
    store.close()


def test_used_percent_color_follows_pace():
    from t3_telemetry.ui import _pace_color

    assert _pace_color(10, 40) == "green"
    assert _pace_color(36, 40) == "green"
    assert _pace_color(37, 40) == "orange1"
    assert _pace_color(43, 40) == "orange1"
    assert _pace_color(44, 40) == "red"
