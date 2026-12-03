from datetime import datetime, timedelta, timezone
import hashlib
import io
import json

import pytest
from rich.console import Console

from t3_telemetry.quota_fit import Estimate, ModelFit, PoolFit
from t3_telemetry.quota_log import QuotaReading
from t3_telemetry.quota_report import build_quota_report, format_quota_cost, render_quota_report
from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso


def test_quota_report_fits_stored_readings_and_renders_at_width_80(tmp_path):
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    start = now - timedelta(hours=6)
    reset = now + timedelta(hours=5)
    t3_dir = tmp_path / "t3"
    t3_dir.mkdir()
    instance = "antigravity_main"
    (t3_dir / "settings.json").write_text(json.dumps({"providerInstances": {
        instance: {"driver": "antigravity"},
    }}))
    digest = hashlib.sha256(instance.encode()).hexdigest()
    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_sessions([SessionRecord("agy", "antigravity", "agy"),
                           SessionRecord("unknown", "antigravity", "unknown")])
    store.set_file(t3_dir / "providers" / "antigravity" / digest / "antigravity-acp"
                   / "conversations" / "agy.db", "antigravity", 0, 0, 0, "agy")

    used = 0.1
    readings = [
        QuotaReading(instance, "gemini", "weekly", used, reset, start, "agy_poll"),
        QuotaReading("codex", "all", "5h", 0.3, reset, now, "codex_rollout"),
    ]
    steps = [StepRecord("unknown", "unmapped", utc_iso(start), "gemini-4-hydrogen", output_tokens=8000)]
    for index in range(1, 13):
        observed = start + timedelta(minutes=30 * index)
        tokens = (6 + (index * 7) % 11) * 20_000
        # Some usage is logged just before the previous poll, and some shortly before
        # this one. The 15 s candidate aligns both with the observed quota delta.
        before = observed - timedelta(minutes=30, seconds=5) if index % 2 else observed - timedelta(seconds=20)
        steps.append(StepRecord("agy", str(index), utc_iso(before), "gemini-4-hydrogen-high",
                                output_tokens=tokens))
        used += 0.002 * 7.5 * tokens / 1e6
        readings.append(QuotaReading(instance, "gemini", "weekly", used, reset, observed, "agy_poll"))
    store.upsert_steps(steps)
    store.insert_quota_readings(readings)
    report = build_quota_report(store, t3_dir, now)
    store.close()

    fit, = report.fits
    assert (fit.instance_id, fit.pool, fit.win, fit.rows) == (instance, "gemini", "weekly", 12)
    assert fit.lag_seconds == 15
    assert fit.models[0].per_dollar.value == pytest.approx(0.002)
    assert report.headroom[0].left["gemini-4-hydrogen"][0] == pytest.approx((1 - used) / 0.002)
    assert report.collecting == [("codex", "all", "5h", 0)]
    assert report.unmapped_steps == 1

    payload = report.to_dict()
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert payload["generated_at"] == utc_iso(now)
    assert payload["headroom"][0]["resets_at"] == utc_iso(reset)
    assert set(payload["fits"][0]["models"][0]["per_dollar"]) == {"value", "low", "high"}

    console = Console(file=io.StringIO(), record=True, width=80)
    for renderable in render_quota_report(report, console.width):
        console.print(renderable)
    output = console.export_text()
    for label in ("antigravity_main", "lag 15s", "quota ∝ API price", "gemini-4-hydrogen", "collecting", "Headroom"):
        assert label in " ".join(output.split())
    assert max(map(len, output.splitlines())) <= 80


def test_configured_antigravity_without_readings_is_collecting(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"providerInstances": {
        "agy": {"driver": "antigravity"},
    }}))
    store = TelemetryStore(tmp_path / "store.db")
    report = build_quota_report(store, tmp_path, datetime.now(timezone.utc))
    store.close()
    assert report.fits == report.headroom == []
    assert set(report.collecting) == {
        ("agy", "gemini", "5h", 0), ("agy", "gemini", "weekly", 0),
        ("agy", "3p", "5h", 0), ("agy", "3p", "weekly", 0),
    }


def test_retired_argon_readings_leave_the_report(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"providerInstances": {
        "agy": {"driver": "antigravity"},
    }}))
    store = TelemetryStore(tmp_path / "store.db")
    now = datetime.now(timezone.utc)
    store.insert_quota_readings([QuotaReading(
        "agy", "argon", "weekly", 0.3, now + timedelta(days=2), now - timedelta(hours=1), "agy_poll", "gemini-argon-wtu-weekly",
    )])
    report = build_quota_report(store, tmp_path, now)
    store.close()
    assert all(pool != "argon" for _, pool, _, _ in report.collecting)
    assert all(row.pool != "argon" for row in report.headroom)


def test_5h_fits_use_one_week_and_weekly_fits_two():
    from t3_telemetry.quota_intervals import Interval
    from t3_telemetry.quota_report import _group_intervals

    now = datetime(2026, 11, 23, tzinfo=timezone.utc)
    def interval(win, days_ago):
        end = now - timedelta(days=days_ago)
        return Interval("agy", "gemini", win, end - timedelta(minutes=5), end, 0.01, {}, {}, frozenset(), True)

    groups = _group_intervals([interval(w, d) for w in ("5h", "weekly") for d in (1, 10)], now, 14)
    assert [i.end for i in groups["agy", "gemini", "5h"]] == [now - timedelta(days=1)]
    assert len(groups["agy", "gemini", "weekly"]) == 2


def test_format_quota_cost_distinguishes_unpriced_from_insufficient_evidence():
    leak = Estimate(0.0, 0.0, 0.0)
    good_fit = PoolFit("agy", "gemini", "5h", 10, True, 0, leak, 0.01, True, 0.95, [], [])
    bad_fit = PoolFit("agy", "gemini", "5h", 10, True, 0, leak, 0.01, True, 0.0, [], [])

    priced = ModelFit("paid", Estimate(0.01, 0.008, 0.012), {}, 0.1, 1.0, None, 10, 500_000, "high")
    free_or_sparse = ModelFit("free", None, {}, 0.1, 1.0, None, 10, 500_000, "medium", unpriced=False)
    uncertain = ModelFit("uncertain", Estimate(0.01, 0.0, 0.02), {}, 0.1, 1.0, None, 2, 500_000, "low")
    missing_rate = ModelFit("absent", None, {}, 0.1, 1.0, None, 10, 500_000, "medium", unpriced=True)

    assert format_quota_cost(good_fit, priced, 1.0) == "$100"
    assert format_quota_cost(good_fit, missing_rate, 1.0) == "unpriced"
    assert format_quota_cost(bad_fit, missing_rate, 1.0) == "unpriced"
    assert format_quota_cost(good_fit, free_or_sparse, 1.0) == "—"
    assert format_quota_cost(good_fit, uncertain, 1.0) == "—"
    assert format_quota_cost(bad_fit, priced, 1.0) == "—"


def test_quota_report_defaults_to_tokens_in_headroom_and_preserves_fit_diagnostics():
    from t3_telemetry.quota_fit import Headroom
    from t3_telemetry.quota_report import QuotaReport

    now = datetime(2026, 11, 23, 12, tzinfo=timezone.utc)
    leak = Estimate(0.0, 0.0, 0.0)
    model = ModelFit("gemini-4-hydrogen", Estimate(0.02, 0.018, 0.022), {}, 0.01, 1.0,
                     {"input": 2.0, "output": 10.0}, 10, 1_000_000, "high")
    fit = PoolFit("agy", "gemini", "5h", 10, True, 0, leak, 0.02, True, 0.95, [model], [])
    hr = Headroom("agy", "gemini", "5h", 0.75, now + timedelta(hours=2), now, 0.1, None,
                  {"gemini-4-hydrogen": (12.5, 25_000_000)})
    report = QuotaReport(now, 14, [fit], [], [hr], 0)

    console = Console(file=io.StringIO(), record=True, width=100)
    for renderable in render_quota_report(report, console.width):
        console.print(renderable)
    output = console.export_text()
    assert "quota/$1" in output
    assert "2 / 10" in output
    assert "tokens left" in output
    assert "$ left / tokens left" not in output
    assert "25.0M tok" in output
    assert "$12.5" not in output


def test_local_first_drops_synced_readings_for_pools_read_here():
    from t3_telemetry.quota_report import local_first

    rows = [
        {"instance_id": "claudeAgent", "pool": "all", "win": "5h", "host": None},
        {"instance_id": "claudeAgent", "pool": "all", "win": "5h", "host": "macbook"},
        {"instance_id": "codex", "pool": "all", "win": "5h", "host": "macbook"},
        {"instance_id": "codex", "pool": "all", "win": "weekly", "host": "hub"},
    ]
    kept = local_first(rows, "hub")
    assert [(r["instance_id"], r["win"], r["host"]) for r in kept] == [
        ("claudeAgent", "5h", None), ("codex", "5h", "macbook"), ("codex", "weekly", "hub"),
    ]
