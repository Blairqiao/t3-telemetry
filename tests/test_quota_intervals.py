from datetime import datetime, timedelta, timezone
import hashlib
import json

import pytest

from t3_telemetry.prices import RateCatalog, step_cost, use_catalog
from t3_telemetry.quota_intervals import base_model, build_intervals, pool_for, session_accounts
from t3_telemetry.store import SessionRecord, TelemetryStore


def test_base_model_and_pool():
    assert base_model(" Gemini-4-Hydrogen-MEDIUM ") == "gemini-4-hydrogen"
    assert base_model("gemini-3.8-flash-tiered") == "gemini-3.8-flash"
    assert base_model("claude-opus-5-5") == "claude-opus-5-5"
    assert base_model("gpt-6.2-sol-medium-high") == "gpt-6.2-sol-medium"
    assert base_model(" <unknown>") is None
    assert base_model("") is None
    assert base_model(None) is None
    assert pool_for("antigravity", "gemini-4-argon-high") == "gemini"
    assert pool_for("antigravity", "claude-opus-5-5-medium") == "3p"
    assert pool_for("antigravity", "gpt-6.2-astra-high") == "3p"
    assert pool_for("antigravity", "gemini-3.8-flash-low") == "gemini"
    assert pool_for("codex", "gpt-6.2-sol") == "all"


def test_session_accounts_uses_file_paths_then_parents(tmp_path):
    store = TelemetryStore(tmp_path / "store.sqlite")
    t3_dir = tmp_path
    home = tmp_path / "home"
    cli_dir = home / ".gemini" / "antigravity-cli"
    (t3_dir / "settings.json").write_text(json.dumps({"providerInstances": {
        "antigravity_main": {"driver": "antigravity"},
        "antigravity_alt": {"driver": "antigravity"},
        "codex_alt": {"driver": "codex"},
    }}))
    store.upsert_sessions([
        SessionRecord("agy-t3", "antigravity", "t3"),
        SessionRecord("agy-cli", "antigravity", "cli"),
        SessionRecord("agy-child", "antigravity", "child", parent_session_key="agy-parent"),
        SessionRecord("agy-parent", "antigravity", "parent", parent_session_key="agy-t3"),
        SessionRecord("agy-unmapped", "antigravity", "unmapped"),
        SessionRecord("codex", "codex", "codex"),
        SessionRecord("codex-child", "codex", "child", parent_session_key="codex"),
        SessionRecord("codex-default", "codex", "default"),
        SessionRecord("claude", "claude", "claude"),
    ])
    digest = hashlib.sha256(b"antigravity_main").hexdigest()
    store.set_file(t3_dir / "providers" / "antigravity" / digest / "antigravity-acp"
                   / "conversations" / "t3.db", "antigravity", 0, 0, 0, "agy-t3")
    store.set_file(cli_dir / "conversations" / "cli.db", "antigravity", 0, 0, 0, "agy-cli")
    store.set_file(tmp_path / "codex.jsonl", "codex", 0, 0, 0, "codex")
    store.replace_t3_graph(
        [{"thread_id": "agy-thread", "provider_instance_id": "antigravity_alt"},
         {"thread_id": "codex-thread", "provider_instance_id": "codex_alt"}],
        [{"session_key": "agy-t3", "thread_id": "agy-thread"},
         {"session_key": "codex", "thread_id": "codex-thread"}],
    )
    assert session_accounts(store, t3_dir, agy_homes={"antigravity_alt": home},
                            home=home, cli_dir=cli_dir) == {
        "agy-t3": "antigravity_main",
        "agy-cli": "antigravity_alt",
        "agy-child": "antigravity_main",
        "agy-parent": "antigravity_main",
        "codex": "codex_alt",
        "codex-child": "codex_alt",
        "codex-default": "codex",
        "claude": "claudeAgent",
    }
    assert "agy-cli" not in session_accounts(store, t3_dir, agy_homes={}, home=home, cli_dir=cli_dir)
    (t3_dir / "settings.json").write_text(json.dumps({"providerInstances": {
        "antigravity_main": {"driver": "antigravity"},
    }}))
    assert session_accounts(store, t3_dir, agy_homes={}, home=home,
                            cli_dir=cli_dir)["agy-cli"] == "antigravity_main"
    store.close()


def test_session_accounts_falls_back_to_t3_threads_without_session_files(tmp_path):
    store = TelemetryStore(tmp_path / "store.sqlite")
    t3_dir = tmp_path
    home = tmp_path / "home"
    cli_dir = home / ".gemini" / "antigravity-cli"
    (t3_dir / "settings.json").write_text(json.dumps({"providerInstances": {}}))
    store.upsert_sessions([
        SessionRecord("agy-synced", "antigravity", "synced-1", host="remote-host"),
        SessionRecord("agy-synced-child", "antigravity", "synced-child",
                      parent_session_key="agy-synced", host="remote-host"),
        SessionRecord("agy-mismatched", "antigravity", "synced-2", host="remote-host"),
        SessionRecord("codex-synced", "codex", "codex-1", host="remote-host"),
        SessionRecord("codex-synced-child", "codex", "codex-child",
                      parent_session_key="codex-synced", host="remote-host"),
    ])
    store.replace_t3_graph(
        [
            {"thread_id": "t-agy", "provider_instance_id": "antigravity_gemini_main"},
            {"thread_id": "t-mismatch", "provider_instance_id": "claudeAgent"},
            {"thread_id": "t-codex", "provider_instance_id": "codex_alt"},
        ],
        [
            {"session_key": "agy-synced", "thread_id": "t-agy"},
            {"session_key": "agy-mismatched", "thread_id": "t-mismatch"},
            {"session_key": "codex-synced", "thread_id": "t-codex"},
        ],
    )
    assert session_accounts(store, t3_dir, agy_homes={}, home=home, cli_dir=cli_dir) == {
        "agy-synced": "antigravity_gemini_main",
        "agy-synced-child": "antigravity_gemini_main",
        "codex-synced": "codex_alt",
        "codex-synced-child": "codex_alt",
    }
    store.close()


START = datetime(2026, 11, 18, tzinfo=timezone.utc)


def quota_row(minute, used, *, source="agy_poll", reset=300):
    return {"instance_id": "agy", "pool": "gemini", "win": "5h",
            "observed_at": (START + timedelta(minutes=minute)).isoformat(), "used": used,
            "resets_at": (START + timedelta(minutes=reset)).isoformat(), "source": source}


def step_row(second, *, model="gemini-4-hydrogen-medium", session="ours"):
    ts = START + timedelta(seconds=second)
    return {"ts": ts.isoformat().replace("+00:00", "Z"), "provider": "antigravity",
            "model": model, "session_key": session, "input_tokens": 100, "cache_read_tokens": 200,
            "cache_creation_tokens": 300, "output_tokens": 400, "thinking_tokens": 150}


def test_precise_intervals_deduplicate_and_skip_resets_and_decreases():
    readings = [quota_row(0, 0.04), quota_row(1, 0.05), quota_row(1, 0.045),
                quota_row(2, 0.05), quota_row(3, 0.01, reset=600),
                quota_row(4, 0.03, reset=600), quota_row(5, 0.02, reset=600),
                quota_row(6, 0.04, reset=600)]
    intervals = build_intervals(readings, [], {})
    assert [(i.end - START).total_seconds() for i in intervals] == [60, 120, 240, 360]
    assert [i.delta for i in intervals] == pytest.approx([0.01, 0, 0.02, 0.01])
    assert all(i.precise for i in intervals)


def test_oscillating_readings_do_not_double_count_burn():
    readings = [
        quota_row(0, 0.216), quota_row(1, 0.209), quota_row(2, 0.216),
        quota_row(3, 0.209), quota_row(4, 0.216), quota_row(5, 0.220),
    ]
    intervals = build_intervals(readings, [], {})
    assert sum(i.delta for i in intervals) == pytest.approx(0.004)


def test_imprecise_intervals_accumulate_until_minimum_delta():
    readings = [quota_row(0, 0.04), quota_row(1, 0.04), quota_row(2, 0.05, source="t3_log"),
                quota_row(3, 0.06), quota_row(4, 0.07)]
    intervals = build_intervals(readings, [step_row(180)], {"ours": "agy"})
    interval, = intervals
    assert not interval.precise
    assert interval.start == START
    assert interval.end == START + timedelta(minutes=3)
    assert interval.delta == pytest.approx(0.02)
    assert interval.tokens["gemini-4-hydrogen", "output"] == 400


def test_usage_filters_accounts_pools_and_shifted_interval_boundaries():
    readings = [quota_row(0, 0.04), quota_row(1, 0.05)]
    steps = [step_row(-1), step_row(0), step_row(60, model="gemini-test-unpriced"),
             step_row(61), step_row(12, session="theirs"), step_row(15, model="claude-opus-5-5-high")]
    accounts = {"ours": "agy", "theirs": "other"}
    interval, = build_intervals(readings, steps, accounts)
    assert interval.tokens == {("gemini-test-unpriced", "input"): 100,
                               ("gemini-test-unpriced", "cache_read"): 200,
                               ("gemini-test-unpriced", "cache_write"): 300,
                               ("gemini-test-unpriced", "output"): 400}
    assert interval.unpriced == {"gemini-test-unpriced"}
    assert interval.cost == {}

    shifted, = build_intervals(readings, steps, accounts, lag=timedelta(seconds=2),
                               extra_pools={"gemini": ("claude-opus-5-5",)})
    assert shifted.tokens["gemini-4-hydrogen", "output"] == 800
    assert shifted.tokens["claude-opus-5-5", "output"] == 400
    assert shifted.tokens["gemini-4-hydrogen", "cache_write"] == 600
    assert set(shifted.cost) == {"gemini-4-hydrogen", "claude-opus-5-5"}
    assert shifted.cost["gemini-4-hydrogen"] == pytest.approx(
        2 * (100 * 1.5 + 200 * 0.075 + 300 * 1.875 + 400 * 7.5) / 1e6)
    assert not shifted.unpriced


def test_transient_upward_spikes_do_not_latch_burn():
    readings = [
        quota_row(0, 0.222661),
        quota_row(1, 0.228484),
        quota_row(2, 0.222815),
        quota_row(3, 0.228484),
        quota_row(4, 0.222892),
        quota_row(5, 0.228484),
        quota_row(6, 0.222892),
    ]
    intervals = build_intervals(readings, [], {})
    assert sum(i.delta for i in intervals) == pytest.approx(0.222892 - 0.222661)



def test_argon_steps_join_the_gemini_pool_only_after_the_split_ends():
    readings = [quota_row(0, 0.04), quota_row(1, 0.05)]
    steps = [step_row(15, model="gemini-4-argon-high"), step_row(45, model="gemini-4-argon-high")]
    accounts = {"ours": "agy"}
    merged, = build_intervals(readings, steps, accounts)
    assert merged.tokens["gemini-4-argon", "output"] == 800
    split, = build_intervals(readings, steps, accounts,
                             argon_split_until={"agy": START + timedelta(seconds=30)})
    assert split.tokens["gemini-4-argon", "output"] == 400


def test_build_intervals_prices_speed_1h_writes_free_and_absent_models():
    catalog = RateCatalog.from_document({
        "hand-priced": {
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 10e-6,
            "cache_read_input_token_cost": 0.2e-6,
            "cache_creation_input_token_cost": 2.5e-6,
            "cache_creation_input_token_cost_above_1hr": 5e-6,
            "provider_specific_entry": {"fast": 2.0},
        },
        "free-model": {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        },
    })
    readings = [quota_row(0, 0.10), quota_row(1, 0.20)]
    steps = [
        {
            **step_row(10, model="hand-priced"),
            "input_tokens": 1000,
            "cache_read_tokens": 2000,
            "cache_creation_tokens": 3000,
            "output_tokens": 500,
            "speed": "fast",
            "cache_write_1h": 1000,
        },
        {
            **step_row(20, model="free-model"),
            "input_tokens": 400,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "output_tokens": 100,
        },
        {
            **step_row(30, model="absent-model"),
            "input_tokens": 200,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "output_tokens": 50,
        },
    ]
    # Fast multiplier 2x: input=4/M, cache_read=0.4/M, cache_write_5m=5/M (2000 tok),
    # cache_write_1h=10/M (1000 tok), output=20/M.
    expected_usd = (1000 * 4.0 + 2000 * 0.4 + 2000 * 5.0 + 1000 * 10.0 + 500 * 20.0) / 1e6
    with use_catalog(catalog):
        assert step_cost("hand-priced", START, 1000, 2000, 3000, 500, speed="fast", cache_write_1h=1000).total == pytest.approx(expected_usd)
        interval, = build_intervals(readings, steps, {"ours": "agy"})

    assert interval.cost == {"hand-priced": pytest.approx(expected_usd)}
    assert interval.unpriced == frozenset({"absent-model"})
    assert interval.tokens["hand-priced", "output"] == 500
    assert interval.tokens["free-model", "output"] == 100
    assert interval.tokens["absent-model", "output"] == 50
