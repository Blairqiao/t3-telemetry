import hashlib
import json

from t3_telemetry.quota_intervals import base_model, pool_for, session_accounts
from t3_telemetry.store import SessionRecord, TelemetryStore


def test_base_model_and_pool():
    assert base_model(" Gemini-4-Hydrogen-MEDIUM ") == "gemini-4-hydrogen"
    assert base_model("gemini-3.8-flash-tiered") == "gemini-3.8-flash"
    assert base_model("claude-opus-5-5") == "claude-opus-5-5"
    assert base_model("gpt-6.2-sol-medium-high") == "gpt-6.2-sol-medium"
    assert base_model(" <unknown>") is None
    assert base_model("") is None
    assert base_model(None) is None
    assert pool_for("antigravity", "gemini-4-argon-high") == "argon"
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
