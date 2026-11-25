import json

import pytest

from t3_telemetry.sources.claude import parse_claude_file


def line(value):
    return (json.dumps(value) + "\n").encode()


def assistant(message_id, timestamp, usage, content, model="model-a", **extra):
    return {"type": "assistant", "timestamp": timestamp, "message": {
        "id": message_id, "model": model, "usage": usage, "content": content,
    }, **extra}


def test_dedup_incremental_and_partial(tmp_path):
    path = tmp_path / "session.jsonl"
    first = assistant("m1", "2026-11-03T22:08:01.113Z", {"input_tokens": 1}, [
        {"type": "tool_use", "name": "Read"},
    ], entrypoint="sdk-ts", cwd="/work")
    second = assistant("m1", "2026-11-03T22:08:02Z", {
        "input_tokens": 2, "cache_read_input_tokens": 3,
        "cache_creation_input_tokens": 4, "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 2},
    }, [{"type": "tool_use", "name": "Read"}, {"type": "tool_use", "name": "Edit"}],
        model="model-b", entrypoint="cli")
    next_line = line(assistant("m2", "2026-11-03T22:08:03Z", {}, "text", entrypoint="t3-code"))
    complete = line({"type": "ai-title", "aiTitle": "A title"}) + line(first) + b"{bad json}\n" + line([]) + line(second)
    path.write_bytes(complete + next_line[:15])

    result = parse_claude_file(path)
    assert result.offset == len(complete)
    assert len(result.sessions) == len(result.steps) == 1
    session, step = result.sessions[0], result.steps[0]
    assert (session.session_key, session.native_id, session.title, session.cwd) == (
        "claude:session", "session", "A title", "/work")
    assert (session.first_ts, session.last_ts, session.origin_hint, session.model) == (
        "2026-11-03T22:08:01.113000Z", "2026-11-03T22:08:02.000000Z", "cli", "model-b")
    assert (step.event_id, step.input_tokens, step.cache_read_tokens,
            step.cache_creation_tokens, step.output_tokens, step.thinking_tokens) == ("m1", 2, 3, 4, 5, 2)
    assert step.tool_names == ["Read", "Edit"]

    with path.open("ab") as stream:
        stream.write(next_line[15:])
    result = parse_claude_file(path, result.offset)
    assert result.offset == path.stat().st_size
    assert [step.event_id for step in result.steps] == ["m2"]
    assert result.steps[0].tool_names == []
    assert result.sessions[0].origin_hint == "t3"


def test_subagent_metadata_and_parent(tmp_path):
    path = tmp_path / "parent" / "subagents" / "agent-child.jsonl"
    path.parent.mkdir(parents=True)
    path.with_suffix(".meta.json").write_text(json.dumps({"description": "Investigate"}))
    path.write_bytes(line({"type": "ai-title", "aiTitle": "Ignored"}))
    session = parse_claude_file(path).sessions[0]
    assert (session.session_key, session.native_id, session.parent_session_key, session.title) == (
        "claude:parent/agent-child", "parent/agent-child", "claude:parent", "Investigate")


@pytest.mark.parametrize(("entrypoint", "expected"), [
    ("t3-code", "t3"), ("cli", "cli"), ("sdk-cli", "sdk"), ("other", "unknown"),
])
def test_origin_mapping(tmp_path, entrypoint, expected):
    path = tmp_path / "session.jsonl"
    path.write_bytes(line({"entrypoint": entrypoint}))
    assert parse_claude_file(path).sessions[0].origin_hint == expected


def test_origin_precedence_and_invalid_lines(tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_bytes(b"\xff\n" + b"".join(line({"entrypoint": origin}) for origin in
                                      ("t3-code", "cli", "sdk-ts", "other")))
    result = parse_claude_file(path)
    assert result.sessions[0].origin_hint == "t3"
    assert result.offset == path.stat().st_size


def test_turns_items_and_resuming(tmp_path):
    from t3_telemetry.store import TelemetryStore

    path = tmp_path / "session.jsonl"
    entries = [
        {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "promptId": "p1",
         "message": {"content": "First prompt"}},
        {"type": "user", "timestamp": "2026-01-01T00:00:01Z", "promptId": "meta",
         "isMeta": True, "message": {"content": "Internal"}},
        assistant("m1", "2026-01-01T00:00:02Z", {}, [
            {"type": "thinking", "thinking": "private"},
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            {"type": "tool_use", "id": "t2", "name": "Edit", "input": {"file_path": "a.py"}},
        ]),
        {"type": "user", "timestamp": "2026-01-01T00:00:03Z", "promptId": "p1",
         "message": {"content": [{"type": "tool_result", "tool_use_id": "t1"},
                                 {"type": "tool_result", "tool_use_id": "t2", "is_error": True}]}},
        assistant("m2", "2026-01-01T00:00:04Z", {}, [{"type": "text", "text": "Done"}]),
        {"type": "user", "timestamp": "2026-01-01T00:00:05Z", "uuid": "u2",
         "message": {"content": [{"type": "text", "text": "Second"}, {"type": "text", "text": "prompt"}]}},
        assistant("m3", "2026-01-01T00:00:06Z", {}, [{"type": "text", "text": "Reply"}]),
    ]
    chunks = [line(entry) for entry in entries]
    path.write_bytes(b"".join(chunks))
    whole = parse_claude_file(path)
    split = sum(map(len, chunks[:3]))
    path.write_bytes(b"".join(chunks[:3]))
    first = parse_claude_file(path)
    path.write_bytes(b"".join(chunks))
    second = parse_claude_file(path, first.offset, turn_id="p1")
    assert first.offset == split
    assert [step.turn_id for step in whole.steps] == ["p1", "p1", "uuid:u2"]

    stores = [TelemetryStore(tmp_path / f"{name}.db") for name in ("whole", "split")]
    for store, results in zip(stores, ([whole], [first, second])):
        for result in results:
            store.upsert_sessions(result.sessions)
            store.upsert_steps(result.steps)
            store.upsert_turns(result.turns)
            store.upsert_items(result.items)
    turns = [dict(row) for row in stores[0].turns_for(["claude:session"])]
    assert [(t["turn_id"], t["prompt"], t["reply"]) for t in turns] == [
        ("p1", "First prompt", "Done"), ("uuid:u2", "Second\nprompt", "Reply")]
    items = [dict(row) for row in stores[0].items_for(["claude:session"])]
    assert [(i["kind"], i["text"], i["status"]) for i in items] == [
        ("think", "", "completed"), ("run", "ls", "completed"), ("edit", "a.py", "failed")]
    assert turns == [dict(row) for row in stores[1].turns_for(["claude:session"])]
    # Sequence values encode the starting offset, but preserve the same order.
    resumed_items = [dict(row) for row in stores[1].items_for(["claude:session"])]
    assert [{k: v for k, v in i.items() if k != "seq"} for i in items] == [
        {k: v for k, v in i.items() if k != "seq"} for i in resumed_items]
    for store in stores:
        store.close()


def test_subagent_model_from_meta(tmp_path):
    path = tmp_path / "parent" / "subagents" / "agent-child.jsonl"
    path.parent.mkdir(parents=True)
    path.with_suffix(".meta.json").write_text(json.dumps({
        "description": "Implement task 1",
        "model": "sonnet",
        "pickedEffortModel": "claude-opus-5-5",
    }))
    path.write_bytes(line({"type": "ai-title", "aiTitle": "Ignored"}))
    session = parse_claude_file(path).sessions[0]
    assert session.model == "sonnet"
    assert session.title == "Implement task 1"


def test_api_request_and_synthetic_handling(tmp_path):
    path = tmp_path / "session.jsonl"
    entries = [
        {"type": "api-request", "timestamp": "2026-11-11T00:00:00Z", "params": {"model": "claude-opus-5-5"}},
        {"type": "assistant", "timestamp": "2026-11-11T00:00:01Z", "message": {
            "id": "m1", "model": "<synthetic>", "usage": {
                "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            }, "content": [{"type": "text", "text": "You've hit your 5-hour limit"}],
        }},
    ]
    path.write_bytes(b"".join(line(e) for e in entries))
    result = parse_claude_file(path)
    assert result.sessions[0].model == "claude-opus-5-5"
    assert len(result.steps) == 0  # Synthetic 0-token notification dropped

    # If subsequent assistant message arrives with real usage but synthetic model, it inherits session.model
    entries.append({
        "type": "assistant", "timestamp": "2026-11-11T00:00:02Z", "message": {
            "id": "m2", "model": "<synthetic>", "usage": {
                "input_tokens": 100, "output_tokens": 50,
            }, "content": [{"type": "text", "text": "Resumed output"}],
        }
    })
    path.write_bytes(b"".join(line(e) for e in entries))
    result = parse_claude_file(path)
    assert len(result.steps) == 1
    assert result.steps[0].event_id == "m2"
    assert result.steps[0].model == "claude-opus-5-5"
    assert result.sessions[0].model == "claude-opus-5-5"



def test_reasoning_priority_and_duplicate_chunks_for_subagent(tmp_path):
    path = tmp_path / "parent" / "subagents" / "agent-child.jsonl"
    path.parent.mkdir(parents=True)
    ts = "2026-11-03T22:08:01Z"
    path.write_bytes(b"".join(line(entry) for entry in [
        assistant("a", ts, {"input_tokens": 1}, [], perTurnEffort=" Med ", effort="high"),
        assistant("a", ts, {"output_tokens": 2}, []),
        assistant("b", ts, {"input_tokens": 3}, [], perTurnEffort=" ", effort="very_high"),
        assistant("c", ts, {"input_tokens": 4}, [], perTurnEffort="low", effort=None),
    ]))

    result = parse_claude_file(path)
    assert [(step.event_id, step.reasoning_level) for step in result.steps] == [
        ("a", "medium"), ("b", "xhigh"), ("c", "low"),
    ]
    assert result.sessions[0].reasoning_level == "low"


@pytest.mark.parametrize(("params", "level"), [
    ({"output_config": {"effort": "HIGH"}, "effort": "low", "thinking": {"type": "disabled"}}, "high"),
    ({"output_config": {"effort": " "}, "effort": "med"}, "medium"),
    ({"output_config": False, "thinking": {"type": "disabled"}}, "none"),
])
def test_api_request_reasoning_and_resume(tmp_path, params, level):
    path = tmp_path / "session.jsonl"
    ts = "2026-11-03T22:08:01Z"
    path.write_bytes(line({"type": "api-request", "params": params}))
    first = parse_claude_file(path)
    assert first.sessions[0].reasoning_level == level

    with path.open("ab") as stream:
        stream.write(line(assistant("a", ts, {"output_tokens": 2}, [])))
    full = parse_claude_file(path)
    resumed = parse_claude_file(path, first.offset, reasoning_level=level)
    assert full.steps == resumed.steps
    assert resumed.steps[0].reasoning_level == resumed.sessions[0].reasoning_level == level


def test_duplicate_claude_message_preserves_speed_and_cache_write_1h(tmp_path):
    path = tmp_path / "session.jsonl"
    ts = "2026-11-03T22:08:01Z"
    path.write_bytes(b"".join(line(entry) for entry in [
        assistant("m1", ts, {
            "input_tokens": 10, "cache_creation_input_tokens": 500, "output_tokens": 1,
            "speed": "priority",
            "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 400},
        }, []),
        assistant("m1", ts, {
            "input_tokens": 10, "cache_creation_input_tokens": 500, "output_tokens": 25,
        }, []),
        assistant("m2", ts, {"input_tokens": 5, "speed": "ultrafast"}, []),
        assistant("m3", ts, {"input_tokens": 5, "speed": "default"}, []),
        assistant("m4", ts, {"input_tokens": 5}, []),
    ]))
    result = parse_claude_file(path)
    by_id = {step.event_id: step for step in result.steps}
    assert (by_id["m1"].speed, by_id["m1"].cache_creation_tokens, by_id["m1"].cache_write_1h, by_id["m1"].output_tokens) == (
        "fast", 500, 400, 25,
    )
    assert by_id["m2"].speed == "ultrafast"
    assert by_id["m3"].speed == "standard"
    assert by_id["m4"].speed is None


def test_synthetic_claude_one_hour_cache_write_subset(tmp_path):
    path = tmp_path / "session.jsonl"
    ts = "2026-11-03T22:08:01Z"
    path.write_bytes(b"".join(line(entry) for entry in [
        {"type": "api-request", "timestamp": ts, "params": {"model": "claude-opus-4-6"}},
        assistant("syn-subset", ts, {
            "cache_creation_input_tokens": 600,
            "cache_creation": {"ephemeral_1h_input_tokens": 450, "ephemeral_5m_input_tokens": 150},
            "speed": "fast",
        }, [], model="<synthetic>"),
        assistant("syn-clamped", ts, {
            "cache_creation_input_tokens": 200,
            "cache_creation": {"ephemeral_1h_input_tokens": 500},
        }, [], model="<synthetic>"),
        assistant("syn-derived", ts, {
            "cache_creation": {"ephemeral_1h_input_tokens": 300, "ephemeral_5m_input_tokens": 100},
        }, [], model="<synthetic>"),
    ]))
    result = parse_claude_file(path)
    by_id = {step.event_id: step for step in result.steps}
    assert (by_id["syn-subset"].model, by_id["syn-subset"].cache_creation_tokens, by_id["syn-subset"].cache_write_1h, by_id["syn-subset"].speed) == (
        "claude-opus-4-6", 600, 450, "fast",
    )
    assert (by_id["syn-clamped"].cache_creation_tokens, by_id["syn-clamped"].cache_write_1h) == (200, 200)
    assert (by_id["syn-derived"].cache_creation_tokens, by_id["syn-derived"].cache_write_1h) == (400, 300)


def test_claude_tool_use_result_pairing_parallel_and_finish_first(tmp_path):
    from t3_telemetry.store import TelemetryStore

    path = tmp_path / "session.jsonl"
    chunk1 = b"".join(line(e) for e in [
        {"type": "user", "timestamp": "2026-11-03T22:08:00Z", "promptId": "p1", "message": {"content": "go"}},
        assistant("m1", "2026-11-03T22:08:01Z", {}, [
            {"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": "echo hi"}},
            {"type": "tool_use", "id": "tu-2", "name": "Read", "input": {"file_path": "f.py"}},
        ]),
    ])
    chunk2 = b"".join(line(e) for e in [
        {"type": "user", "timestamp": "2026-11-03T22:08:02Z", "promptId": "p1",
         "message": {"content": [
             {"type": "tool_result", "tool_use_id": "tu-1"},
             {"type": "tool_result", "tool_use_id": "tu-2", "is_error": True},
         ]}},
    ])

    path.write_bytes(chunk1)
    first = parse_claude_file(path)
    assert [(i.item_id, i.kind, i.tool_name, i.status) for i in first.items] == [
        ("tu-1", "run", "Bash", "running"),
        ("tu-2", "tool", "Read", "running"),
    ]
    assert first.turns[0].status is None

    with path.open("ab") as stream:
        stream.write(chunk2)
    second = parse_claude_file(path, first.offset, turn_id="p1")
    assert [(i.item_id, i.status) for i in second.items] == [
        ("tu-1", "completed"),
        ("tu-2", "failed"),
    ]

    store_normal = TelemetryStore(tmp_path / "normal.db")
    for res in (first, second):
        store_normal.upsert_sessions(res.sessions)
        store_normal.upsert_turns(res.turns)
        store_normal.upsert_items(res.items)

    store_reverse = TelemetryStore(tmp_path / "reverse.db")
    for res in (second, first):
        store_reverse.upsert_sessions(res.sessions)
        store_reverse.upsert_turns(res.turns)
        store_reverse.upsert_items(res.items)

    cols = lambda r: (r["item_id"], r["kind"], r["text"], r["tool_name"], r["status"], r["started_at"], r["completed_at"])
    normal_rows = [cols(r) for r in store_normal.items_for(["claude:session"])]
    reverse_rows = [cols(r) for r in store_reverse.items_for(["claude:session"])]
    assert normal_rows == reverse_rows == [
        ("tu-1", "run", "echo hi", "Bash", "completed", "2026-11-03T22:08:01.000000Z", "2026-11-03T22:08:02.000000Z"),
        ("tu-2", "tool", "Read f.py", "Read", "failed", "2026-11-03T22:08:01.000000Z", "2026-11-03T22:08:02.000000Z"),
    ]
    assert store_normal.turns_for(["claude:session"])[0]["status"] is None
    store_normal.close()
    store_reverse.close()


def test_claude_result_first_without_seeded_turn_and_cross_prompt_reassociation(tmp_path):
    from t3_telemetry.store import TelemetryStore

    # Genuine result-first sequence parsed without a seeded turn_id.
    (tmp_path / "r1").mkdir()
    (tmp_path / "u1").mkdir()
    result_only = tmp_path / "r1" / "session-a.jsonl"
    result_only.write_bytes(b"".join(line(e) for e in [
        {"type": "user", "timestamp": "2026-11-03T22:08:02Z",
         "message": {"content": [{"type": "tool_result", "tool_use_id": "tu-1"}]}},
    ]))
    parsed_result = parse_claude_file(result_only)
    assert [(i.item_id, i.turn_id, i.status, i.completed_at) for i in parsed_result.items] == [
        ("tu-1", "", "completed", "2026-11-03T22:08:02.000000Z"),
    ]

    use_only = tmp_path / "u1" / "session-a.jsonl"
    use_only.write_bytes(b"".join(line(e) for e in [
        {"type": "user", "timestamp": "2026-11-03T22:08:00Z", "promptId": "p1", "message": {"content": "go"}},
        assistant("m1", "2026-11-03T22:08:01Z", {}, [
            {"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": "echo hi"}},
        ]),
    ]))
    parsed_use = parse_claude_file(use_only)

    store = TelemetryStore(tmp_path / "no-seed.db")
    for res in (parsed_result, parsed_use):
        store.upsert_sessions(res.sessions)
        store.upsert_turns(res.turns)
        store.upsert_items(res.items)
    row, = store.items_for(["claude:session-a"])
    assert (row["turn_id"], row["kind"], row["text"], row["tool_name"], row["status"],
            row["started_at"], row["completed_at"]) == (
        "p1", "run", "echo hi", "Bash", "completed",
        "2026-11-03T22:08:01.000000Z", "2026-11-03T22:08:02.000000Z",
    )
    store.close()

    # Result seen under a different prompt p2 must not pin the tool away from its tool_use turn p1.
    (tmp_path / "r2").mkdir()
    (tmp_path / "u2").mkdir()
    cross_prompt = tmp_path / "r2" / "session-b.jsonl"
    cross_prompt.write_bytes(b"".join(line(e) for e in [
        {"type": "user", "timestamp": "2026-11-03T22:08:02Z", "promptId": "p2", "message": {"content": "next"}},
        {"type": "user", "timestamp": "2026-11-03T22:08:03Z",
         "message": {"content": [{"type": "tool_result", "tool_use_id": "tu-x", "is_error": True}]}},
    ]))
    res_p2 = parse_claude_file(cross_prompt)
    assert res_p2.items[0].turn_id == "p2"

    use_p1 = tmp_path / "u2" / "session-b.jsonl"
    use_p1.write_bytes(b"".join(line(e) for e in [
        {"type": "user", "timestamp": "2026-11-03T22:08:00Z", "promptId": "p1", "message": {"content": "first"}},
        assistant("m1", "2026-11-03T22:08:01Z", {}, [
            {"type": "tool_use", "id": "tu-x", "name": "Read", "input": {"file_path": "a.py"}},
        ]),
    ]))
    res_p1 = parse_claude_file(use_p1)

    for order in ((res_p2, res_p1), (res_p1, res_p2)):
        db = TelemetryStore(tmp_path / f"cross-{id(order)}.db")
        for res in order:
            db.upsert_sessions(res.sessions)
            db.upsert_turns(res.turns)
            db.upsert_items(res.items)
        item, = db.items_for(["claude:session-b"])
        assert (item["turn_id"], item["kind"], item["text"], item["tool_name"], item["status"]) == (
            "p1", "tool", "Read a.py", "Read", "failed",
        )
        db.close()
