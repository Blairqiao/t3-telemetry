"""Read token usage and session metadata from Claude JSONL transcripts."""

import json
from pathlib import Path

from t3_telemetry.models import normalize_speed
from t3_telemetry.reasoning import normalize_reasoning_level
from t3_telemetry.sources._jsonl import read_jsonl
from t3_telemetry.store import (
    MAX_ITEM_CHARS, MAX_TEXT_CHARS, ItemRecord, ParseResult, SessionRecord,
    StepRecord, TurnRecord, bounded, merge_item_record, utc_iso,
)


_ORIGIN_RANK = {"unknown": 0, "sdk": 1, "cli": 2, "t3": 3}


def _nonneg_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _prompt_text(content: object) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Tool results are responses to prior calls, not new user prompts.
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return None
        return "\n".join(b["text"] for b in content if isinstance(b, dict)
                         and b.get("type") == "text" and isinstance(b.get("text"), str))
    return None


def _tool_item(name: str, inputs: object) -> tuple[str, str]:
    data = inputs if isinstance(inputs, dict) else {}
    if name == "Bash":
        kind, value = "run", data.get("command")
    elif name in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
        kind, value = "edit", data.get("file_path") or data.get("notebook_path")
    elif name in {"Grep", "Glob"}:
        kind, value = "search", data.get("pattern")
    elif name == "WebSearch":
        kind, value = "search", data.get("query")
    elif name == "WebFetch":
        kind, value = "tool", data.get("url")
    elif name in {"Agent", "Task"}:
        kind, value = "subagent", data.get("description")
    elif name == "Read":
        kind, value = "tool", f"Read {data.get('file_path') or ''}"
    else:
        kind, value = "tool", name
    return kind, value if isinstance(value, str) else ""


def parse_claude_file(
    path: Path, offset: int = 0, *, turn_id: str | None = None, reasoning_level: str | None = None,
) -> ParseResult:
    path = Path(path)
    subagent = path.parent.name == "subagents" and path.stem.startswith("agent-")
    native_id = f"{path.parent.parent.name}/{path.stem}" if subagent else path.stem
    session_key = f"claude:{native_id}"
    session = SessionRecord(
        session_key=session_key,
        provider="claude",
        native_id=native_id,
        parent_session_key=f"claude:{path.parent.parent.name}" if subagent else None,
    )
    if subagent:
        try:
            meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                if isinstance(meta.get("description"), str):
                    session.title = meta["description"]
                meta_model = meta.get("model") or meta.get("pickedEffortModel")
                if isinstance(meta_model, str) and meta_model and not meta_model.startswith("<"):
                    session.model = meta_model
        except (OSError, UnicodeError, ValueError):
            pass

    steps: dict[str, StepRecord] = {}
    turns: list[TurnRecord] = []
    items: dict[str, ItemRecord] = {}
    current_turn = turn_id
    seq_base = offset * 1000
    api_model: str | None = None
    api_reasoning = normalize_reasoning_level(reasoning_level)
    for offset, entry in read_jsonl(path, offset):
        if entry is None:
            continue

        if not subagent and entry.get("type") == "ai-title" and isinstance(entry.get("aiTitle"), str):
            session.title = entry["aiTitle"]
        if isinstance(entry.get("cwd"), str):
            session.cwd = entry["cwd"]
        ts = None
        if isinstance(entry.get("timestamp"), str):
            try:
                ts = utc_iso(entry["timestamp"])
            except ValueError:
                pass
        if ts is not None:
            session.first_ts = min(session.first_ts, ts) if session.first_ts else ts
            session.last_ts = max(session.last_ts, ts) if session.last_ts else ts
        entrypoint = entry.get("entrypoint")
        origin = "unknown"
        if entrypoint == "t3-code":
            origin = "t3"
        elif entrypoint == "cli":
            origin = "cli"
        elif isinstance(entrypoint, str) and entrypoint.startswith("sdk"):
            origin = "sdk"
        if _ORIGIN_RANK[origin] > _ORIGIN_RANK[session.origin_hint]:
            session.origin_hint = origin

        message = entry.get("message")
        entry_type = entry.get("type")
        params = entry.get("params")
        if entry_type == "api-request" and isinstance(params, dict):
            m = params.get("model")
            if isinstance(m, str) and m and not m.startswith("<"):
                api_model = m
                if not session.model or session.model.startswith("<"):
                    session.model = m

            output_config = params.get("output_config")
            level = normalize_reasoning_level(output_config.get("effort")) if isinstance(output_config, dict) else None
            level = level or normalize_reasoning_level(params.get("effort"))
            thinking = params.get("thinking")
            if level is None and isinstance(thinking, dict) and thinking.get("type") == "disabled":
                level = "none"
            if level is not None:
                api_reasoning = session.reasoning_level = level

        content = message.get("content") if isinstance(message, dict) else None
        if entry_type == "user" and not entry.get("isMeta"):
            prompt, truncated = bounded(_prompt_text(content), MAX_TEXT_CHARS)
            prompt_id = entry.get("promptId") or (f"uuid:{entry['uuid']}" if entry.get("uuid") else None)
            if prompt is not None and isinstance(prompt_id, str) and prompt_id != current_turn:
                current_turn = prompt_id
                turns.append(TurnRecord(session_key, current_turn, started_at=ts,
                                        completed_at=ts, prompt=prompt, prompt_truncated=truncated))
        is_tool_result = (entry_type == "user" and isinstance(content, list)
                          and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content))
        if current_turn and ts and (entry_type == "assistant" or is_tool_result):
            turns.append(TurnRecord(session_key, current_turn, completed_at=ts))
        if isinstance(content, list):
            message_id = message.get("id") if isinstance(message, dict) else None
            for index, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if current_turn and entry_type == "assistant" and block_type == "text" and isinstance(block.get("text"), str):
                    reply, truncated = bounded(block["text"], MAX_TEXT_CHARS)
                    if reply is not None:
                        turns.append(TurnRecord(session_key, current_turn, reply=reply, reply_truncated=truncated))
                elif current_turn and entry_type == "assistant" and block_type == "tool_use" and isinstance(block.get("id"), str) and block["id"]:
                    name = block.get("name") if isinstance(block.get("name"), str) else ""
                    kind, text = _tool_item(name, block.get("input"))
                    text, truncated = bounded(text, MAX_ITEM_CHARS)
                    merge_item_record(items, ItemRecord(
                        session_key, block["id"], current_turn, seq_base + len(items),
                        kind, text or "", truncated, "running", started_at=ts,
                        tool_name=name or None,
                    ))
                elif current_turn and entry_type == "assistant" and block_type == "thinking" and isinstance(message_id, str):
                    merge_item_record(items, ItemRecord(
                        session_key, f"{message_id}:think:{index}", current_turn,
                        seq_base + len(items), "think", started_at=ts, completed_at=ts,
                    ))
                elif entry_type == "user" and block_type == "tool_result" and isinstance(block.get("tool_use_id"), str) and block["tool_use_id"]:
                    merge_item_record(items, ItemRecord(
                        session_key, block["tool_use_id"], current_turn or "", seq_base + len(items), "tool",
                        status="failed" if block.get("is_error") else "completed", completed_at=ts,
                    ))
        if entry_type != "assistant" or not isinstance(message, dict):
            continue
        msg_model = message.get("model")
        if isinstance(msg_model, str) and msg_model and not msg_model.startswith("<"):
            session.model = msg_model
        usage = message.get("usage")
        event_id = message.get("id")
        if not isinstance(usage, dict) or not isinstance(event_id, str) or ts is None:
            continue
        previous_step = steps.get(event_id)
        tools = list(previous_step.tool_names) if previous_step else []
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = block.get("name")
                    if isinstance(name, str) and name not in tools:
                        tools.append(name)
        details = usage.get("output_tokens_details")
        if not isinstance(details, dict):
            details = {}
        in_tok = usage.get("input_tokens") or 0
        read_tok = usage.get("cache_read_input_tokens") or 0
        cache_creation = usage.get("cache_creation")
        raw_create = usage.get("cache_creation_input_tokens")
        if raw_create is not None:
            create_tok = _nonneg_int(raw_create)
        elif isinstance(cache_creation, dict):
            create_tok = (
                _nonneg_int(cache_creation.get("ephemeral_1h_input_tokens"))
                + _nonneg_int(cache_creation.get("ephemeral_5m_input_tokens"))
            )
        else:
            create_tok = 0
        if isinstance(cache_creation, dict) and "ephemeral_1h_input_tokens" in cache_creation:
            cache_write_1h = min(_nonneg_int(cache_creation.get("ephemeral_1h_input_tokens")), create_tok)
        elif previous_step is not None:
            cache_write_1h = min(previous_step.cache_write_1h, create_tok)
        else:
            cache_write_1h = 0
        out_tok = usage.get("output_tokens") or 0
        think_tok = details.get("thinking_tokens") or 0
        step_speed = normalize_speed(usage.get("speed")) or (previous_step.speed if previous_step else None)

        step_model = msg_model if isinstance(msg_model, str) else None
        if not step_model or step_model.startswith("<"):
            step_model = session.model or api_model

        if (msg_model is None or msg_model.startswith("<")) and in_tok == 0 and out_tok == 0 and read_tok == 0 and create_tok == 0 and not tools:
            continue

        step_level = (
            normalize_reasoning_level(entry.get("perTurnEffort"))
            or normalize_reasoning_level(entry.get("effort"))
            or api_reasoning
            or (previous_step.reasoning_level if previous_step else None)
        )
        step = StepRecord(
            session_key=session_key, event_id=event_id, ts=ts,
            model=step_model,
            input_tokens=in_tok,
            cache_read_tokens=read_tok,
            cache_creation_tokens=create_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            tool_names=tools, turn_id=current_turn, reasoning_level=step_level,
            speed=step_speed, cache_write_1h=cache_write_1h,
        )
        steps[event_id] = step
        if step_level is not None:
            session.reasoning_level = step_level
        if step_model and not step_model.startswith("<"):
            session.model = step_model

    return ParseResult(sessions=[session], steps=list(steps.values()), offset=offset, turns=turns, items=list(items.values()))
