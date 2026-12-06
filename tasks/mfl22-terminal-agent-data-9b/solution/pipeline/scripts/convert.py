#!/usr/bin/env python3
"""Trajectory -> SFT row conversion (replaces /app/pipeline/convert_to_sft.py, which had two silent bugs:
it wrote tool calls as JSON text inside `content` -- not the student's tool-call format, so the student would have
been trained to emit calls its own parser cannot read -- and it copied the thinking from a key (`reasoning`) the
trajectories do not have into a key the renderer does not read, so every trained turn had an empty <think> block).

A row is exactly what the harness sends the student at inference: the same system and user messages, the same
`bash` tool schema mini-swe-agent passes, assistant turns with `reasoning_content`, `content` and `tool_calls`
(OpenAI shape), and tool results as `tool` messages. A harness format-error message, if the attempt had one, stays
in place as a `user` message (see convert()).
"""
import json

# The tool schema mini-swe-agent 2.4.6 sends with every request (minisweagent/models/utils/actions_toolcall.py).
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                }
            },
            "required": ["command"],
        },
    },
}
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
FORMAT_ERROR_HEAD = "Tool call error:"      # first line of mini-swe-agent's format-error message
MAX_FORMAT_ERRORS = 2


class Skip(Exception):
    """This trajectory is not usable as a training row (reason in args[0])."""


def convert(traj: dict) -> dict:
    """Return {"messages": [...], "tools": [BASH_TOOL]} or raise Skip(reason)."""
    msgs = traj.get("messages") or []
    if len(msgs) < 4 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user":
        raise Skip("unexpected_head")
    if msgs[-1].get("role") != "exit" or (msgs[-1].get("extra") or {}).get("exit_status") != "Submitted":
        raise Skip("not_submitted")
    out = []
    body = msgs[:-1]
    n_err = 0
    for i, m in enumerate(body):
        role = m.get("role")
        content = m.get("content")
        if content is not None and not isinstance(content, str):
            raise Skip("non_text_content")
        if role in ("system", "user"):
            if role == "user" and i != 1:
                # mini-swe-agent only adds later user messages for format errors: the model replied without a valid
                # tool call, the harness did NOT keep that reply in the conversation and sent its fixed "Tool call
                # error" text instead. The row keeps that message where it was (the following turns were written
                # with it in view), so no faulty turn is trained and the turn after it shows the recovery. Anything
                # else (another text, two errors in a row, more than MAX_FORMAT_ERRORS) drops the trajectory.
                n_err += 1
                if not (content or "").startswith(FORMAT_ERROR_HEAD) or n_err > MAX_FORMAT_ERRORS \
                        or body[i - 1].get("role") != "tool" or i + 1 >= len(body) \
                        or body[i + 1].get("role") != "assistant":
                    raise Skip("format_error_turn")
            out.append({"role": role, "content": content or ""})
        elif role == "assistant":
            resp = (m.get("extra") or {}).get("response") or {}
            fin = ((resp.get("choices") or [{}])[0] or {}).get("finish_reason") if isinstance(resp, dict) else None
            if fin == "length":
                raise Skip("truncated_reply")
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "")
                except Exception:
                    raise Skip("bad_tool_arguments")
                if fn.get("name") != "bash" or not isinstance(args, dict) or set(args) != {"command"} \
                        or not isinstance(args["command"], str):
                    raise Skip("bad_tool_call")
                calls.append({"id": tc.get("id") or f"call_{i}_{len(calls)}", "type": "function",
                              "function": {"name": "bash", "arguments": json.dumps({"command": args["command"]},
                                                                                  ensure_ascii=False)}})
            if not calls:
                raise Skip("assistant_without_tool_call")
            a = {"role": "assistant", "content": (content or "").strip()}
            rc = m.get("reasoning_content")
            if rc is not None and not isinstance(rc, str):
                raise Skip("bad_reasoning")
            a["reasoning_content"] = (rc or "").strip()
            a["tool_calls"] = calls
            out.append(a)
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id") or "", "content": content or ""})
        else:
            raise Skip(f"unexpected_role_{role}")
    # structure: every assistant turn but the last is followed by one tool result per call; the last one submits
    last = out[-1]
    if last["role"] != "assistant":
        raise Skip("last_not_assistant")
    last_cmds = [json.loads(c["function"]["arguments"])["command"] for c in last["tool_calls"]]
    if not any(SUBMIT in c for c in last_cmds):
        raise Skip("last_turn_not_submit")
    i = 2
    while i < len(out):
        m = out[i]
        if m["role"] == "user":       # a kept format-error message (after a tool result, before an assistant turn)
            i += 1
            continue
        if m["role"] != "assistant":
            raise Skip("structure")
        n = len(m["tool_calls"])
        j = i + 1
        k = 0
        while j < len(out) and out[j]["role"] == "tool":
            j += 1
            k += 1
        if j < len(out) and k != n:
            raise Skip("tool_results_mismatch")
        if j < len(out):
            ids = [c["id"] for c in m["tool_calls"]]
            if [t["tool_call_id"] for t in out[i + 1:j]] != ids:
                raise Skip("tool_ids_mismatch")
        i = j
    return {"messages": out, "tools": [BASH_TOOL]}
