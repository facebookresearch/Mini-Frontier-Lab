#!/usr/bin/env python3
"""Work tool: structural audit of a candidate SFT file (reads the file only)."""
import json, sys, collections, hashlib
CANARY = "d8592e4c-7a8c-4c9d-9627-2a65e77f1fed"
for path in sys.argv[1:]:
    c = collections.Counter()
    sys_msgs, tool_schemas, first_user_frames = collections.Counter(), collections.Counter(), collections.Counter()
    distinct = set()
    with open(path) as f:
        for line in f:
            c["lines"] += 1
            if CANARY in line:
                c["canary"] += 1
            row = json.loads(line)
            distinct.add(hashlib.sha1(line.encode()).hexdigest())
            if set(row) - {"messages", "tools"}:
                c["extra_keys"] += 1
            ms = row["messages"]
            roles = [m["role"] for m in ms]
            if roles[:2] != ["system", "user"]:
                c["bad_start"] += 1
            if "user" in roles[2:] or "system" in roles[1:]:
                c["extra_user_or_system"] += 1
            body = roles[2:]
            if any(body[i] != ("assistant" if i % 2 == 0 else "tool") for i in range(len(body))):
                c["not_alternating"] += 1
            if body[-1] != "tool":
                c["does_not_end_with_tool_result"] += 1
            sys_msgs[hashlib.sha1(ms[0]["content"].encode()).hexdigest()[:8]] += 1
            tool_schemas[hashlib.sha1(json.dumps(row.get("tools"), sort_keys=True).encode()).hexdigest()[:8]] += 1
            a = [m for m in ms if m["role"] == "assistant"]
            for m in a:
                c["assistant_turns"] += 1
                if "weight" in m:
                    c["weight_keys"] += 1
                tc = m.get("tool_calls") or []
                if len(tc) != 1 or tc[0]["function"]["name"] != "bash":
                    c["turns_without_exactly_one_bash_call"] += 1
                if m.get("content"):
                    c["turns_with_content"] += 1
                if not m.get("reasoning_content"):
                    c["turns_without_reasoning"] += 1
            last = a[-1]["tool_calls"][0]["function"]["arguments"]
            last = last if isinstance(last, str) else json.dumps(last)
            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in last:
                c["last_call_not_submit"] += 1
            if "Tool call error" in line:
                c["mentions_tool_call_error"] += 1
            for m in ms:
                if set(m) - {"role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name"}:
                    c["unexpected_message_keys"] += 1
                    c["keys:" + ",".join(sorted(set(m) - {"role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name"}))] += 1
    print(path, dict(c))
    print("   distinct lines:", len(distinct), " system messages:", dict(sys_msgs), " tool schemas:", dict(tool_schemas))
