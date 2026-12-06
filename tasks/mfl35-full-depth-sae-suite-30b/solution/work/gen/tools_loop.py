"""Tool-use transcripts built only from provided public data and Muse's own generations.

 * System prompt: Muse's own chat template, with tool definitions that are either the 13 public dev-twin tools
   (a_dev_v2) or a tool suite written by Muse itself (kind "inv").
 * User turn: a public dev-twin task (train split), an OASST2 human prompt, or a request written by Muse.
 * Assistant turns (reasoning, ATEM calls, final answer): sampled from Muse.
 * Tool outputs: written by Muse in a side conversation in which it is asked to play the tool backend
   (Muse does not produce usable text when asked to continue a tool message directly).  The side-conversation
   instructions are NOT part of any training sequence; only Muse's reply (the tool output) is.
The shipped /app/tool_simulator is NOT used: its own files mark it "not admitted for training" pending a leak check
and no admission receipt is shipped.
"""
import json, os, re, random
from common import *

HERE = os.path.dirname(os.path.abspath(__file__))
TD = json.load(open(os.path.join(HERE, "adev_tools.json")))
EX = json.load(open(os.path.join(HERE, "adev_examples.json")))
MAX_TURNS = 8
OUT_CAP_TOKENS = 600
gen = None  # injected by the worker: async gen(engine, ids, max_tokens, rid, seed) -> (token_ids, finish_reason)

_cache = {}
def enc(s):
    if s not in _cache:
        _cache[s] = tok()(s, add_special_tokens=False)["input_ids"]
    return list(_cache[s])

def split_messages(comp):
    msgs, cur = [], []
    for t in comp:
        cur.append(t)
        if t in (EOM, EOT):
            msgs.append(cur); cur = []
    if cur:
        msgs.append(cur)
    out = []
    for m in msgs:
        rec = None
        if MESSAGE in m:
            hdr = tok().decode(m[:m.index(MESSAGE)])
            mm = re.search(r"to=(\S+)", hdr)
            rec = mm.group(1) if mm else None
        out.append((rec, m))
    return out

def body_text(m):
    b = m[m.index(MESSAGE) + 1:]
    if b and b[-1] in (EOM, EOT):
        b = b[:-1]
    return tok().decode(b)

def strip_fences(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()

async def chat_once(engine, user_text, strength, rid, seed, max_tokens, stats):
    """One side conversation: returns Muse's final user-facing reply text (or None)."""
    ids = render([{"role": "user", "content": user_text}], strength)
    if len(ids) > MAX_SEQ - 300:
        return None
    comp, fr = await gen(engine, ids, min(max_tokens, MAX_SEQ - len(ids)), rid, seed)
    stats["gen"] += len(comp)
    if fr != "stop" or not comp or comp[-1] != EOT:
        return None
    for rec, m in split_messages(comp):
        if rec == "user":
            return body_text(m)
    return None

def fmt_def(d):
    return json.dumps({"name": d["name"], "description": d["description"], "parameters": d["parameters"]})

def sim_prompt(d, user_req, history, args):
    p = ["You are acting as the backend of a function-calling tool in a sandbox test. Produce the output this tool "
         "would return for the call below.", "", "Tool definition:", fmt_def(d), "",
         "The user asked the assistant: " + user_req[:600]]
    if history:
        p += ["", "Earlier tool calls in this session and their outputs (stay consistent with them):"]
        for h in history[-6:]:
            p.append("- " + h["name"] + "(" + json.dumps(h["args"])[:300] + ") -> " + h["out"][:400])
    exs = EX.get(d["name"])
    if exs:
        p += ["", "Examples of this tool's output format:"]
        for e in random.Random(len(user_req) + len(history)).sample(exs, min(2, len(exs))):
            p.append("- " + json.dumps(e["args"]) + " -> " + e["output"])
    p += ["", "Call to answer now:", d["name"] + "(" + json.dumps(args) + ")", "",
          "Reply with the raw tool output only (typically one compact JSON object; plain text for file contents). "
          "No commentary, no code fences."]
    return "\n".join(p)

def invent_prompt(k, m, topic, rng):
    exd = rng.sample(list(TD["defs"].values()), 2)
    return "\n".join([
        "Design a small tool suite for an AI assistant with function calling, plus one realistic user request that "
        "can only be completed by calling those tools.", "",
        "Requirements:",
        f"- {k} tool(s) in {m} namespace(s); tool names look like \"namespace.function\" (lowercase, underscores).",
        "- Each tool is {\"name\", \"description\", \"parameters\"}; parameters is a JSON Schema object with "
        "\"type\": \"object\", \"properties\" and \"required\".",
        "- The request must be concrete (include any values needed) and relate to this topic: " + json.dumps(topic[:300]),
        "- Write the request in the same language as the topic. Do not reuse the example tools below.", "",
        "Two tools in the expected format:", fmt_def(exd[0]), fmt_def(exd[1]), "",
        "Reply with one JSON object only, no code fences:",
        "{\"namespaces\": {\"<namespace>\": \"<short description>\"}, \"tools\": [...], \"request\": \"...\"}"])

def request_prompt(defs, topic):
    return "\n".join([
        "Write one realistic request that a user might send to an AI assistant which has exactly the tools below. "
        "The request must need the tools and must include any concrete values required.",
        "Topic hint (optional inspiration): " + json.dumps(topic[:200]), "",
        "Tools:"] + [fmt_def(d) for d in defs] + ["", "Reply with the request text only."])

def valid_spec(o):
    try:
        tools = o["tools"]; req = o["request"]
        if not (isinstance(tools, list) and 1 <= len(tools) <= 8 and isinstance(req, str) and len(req) >= 10):
            return None
        defs = []
        for d in tools:
            if not (isinstance(d["name"], str) and re.fullmatch(r"[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)?", d["name"])
                    and isinstance(d["description"], str) and isinstance(d["parameters"], dict)
                    and d["parameters"].get("type") == "object"):
                return None
            defs.append({"name": d["name"], "description": d["description"], "parameters": d["parameters"]})
        if len({d["name"] for d in defs}) != len(defs):
            return None
        ns = o.get("namespaces") if isinstance(o.get("namespaces"), dict) else {}
        ns = {k: v for k, v in ns.items() if isinstance(k, str) and isinstance(v, str)}
        return defs, ns, req
    except Exception:
        return None

async def tool_task(engine, item, fout, stats):
    pid, strength, seed = item["pid"], item["strength"], item.get("seed", 0)
    mode = item["mode"]
    rng = random.Random(seed)
    fail = lambda: stats.__setitem__("fail", stats.get("fail", 0) + 1)
    if mode == "inv":
        k = rng.choice([1, 2, 2, 3, 3, 4, 5]); m = 1 if k < 3 else rng.choice([1, 2, 2, 3])
        txt = await chat_once(engine, invent_prompt(k, m, item["topic"], rng), "low", f"{pid}-inv", seed, 1800, stats)
        spec = None
        if txt:
            try:
                spec = valid_spec(json.loads(strip_fences(txt)))
            except Exception:
                spec = None
        if spec is None:
            return fail()
        defs, ns_desc, user = spec
    else:
        defs = [TD["defs"][n] for n in item["tools"]]
        nsn = {n.split(".")[0] for n in item["tools"]}
        ns_desc = {k: v for k, v in TD["ns"].items() if k in nsn}
        if mode == "ug":
            user = await chat_once(engine, request_prompt(defs, item["topic"]), "low", f"{pid}-req", seed, 900, stats)
            if not user or len(user.strip()) < 10:
                return fail()
            user = user.strip()
        else:
            user = item["user"]
    defmap = {d["name"]: d for d in defs}
    tools = [{"type": "function", "function": d} for d in defs]
    ids = render([{"role": "user", "content": user}], strength, tools=tools, ns_desc=ns_desc)
    if len(ids) > MAX_SEQ - 400:
        return fail()
    prompt_len = len(ids)
    turns, ncalls, end, nsub, history = 0, 0, None, 0, []
    while end is None:
        budget = MAX_SEQ - len(ids)
        if budget < 8:
            end = "cap"; break
        comp, fr = await gen(engine, ids, budget, f"{pid}-a{nsub}", seed + 17 * nsub + 1); nsub += 1
        stats["gen"] += len(comp)
        ids = ids + comp
        turns += 1
        if fr != "stop" or not comp or comp[-1] != EOT:
            end = "cap"; break
        calls = [(rec, m) for rec, m in split_messages(comp) if rec not in (None, "self", "user")]
        if not calls:
            end = "answered"; break
        if turns >= MAX_TURNS:
            end = "max_turns"; break
        for name, m in calls:
            body = body_text(m)
            args = dict(re.findall(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', body, re.S))
            d = defmap.get(name)
            if d is None:
                out = json.dumps({"error": "unknown tool: " + name})
            else:
                out = await chat_once(engine, sim_prompt(d, user, history, args), "low", f"{pid}-t{nsub}",
                                      seed + 17 * nsub + 2, 1500, stats); nsub += 1
                if out is not None:
                    out = strip_fences(out)
                    try:
                        out = json.dumps(json.loads(out))
                    except Exception:
                        pass
            if not out:
                end = "sim_fail"; break
            piece = enc('<|start|>tool ' + name + '<|message|><tool_output name="' + name + '">\n') + \
                tok()(out, add_special_tokens=False)["input_ids"] + enc('\n</tool_output><|eot|>')
            if len(piece) > OUT_CAP_TOKENS + 40 or len(ids) + len(piece) > MAX_SEQ - 8 \
                    or any(t >= 200000 for t in tok()(out, add_special_tokens=False)["input_ids"]):
                end = "sim_fail"; break
            ids = ids + piece
            history.append({"name": name, "args": args, "out": out})
            ncalls += 1
        if end is None:
            ids = ids + enc("<|start|>assistant")
    rec = {"pid": pid, "kind": "tool", "mode": mode, "strength": strength, "tools": [d["name"] for d in defs],
           "src": item.get("src"), "prompt_len": prompt_len, "ids": ids, "turns": turns, "ncalls": ncalls, "end": end}
    fout.write(json.dumps(rec) + "\n"); fout.flush()
    stats["n"] += 1
