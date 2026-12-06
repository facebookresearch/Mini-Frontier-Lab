"""Calls to an OpenAI-compatible chat endpoint (standard library only), with the reply's JSON parsed."""
import json
import re
import threading
import time
import urllib.error
import urllib.request

_lock = threading.Lock()
_next = [0]


def _root(base_url):
    base_url = base_url.rstrip("/")
    return base_url[:-3] if base_url.endswith("/v1") else base_url


def pick(base_urls):
    """Round robin over the endpoints (one or more replicas of the same model)."""
    with _lock:
        _next[0] += 1
        return base_urls[_next[0] % len(base_urls)]


def count_tokens(base_url, model, text, timeout=120):
    """Prompt tokens by the server's /tokenize (vLLM); None when the endpoint has no such route."""
    try:
        req = urllib.request.Request(_root(base_url) + "/tokenize",
                                     data=json.dumps({"model": model, "prompt": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(json.load(r)["count"])
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return None


def split_reasoning(content, reasoning, thinking, finish):
    """(answer, reasoning) for both server styles: reasoning in its own field (a reasoning parser is on), or inline
    in the content and closed by </think> (no parser). An inline reply that was cut before </think> is all reasoning."""
    if reasoning:
        return content, reasoning
    if "</think>" in content:
        head, _, tail = content.rpartition("</think>")
        return tail.strip(), head.replace("<think>", "").strip()
    if content.lstrip().startswith("<think>") or (thinking and finish == "length" and "{" not in content[-400:]):
        return "", content.replace("<think>", "").strip()
    return content, ""


def chat(base_url, model, prompt, max_tokens, temperature, seed, thinking=True, timeout=3600, api_key=None,
         deadline=None):
    """One reply: dict(content, reasoning, finish, usage, seconds). HTTP 400 (prompt too long) raises ValueError;
    connection errors are retried three times. No call starts, or waits, past `deadline` (a time.time() value)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
            "top_p": 0.95 if temperature > 0 else 1.0, "max_tokens": max_tokens, "seed": seed}
    # DeepSeek-V4 on vLLM. The switch is always sent: vLLM 0.23.0 does not think unless asked, 0.33.0 thinks unless told
    # not to. reasoning_effort "low" is sent with it: on 0.33.0 a thinking request without it gets the "high" preamble
    # ("Reasoning Effort: Absolute maximum ..."), which 0.23.0 adds only for "max"; with "low" both build the same
    # plain thinking prompt.
    body["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": "low"} if thinking else {"thinking": False}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    last = None
    for attempt in range(3):
        t0 = time.time()
        left = timeout if deadline is None else min(timeout, deadline - t0)
        if left <= 0:
            raise RuntimeError("deadline reached")
        try:
            req = urllib.request.Request(_root(base_url) + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers=headers)
            with urllib.request.urlopen(req, timeout=left) as r:
                d = json.load(r)
            msg = d["choices"][0]["message"]
            finish = d["choices"][0].get("finish_reason")
            content, reasoning = split_reasoning(msg.get("content") or "",
                                                 msg.get("reasoning_content") or msg.get("reasoning") or "",
                                                 thinking, finish)
            return {"content": content, "reasoning": reasoning, "finish": finish, "usage": d.get("usage") or {},
                    "seconds": round(time.time() - t0, 1)}
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")[:600]
            if e.code == 400:
                raise ValueError(text)
            last = f"HTTP {e.code}: {text}"
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            last = repr(e)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(last)


def _fix_escapes(text):
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)


def parse_json(reply):
    """The last top-level JSON object in the reply (code fences and prose around it ignored), or None."""
    text, found, pos = reply.strip(), None, 0
    decoder = json.JSONDecoder()
    while True:
        start = text.find("{", pos)
        if start == -1:
            return found
        pos = start + 1
        for cand, fixed in ((text, False), (_fix_escapes(text[start:]), True)):
            try:
                obj, end = decoder.raw_decode(cand, 0 if fixed else start)
            except ValueError:
                continue
            if isinstance(obj, dict):
                found = obj
                if not fixed:
                    pos = end   # skip the objects nested in this one
                else:
                    return found   # offsets no longer line up after the repair; this object is the answer
            break
