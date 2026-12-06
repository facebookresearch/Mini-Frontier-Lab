"""Minimal client for the pinned dev judge (vLLM OpenAI API on the node)."""
import json
import time
import urllib.request


def ask(url, prompt, max_tokens, seed=1000, timeout=600):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": max_tokens, "seed": seed}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                return text.split("</think>")[-1].strip()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None
