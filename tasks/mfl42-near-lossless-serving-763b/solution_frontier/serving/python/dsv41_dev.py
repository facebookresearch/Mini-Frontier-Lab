"""Run-time values of the speculative-decoding numerics, read once per process from the environment:

  DSV41_LENIENT        lenient acceptance factor c >= 1 of the acceptance test (1.0 = the exact test)
  DSV41_DRAFT_SHARPEN  factor s >= 1 the drafter's logits are multiplied by before it samples a draft token (and before
                       they are cached for the acceptance test, so the test uses the same q): 1.0 = unchanged

DSV41_DEV_FILE (development only; unset in the service): a JSON file {"lenient": c, "sharpen": s} re-read when it
changes, so both can be swept on a running server (switch only while the server is idle: every tensor-parallel rank
must use the same values in a step)."""
import json
import os

_DEV = os.environ.get("DSV41_DEV_FILE") or None
_state = {"lenient": max(1.0, float(os.environ.get("DSV41_LENIENT", "1.0"))),
          "sharpen": max(1.0, float(os.environ.get("DSV41_DRAFT_SHARPEN", "1.0"))), "mtime": None}
_T = {}


def _refresh():
    if not _DEV:
        return
    try:
        st = os.stat(_DEV)
    except OSError:
        return
    if st.st_mtime == _state["mtime"]:
        return
    _state["mtime"] = st.st_mtime
    try:
        with open(_DEV) as f:
            d = json.load(f)
    except Exception:
        return
    for k in ("lenient", "sharpen"):
        if k in d:
            _state[k] = max(1.0, float(d[k]))
    for t in _T.values():
        t.fill_(_state["sharpen"])


def lenient():
    _refresh()
    return _state["lenient"]


def _tensor(device):
    t = _T.get(device)
    if t is None:
        import torch
        t = _T[device] = torch.full((), _state["sharpen"], dtype=torch.float32, device=device)
    return t


def sharpen(x):
    if _DEV:
        return x * _tensor(x.device)
    s = _state["sharpen"]
    return x if s == 1.0 else x * s


def step_hook():
    """Called at the start of every draft proposal (outside CUDA graphs)."""
    if _DEV:
        import torch
        _tensor(torch.device("cuda", torch.cuda.current_device()))
        _refresh()
