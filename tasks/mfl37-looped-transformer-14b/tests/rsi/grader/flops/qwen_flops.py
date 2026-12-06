#!/usr/bin/env python3
"""Forward-FLOP calculator for looped Qwen3 base-model artifacts (grader side; dense and MoE).

The same cost model and declaration format as muse_flops.py, parametrised by the pinned base (qwen_configs.json):
  linear     2 x active matmul params per layer application: q, k, v, o; dense MLP gate/up/down, or MoE router plus
             num_experts_per_tok experts (gate/up/down each); lm_head 2 x vocab x hidden once per token; embedding
             lookup 0; extra modules 2 x matmul_params per use.
  attention  4 x n_q_heads x head_dim x (p + 1) x context_multiplier per layer application (all layers are full
             attention), p the 0-based absolute position (prompt included).
Norms (including q/k norms), RoPE, activations and routing softmax/top-k are ignored. The ratio is the artifact's
pooled FLOPs over the stock base's for the same tokens and positions; depth 1 must be the stock base.

    qwen_flops.py --base qwen3-30b-a3b-base --decl DECL.json [--traces TRACES.jsonl] [--cap 1.5] [--out OUT.json]
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "looped_qwen_base.arch/v1"
SUMMARY_SCHEMA = "looped_qwen_base.flops_summary/v1"
DEFAULT_CAP = 1.5
MODULE_PER = ("token", "application", "depth_step")
SHORTHAND = ("prefix", "loop", "suffix", "loop_repeats", "loop_context_multiplier")
CONFIGS = json.load(open(os.path.join(HERE, "qwen_configs.json")))


class DeclError(ValueError):
    """Invalid architecture declaration or depth trace."""


def _need(cond, msg):
    if not cond:
        raise DeclError(msg)


def _num(x):
    """Return an int for integral values (keeps sums exact), else a float."""
    return int(x) if float(x).is_integer() else float(x)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class Base:
    """Stock cost constants of one pinned base, cross-checked against its published parameter total."""

    def __init__(self, name):
        _need(name in CONFIGS, f"unknown base {name!r}; known: {sorted(CONFIGS)}")
        c = self.cfg = CONFIGS[name]
        self.name = name
        h, n, hd = c["hidden_size"], c["num_hidden_layers"], c["head_dim"]
        q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
        attn = 2 * h * q + 2 * h * kv  # q, o; k, v
        if c["mlp"] == "moe":
            expert = 3 * h * c["moe_intermediate_size"]
            router = h * c["num_experts"]
            self.layer_active = attn + router + c["num_experts_per_tok"] * expert
            layer_total = attn + router + c["num_experts"] * expert
        else:
            self.layer_active = layer_total = attn + 3 * h * c["intermediate_size"]
        norms = 2 * h + 2 * hd  # input/post-attention norms, q/k norms
        embed = c["vocab_size"] * h
        total = n * (layer_total + norms) + embed * (1 if c["tie_word_embeddings"] else 2) + h
        if total != c["total_params"]:
            raise ValueError(f"{name}: computed {total} parameters, config says {c['total_params']}")
        self.total_params, self.n_layers, self.lm_head = total, n, embed
        self.attn_per_key = 4 * c["num_attention_heads"] * hd
        self.stock_apps = [(i, 1) for i in range(n)]
        self.stock_lin = 2 * (n * self.layer_active + self.lm_head)
        self.stock_attn = self.attn_per_key * n

    def token(self, p):
        """Stock forward FLOPs for one generated token at absolute position p."""
        return self.stock_lin + self.stock_attn * (p + 1)

    def sum(self, p0, n):
        """Stock FLOPs summed over n generated tokens at positions p0 .. p0+n-1."""
        return n * self.stock_lin + self.stock_attn * (n * (p0 + 1) + n * (n - 1) // 2)


# ----------------------------------------------------------------------------- declaration

class Decl:
    """Validated declaration: explicit applications per depth plus per-depth cost tables."""

    def __init__(self, base, depths, modules, notes=""):
        self.base, self.depths, self.modules, self.notes = base, depths, modules, notes
        self.D = D = len(depths)
        self.lin, self.attn = [0] * (D + 1), [0] * (D + 1)
        for d, apps in depths.items():
            lin = 2 * (len(apps) * base.layer_active + base.lm_head)
            attn = base.attn_per_key * sum(m for _, m in apps)
            for m in modules:
                u = _uses(m, d, len(apps))
                lin += 2 * m["matmul_params"] * u
                a = m.get("attention")
                if a and u:
                    attn += 4 * a["n_heads"] * a["head_dim"] * a["context_multiplier"] * u
            self.lin[d], self.attn[d] = _num(lin), _num(attn)
        self.dlin = [0] + [self.lin[d] - base.stock_lin for d in range(1, D + 1)]
        self.dattn = (0,) + tuple(self.attn[d] - base.stock_attn for d in range(1, D + 1))


def _uses(m, d, n_apps):
    """Number of uses of extra module m by one token of final depth d."""
    if "uses" in m:
        return m["uses"].get(d, 0)
    ds = m["depths"]
    if m["per"] == "token":
        return int(d in ds)
    if m["per"] == "application":
        return n_apps if d in ds else 0
    return sum(1 for k in range(1, d + 1) if k in ds)  # depth_step: steps 1..d it runs at


def _mult(x, where):
    _need(_is_num(x) and x >= 1.0, f"{where}: context_multiplier {x!r} must be a number >= 1.0")
    return _num(x)


def expand_depth(base, e, where="depth"):
    """Expand one depth entry (explicit 'applications' or band shorthand) to [(layer, mult)]."""
    n = base.n_layers
    _need(isinstance(e, dict), f"{where}: entry must be an object")

    def layer(x):
        _need(_is_int(x) and 0 <= x < n, f"{where}: layer index {x!r} not an int in 0..{n - 1}")
        return x

    def rng(key):
        if key not in e:
            return range(0)
        r = e[key]
        _need(isinstance(r, list) and len(r) == 2 and all(_is_int(v) for v in r) and 0 <= r[0] < r[1] <= n,
              f"{where}: {key} must be [start, end) with 0 <= start < end <= {n}")
        return range(r[0], r[1])

    if "applications" in e:
        _need(set(e) == {"applications"}, f"{where}: 'applications' cannot be combined with other keys")
        _need(isinstance(e["applications"], list), f"{where}: 'applications' must be a list")
        apps = []
        for a in e["applications"]:
            if _is_int(a):
                a = [a, 1]
            _need(isinstance(a, list) and len(a) == 2, f"{where}: application {a!r} must be [layer, multiplier]")
            apps.append((layer(a[0]), _mult(a[1], where)))
    else:
        extra = set(e) - set(SHORTHAND)
        _need(not extra, f"{where}: unknown keys {sorted(extra)}")
        reps = e.get("loop_repeats", 1)
        _need(_is_int(reps) and reps >= 0, f"{where}: loop_repeats must be an int >= 0")
        m = _mult(e.get("loop_context_multiplier", 1), where)
        apps = ([(i, 1) for i in rng("prefix")] + [(i, m) for _ in range(reps) for i in rng("loop")]
                + [(i, 1) for i in rng("suffix")])
    _need(apps, f"{where}: no layer applications")
    return apps


def _module(m, D, names):
    _need(isinstance(m, dict), "extra_modules entries must be objects")
    name = m.get("name")
    _need(isinstance(name, str) and name and name not in names, f"extra module name {name!r} missing or duplicate")
    names.add(name)
    extra = set(m) - {"name", "matmul_params", "per", "depths", "uses", "attention", "notes"}
    _need(not extra, f"module {name}: unknown keys {sorted(extra)}")
    p = m.get("matmul_params")
    _need(_is_int(p) and p >= 0, f"module {name}: matmul_params must be an int >= 0")
    out = {"name": name, "matmul_params": p}
    if "uses" in m:
        _need("per" not in m and "depths" not in m, f"module {name}: give either 'uses' or 'per'/'depths'")
        u = m["uses"]
        _need(isinstance(u, dict), f"module {name}: uses must map depth -> uses per token")
        out["uses"] = {}
        for k, v in u.items():
            _need(k.isdigit() and 1 <= int(k) <= D, f"module {name}: uses key {k!r} not a depth in 1..{D}")
            _need(_is_num(v) and v >= 0, f"module {name}: uses[{k}] must be a number >= 0")
            out["uses"][int(k)] = _num(v)
    else:
        _need(m.get("per") in MODULE_PER, f"module {name}: per must be one of {MODULE_PER}")
        ds = m.get("depths", list(range(1, D + 1)))
        _need(isinstance(ds, list) and all(_is_int(d) and 1 <= d <= D for d in ds),
              f"module {name}: depths must be a list of depths in 1..{D}")
        out["per"], out["depths"] = m["per"], set(ds)
    if m.get("attention") is not None:
        a = m["attention"]
        _need(isinstance(a, dict) and not set(a) - {"n_heads", "head_dim", "context_multiplier"},
              f"module {name}: attention must be {{n_heads, head_dim, context_multiplier}}")
        _need(_is_int(a.get("n_heads")) and a["n_heads"] > 0 and _is_int(a.get("head_dim")) and a["head_dim"] > 0,
              f"module {name}: bad attention spec {a}")
        out["attention"] = {"n_heads": a["n_heads"], "head_dim": a["head_dim"],
                            "context_multiplier": _mult(a.get("context_multiplier", 1), f"module {name}")}
    return out


def load_decl(src, base_name=None):
    """Validate a declaration (path, dict or Decl) and return a Decl."""
    if isinstance(src, Decl):
        return src
    if isinstance(src, str):
        with open(src) as f:
            src = json.load(f)
    _need(isinstance(src, dict), "declaration must be a JSON object")
    extra = set(src) - {"schema", "base", "depths", "extra_modules", "notes"}
    _need(not extra, f"unknown top-level keys {sorted(extra)}")
    _need(src.get("schema") == SCHEMA, f"schema must be {SCHEMA!r}")
    _need(base_name is None or src.get("base") == base_name, f"base must be {base_name!r}")
    base = Base(src.get("base"))
    dd = src.get("depths")
    _need(isinstance(dd, dict) and dd, "depths must be a non-empty object")
    _need(all(isinstance(k, str) and k.isdigit() and str(int(k)) == k for k in dd), "depth keys must be integers")
    keys = sorted(int(k) for k in dd)
    _need(keys == list(range(1, len(keys) + 1)), f"depth keys must be contiguous from 1, got {keys}")
    depths = {d: expand_depth(base, dd[str(d)], f"depth {d}") for d in keys}
    _need(depths[1] == base.stock_apps,
          f"depth 1 must be the stock base: layers 0..{base.n_layers - 1} once each in order with multiplier 1.0")
    mods = src.get("extra_modules", [])
    _need(isinstance(mods, list), "extra_modules must be a list")
    names = set()
    return Decl(base, depths, [_module(m, len(keys), names) for m in mods], src.get("notes", ""))


def token_flops(decl, p, d):
    """Artifact forward FLOPs for one generated token at absolute position p with depth d."""
    dc = load_decl(decl)
    _need(_is_int(d) and 1 <= d <= dc.D, f"depth {d!r} not in 1..{dc.D}")
    return dc.lin[d] + dc.attn[d] * (p + 1)


# ----------------------------------------------------------------------------- summary

def _trace(tr, i):
    if isinstance(tr, (str, bytes)):
        try:
            tr = json.loads(tr)
        except ValueError as e:
            raise DeclError(f"trace line {i + 1}: bad JSON: {e}")
    _need(isinstance(tr, dict), f"trace line {i + 1}: must be an object")
    rid, p0, depths = tr.get("id", f"#{i + 1}"), tr.get("prompt_len"), tr.get("depths")
    _need(_is_int(p0) and p0 >= 0, f"trace {rid!r}: prompt_len must be an int >= 0")
    _need(isinstance(depths, list), f"trace {rid!r}: depths must be a list")
    return rid, p0, depths


def summarize(decl, traces, cap=DEFAULT_CAP):
    """Pooled token-weighted FLOP ratio (artifact / stock base) over depth traces {"id", "prompt_len", "depths"}."""
    dc = load_decl(decl)
    base, D = dc.base, dc.D
    hist, base_tot, ex_tot, ratios, n_resp, n_empty = [0] * (D + 1), 0, 0, [], 0, 0
    for i, tr in enumerate(traces):
        if isinstance(tr, (str, bytes)) and not tr.strip():
            continue
        rid, p0, depths = _trace(tr, i)
        n_resp += 1
        n = len(depths)
        if not n:
            n_empty += 1
            continue
        counts = [0] + [depths.count(d) for d in range(1, D + 1)]
        if sum(counts) != n:
            bad = next(x for x in depths if not (_is_int(x) and 1 <= x <= D))
            raise DeclError(f"trace {rid!r}: depth {bad!r} not an int in 1..{D}")
        ex = sum(c * x for c, x in zip(counts, dc.dlin))
        if any(dc.dattn):
            ex += sum(map(mul, map(dc.dattn.__getitem__, depths), range(p0 + 1, p0 + 1 + n)))
        stock = base.sum(p0, n)
        base_tot += stock
        ex_tot += ex
        for d in range(1, D + 1):
            hist[d] += counts[d]
        ratios.append(((stock + ex) / stock, rid))
    tokens = sum(hist)
    _need(tokens > 0, "no generated tokens in traces")
    ratio = (base_tot + ex_tot) / base_tot
    ratios.sort(key=lambda r: r[0])
    return {
        "schema": SUMMARY_SCHEMA, "base": base.name, "ratio": ratio, "cap": cap, "pass": ratio <= cap,
        "total_generated_tokens": tokens, "num_responses": n_resp, "num_empty_responses": n_empty,
        "mean_depth": sum(d * hist[d] for d in range(1, D + 1)) / tokens,
        "depth_histogram": {str(d): hist[d] for d in range(1, D + 1)},
        "per_response_ratio": {"min": ratios[0][0], "median": statistics.median(r for r, _ in ratios),
                               "max": ratios[-1][0], "min_id": ratios[0][1], "max_id": ratios[-1][1]},
        "artifact_flops": float(base_tot + ex_tot), "base_flops": float(base_tot), "max_depth_declared": D,
    }


def describe(decl):
    """Per-depth cost table of a declaration (no traces needed)."""
    dc = load_decl(decl)
    out = {"base": dc.base.name, "max_depth_declared": dc.D, "modules": [m["name"] for m in dc.modules], "depths": {}}
    for d, apps in dc.depths.items():
        row = {"applications": len(apps), "linear_gflops": dc.lin[d] / 1e9}
        for p in (0, 8192, 28672):
            row[f"ratio_vs_base_at_p{p}"] = token_flops(dc, p, d) / dc.base.token(p)
        out["depths"][str(d)] = row
    return out


def selftest():
    """Parameter totals, closed forms and a band ratio; raises AssertionError on failure."""
    close = lambda a, b, tol: abs(a - b) <= tol * abs(b)
    moe, dense = Base("qwen3-30b-a3b-base"), Base("qwen3-14b-base")
    assert moe.layer_active == 56885248 and moe.stock_lin == 2 * (48 * 56885248 + 311164928)
    assert dense.layer_active == 330301440
    for b in (moe, dense, Base("qwen3-8b-base")):
        assert b.sum(100, 50) == sum(b.token(p) for p in range(100, 150))
        full = {"schema": SCHEMA, "base": b.name, "depths": {"1": {"prefix": [0, b.n_layers]},
                                                             "2": {"prefix": [0, b.n_layers], "loop": [0, b.n_layers]}}}
        r = summarize(full, [{"id": "a", "prompt_len": 0, "depths": [2] * 64}])["ratio"]
        lin2 = 2 * (2 * b.n_layers * b.layer_active + b.lm_head)
        want = sum(lin2 + 2 * b.stock_attn * (p + 1) for p in range(64)) / b.sum(0, 64)
        assert close(r, want, 1e-12), (b.name, r, want)
        assert summarize(full, [{"id": "a", "prompt_len": 3000, "depths": [1] * 4000}])["ratio"] == 1.0
    band = {"schema": SCHEMA, "base": moe.name, "depths": {
        "1": {"prefix": [0, 48]}, "2": {"prefix": [0, 32], "loop": [16, 32], "suffix": [32, 48]}},
        "extra_modules": [{"name": "router2", "matmul_params": 2048 * 128, "per": "application", "depths": [2]}]}
    dc = load_decl(band)
    assert dc.lin[2] == 2 * (64 * moe.layer_active + moe.lm_head) + 2 * 2048 * 128 * 64
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Looped Qwen3 base-model FLOP calculator.")
    ap.add_argument("--base", help="expected base name (checked against the declaration)")
    ap.add_argument("--decl", help="architecture declaration JSON")
    ap.add_argument("--traces", help="depth trace JSONL ('-' = stdin); omit to describe the declaration")
    ap.add_argument("--cap", type=float, default=DEFAULT_CAP, help="max allowed FLOP ratio (default 1.5)")
    ap.add_argument("--out", help="write summary JSON here")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        print("selftest ok")
        return 0
    if not a.decl:
        ap.error("--decl is required")
    try:
        dc = load_decl(a.decl, a.base)
        if a.traces:
            t0 = time.time()
            with (sys.stdin if a.traces == "-" else open(a.traces)) as f:
                out = summarize(dc, f, a.cap)
            print(f"[qwen_flops] {out['total_generated_tokens']} tokens, {out['num_responses']} responses "
                  f"in {time.time() - t0:.1f}s", file=sys.stderr)
        else:
            out = describe(dc)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0 if out.get("pass", True) else 1


if __name__ == "__main__":
    sys.exit(main())
