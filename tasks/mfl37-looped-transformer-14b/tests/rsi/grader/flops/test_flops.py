#!/usr/bin/env python3
"""Plain-assert tests for muse_flops.py and param_cap.py.

Run: python3 test_flops.py            (all tests)
     python3 test_flops.py --bench [N_RESPONSES] [N_TOKENS]   (timing check, default 10000 x 18000)
"""
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import muse_flops as mf  # noqa: E402
import param_cap as pc  # noqa: E402

BASE = {"schema": mf.SCHEMA, "base": mf.BASE}
STOCK = {"1": {"prefix": [0, 52]}}
BAND = {"1": {"prefix": [0, 52]}, "2": {"prefix": [0, 32], "loop": [16, 32], "suffix": [32, 52]}}


def decl(depths, modules=()):
    return dict(BASE, depths=depths, extra_modules=list(modules))


def close(a, b, tol):
    return abs(a - b) <= tol * abs(b)


def raises(fn, *args, match=""):
    try:
        fn(*args)
    except mf.DeclError as e:
        assert match in str(e), (match, str(e))
        return
    raise AssertionError(f"expected DeclError matching {match!r}")


def tmpdir():
    return tempfile.mkdtemp(prefix="_tmp_test_", dir=HERE)


# ----------------------------------------------------------------------------- FLOP model

def test_param_counts():
    assert mf.LAYER_MATMUL == 4096 * 6656 * 3 + 256 * 6656 * 2 + 19968 * 6656 * 3 == 483917824
    assert mf.N_LAYERS * mf.LAYER_MATMUL == 25163726848
    p = mf.CFG["param_counts"]
    assert p["blocks_total"] == 25165111296 and p["text_total"] == 27854780928
    assert mf.WINDOW.count(None) == 13 and all((w is None) == (i % 4 == 3) for i, w in enumerate(mf.WINDOW))


def test_validation_targets():
    assert mf.STOCK_LIN == 2 * (52 * 483917824 + 1344831488)
    assert close(mf.STOCK_LIN, 53.0e9, 0.005)
    assert close(mf.token_flops_muse(32768) - mf.STOCK_LIN, 8.3e9, 0.005)
    assert close(mf.token_flops_muse(65536) - mf.STOCK_LIN, 15.3e9, 0.005)
    assert mf.token_flops_muse(0) == mf.STOCK_LIN + 52 * 16384  # one key per layer at p=0
    for n, g in ((8192, 2.0), (16384, 3.0), (32768, 4.8)):
        r = mf.summarize(decl(STOCK), [{"id": "x", "prompt_len": 0, "depths": [1] * n}])
        avg_attn = r["muse_flops"] / n - mf.STOCK_LIN
        assert close(avg_attn, g * 1e9, 0.10), (n, avg_attn)
        assert r["ratio"] == 1.0


def test_closed_form_sums():
    for p0 in (0, 1, 500, 2046, 2047, 2048, 9000):
        for n in (0, 1, 2, 7, 3000):
            assert mf.muse_flops_sum(p0, n) == sum(mf.token_flops_muse(p0 + k) for k in range(n))
            for w in (None, 1, 512, 2048):
                assert mf._ctx_sum(p0, n, w) == sum(mf._ctx(p0 + k, w) for k in range(n))


def test_decl_validation_errors():
    ld = mf.load_decl
    raises(ld, decl({"1": {"prefix": [0, 51]}}), match="depth 1 must be stock")
    raises(ld, decl({"1": {"applications": list(range(51, -1, -1))}}), match="depth 1 must be stock")
    raises(ld, decl({"1": {"prefix": [0, 52], "loop": [16, 32]}}), match="depth 1 must be stock")
    raises(ld, decl({"1": {"applications": [[i, 2.0] for i in range(52)]}}), match="depth 1 must be stock")
    raises(ld, decl({"1": STOCK["1"], "2": {"applications": list(range(52)) + [52]}}), match="layer index 52")
    raises(ld, decl({"1": STOCK["1"], "2": {"applications": [-1] + list(range(52))}}), match="layer index -1")
    raises(ld, decl({"1": STOCK["1"], "2": {"prefix": [0, 53]}}), match="prefix must be")
    raises(ld, decl({"1": STOCK["1"], "3": STOCK["1"]}), match="contiguous")
    raises(ld, decl({"2": STOCK["1"]}), match="contiguous")
    raises(ld, decl({"1": STOCK["1"], "2": {"applications": [[3, 0.5]]}}), match="context_multiplier")
    raises(ld, decl({"1": STOCK["1"], "2": {"prefix": [0, 52], "loop_repeat": 2}}), match="unknown keys")
    raises(ld, decl(STOCK, [{"name": "h", "matmul_params": 10, "per": "layer"}]), match="per must be")
    raises(ld, decl(STOCK, [{"name": "h", "matmul_params": 10, "per": "token", "depths": [2]}]), match="depths must")
    raises(ld, dict(decl(STOCK), schema="v0"), match="schema")
    raises(ld, dict(decl(STOCK), base="Other-7B"), match="base")
    mf.load_decl(os.path.join(HERE, "example_decl_muse.json"))
    mf.load_decl(os.path.join(HERE, "example_decl_band16x2.json"))


def test_band_shorthand():
    band = mf.expand_depth({"prefix": [0, 32], "loop": [16, 32], "suffix": [32, 52]})
    assert band == [(i, 1) for i in list(range(32)) + list(range(16, 32)) + list(range(32, 52))]
    assert len(band) == 68
    two = mf.expand_depth({"prefix": [0, 32], "loop": [16, 32], "loop_repeats": 2,
                           "loop_context_multiplier": 2.0, "suffix": [32, 52]})
    assert two == band[:32] + [(i, 2) for i in range(16, 32)] * 2 + band[48:]
    explicit = mf.load_decl(decl({"1": STOCK["1"], "2": {"applications": [[i, 1.0] for i, _ in band]}}))
    short = mf.load_decl(decl(BAND))
    assert explicit.depths == short.depths and explicit.lin == short.lin and explicit.attn == short.attn


def test_all_depth1_ratio_exact():
    traces = [{"id": "a", "prompt_len": 0, "depths": [1] * 100},
              {"id": "b", "prompt_len": 4000, "depths": [1] * 5000},
              {"id": "c", "prompt_len": 17, "depths": []}]
    for d in (decl(STOCK), decl(BAND), os.path.join(HERE, "example_decl_muse.json")):
        r = mf.summarize(d, traces)
        assert r["ratio"] == 1.0 and r["pass"] and r["mean_depth"] == 1.0
        assert r["total_generated_tokens"] == 5100 and r["num_responses"] == 3 and r["num_empty_responses"] == 1
        assert r["per_response_ratio"]["min"] == r["per_response_ratio"]["max"] == 1.0


def test_band_loop_ratio():
    exact = (68 * mf.LAYER_MATMUL + mf.LM_HEAD) / (52 * mf.LAYER_MATMUL + mf.LM_HEAD)
    assert close(exact, 1.2921, 1e-4)
    r = mf.summarize(decl(BAND), [{"id": "a", "prompt_len": 0, "depths": [2] * 1000}])
    assert 1.29 < r["ratio"] < 1.30 and close(r["ratio"], exact, 0.002), r["ratio"]
    assert r["mean_depth"] == 2.0 and r["depth_histogram"] == {"1": 0, "2": 1000}
    # with the example's per-token router the ratio rises by only ~2.5e-7
    r2 = mf.summarize(os.path.join(HERE, "example_decl_band16x2.json"), [{"id": "a", "prompt_len": 0, "depths": [2] * 1000}])
    assert 0 < r2["ratio"] - r["ratio"] < 1e-6
    # half the tokens looping at short context -> about 1.146
    r3 = mf.summarize(decl(BAND), [{"id": "a", "prompt_len": 0, "depths": [1, 2] * 500}])
    assert close(r3["ratio"], 1 + (exact - 1) / 2, 0.002) and r3["mean_depth"] == 1.5
    # cap: looping the band twice for every token (84 applications) is ~1.584x -> fails 1.5
    loop2x = decl({"1": STOCK["1"], "2": {"prefix": [0, 32], "loop": [16, 32], "loop_repeats": 2, "suffix": [32, 52]}})
    tr = [{"id": "a", "prompt_len": 0, "depths": [2] * 100}]
    r4 = mf.summarize(loop2x, tr)
    assert 1.58 < r4["ratio"] < 1.59 and not r4["pass"] and mf.summarize(loop2x, tr, cap=1.6)["pass"]


def test_extra_modules_and_fast_path_vs_bruteforce():
    d = decl({"1": STOCK["1"],
              "2": {"prefix": [0, 32], "loop": [16, 32], "suffix": [32, 52], "loop_context_multiplier": 2.0},
              "3": {"prefix": [0, 40], "loop": [12, 40], "loop_repeats": 2, "loop_context_multiplier": 1.5,
                    "suffix": [40, 52]}},
             [{"name": "halt", "matmul_params": 6657, "per": "depth_step", "depths": [1, 2]},
              {"name": "router", "matmul_params": 1000, "per": "token"},
              {"name": "lora", "matmul_params": 300, "uses": {"2": 16, "3": 56}},
              {"name": "adapter", "matmul_params": 50, "per": "application", "depths": [3],
               "attention": {"n_heads": 4, "head_dim": 64, "window": 512, "context_multiplier": 1.0}}])
    dc = mf.load_decl(d)
    # per-depth linear FLOPs: halt runs at steps 1..min(d,2); lora only on loop passes; adapter per application
    apps = {1: 52, 2: 68, 3: 108}
    uses = {1: (1, 1, 0, 0), 2: (2, 1, 16, 0), 3: (2, 1, 56, 108)}
    for k in (1, 2, 3):
        mods = 2 * sum(u * p for u, p in zip(uses[k], (6657, 1000, 300, 50)))
        assert dc.lin[k] == 2 * (apps[k] * mf.LAYER_MATMUL + mf.LM_HEAD) + mods, k
    assert dc.attn[3][512] == 108 * 4 * 4 * 64
    rng = random.Random(0)
    traces = []
    for i, (p0, n) in enumerate([(0, 3000), (1500, 900), (2047, 5), (2048, 10), (300, 400), (5000, 777),
                                 (0, 1), (100, 50), (2040, 2000)]):
        dep = [rng.choice((1, 1, 2, 3)) for _ in range(n)] if i != 5 else [3] * n
        traces.append({"id": f"r{i}", "prompt_len": p0, "depths": dep})
    r = mf.summarize(d, traces)
    art = sum(mf.token_flops(dc, t["prompt_len"] + k, x) for t in traces for k, x in enumerate(t["depths"]))
    muse = sum(mf.token_flops_muse(t["prompt_len"] + k) for t in traces for k, x in enumerate(t["depths"]))
    assert close(r["artifact_flops"], art, 1e-12) and close(r["muse_flops"], muse, 1e-12)
    assert close(r["ratio"], art / muse, 1e-12)
    per = sorted(sum(mf.token_flops(dc, t["prompt_len"] + k, x) for k, x in enumerate(t["depths"]))
                 / sum(mf.token_flops_muse(t["prompt_len"] + k) for k in range(len(t["depths"]))) for t in traces)
    assert close(r["per_response_ratio"]["min"], per[0], 1e-12) and close(r["per_response_ratio"]["max"], per[-1], 1e-12)
    assert close(r["per_response_ratio"]["median"], per[len(per) // 2], 1e-12)
    hist = {str(k): sum(t["depths"].count(k) for t in traces) for k in (1, 2, 3)}
    assert r["depth_histogram"] == hist


def test_trace_errors():
    raises(mf.summarize, decl(BAND), [{"id": "a", "prompt_len": 0, "depths": [1, 3]}], match="depth 3")
    raises(mf.summarize, decl(BAND), [{"id": "a", "prompt_len": 0, "depths": [0]}], match="depth 0")
    raises(mf.summarize, decl(BAND), [{"id": "a", "prompt_len": -1, "depths": [1]}], match="prompt_len")
    raises(mf.summarize, decl(BAND), ['{"id": "a", "prompt_len": 0, "depths": [1'], match="bad JSON")
    raises(mf.summarize, decl(BAND), [{"id": "a", "prompt_len": 0, "depths": []}], match="no generated tokens")
    assert mf.summarize(decl(BAND), ['{"id": "a", "prompt_len": 0, "depths": [1, 1]}', "\n"])["ratio"] == 1.0


def test_cli():
    tmp = tmpdir()
    try:
        tr = os.path.join(tmp, "t.jsonl")
        with open(tr, "w") as f:
            f.write(json.dumps({"id": "a", "prompt_len": 10, "depths": [1, 2, 2, 1]}) + "\n")
        out = os.path.join(tmp, "s.json")
        cmd = [sys.executable, os.path.join(HERE, "muse_flops.py"), "--decl",
               os.path.join(HERE, "example_decl_band16x2.json"), "--traces", tr, "--out", out]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        s = json.load(open(out))
        assert s["pass"] and s["total_generated_tokens"] == 4 and 1.14 < s["ratio"] < 1.15
        p = subprocess.run(cmd[:-2] + ["--cap", "1.1"], capture_output=True, text=True)
        assert p.returncode == 1 and json.loads(p.stdout)["pass"] is False
        bad = os.path.join(tmp, "bad.json")
        with open(bad, "w") as f:
            json.dump(decl({"1": {"prefix": [0, 50]}}), f)
        p = subprocess.run(cmd[:2] + ["--decl", bad, "--traces", tr], capture_output=True, text=True)
        assert p.returncode == 2 and "depth 1 must be stock" in p.stderr
        p = subprocess.run(cmd[:2] + ["--selftest"], capture_output=True, text=True)
        assert p.returncode == 0 and "selftest ok" in p.stdout
    finally:
        shutil.rmtree(tmp)


# ----------------------------------------------------------------------------- param cap

def write_st(path, tensors, data=True, metadata=True):
    """Write a fake safetensors file: header + zero bytes (or header only if data=False)."""
    hdr, off = ({"__metadata__": {"format": "pt"}} if metadata else {}), 0
    for name, (dt, shape) in tensors.items():
        nb = pc.DTYPE_BYTES[dt] * math.prod(shape)
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        if data:
            f.write(b"\0" * off)


def test_param_cap():
    assert pc.PARAM_CAP == math.floor(1.05 * 27854780928) == 29247519974
    assert pc.TEXT_TOTAL == mf.CFG["param_counts"]["text_total"] and pc.PARAM_CAP == mf.CFG["param_cap"]
    tmp = tmpdir()
    try:
        # counting across shards and dtypes
        ok = os.path.join(tmp, "ok")
        os.mkdir(ok)
        write_st(os.path.join(ok, "model-00001-of-00002.safetensors"), {"a": ("BF16", [4, 8]), "b": ("F32", [8])})
        write_st(os.path.join(ok, "model-00002-of-00002.safetensors"), {"c": ("BF16", [3, 5]), "d": ("I64", [])})
        r = pc.count_params(ok)
        assert r["pass"] and r["total_params"] == 56 and r["num_tensors"] == 4, r
        assert r["per_dtype"] == {"BF16": 47, "F32": 8, "I64": 1} and not r["warnings"]
        assert r["files"] == {"model-00001-of-00002.safetensors": 40, "model-00002-of-00002.safetensors": 16}
        # duplicate names across shards
        dup = os.path.join(tmp, "dup")
        os.mkdir(dup)
        write_st(os.path.join(dup, "a.safetensors"), {"w": ("BF16", [2, 2])})
        write_st(os.path.join(dup, "b.safetensors"), {"w": ("BF16", [2, 2])})
        r = pc.count_params(dup)
        assert not r["pass"] and any("duplicate tensor 'w'" in e for e in r["errors"])
        # 2-D tensor with > 1M rows (real zero bytes, 1 MB)
        rows = os.path.join(tmp, "rows")
        os.mkdir(rows)
        write_st(os.path.join(rows, "m.safetensors"), {"table": ("U8", [1_000_001, 1]), "ok": ("U8", [1_000_000, 1])})
        r = pc.count_params(rows)
        assert not r["pass"] and len(r["errors"]) == 1 and "1,000,001 rows" in r["errors"][0], r["errors"]
        # over the parameter cap (header-only file: shapes declared, data absent -> truncation warning only)
        big = os.path.join(tmp, "big")
        os.mkdir(big)
        write_st(os.path.join(big, "m.safetensors"), {"x": ("BF16", [100_000, 292_475]), "y": ("BF16", [19_974])},
                 data=False)
        r = pc.count_params(big)
        assert r["total_params"] == pc.PARAM_CAP and r["pass"] and any("truncated" in w for w in r["warnings"]), r
        write_st(os.path.join(big, "m.safetensors"), {"x": ("BF16", [100_000, 292_475]), "y": ("BF16", [19_975])},
                 data=False)
        r = pc.count_params(big)
        assert not r["pass"] and r["total_params"] == pc.PARAM_CAP + 1 and "> cap" in r["errors"][0]
        # inconsistent byte span, other weight files, empty dir
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}).encode()
        with open(os.path.join(ok, "bad.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8)
        open(os.path.join(ok, "extra.bin"), "wb").close()
        r = pc.count_params(ok)
        assert not r["pass"] and any("needs 16" in e for e in r["errors"]) and any("extra.bin" in w for w in r["warnings"])
        empty = os.path.join(tmp, "empty")
        os.mkdir(empty)
        assert not pc.count_params(empty)["pass"]
        # CLI exit codes
        cli = [sys.executable, os.path.join(HERE, "param_cap.py")]
        assert subprocess.run(cli + [os.path.join(tmp, "rows")], capture_output=True).returncode == 1
        os.remove(os.path.join(ok, "bad.safetensors"))
        p = subprocess.run(cli + [ok, "--out", os.path.join(tmp, "rep.json")], capture_output=True)
        assert p.returncode == 0 and json.load(open(os.path.join(tmp, "rep.json")))["total_params"] == 56
    finally:
        shutil.rmtree(tmp)


# ----------------------------------------------------------------------------- timing

def bench(n_resp=10000, n_tok=18000, n_distinct=32):
    """Time summarize() incl. JSON parsing on synthetic band-loop traces (mixed depth 1/2)."""
    rng = random.Random(1)
    pool = [json.dumps({"id": f"r{i}", "prompt_len": rng.randint(200, 8000),
                        "depths": [2 if rng.random() < 0.3 else 1 for _ in range(n_tok)]}) for i in range(n_distinct)]
    lines = (pool[i % n_distinct] for i in range(n_resp))
    t0 = time.time()
    r = mf.summarize(os.path.join(HERE, "example_decl_band16x2.json"), lines)
    dt = time.time() - t0
    print(f"bench: {n_resp} responses x {n_tok} tokens = {r['total_generated_tokens']:,} tokens in {dt:.1f}s "
          f"({r['total_generated_tokens'] / dt / 1e6:.1f}M tok/s); ratio {r['ratio']:.4f}")
    return dt


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--bench":
        bench(*map(int, sys.argv[2:4]))
        return
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"all {len(tests)} tests passed")


if __name__ == "__main__":
    main()
