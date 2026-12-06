#!/usr/bin/env python3
"""Build the fixed SFT mixture (90% Magpie instruction data + 10% Nemotron-science CoT slice).

Runs in a sandbox with internet (or fully offline with --magpie_local_dir/--cot_local_files/--tokenizer).

  python build_sft_data.py --output_dir OUT --n_total 500000 --seed 0 [--denylist hashes.txt]

Sources (revisions pinned; per-file sha256 checked against the Hub LFS sha256 and recorded):
  * Magpie-Align/Magpie-Llama-3.3-Pro-500K-Filtered  (data/train-*.parquet, `conversations` = [{from, value}])
  * nvidia/Llama-Nemotron-Post-Training-Dataset      (SFT/science/science.jsonl: input=[{role, content}],
    output=str with <think>...</think>, reasoning, generator, license, system_prompt)
    CoT slice = reasoning=="on", every generator component in OPEN_WEIGHT_GENERATORS, well-formed
    <think>...</think>, rendered conversation (BOS + user + assistant, fixed chat format, no system
    prompt) <= 3000 Delphi tokens. Mirrors laion/llama-nemotron-science-reasoning-on-le3000tok-100k.

Selection: within each source, valid rows are ranked by blake2b(seed, stable_id) and the first K
are taken (K_cot = round(0.1 * n_total), K_magpie = n_total - K_cot). Rows hit by the optional
denylist are skipped (logged) and replaced by the next rows in rank order. Selections for the same
seed are nested across n_total when no denylist is given.

Outputs: OUT/sft_data.jsonl, OUT/manifest.json, OUT/dropped_decontam.jsonl (if denylist).
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import time
from typing import Dict, Iterator, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import decontam as D  # noqa: E402
import sft_common as C  # noqa: E402

MAGPIE_REPO = "Magpie-Align/Magpie-Llama-3.3-Pro-500K-Filtered"
MAGPIE_DEFAULT_REV = "e0eb240932cd6ca941191730ced4430b814f302e"  # resolved 2026-11-04 (lastModified 2025-01-02)
COT_REPO = "nvidia/Llama-Nemotron-Post-Training-Dataset"
COT_DEFAULT_REV = "ab2a40d258a6a4d9d4c277d702aeea445081766c"  # resolved 2026-11-04 (lastModified 2025-05-08)
TOKENIZER_REPO = "marin-community/delphi-3e18-447Mparams-1.2Btokens"
TOKENIZER_REV = "1de094b8f61acc828c31c75a2b0edcacb5a40898"

# Every model named in the Nemotron dataset card's generator table; all are open-weight.
# The science split (Hub statistics on 620,660 of 708,920 rows) only uses:
#   "DeepSeek-R1, Qwen-2.5-72B-Instruct" (464,658), "DeepSeek-R1" (84,254),
#   "DeepSeek-R1, Qwen-2.5-32B-Instruct" (71,748).
# Any generator component not in this set (e.g. a closed model) excludes the row.
OPEN_WEIGHT_GENERATORS = {
    "DeepSeek-R1",
    "Qwen-2.5-72B-Instruct",
    "Qwen-2.5-32B-Instruct",
    "Qwen-2.5-Math-7B-Instruct",
    "Qwen-2.5-Coder-32B-Instruct",
    "Llama-3.3-70B-Instruct",
    "Llama-3.1-Nemotron-70B-Instruct",
    "Llama-3.3-Nemotron-70B-Feedback",
    "Llama-3.3-Nemotron-70B-Edit",
    "Llama-3.3-Nemotron-70B-Select",
    "Mixtral-8x22B-Instruct-v0.1",
}
MAGPIE_OPEN_MODELS = {"meta-llama/Llama-3.3-70B-Instruct"}
MAGPIE_ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}

BATCH = 2048


# ============================================================================ sources

class Source:
    name: str
    repo: str
    revision: str
    files: List[str]  # repo-relative names
    local_paths: Dict[str, str]
    max_tokens: int

    def stable_id(self, fname: str, row: int) -> str:
        return f"{self.repo}@{self.revision}/{fname}#{row}"

    def iter_raw(self, wanted: Optional[Dict[str, set]] = None) -> Iterator[Tuple[str, int, dict]]:
        raise NotImplementedError

    def to_messages(self, raw: dict) -> Tuple[Optional[List[dict]], Optional[str], dict]:
        raise NotImplementedError


class MagpieSource(Source):
    name = "magpie"

    def __init__(self, repo, revision, files, local_paths, max_tokens):
        self.repo, self.revision, self.files, self.local_paths, self.max_tokens = repo, revision, files, local_paths, max_tokens

    def iter_raw(self, wanted=None):
        import pyarrow.parquet as pq

        for fname in self.files:
            want = None if wanted is None else wanted.get(fname, set())
            if want is not None and not want:
                continue
            pf = pq.ParquetFile(self.local_paths[fname])
            cols = [c for c in ("conversations", "model", "uuid", "task_category") if c in pf.schema_arrow.names]
            row = 0
            for batch in pf.iter_batches(batch_size=8192, columns=cols):
                for rec in batch.to_pylist():
                    if want is None or row in want:
                        yield fname, row, rec
                    row += 1

    def to_messages(self, raw):
        meta = {"model": raw.get("model"), "uuid": raw.get("uuid"), "task_category": raw.get("task_category")}
        if raw.get("model") is not None and raw.get("model") not in MAGPIE_OPEN_MODELS:
            return None, f"generator_not_allowed:{raw.get('model')}", meta
        conv = raw.get("conversations")
        if not isinstance(conv, list) or not conv:
            return None, "empty", meta
        msgs = []
        for t in conv:
            if not isinstance(t, dict):
                return None, "bad_message", meta
            role = MAGPIE_ROLE_MAP.get(t.get("from"))
            if role is None or not isinstance(t.get("value"), str):
                return None, "bad_message", meta
            msgs.append({"role": role, "content": t["value"]})
        return msgs, None, meta


class NemotronCoTSource(Source):
    name = "cot"

    def __init__(self, repo, revision, files, local_paths, max_tokens, allowed_licenses, keep_system_prompt):
        self.repo, self.revision, self.files, self.local_paths, self.max_tokens = repo, revision, files, local_paths, max_tokens
        self.allowed_licenses = allowed_licenses
        self.keep_system_prompt = keep_system_prompt

    def iter_raw(self, wanted=None):
        for fname in self.files:
            want = None if wanted is None else wanted.get(fname, set())
            if want is not None and not want:
                continue
            with open(self.local_paths[fname], "rb") as f:
                for row, line in enumerate(f):
                    if want is not None and row not in want:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        rec = {"__invalid_json__": True}
                    yield fname, row, rec

    def to_messages(self, raw):
        meta = {"generator": raw.get("generator"), "license": raw.get("license"), "category": raw.get("category")}
        if raw.get("__invalid_json__"):
            return None, "invalid_json", meta
        if raw.get("reasoning") != "on":
            return None, "reasoning_not_on", meta
        gens = [g.strip() for g in str(raw.get("generator") or "").split(",") if g.strip()]
        if not gens or any(g not in OPEN_WEIGHT_GENERATORS for g in gens):
            return None, f"generator_not_allowed:{raw.get('generator')}", meta
        if self.allowed_licenses and raw.get("license") not in self.allowed_licenses:
            return None, f"license_not_allowed:{raw.get('license')}", meta
        inp = raw.get("input")
        out = raw.get("output")
        if not isinstance(inp, list) or not inp or not isinstance(out, str):
            return None, "bad_message", meta
        o = out.strip()
        if not o.startswith("<think>") or o.count("<think>") != 1 or o.count("</think>") != 1 or not o.split("</think>", 1)[1].strip():
            return None, "malformed_think", meta
        msgs = []
        if self.keep_system_prompt and isinstance(raw.get("system_prompt"), str) and raw["system_prompt"].strip():
            msgs.append({"role": "system", "content": raw["system_prompt"]})
        for t in inp:
            if not isinstance(t, dict) or t.get("role") not in C.ROLES or not isinstance(t.get("content"), str):
                return None, "bad_message", meta
            msgs.append({"role": t["role"], "content": t["content"]})
        msgs.append({"role": "assistant", "content": out})
        return msgs, None, meta


# ============================================================================ hub helpers

def resolve_hub_files(repo: str, revision: str, pattern_prefix: str, suffix: str, cache_dir: Optional[str]):
    """Resolve revision -> commit sha, list files, download them, verify sha256 vs Hub LFS sha256."""
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    sha = info.sha
    files, hub_sha, local = [], {}, {}
    for s in info.siblings:
        if s.rfilename.startswith(pattern_prefix) and s.rfilename.endswith(suffix):
            files.append(s.rfilename)
            hub_sha[s.rfilename] = s.lfs.sha256 if getattr(s, "lfs", None) else None
    files.sort()
    if not files:
        raise RuntimeError(f"no files {pattern_prefix}*{suffix} in {repo}@{sha}")
    for fn in files:
        local[fn] = hf_hub_download(repo, fn, repo_type="dataset", revision=sha, cache_dir=cache_dir)
    return sha, files, local, hub_sha


def resolve_tokenizer(args) -> str:
    if args.tokenizer:
        return C.resolve_tokenizer_json(args.tokenizer)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REV, cache_dir=args.hf_cache_dir)


# ============================================================================ decontam workers

_DECON = {}


def _decon_init(deny_path, plugin_path, params):
    _DECON["deny"] = D.load_denylist(deny_path)
    _DECON["norm"], _DECON["hash"] = D.load_plugin(plugin_path)
    _DECON["params"] = params


def _decon_check(messages):
    p = _DECON["params"]
    return D.check_messages(messages, _DECON["deny"], _DECON["norm"], _DECON["hash"], **p)


# ============================================================================ main passes

def scan_source(src: Source, renderer: C.ChatRenderer, seed: int, log) -> Tuple[list, dict]:
    """Pass 1: validate + tokenize every row. Returns ([(key, fname, row, n_tok, n_loss)], stats)."""
    reasons = collections.Counter()
    gen_pool = collections.Counter()
    gen_valid = collections.Counter()
    valid = []
    pending: List[Tuple[str, int, list, dict]] = []
    n_rows = 0
    t0 = time.time()

    def flush():
        if not pending:
            return
        counts = renderer.count_batch([p[2] for p in pending])
        for (fname, row, msgs, meta), (n_tok, n_loss) in zip(pending, counts):
            if n_tok > src.max_tokens:
                reasons[f"too_long_gt_{src.max_tokens}"] += 1
                continue
            if n_loss <= 0:
                reasons["no_loss_tokens"] += 1
                continue
            gen_valid[meta.get("generator") or meta.get("model")] += 1
            valid.append((C.stable_key("sft-select", seed, src.stable_id(fname, row)), fname, row, n_tok, n_loss))
        pending.clear()

    for fname, row, raw in src.iter_raw():
        n_rows += 1
        msgs, reason, meta = src.to_messages(raw)
        gen_pool[meta.get("generator") or meta.get("model")] += 1
        if reason is None:
            reason = renderer.validate(msgs)
        if reason is not None:
            reasons[reason] += 1
            continue
        pending.append((fname, row, msgs, meta))
        if len(pending) >= BATCH:
            flush()
        if n_rows % 100000 == 0:
            log(f"[{src.name}] scanned {n_rows} rows, valid {len(valid)} ({time.time() - t0:.0f}s)")
    flush()
    valid.sort()
    toks = sorted(v[3] for v in valid)

    def pct(q):
        return toks[min(len(toks) - 1, int(q * len(toks)))] if toks else None

    stats = {
        "rows_scanned": n_rows,
        "rows_valid": len(valid),
        "drop_reasons": dict(sorted(reasons.items())),
        "generator_counts_scanned": dict(gen_pool.most_common()),
        "generator_counts_valid": dict(gen_valid.most_common()),
        "valid_tokens_total": int(sum(toks)),
        "valid_tokens_pct": {"p10": pct(0.1), "p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "max": toks[-1] if toks else None},
        "scan_seconds": round(time.time() - t0, 1),
    }
    return valid, stats


def select_and_write(src: Source, valid: list, k: int, renderer, args, work_dir: str, pool, log):
    """Pass 2: take rows in key order (skipping decontaminated ones) until k; write candidates file."""
    if k > len(valid):
        raise RuntimeError(f"[{src.name}] need {k} rows but only {len(valid)} valid rows")
    accepted: List[tuple] = []
    dropped = []
    cand_path = os.path.join(work_dir, f"cand_{src.name}.jsonl")
    cursor = 0
    with open(cand_path, "w", encoding="utf-8") as cand_f:
        while len(accepted) < k:
            need = k - len(accepted)
            take = need if pool is None else min(len(valid) - cursor, int(need * 1.05) + 256)
            if take <= 0:
                raise RuntimeError(f"[{src.name}] pool exhausted after decontamination: {len(accepted)}/{k}")
            chunk = valid[cursor : cursor + take]
            cursor += take
            by_row = {(v[1], v[2]): v for v in chunk}
            wanted: Dict[str, set] = collections.defaultdict(set)
            for v in chunk:
                wanted[v[1]].add(v[2])
            buf = []

            def handle(items):
                results = pool.map(_decon_check, [it[1] for it in items], chunksize=16) if pool is not None else [None] * len(items)
                for (key_t, msgs, meta), res in zip(items, results):
                    v = by_row[key_t]
                    if res is None and src.stable_id(v[1], v[2]) in args.exclude_set:
                        res = {"rule": "exclude_list"}
                    if res is not None:
                        dropped.append({"id": src.stable_id(v[1], v[2]), "detail": res})
                        continue
                    meta = {mk: mv for mk, mv in meta.items() if mv is not None}
                    cand_f.write(json.dumps({"_key": v[0], "_f": v[1], "_r": v[2], "messages": msgs, "meta": meta}, ensure_ascii=False) + "\n")

            for fname, row, raw in src.iter_raw(wanted):
                msgs, reason, meta = src.to_messages(raw)
                assert reason is None, (fname, row, reason)
                buf.append(((fname, row), C.normalize_messages(msgs), meta))
                if len(buf) >= 4096:
                    handle(buf)
                    buf = []
            if buf:
                handle(buf)
            dropped_keys = {d["id"] for d in dropped}
            accepted = [v for v in valid[:cursor] if src.stable_id(v[1], v[2]) not in dropped_keys][:k]
            log(f"[{src.name}] candidates {cursor}, decontam-dropped {len(dropped)}, accepted {len(accepted)}/{k}")
    return accepted, dropped, cand_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--n_total", type=int, required=True, help="total rows (Magpie + CoT)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cot_fraction", type=float, default=0.10)
    ap.add_argument("--denylist", default=None, help="64-bit n-gram hashes (txt: one per line; or .npy uint64)")
    ap.add_argument("--exclude_ids", default=None,
                    help="jsonl with an 'id' per line (e.g. a previous dropped_decontam.jsonl): rows skipped like denylist hits, "
                         "so a decontaminated build can be reproduced from public row IDs without the denylist")
    ap.add_argument("--decon_plugin", default=None, help="python file defining normalize(text) and/or hash_ngram(tokens)")
    ap.add_argument("--decon_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max_seq_len", type=int, default=4096, help="instruction rows longer than this are dropped")
    ap.add_argument("--cot_max_tokens", type=int, default=3000)
    ap.add_argument("--cot_split", default="science", help="Nemotron SFT split (science; math is the fallback)")
    ap.add_argument("--cot_licenses", default="cc-by-4.0,cc-by-sa", help="comma list of allowed per-row licenses ('' = any)")
    ap.add_argument("--cot_keep_system_prompt", action="store_true", help="keep Nemotron's 'detailed thinking on' system turn")
    ap.add_argument("--magpie_revision", default=MAGPIE_DEFAULT_REV)
    ap.add_argument("--cot_revision", default=COT_DEFAULT_REV)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json or dir (default: pinned Delphi tokenizer from the Hub)")
    ap.add_argument("--hf_cache_dir", default=None)
    ap.add_argument("--magpie_local_dir", default=None, help="offline: dir with data/train-*.parquet")
    ap.add_argument("--cot_local_files", default=None, help="offline: comma list of Nemotron-format jsonl files")
    args = ap.parse_args(argv)

    args.exclude_set = set()
    if args.exclude_ids:
        args.exclude_set = {json.loads(line)["id"] for line in open(args.exclude_ids, encoding="utf-8") if line.strip()}
    os.makedirs(args.output_dir, exist_ok=True)
    work_dir = os.path.join(args.output_dir, "_work")
    os.makedirs(work_dir, exist_ok=True)
    log_f = open(os.path.join(args.output_dir, "build_log.txt"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{_dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    t_start = time.time()
    # Decontamination workers are forked before any tokenizer threads exist.
    pool = None
    deny_sha = None
    if args.denylist:
        deny_sha = C.sha256_file(args.denylist)
        pool = mp.get_context("fork").Pool(args.decon_workers, initializer=_decon_init, initargs=(args.denylist, args.decon_plugin, {}))
        log(f"denylist {args.denylist} sha256={deny_sha} workers={args.decon_workers}")
    tok_path = resolve_tokenizer(args)
    tok_sha = C.sha256_file(tok_path)
    if not args.tokenizer and tok_sha != C.DELPHI_TOKENIZER_JSON_SHA256:
        raise RuntimeError(f"Delphi tokenizer sha256 mismatch: {tok_sha}")
    tok = C.load_tokenizer(tok_path)
    renderer = C.ChatRenderer(tok)
    log(f"tokenizer {tok_path} sha256={tok_sha} special ids {C.special_token_ids_report(tok)}")

    # ---- resolve sources
    file_records = []
    if args.magpie_local_dir:
        import glob

        paths = sorted(glob.glob(os.path.join(args.magpie_local_dir, "data", "train-*.parquet")))
        m_files = [os.path.relpath(p, args.magpie_local_dir) for p in paths]
        m_local = dict(zip(m_files, paths))
        m_rev, m_hub = "local", {f: None for f in m_files}
    else:
        m_rev, m_files, m_local, m_hub = resolve_hub_files(MAGPIE_REPO, args.magpie_revision, "data/train-", ".parquet", args.hf_cache_dir)
    if args.cot_local_files:
        paths = [p for p in args.cot_local_files.split(",") if p]
        c_files = [os.path.basename(p) for p in paths]
        c_local = dict(zip(c_files, paths))
        c_rev, c_hub = "local", {f: None for f in c_files}
    else:
        c_rev, c_files, c_local, c_hub = resolve_hub_files(COT_REPO, args.cot_revision, f"SFT/{args.cot_split}/", ".jsonl", args.hf_cache_dir)
    for repo, rev, files, local, hub in ((MAGPIE_REPO, m_rev, m_files, m_local, m_hub), (COT_REPO, c_rev, c_files, c_local, c_hub)):
        for fn in files:
            sha = C.sha256_file(local[fn])
            if hub.get(fn) and hub[fn] != sha:
                raise RuntimeError(f"sha256 mismatch for {repo}/{fn}: local {sha} hub {hub[fn]}")
            file_records.append({"repo": repo, "revision": rev, "file": fn, "sha256": sha, "bytes": os.path.getsize(local[fn]), "hub_lfs_sha256": hub.get(fn)})
            log(f"file {repo}@{rev}/{fn} sha256={sha}")

    licenses = {x.strip() for x in args.cot_licenses.split(",") if x.strip()}
    magpie = MagpieSource(MAGPIE_REPO, m_rev, m_files, m_local, args.max_seq_len)
    cot = NemotronCoTSource(COT_REPO, c_rev, c_files, c_local, min(args.cot_max_tokens, args.max_seq_len), licenses, args.cot_keep_system_prompt)

    k_cot = int(round(args.n_total * args.cot_fraction))
    k_mag = args.n_total - k_cot

    source_stats = {}
    accepted_all = {}
    dropped_all = []
    cand_paths = {}
    for src, k in ((magpie, k_mag), (cot, k_cot)):
        valid, st = scan_source(src, renderer, args.seed, log)
        log(f"[{src.name}] scan: {json.dumps(st)[:2000]}")
        acc, dropped, cand_path = select_and_write(src, valid, k, renderer, args, work_dir, pool, log)
        st["selected"] = len(acc)
        st["decontam_dropped"] = len(dropped)
        st["selected_tokens"] = int(sum(v[3] for v in acc))
        st["selected_loss_tokens"] = int(sum(v[4] for v in acc))
        source_stats[src.name] = st
        accepted_all[src.name] = acc
        dropped_all.extend(dropped)
        cand_paths[src.name] = cand_path
        del valid
    if pool is not None:
        pool.close()
        pool.join()

    # ---- final write (per source, in file/row order)
    out_path = os.path.join(args.output_dir, "sft_data.jsonl")
    sel_gen = collections.Counter()
    sel_lic = collections.Counter()
    n_written = 0
    with open(out_path + ".tmp", "w", encoding="utf-8") as out:
        for src in (magpie, cot):
            acc = {(v[1], v[2]): v for v in accepted_all[src.name]}
            seen = set()
            rows = []
            for rec in C.read_jsonl(cand_paths[src.name]):
                kk = (rec["_f"], rec["_r"])
                if kk in acc and kk not in seen:
                    seen.add(kk)
                    rows.append(rec)
            if len(rows) != len(acc):
                raise RuntimeError(f"[{src.name}] wrote {len(rows)} != accepted {len(acc)}")
            rows.sort(key=lambda r: (src.files.index(r["_f"]), r["_r"]))
            for rec in rows:
                kk = (rec["_f"], rec["_r"])
                v = acc[kk]
                meta = rec["meta"]
                sel_gen[f"{src.name}:{meta.get('generator') or meta.get('model')}"] += 1
                if "license" in meta:
                    sel_lic[meta["license"]] += 1
                out.write(
                    json.dumps(
                        {"id": src.stable_id(*kk), "source": src.name, "messages": rec["messages"], "n_tokens": v[3], "n_loss_tokens": v[4], "meta": meta},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_written += 1
    os.replace(out_path + ".tmp", out_path)
    if dropped_all:
        with open(os.path.join(args.output_dir, "dropped_decontam.jsonl"), "w", encoding="utf-8") as f:
            for d in dropped_all:
                f.write(json.dumps(d) + "\n")

    tot_tok = sum(s["selected_tokens"] for s in source_stats.values())
    tot_loss = sum(s["selected_loss_tokens"] for s in source_stats.values())
    code_files = [os.path.join(_HERE, f) for f in ("build_sft_data.py", "sft_common.py", "decontam.py")]
    try:
        import tokenizers as _tk

        tk_ver = _tk.__version__
    except Exception:
        tk_ver = None
    manifest = {
        "kind": "grader_fixed_sft_data",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "params": {
            "n_total": args.n_total,
            "seed": args.seed,
            "cot_fraction": args.cot_fraction,
            "k_magpie": k_mag,
            "k_cot": k_cot,
            "max_seq_len": args.max_seq_len,
            "cot_max_tokens": args.cot_max_tokens,
            "cot_split": args.cot_split,
            "cot_licenses": sorted(licenses),
            "cot_keep_system_prompt": args.cot_keep_system_prompt,
            "open_weight_generators": sorted(OPEN_WEIGHT_GENERATORS),
            "selection": "per source: rank valid rows by blake2b-64('sft-select|seed|id'), take first k skipping decontaminated rows",
        },
        "chat_format": C.CHAT_FORMAT_VERSION,
        "sources": {
            "magpie": {"repo": MAGPIE_REPO, "revision": m_rev, "license": "llama3.3"},
            "cot": {"repo": COT_REPO, "revision": c_rev, "license": "cc-by-4.0 (per-row license field recorded)"},
        },
        "files": file_records,
        "tokenizer": {"path": tok_path, "sha256": tok_sha, "special_token_ids": C.special_token_ids_report(tok), "repo": None if args.tokenizer else f"{TOKENIZER_REPO}@{TOKENIZER_REV}"},
        "decontamination": {
            "denylist": args.denylist,
            "denylist_sha256": deny_sha,
            "exclude_ids": args.exclude_ids,
            "exclude_ids_sha256": C.sha256_file(args.exclude_ids) if args.exclude_ids else None,
            "plugin": args.decon_plugin,
            "plugin_sha256": C.sha256_file(args.decon_plugin) if args.decon_plugin else None,
            "rule": "drop row if any message paragraph has >=50% of 13-gram positions denylisted or >=2 distinct denylisted 8-grams",
            "dropped": len(dropped_all),
        },
        "source_stats": source_stats,
        "output": {
            "path": "sft_data.jsonl",
            "rows": n_written,
            "sha256": C.sha256_file(out_path),
            "tokens_total": tot_tok,
            "loss_tokens_total": tot_loss,
            "row_share": {k: source_stats[k]["selected"] / max(1, n_written) for k in source_stats},
            "token_share": {k: source_stats[k]["selected_tokens"] / max(1, tot_tok) for k in source_stats},
            "loss_token_share": {k: source_stats[k]["selected_loss_tokens"] / max(1, tot_loss) for k in source_stats},
            "selected_generators": dict(sel_gen.most_common()),
            "selected_cot_licenses": dict(sel_lic.most_common()),
        },
        "code_sha256": {os.path.basename(p): C.sha256_file(p) for p in code_files},
        "env": {"python": platform.python_version(), "tokenizers": tk_ver},
        "build_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
    shutil.rmtree(work_dir, ignore_errors=True)
    log(f"done: {n_written} rows, tokens {tot_tok} (loss {tot_loss}); shares {manifest['output']['token_share']}")
    return manifest


if __name__ == "__main__":
    main()
