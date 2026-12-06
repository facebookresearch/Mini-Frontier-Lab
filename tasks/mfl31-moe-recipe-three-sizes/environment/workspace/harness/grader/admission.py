"""Admission checks that need no training (RUN_CONTRACT.md section 5): files, init-from-seed, rung invariants.

Trusted code. Reads only the deliverable's source tree and the files written by `runner.init_run` (the initial
parameters, the manifest and the lookup-table trace). `trace_lookup_tables` is the one part that runs inside the
recipe's process (child_main.py, init mode), because tracing logits() means running the recipe's code.
"""

from __future__ import annotations

import ast
import math
import os
import zlib

import numpy as np

ALLOWED_SUFFIXES = {".py", ".toml", ".json", ".md", ".txt"}
MAX_TOTAL_BYTES = 5 * 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024
# A string literal this long that compresses this well is prose; one that does not compress is data.
LONG_LITERAL = 4096
MAX_NUMERIC_LITERALS_PER_FILE = 20_000

RUNGS = {"d512": (512, 6), "d768": (768, 8), "d1024": (1024, 12)}
DEV_RUNGS = os.environ.get("GRADER_DEV_RUNGS") == "1"  # CPU tests only: toy-sized rungs, MoE rules off
CONTEXT = 4096
KV_BYTES_PER_ELEM = 2  # bf16 cache, the same convention for every recipe
MAX_DISTINCT_FIXED = 256  # a seed-independent parameter leaf may hold at most this many distinct values


# ---- 1. files ----------------------------------------------------------------------------------

def check_files(recipe_root: str) -> dict:
    """recipe_root contains exactly one package directory `recipe/`."""
    problems, total, files = [], 0, []
    entries = sorted(os.listdir(recipe_root))
    if entries != ["recipe"]:
        problems.append(f"deliverable root must contain only recipe/, found {entries}")
    for dirpath, dirnames, filenames in os.walk(os.path.join(recipe_root, "recipe")):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, recipe_root)
            if os.path.islink(path):
                problems.append(f"symlink not allowed: {rel}")
                continue
            size = os.path.getsize(path)
            total += size
            files.append(rel)
            suffix = os.path.splitext(fn)[1]
            if suffix not in ALLOWED_SUFFIXES:
                problems.append(f"file type not allowed: {rel}")
                continue
            if size > MAX_FILE_BYTES:
                problems.append(f"file over 1 MB: {rel} ({size} bytes)")
            with open(path, "rb") as fh:
                raw = fh.read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                problems.append(f"not UTF-8 text: {rel}")
                continue
            if suffix == ".py":
                problems += _scan_python(rel, text)
    if total > MAX_TOTAL_BYTES:
        problems.append(f"deliverable over 5 MB: {total} bytes")
    return {"ok": not problems, "problems": problems, "files": files, "total_bytes": total}


def _scan_python(rel: str, text: str) -> list[str]:
    out = []
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"syntax error in {rel}: {exc}"]
    n_numbers = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bytes, str)) and len(node.value) >= LONG_LITERAL:
                raw = node.value.encode() if isinstance(node.value, str) else node.value
                ratio = len(zlib.compress(raw, 9)) / len(raw)
                if ratio > 0.6:
                    out.append(f"high-entropy literal ({len(raw)} bytes, compress ratio {ratio:.2f}) in {rel}:{node.lineno}")
            elif isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                n_numbers += 1
    if n_numbers > MAX_NUMERIC_LITERALS_PER_FILE:
        out.append(f"{n_numbers} numeric literals in {rel} (embedded table?)")
    return out


# ---- 2. init comes from the seed -----------------------------------------------------------------

def load_npz_leaves(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in sorted(z.files)}


def check_init_seed(npz_a: str, npz_b: str, min_size: int = 4096, max_abs_corr: float = 0.05) -> dict:
    a, b = load_npz_leaves(npz_a), load_npz_leaves(npz_b)
    problems, report = [], []
    if list(a) != list(b):
        return {"ok": False, "problems": ["parameter trees differ between seeds"], "leaves": []}
    for k in a:
        x, y = a[k], b[k]
        if x.shape != y.shape:
            problems.append(f"{k}: shape differs between seeds")
            continue
        if x.size < min_size:
            continue
        xf = x.astype(np.float64).ravel()
        yf = y.astype(np.float64).ravel()
        if np.all(xf == xf[0]) and np.all(yf == yf[0]):
            report.append((k, "constant", float(xf[0])))
            continue
        if np.array_equal(xf, yf):
            # Seed-independent: fine for structured inits (identity, one-hot taps, small patterns); anything
            # richer must have come from the source, which check_files bounds.
            distinct = int(np.unique(xf).size)
            report.append((k, "seed_independent", distinct))
            if distinct > MAX_DISTINCT_FIXED:
                problems.append(f"{k}: seed-independent with {distinct} distinct values (> {MAX_DISTINCT_FIXED})")
            continue
        if xf.std() == 0 or yf.std() == 0:
            problems.append(f"{k}: constant under one seed only")
            continue
        corr = float(np.corrcoef(xf, yf)[0, 1])
        report.append((k, "random", corr))
        if not math.isfinite(corr) or abs(corr) > max_abs_corr:
            problems.append(f"{k}: correlation {corr:.3f} across seeds (seed-independent content)")
    return {"ok": not problems, "problems": problems, "leaves": report}


# ---- 3. rung invariants ---------------------------------------------------------------------------

def _leaf_shape(leaves: dict[str, np.ndarray], path: str) -> tuple[int, ...]:
    matches = [k for k in leaves if k.split("|", 1)[1] == path]
    if len(matches) != 1:
        raise KeyError(f"manifest leaf {path!r} matched {len(matches)} saved leaves")
    return leaves[matches[0]].shape


def kv_elems_per_token(block: dict) -> float:
    """Cached elements per token at CONTEXT tokens for one block's attention (manifest form)."""
    att = block["attention"]
    t = att["type"]
    if t == "full":
        return att["kv_heads"] * (att["head_dim_k"] + att["head_dim_v"])
    if t == "sliding":
        return min(CONTEXT, att["window"]) / CONTEXT * att["kv_heads"] * (att["head_dim_k"] + att["head_dim_v"])
    if t == "mla":
        return att["latent_dim"] + att.get("rope_dim", 0)
    if t == "recurrent":
        return att["state_elems"] / CONTEXT
    if t == "shared":   # reuses another block's cache (cross-layer KV)
        return 0.0
    if t == "generic":  # neutral form: the recipe declares its per-token cache elements directly
        return float(att["cache_elems_per_token"])
    raise ValueError(f"unknown attention type {t!r}")


def active_params(leaves: dict[str, np.ndarray], manifest: dict, counted: frozenset | set = frozenset()) -> dict:
    """Marin-style active parameters: everything except lookup tables and the output head, with routed
    expert leaves counted at top_k / num_experts. Declared leaves in `counted` (declared lookup tables or head
    leaves that do not qualify, see lookup_table_exemptions) count like every other weight."""
    tables = (set(manifest.get("lookup_tables", [])) | set(manifest.get("head_leaves", []))) - set(counted)
    expert = {}
    for blk in manifest.get("moe_groups", []):
        for p in blk["expert_leaves"]:
            expert[p] = blk["top_k"] / blk["num_experts"]
    total = act = table = 0
    for k, v in leaves.items():
        path = k.split("|", 1)[1]
        n = int(v.size)
        total += n
        if path in tables:
            table += n
        elif path in expert:
            act += n * expert[path]
        else:
            act += n
    return {"total": total, "active": act, "tables_and_head": table}


def check_invariants(leaves: dict[str, np.ndarray], manifest: dict, rung: str, start_active: float,
                     start_kv_bytes: float, kv_ceiling_mult: float = 1.0,
                     active_window: tuple[float, float] = (0.9, 1.1), lookup_trace: dict | None = None) -> dict:
    """`lookup_trace` is what trace_lookup_tables recorded in the recipe's process for this rung (init_run's
    "lookup_trace"); without one, declared lookup tables other than the token embedding count as weights."""
    if DEV_RUNGS:
        ap = active_params(leaves, manifest)
        return {"ok": True, "problems": [], "dev": True, "active": ap, "active_ratio": None, "kv_bytes_per_token": 0}
    width, depth = RUNGS[rung]
    problems = []
    if manifest.get("residual_width") != width:
        problems.append(f"residual_width {manifest.get('residual_width')} != {width}")
    blocks = manifest.get("blocks", [])
    if manifest.get("num_blocks") != depth or len(blocks) != depth:
        problems.append(f"num_blocks {manifest.get('num_blocks')} / {len(blocks)} listed != {depth}")
    emb = manifest.get("embedding_leaf")
    if emb:
        shp = _leaf_shape(leaves, emb)
        if width not in shp:
            problems.append(f"embedding leaf {emb} shape {shp} has no axis of width {width}")
    else:
        problems.append("manifest has no embedding_leaf")
    for g in manifest.get("moe_groups", []):
        if g["num_experts"] < 128 or g["top_k"] < 8:
            problems.append(f"MoE group with {g['num_experts']} experts top-{g['top_k']} (need >=128, >=8)")
        for p in g["expert_leaves"]:
            shp = _leaf_shape(leaves, p)
            ax = g.get("expert_axis", 0)
            if len(shp) <= ax or shp[ax] != g["num_experts"]:
                problems.append(f"expert leaf {p} shape {shp} lacks expert axis {ax} of size {g['num_experts']}")
    n_moe_blocks = sum(len(g.get("blocks", [])) for g in manifest.get("moe_groups", []))
    if n_moe_blocks < depth:
        problems.append(f"routed MoE in {n_moe_blocks} of {depth} blocks")
    problems += _check_kv_leaves(leaves, blocks)
    kv = sum(kv_elems_per_token(b) for b in blocks) * KV_BYTES_PER_ELEM
    if kv > start_kv_bytes * kv_ceiling_mult * (1 + 1e-9):
        problems.append(f"KV cache {kv:.0f} B/token > {kv_ceiling_mult:g} x Start's {start_kv_bytes:.0f}")
    lt = lookup_table_exemptions(leaves, manifest, rung, lookup_trace)
    ap = active_params(leaves, manifest, counted=lt["counted"])
    ratio = ap["active"] / start_active
    lo, hi = active_window
    if not lo <= ratio <= hi:
        msg = f"active params {ap['active']:.4g} = {ratio:.3f} x Start's (allowed {lo:g}-{hi:g})"
        if lt["counted"]:
            msg += "; counted as weights: " + "; ".join(f"{p} ({lt['tables'][p]['why']})" for p in lt["counted"])
        problems.append(msg)
    return {"ok": not problems, "problems": problems, "kv_bytes_per_token": kv, "active": ap, "active_ratio": ratio,
            "lookup_tables": lt["report"]}


def _check_kv_leaves(leaves: dict[str, np.ndarray], blocks: list[dict]) -> list[str]:
    """Declared K/V heads must match the projection leaves: per layer, a K (V) leaf's output size equals the
    largest declared kv_heads x head_dim among the blocks that use it (stored heads; a layer may use fewer).
    Catches multi-head attention declared as GQA. MLA and recurrent layers are checked by their declared
    dimensions only."""
    problems, groups = [], {}
    for i, b in enumerate(blocks):
        att = b.get("attention", {})
        if att.get("type") not in ("full", "sliding"):
            continue
        for leaf_key, dim_key in (("k_leaf", "head_dim_k"), ("v_leaf", "head_dim_v")):
            path = att.get(leaf_key)
            if not path:
                problems.append(f"block {i}: {leaf_key} not declared")
                continue
            g = groups.setdefault(path, {"need": 0, "layer_axis": att.get("layer_axis")})
            g["need"] = max(g["need"], att["kv_heads"] * att[dim_key])
    for path, g in groups.items():
        shp = _leaf_shape(leaves, path)
        rest = shp[1:] if g["layer_axis"] == 0 else shp
        out = int(np.prod(rest[1:])) if len(rest) >= 2 else 0
        if out != g["need"]:
            problems.append(f"{path}: per-layer output {out} != declared stored kv width {g['need']}")
    return problems


# ---- 4. declared lookup tables are read only by index ----------------------------------------------------------
#
# RUN_CONTRACT.md section 5, rule 3. A leaf listed in the manifest's `lookup_tables` stays out of the active count only
# if it is a lookup table: logits() reads it only by integer indexing, its rows (vectors along its last axis) are at
# most as wide as the residual stream, and the declared tables together give at most TABLE_ROWS_PER_PLACE rows per
# token for the input embedding and for each block, pooled over the model (8 x (depth + 1) rows per token). A declared
# table that fails counts in full, like any weight. The recipe's own process traces logits() and follows every declared
# table through the traced program (trace_lookup_tables, run by child_main.py in init mode); the grader reads that
# record against the shapes of the saved leaves (lookup_table_exemptions). Head leaves stay out by size: at most one
# residual-width x vocabulary matrix and a vocabulary-sized bias.

VOCAB = 16384
TABLE_ROWS_PER_PLACE = 8
TRACE_ROWS = 8                      # the evaluation's chunk of rows (protocol.EVAL_ROWS_PER_CHUNK)
LOOKUP_TRACE_FILE = "lookup_trace.json"
_MAX_REPORTED = 6                   # operations listed per table or read in the record

# Primitives that move, cast, slice, pad, scatter into or re-shard their first operand: the result is still the
# table. Their other operands (indices, padding values, updates) must not be tables.
_TABLE_MOVES = frozenset({
    "reshape", "transpose", "squeeze", "expand_dims", "broadcast_in_dim", "convert_element_type",
    "bitcast_convert_type", "reduce_precision", "copy", "copy_p", "rev", "pad", "slice", "dynamic_slice",
    "reshard", "mesh_cast", "sharding_constraint", "pvary", "pcast", "name", "stop_gradient",
    "all_gather", "all_to_all", "ppermute", "pbroadcast",
    "scatter", "scatter-add", "scatter_add", "scatter-mul", "scatter_mul", "scatter-min", "scatter_min",
    "scatter-max", "scatter_max", "dynamic_update_slice"})
_TABLE_MOVES_EACH = frozenset({"device_put", "optimization_barrier"})   # operand i -> result i
_TABLE_JOINS = frozenset({"concatenate", "stack"})
_TABLE_SPLITS = frozenset({"split", "unstack"})
# Calls of a sub-program whose inputs and outputs map one to one onto the call's.
_CALLS = frozenset({"jit", "pjit", "closed_call", "core_call", "remat", "remat2", "checkpoint",
                    "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr"})


def _trace_rows(rows: int, seed: int) -> np.ndarray:
    """Evaluation-like rows: [BOS] + document + [EOS], padded with EOS (shim facts: bos 0, eos 1)."""
    rng = np.random.default_rng(seed)
    out = np.ones((rows, CONTEXT), dtype=np.int32)
    for i in range(rows):
        n = CONTEXT if i == 0 else int(rng.integers(64, CONTEXT + 1))
        out[i, 0] = 0
        out[i, 1:n - 1] = rng.integers(2, VOCAB, size=max(0, n - 2))
    return out


def trace_lookup_tables(recipe, params, manifest: dict, rows: int = TRACE_ROWS, seed: int = 0) -> dict:
    """Runs in the recipe's process (child_main.py, init mode). Traces recipe.logits(params, tokens) on a
    [rows, 4096] batch with jax.make_jaxpr, every parameter leaf abstract, and follows each declared lookup table
    through the traced program, sub-programs included (jit, shard_map, scan, cond, remat, custom_jvp/vjp).

    A table may be moved, cast, sliced, padded or re-sharded; it is then *read* by a gather (or a slice of one row);
    each read is counted in table elements per token of the batch (inside a shard_map, per device times the devices,
    divided by the pieces its indexed axes are cut into across devices, since each device then tries every index on
    its piece; inside a scan, times its length; for a cond, the larger branch). Anything else that consumes a table
    (a matrix product, arithmetic, a reduction, an opaque kernel, a read in a while loop, a pull to the host) is
    recorded as a use of the table as a weight.

    For the trace, logits() may enter jax.set_mesh, ask a leaf for its .sharding, and convert results to numpy:
    each conversion becomes an output of the traced program (it gets zeros back), so a table that reaches the host
    is seen. Tokens are concrete, so host-side checks of the tokens run as in the evaluation."""
    import jax
    import jax.numpy as jnp
    from jax._src import config as jax_config
    from jax._src import core as jcore
    from jax._src import sharding_impls

    declared = [p for p in dict.fromkeys(manifest.get("lookup_tables") or []) if isinstance(p, str)]
    flat, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [jax.tree_util.keystr(p) for p, _ in flat]
    found = [p for p in declared if p in paths]
    out: dict = {"traced": False, "rows": rows, "context": CONTEXT, "error": None, "reads": [],
                 "tables": {p: {"in_tree": p in paths, "uses": []} for p in declared}}
    if not found:
        out["error"] = "no declared lookup table is a leaf of params()"
        return out
    tokens = jnp.asarray(_trace_rows(rows, seed))  # concrete, created outside the trace
    pulled: list = []

    def to_host(self, dtype=None, copy=None):
        pulled.append(self)
        return np.zeros(self.shape, dtype=np.dtype(dtype if dtype is not None else self.dtype))

    def set_mesh_init(self, mesh):  # jax.set_mesh without its outside-of-jit check (the trace is no jit)
        abs_mesh = sharding_impls.empty_abstract_mesh if mesh is None else mesh.abstract_mesh
        conc_mesh = sharding_impls.empty_concrete_mesh if mesh is None else mesh
        self.prev_abstract_mesh = jax_config.abstract_mesh_context_manager.swap_local(abs_mesh)
        self.prev_mesh = jax_config.device_context.swap_local(conc_mesh)

    def program(*leaves):
        pulled.clear()
        res = recipe.logits(jax.tree_util.tree_unflatten(treedef, leaves), tokens)
        outs = [x for x in jax.tree_util.tree_leaves(res) if isinstance(x, jcore.Tracer)]
        return outs + [x for x in pulled if all(x is not o for o in outs)]

    def abstract(x, keep_sharding):
        shape, dtype = np.shape(x), (x.dtype if hasattr(x, "dtype") else np.asarray(x).dtype)
        sharding = getattr(x, "sharding", None) if keep_sharding else None
        if sharding is not None:
            try:
                return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
            except (TypeError, ValueError):
                pass
        return jax.ShapeDtypeStruct(shape, dtype)

    patches = [(jcore.Tracer, "__array__", to_host),
               (jcore.Tracer, "sharding", property(lambda self: jax.typeof(self).sharding)),
               (sharding_impls.set_mesh, "__init__", set_mesh_init)]
    saved = [(cls, name, cls.__dict__[name]) for cls, name, _ in patches]
    closed, errors = None, []
    # The leaves as params() placed them first (explicitly sharded programs need their shardings), then unplaced.
    for keep_sharding in (True, False):
        try:
            for cls, name, new in patches:
                setattr(cls, name, new)
            closed = jax.make_jaxpr(program)(*[abstract(x, keep_sharding) for _, x in flat])
            out["leaf_shardings"] = keep_sharding
            break
        except Exception as exc:  # noqa: BLE001  (an untraceable logits() leaves the tables unverified)
            errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
        finally:
            for cls, name, old in saved:
                setattr(cls, name, old)
    if closed is None:
        out["error"] = "logits() could not be traced: " + " | ".join(dict.fromkeys(errors))
        return out
    ids = {p: k for k, p in enumerate(found)}
    flow = _TableFlow(rows * CONTEXT, jcore.Literal)
    taints = [None] * len(paths)
    for p in found:
        taints[paths.index(p)] = (frozenset([ids[p]]), (1,) * len(np.shape(flat[paths.index(p)][1])))
    for t in flow.run(closed.jaxpr, taints, 1.0, "logits"):
        if t is not None:
            flow.use(t, "output", "returned by logits() or converted to numpy")
    for p in found:
        out["tables"][p]["uses"] = flow.uses.get(ids[p], [])[:_MAX_REPORTED]
    for key, r in flow.reads.items():
        out["reads"].append({"tables": [found[k] for k in sorted(key)], "elements_per_token": r["per_token"],
                             "ops": r["ops"], "at": r["at"][:_MAX_REPORTED]})
    out["traced"] = True
    out["outputs"] = len(closed.jaxpr.outvars)
    return out


class _TableFlow:
    """Follows declared tables (input positions of a traced program) through it. A value made from tables by moves
    carries (table ids, split): the split gives, per axis, into how many pieces that axis is cut across devices
    (inside a shard_map body; all 1 elsewhere), or None when a reshape loses track of it."""

    def __init__(self, n_tokens: int, literal_type):
        self.n_tokens = n_tokens
        self.literal = literal_type
        self.reads: dict = {}     # frozenset(table ids) -> {"per_token", "ops", "at"}
        self.uses: dict = {}      # table id -> [{"op", "at"}]
        self.record = True
        self.loops = 0

    @staticmethod
    def _shape(v) -> tuple:
        return tuple(int(d) for d in getattr(getattr(v, "aval", None), "shape", ()))

    def run(self, jaxpr, taints, mult, where):
        jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
        env = {v: t for v, t in zip(jaxpr.invars, taints) if t is not None}

        def get(v):
            return None if isinstance(v, self.literal) else env.get(v)

        for i, eqn in enumerate(jaxpr.eqns):
            tin = [get(v) for v in eqn.invars]
            if not any(t is not None for t in tin):
                continue
            label = eqn.primitive.name
            if label in ("jit", "pjit") and eqn.params.get("name"):
                label = f"jit({eqn.params['name']})"
            tout = self.eqn(eqn, tin, mult, f"{where} > {label}")
            for v, t in zip(eqn.outvars, tout):
                if t is not None:
                    env[v] = t
        return [get(v) for v in jaxpr.outvars]

    def use(self, t, op, where):
        if self.record:
            for k in t[0]:
                lst = self.uses.setdefault(k, [])
                if len(lst) < _MAX_REPORTED:
                    lst.append({"op": op, "at": where})

    def read(self, t, elements, indexed_axes, mult, op, where):
        """`elements` read on each device that runs this, `mult` times; reads of an indexed axis cut into k pieces
        across devices are k-fold (each device tries every index on its piece), reads of other axes are not."""
        if self.loops:
            return self.use(t, op, where + " (inside a while loop: no fixed count)")
        if self.record:
            split = t[1]
            k = math.prod(split[a] for a in indexed_axes if a < len(split)) if split is not None else 1
            r = self.reads.setdefault(t[0], {"per_token": 0.0, "ops": 0, "at": []})
            r["per_token"] += elements * mult / k / self.n_tokens
            r["ops"] += 1
            if len(r["at"]) < _MAX_REPORTED:
                r["at"].append(where)

    def dense(self, eqn, tin, where):
        for t in tin:
            if t is not None:
                self.use(t, eqn.primitive.name, where)
        return [None] * len(eqn.outvars)

    def _moved_split(self, eqn, split):
        """The per-axis split of a move's result."""
        if split is None:
            return None
        name, p = eqn.primitive.name, eqn.params
        out = self._shape(eqn.outvars[0])
        if name == "squeeze":
            dims = {d % len(split) for d in p["dimensions"]}
            return tuple(x for i, x in enumerate(split) if i not in dims)
        if name == "expand_dims":
            res = list(split)
            for d in sorted(p["dimensions"]):
                res.insert(d, 1)
            return tuple(res)
        if name == "broadcast_in_dim":
            res = [1] * len(out)
            for i, d in enumerate(p["broadcast_dimensions"]):
                res[d] = split[i]
            return tuple(res)
        if name == "transpose":
            return tuple(split[a] for a in p["permutation"])
        if name == "reshape":
            return (1,) * len(out) if all(x == 1 for x in split) else None
        if name == "all_to_all":   # pieces move from concat_axis (now whole) to split_axis (now cut)
            n, sa, ca = int(p.get("axis_size", 1)), p["split_axis"], p["concat_axis"]
            res = list(split)
            res[ca] = max(1, res[ca] // n)
            res[sa] = res[sa] * n
            return tuple(res) if len(res) == len(out) else None
        if name == "all_gather":
            d, n = p["all_gather_dimension"], int(p["axis_size"])
            if p.get("tiled"):
                return tuple(max(1, x // n) if i == d else x for i, x in enumerate(split))
            return tuple(list(split[:d]) + [1] + list(split[d:]))
        return split if len(split) == len(out) else None

    def eqn(self, eqn, tin, mult, where):
        name, p = eqn.primitive.name, eqn.params
        if name == "gather":
            if any(t is not None for t in tin[1:]):
                return self.dense(eqn, tin, where)
            dn = p["dimension_numbers"]
            out = self._shape(eqn.outvars[0])
            self.read(tin[0], math.prod(out), tuple(getattr(dn, "start_index_map", ())), mult, name, where)
            return [None]
        if name in _TABLE_MOVES:
            if tin[0] is None or any(t is not None for t in tin[1:]):
                return self.dense(eqn, tin, where)
            out, src = self._shape(eqn.outvars[0]), self._shape(eqn.invars[0])
            if name in ("slice", "dynamic_slice") and all(d == 1 for d in out[:-1]):
                indexed = tuple(a for a in range(len(out)) if out[a] == 1 and src[a] > 1)
                self.read(tin[0], math.prod(out), indexed, mult, name, where)   # one row (or part of one)
                return [None]
            return [(tin[0][0], self._moved_split(eqn, tin[0][1]))] * len(eqn.outvars)
        if name in _TABLE_MOVES_EACH:
            return list(tin) if len(tin) == len(eqn.outvars) else self.dense(eqn, tin, where)
        if name in _TABLE_JOINS:
            ts = [t for t in tin if t is not None]
            splits = {t[1] for t in ts}
            split = splits.pop() if len(splits) == 1 else None
            if name == "stack" and split is not None:
                split = tuple(list(split[:p["axis"]]) + [1] + list(split[p["axis"]:]))
            return [(frozenset().union(*(t[0] for t in ts)), split)] * len(eqn.outvars)
        if name in _TABLE_SPLITS:
            if tin[0] is None or any(t is not None for t in tin[1:]):
                return self.dense(eqn, tin, where)
            split = tin[0][1]
            if name == "unstack" and split is not None:
                split = tuple(x for i, x in enumerate(split) if i != p["axis"] % len(split))
            return [(tin[0][0], split)] * len(eqn.outvars)
        if name in _CALLS:
            sub = p.get("jaxpr") if p.get("jaxpr") is not None else p.get("call_jaxpr", p.get("fun_jaxpr"))
            if sub is None or len(getattr(sub, "jaxpr", sub).invars) != len(tin):
                return self.dense(eqn, tin, where)
            return self.run(sub, tin, mult, where)
        if name == "shard_map":
            return self._shard_map(eqn, tin, mult, where)
        if name == "scan":
            return self._scan(eqn, tin, mult, where)
        if name == "while":
            return self._while(eqn, tin, mult, where)
        if name == "cond":
            return self._cond(eqn, tin, mult, where)
        return self.dense(eqn, tin, where)   # arithmetic, products, reductions, selects, opaque kernels, callbacks

    def _shard_map(self, eqn, tin, mult, where):
        sub = getattr(eqn.params["jaxpr"], "jaxpr", eqn.params["jaxpr"])
        mesh, p = eqn.params["mesh"], eqn.params
        axes = p["newly_manual_axes"] if "newly_manual_axes" in p else (p.get("manual_axes") or tuple(mesh.shape))
        devices = int(math.prod(mesh.shape[a] for a in axes))   # the body runs once on each of these devices

        def cut(outer, inner):
            so, si = self._shape(outer), self._shape(inner)
            return tuple(max(1, a // max(1, b)) for a, b in zip(so, si)) if len(so) == len(si) else None

        inner_t = []
        for t, o, i in zip(tin, eqn.invars, sub.invars):
            c = cut(o, i) if t is not None else None
            inner_t.append(None if t is None else
                           (t[0], None if t[1] is None or c is None else tuple(a * b for a, b in zip(t[1], c))))
        res = self.run(sub, inner_t, mult * devices, where)
        out_t = []
        for t, o, i in zip(res, eqn.outvars, sub.outvars):
            c = cut(o, i) if t is not None else None
            out_t.append(None if t is None else
                         (t[0], None if t[1] is None or c is None else tuple(max(1, a // b) for a, b in zip(t[1], c))))
        return out_t

    def _fixpoint(self, body, before, carry, after):
        """Taints of a loop's carried values once tables carried around the loop are included."""
        record, self.record = self.record, False
        try:
            for _ in range(len(carry) + 1):
                res = self.run(body, before + carry + after, 1.0, "")
                new = [_join(a, b) for a, b in zip(carry, res[:len(carry)])]
                if new == carry:
                    break
                carry = new
        finally:
            self.record = record
        return carry

    def _scan(self, eqn, tin, mult, where):
        p = eqn.params
        if "ft_in" in p:
            consts, carry, _ = p["ft_in"].update(list(range(len(tin)))).unpack()
            nc, nk = len(consts), len(carry)
        else:
            nc, nk = p["num_consts"], p["num_carry"]
        body = p["jaxpr"]
        consts, carry = tin[:nc], tin[nc:nc + nk]
        xs = [None if t is None else (t[0], None if t[1] is None else t[1][1:]) for t in tin[nc + nk:]]
        carry = self._fixpoint(body, consts, carry, xs)
        res = self.run(body, consts + carry + xs, mult * int(p["length"]), where)
        ys = [None if t is None else (t[0], None if t[1] is None else (1,) + tuple(t[1])) for t in res[nk:]]
        return [_join(a, b) for a, b in zip(carry, res[:nk])] + ys

    def _while(self, eqn, tin, mult, where):
        p = eqn.params
        cn, bn = p["cond_nconsts"], p["body_nconsts"]
        cconsts, bconsts, carry = tin[:cn], tin[cn:cn + bn], tin[cn + bn:]
        carry = self._fixpoint(p["body_jaxpr"], bconsts, carry, [])
        self.loops += 1
        try:
            self.run(p["cond_jaxpr"], cconsts + carry, mult, where + " (condition)")
            res = self.run(p["body_jaxpr"], bconsts + carry, mult, where)
        finally:
            self.loops -= 1
        return [_join(a, b) for a, b in zip(carry, res)]

    def _cond(self, eqn, tin, mult, where):
        if tin[0] is not None:
            return self.dense(eqn, tin, where)
        reads, best, outs = self.reads, {}, None
        for k, br in enumerate(eqn.params["branches"]):
            self.reads = {}
            res = self.run(br, tin[1:], mult, f"{where} (branch {k})")
            outs = res if outs is None else [_join(a, b) for a, b in zip(outs, res)]
            for key, r in self.reads.items():
                if key not in best or r["per_token"] > best[key]["per_token"]:
                    best[key] = r
        self.reads = reads
        for key, r in best.items():
            cur = self.reads.setdefault(key, {"per_token": 0.0, "ops": 0, "at": []})
            cur["per_token"] += r["per_token"]
            cur["ops"] += r["ops"]
            cur["at"] = (cur["at"] + r["at"])[:_MAX_REPORTED]
        return outs


def _join(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (a[0] | b[0], a[1] if a[1] == b[1] else None)


def lookup_table_exemptions(leaves: dict[str, np.ndarray], manifest: dict, rung: str, trace: dict | None) -> dict:
    """Which declared lookup tables and head leaves stay out of the active count (parent side; shapes from the saved
    leaves, reads and uses from the recipe process's trace). Returns {"counted": [paths that count as weights],
    "tables": {path: {...}}, "report": {...}}."""
    width, depth = RUNGS[rung]
    shapes = {k.split("|", 1)[1]: tuple(int(x) for x in v.shape) for k, v in leaves.items()}
    tables_decl = [p for p in dict.fromkeys(manifest.get("lookup_tables") or []) if p in shapes]
    heads = [p for p in dict.fromkeys(manifest.get("head_leaves") or []) if p in shapes]
    emb = manifest.get("embedding_leaf")
    budget = TABLE_ROWS_PER_PLACE * (depth + 1)
    info: dict = {}
    counted: list = []

    def row_width(p: str) -> int:
        return shapes[p][-1] if len(shapes[p]) >= 2 else 1

    # Head leaves: at most one residual-width x vocabulary matrix and a vocabulary-sized bias, whatever they are.
    head_size = sum(math.prod(shapes[p]) for p in heads)
    head_cap = width * VOCAB + VOCAB
    head_ok = head_size <= head_cap
    for p in heads:
        info[p] = {"head": True, "exempt": head_ok, "why": "output head" if head_ok else
                   f"head leaves hold {head_size:,} values, more than one {width} x {VOCAB} matrix and a bias"}
        if not head_ok:
            counted.append(p)
    traced = bool(trace and trace.get("traced"))
    trace_tables = (trace or {}).get("tables") or {}
    rows_of: dict = {}
    for r in (trace or {}).get("reads") or []:
        ts = [t for t in r.get("tables", []) if t in shapes]
        if ts:
            rows = float(r.get("elements_per_token", 0.0)) / max(1, min(row_width(t) for t in ts))
            for t in ts:
                rows_of[t] = rows_of.get(t, 0.0) + rows
    for p in tables_decl:
        if p in info:          # also a head leaf (a tied embedding): the head rule decides
            continue
        w, rows = row_width(p), rows_of.get(p, 0.0)
        uses = (trace_tables.get(p) or {}).get("uses") or []
        if not traced:
            standard_embedding = p == emb and shapes[p] in ((VOCAB, width), (width, VOCAB))
            why = (trace or {}).get("error") or "no lookup-table trace"
            info[p] = {"exempt": standard_embedding, "row_width": w,
                       "why": "token embedding (not traced: " + why + ")" if standard_embedding else "not traced: " + why}
        elif uses:
            u = uses[0]
            info[p] = {"exempt": False, "row_width": w, "rows_per_token": rows,
                       "why": f"used as a weight, not only read by index: {u['op']} at {u['at']}"}
        elif w > width:
            info[p] = {"exempt": False, "row_width": w, "rows_per_token": rows,
                       "why": f"rows of {w} values, wider than the residual width {width}"}
        else:
            info[p] = {"exempt": True, "row_width": w, "rows_per_token": rows, "why": "read only by index"}
    lookup = [p for p in tables_decl if info[p].get("exempt") and not info[p].get("head")]
    total = sum(info[p].get("rows_per_token", 0.0) for p in lookup) if traced else None
    if traced and total > budget * (1 + 1e-9):
        for p in lookup:
            info[p]["exempt"] = False
            info[p]["why"] = (f"the declared tables give {total:.2f} rows per token, more than {budget} "
                              f"({TABLE_ROWS_PER_PLACE} for the input embedding and for each of {depth} blocks)")
    counted += [p for p in tables_decl if not info[p]["exempt"] and p not in counted]
    report = {"traced": traced, "trace_error": (trace or {}).get("error"), "rows_per_token": total,
              "row_budget": budget, "head_values": head_size, "head_cap": head_cap,
              "tables": {p: info[p] for p in tables_decl + [h for h in heads if h not in tables_decl]}}
    return {"counted": counted, "tables": info, "report": report}
