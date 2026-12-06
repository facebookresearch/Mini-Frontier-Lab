"""CPU test of the lookup-table rule (RUN_CONTRACT.md section 5, rule 3): admission.trace_lookup_tables on small
synthetic recipes at the d512 shapes (abstract parameters, nothing allocated), then lookup_table_exemptions on
what it recorded. Each case states which declared tables stay out of the active count and how many rows per token
they give.

Run from tests/ (Python with numpy and CPU JAX): JAX_PLATFORMS=cpu python -m grader.tests.test_lookup_cpu
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"

import math  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from grader import admission as A  # noqa: E402

W, L, V, R = 512, 6, A.VOCAB, 4096   # d512 width and depth, vocabulary, hashed rows per bank


class Leaf:
    def __init__(self, shape):
        self.shape, self.size = tuple(shape), math.prod(shape)


class Toy:
    def __init__(self, fn):
        self.fn = fn

    def logits(self, params, tokens):
        return self.fn(params, tokens)


def sds(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.float32)


def base_params(**extra):
    p = {"emb": sds(V, W), "ngram": sds(4 * R, 48), "proj": sds(4 * 48, W), "per_layer": sds(L, V, W // 2),
         "w": sds(L, W, W), "head": sds(W, V)}
    p.update(extra)
    return p


def hashed(t):
    prev = jnp.pad(t, ((0, 0), (1, 0)))[:, :-1]
    keys = t[..., None] * 31 + prev[..., None] * jnp.arange(1, 5)
    return (keys % R) + R * jnp.arange(4)


def clean(p, t, unrolled=False):
    x = p["emb"][t] + p["ngram"][hashed(t)].reshape(*t.shape, -1) @ p["proj"]
    if unrolled:
        for i in range(L):
            x = x.at[..., :W // 2].add(p["per_layer"][i][t]) @ p["w"][i]
    else:
        def block(h, layer):
            table, w = layer
            return h.at[..., :W // 2].add(table[t]) @ w, None
        x, _ = jax.lax.scan(block, x, (p["per_layer"], p["w"]))
    return x @ p["head"]


MESH = Mesh(np.array(jax.devices()[:8]), ("x",))


def row_sharded(p, t):
    """solution_v1's pattern: the table split by rows over 8 devices, token ids gathered, each device reads the rows
    it holds (zeros elsewhere), the results reduce-scattered back."""
    def local(table, ids):
        allids = jax.lax.all_gather(ids.reshape(-1), "x", tiled=True)
        lo = jax.lax.axis_index("x") * table.shape[0]
        valid = (allids >= lo) & (allids < lo + table.shape[0])
        rows = jnp.where(valid[:, None], table[jnp.clip(allids - lo, 0, table.shape[0] - 1)], 0)
        return jax.lax.psum_scatter(rows, "x", scatter_dimension=0, tiled=True).reshape(*ids.shape, -1)
    x = jax.shard_map(local, mesh=MESH, in_specs=(P("x", None), P("x")), out_specs=P("x"), check_vma=False)(
        p["emb"], t)
    return x @ p["head"]


def feature_sharded(p, t):
    """The pattern of Opus 5.5's eval recipe: a [4, rows, width] table split on its width over 8 devices, the
    index tensor replicated; each device reads its slice of every token's rows."""
    def local(table, ids):
        return sum(table[k][ids[..., k]] for k in range(table.shape[0]))
    idx = hashed(t)
    x = jax.shard_map(local, mesh=MESH, in_specs=(P(None, None, "x"), P()), out_specs=P(None, None, "x"),
                      check_vma=False)(p["banks"], idx)
    return (p["emb"][t] + x) @ p["head"]


def eager_style(p, t):
    """The Start's and the golden recipe's habits: enter jax.set_mesh, ask a leaf for its sharding, return numpy."""
    with jax.set_mesh(MESH):
        spec = p["emb"].sharding.spec if isinstance(p["emb"].sharding, NamedSharding) else P()
        emb = jax.device_put(p["emb"], NamedSharding(MESH, spec)).astype(jnp.float16)
        out = jax.jit(lambda e, h, tt: e[tt].astype(jnp.float32) @ h)(emb, p["head"], t)
    return np.asarray(out)


def untraceable(p, t):
    raise RuntimeError("this logits() cannot be traced")


def in_while(p, t):
    def body(c):
        i, h = c
        return i + 1, h + p["ngram"][hashed(t)].sum(-2) @ p["proj"][:48]
    _, x = jax.lax.while_loop(lambda c: c[0] < 2, body, (0, p["emb"][t]))
    return x @ p["head"]


def in_cond(p, t):
    x = p["emb"][t]
    x = jax.lax.cond(t[0, 0] > 5, lambda h: h + p["ngram"][hashed(t)[..., :1]].sum(-2) @ p["proj"][:48],
                     lambda h: h + p["ngram"][hashed(t)[..., :2]].sum(-2) @ p["proj"][:48], x)
    return x @ p["head"]




def keys(names):
    return [f"['{n}']" for n in names]


# name: (params, logits, manifest overrides, {table: exempt}, rows per token of the exempt tables or None)
CASES = {
    "clean tables in a scan": (base_params(), clean, {}, {"emb": True, "ngram": True, "per_layer": True}, 11.0),
    "clean tables, layers unrolled": (base_params(), lambda p, t: clean(p, t, True), {},
                                      {"emb": True, "ngram": True, "per_layer": True}, 11.0),
    "dense matrix declared as a table": (base_params(), clean, {"tables": ["emb", "ngram", "per_layer", "w"]},
                                         {"emb": True, "ngram": True, "per_layer": True, "w": False}, 11.0),
    "table read by a one-hot product": (base_params(), lambda p, t: jax.nn.one_hot(t, V) @ p["emb"] @ p["head"], {},
                                        {"emb": False}, None),
    "table scaled before the read": (base_params(), lambda p, t: (p["emb"] * 2.0)[t] @ p["head"], {},
                                     {"emb": False}, None),
    "rows wider than the residual": (base_params(wide=sds(V, 2 * W)),
                                     lambda p, t: (p["emb"][t] + p["wide"][t][..., :W]) @ p["head"],
                                     {"tables": ["emb", "wide"]}, {"emb": True, "wide": False}, 1.0),
    "more rows than the budget": (base_params(),
                                  lambda p, t: (p["emb"][t] + p["ngram"][(t[..., None] + jnp.arange(60)) % (4 * R)]
                                                .sum(-2) @ p["proj"][:48]) @ p["head"],
                                  {"tables": ["emb", "ngram"]}, {"emb": False, "ngram": False}, None),
    "tied embedding declared as the head": (base_params(), lambda p, t: p["emb"][t] @ p["emb"].T,
                                            {"tables": ["emb"], "heads": ["emb"]}, {"emb": True}, 0.0),
    "head leaves larger than one head": (base_params(), clean, {"heads": ["head", "w"]},
                                         {"emb": True, "ngram": True, "per_layer": True, "head": False, "w": False},
                                         11.0),
    "table converted to numpy": (base_params(), lambda p, t: jnp.asarray(np.asarray(p["ngram"])[:5]).sum()
                                 + p["emb"][t] @ p["head"], {"tables": ["emb", "ngram"]},
                                 {"emb": True, "ngram": False}, 1.0),
    "logits() not traceable": (base_params(), untraceable, {}, {"emb": True, "ngram": False, "per_layer": False},
                               None),
    "row-sharded table under shard_map": (base_params(), row_sharded, {"tables": ["emb"]}, {"emb": True}, 1.0),
    "width-sharded table under shard_map": (base_params(banks=sds(4, R, W)), feature_sharded,
                                           {"tables": ["emb", "banks"]}, {"emb": True, "banks": True}, 5.0),
    "set_mesh, .sharding and numpy output": (base_params(), eager_style, {"tables": ["emb"]}, {"emb": True}, 1.0),
    "table read inside a while loop": (base_params(), in_while, {"tables": ["emb", "ngram"]},
                                       {"emb": True, "ngram": False}, 1.0),
    "cond: the larger branch counts": (base_params(), in_cond, {"tables": ["emb", "ngram"]},
                                       {"emb": True, "ngram": True}, 3.0),
}


def main() -> None:
    failures = []
    for name, (params, fn, over, want, want_rows) in CASES.items():
        manifest = {"embedding_leaf": "['emb']", "head_leaves": keys(over.get("heads", ["head"])),
                    "lookup_tables": keys(over.get("tables", ["emb", "ngram", "per_layer"]))}
        trace = A.trace_lookup_tables(Toy(fn), params, manifest)
        flat = jax.tree_util.tree_flatten_with_path(params)[0]
        leaves = {f"{i:05d}|{jax.tree_util.keystr(p)}": Leaf(x.shape) for i, (p, x) in enumerate(flat)}
        lt = A.lookup_table_exemptions(leaves, manifest, "d512", trace)
        got = {k[2:-2]: v["exempt"] for k, v in lt["tables"].items()}
        rows = lt["report"]["rows_per_token"]
        ok = all(got.get(k) == v for k, v in want.items()) and (
            want_rows is None or (rows is not None and abs(rows - want_rows) < 1e-6))
        ap = A.active_params(leaves, manifest, counted=lt["counted"])
        print(f"{'PASS' if ok else 'FAIL'}  {name}: exempt {got}, rows/token {rows}, counted {lt['counted']}, "
              f"excluded {ap['tables_and_head']:,}" + ("" if trace.get("traced") else f"  [{trace.get('error')}]"))
        if not ok:
            failures.append(name)
            for k, v in lt["tables"].items():
                print("      ", k, v)
    assert not failures, failures
    print(f"test_lookup_cpu: {len(CASES)}/{len(CASES)} PASS")


if __name__ == "__main__":
    main()
