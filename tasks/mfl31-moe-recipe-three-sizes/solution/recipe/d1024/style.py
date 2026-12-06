"""A small causal attention pool for document style, with short and long memory heads.

Each head attends to a token's learned lexical features. Its positive write weight
also depends on the contextual hidden state. The denominator is part of the state;
normalizing by it makes the read meaningful both on the first token and on the last.
"""
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard

HEADS = 16
VALUE = 8
STATE = HEADS * (VALUE + 1)


def retention():
    return jnp.array([1., .998, .985, .94] * (HEADS // 4), jnp.float32)


def project(a, w, precise):
    if precise:
        from ..common.linear import matrix
        return matrix(a, w)
    return jnp.matmul(a.astype(jnp.bfloat16), w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)


class Style(eqx.Module):
    lexical_table: jax.Array
    context: jax.Array
    out: jax.Array

    @classmethod
    def init(cls, width, vocab, key):
        k, q, o = jax.random.split(key, 3)
        return cls(.25 * jax.random.normal(k, (vocab, STATE)),
                   .5 * width ** -.5 * jax.random.normal(q, (width, 2 * HEADS)),
                   .55 * (HEADS * VALUE) ** -.5 * jax.random.normal(o, (HEADS * VALUE, width)))

    def write(self, h, tokens, precise):
        if precise:
            code = self.lexical_table[tokens]
        else:
            from .model import _take_rows
            code = _take_rows(self.lexical_table, tokens)
        code = code.astype(jnp.float32).reshape(*tokens.shape, HEADS, VALUE + 1)
        x = h.astype(jnp.float32)
        x = x * jax.lax.rsqrt(jnp.mean(x*x, axis=-1, keepdims=True) + 1.e-6)
        salience, gate = jnp.split(project(x, self.context, precise), 2, axis=-1)
        alpha = jnp.exp(6. * jnp.tanh((salience + code[..., 0]) / 6.))
        value = jnp.concatenate((alpha[..., None], alpha[..., None] * code[..., 1:]), axis=-1)
        return value, 2. * jax.nn.sigmoid(gate)

    def attend(self, h, state, gate, precise):
        value = state[..., 1:] / jnp.maximum(state[..., :1], 1.e-8)
        v = (value * gate[..., None]).reshape(*h.shape[:-1], HEADS * VALUE)
        return (h + project(v, self.out, precise).astype(h.dtype)).astype(h.dtype)

    def row(self, h, tokens, precise):
        value, gate = self.write(h, tokens, precise)
        reset = jnp.pad(tokens[:, :-1] == 1, ((0, 0), (1, 0)), constant_values=True)
        a = jnp.where(reset[..., None], 0., retention())[..., None]
        # Composition of two affine recurrence steps, (a2*a1, a2*b1+b2).
        def compose(left, right):
            a1,b1=left; a2,b2=right
            return a2*a1, a2*b1+b2
        _, state = jax.lax.associative_scan(compose, (a, value), axis=1)
        return self.attend(h, state, gate, precise)

    def one(self, h, tokens, previous, state):
        value, gate = self.write(h, tokens, True)
        a = jnp.where(previous[:, None] == 1, 0., retention())
        state = a[..., None] * state + value
        return self.attend(h, state, gate, True), state

    def train_read(self, h, tokens):
        rows=P(('replica_dcn','data','expert'))
        return jax.shard_map(lambda p,x,t:p.row(x,t,False), mesh=get_abstract_mesh(),
                             in_specs=(P(),rows,rows),out_specs=rows,check_vma=False)(
                                 jax.tree.map(lambda a:reshard(a,P()),self),reshard(h,rows),reshard(tokens,rows))
