"""A contextual neural cache over the observed tokens of the current document."""
from ..common import pattern
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard

from ..common import induction_short
from . import induction

RANK = 64
KEY_WIDTH = RANK + 1
TILE = 128


def unit(x):
    x = x.astype(jnp.float32)
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-8)


def project(x, w, precise):
    if precise:
        return jnp.matmul(x, w.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
    return jnp.matmul(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)


def document_starts(tokens):
    pos = jnp.arange(tokens.shape[1])
    end = jnp.where(tokens == 1, pos + 1, 0)
    starts = jnp.pad(end[:, :-1], ((0, 0), (1, 0)))
    return jax.lax.associative_scan(jnp.maximum, starts, axis=1)


class Pointer(eqx.Module):
    query: jax.Array
    context_key: jax.Array
    token_key: jax.Array
    gate: jax.Array
    bias: jax.Array
    log_scale: jax.Array
    log_decay: jax.Array
    neighborhood_query: jax.Array
    neighborhood_scale: jax.Array
    feature_weight: jax.Array
    feature_bias: jax.Array

    @classmethod
    def create(cls, width, key):
        a, b, c = jax.random.split(key, 3)
        context = jax.random.normal(a, (width, RANK)) * (width ** -0.5)
        token = jax.random.normal(b, (width, RANK)) * (width ** -0.5)
        context_key = context + jax.random.normal(c, (width, RANK)) * (0.04 * width ** -0.5)
        return cls(context, context_key, token, jnp.zeros((width,)), jnp.array(-2.5), jnp.array(-0.29), jnp.array(-1.4),
                   jax.random.normal(jax.random.fold_in(key,801),(width,64))*width**-.5,
                   jnp.array([-1.5,-1.5]), jnp.zeros((width, 12 if width == 1024 else 8)),
                   jnp.array([0., 1., 0.35, 0.2, 1., 1., 0.8, 0.] + ([.3,.5,.25,.35] if width == 1024 else [])))

    def project(self, h, precise=False):
        h = h.astype(jnp.float32)
        h = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-6)
        scale = 2.0 + 14.0 * jax.nn.sigmoid(self.log_scale.astype(jnp.float32))
        query = (unit(project(h, self.query, precise)) * scale).astype(jnp.float32 if precise else jnp.bfloat16)
        previous = unit(project(h, self.context_key, precise)).astype(jnp.float16 if precise else jnp.bfloat16)
        token = unit(project(h, self.token_key, precise))
        gate = project(h, self.gate[:, None], precise)[..., 0] + self.bias.astype(jnp.float32)
        pa = project(h, self.feature_weight, precise) + self.feature_bias.astype(jnp.float32)
        # A key's salience is stored beside its content vector. The other
        # features belong to the query and are transient in incremental decoding.
        aux = 5. * jnp.tanh(pa / 5.)
        aux = jnp.concatenate((aux[..., :7], jax.nn.softplus(
            self.log_decay.astype(jnp.float32) + aux[..., 7:8]), 2.*jnp.tanh(pa[...,8:]/2.)), axis=-1)
        nq=project(h,self.neighborhood_query,precise).reshape(*h.shape[:-1],2,32)
        gains=8.*jax.nn.sigmoid(self.neighborhood_scale.astype(jnp.float32))
        nq=(unit(nq)*gains[:,None]).reshape(*h.shape[:-1],64)
        query=jnp.concatenate((query,nq.astype(query.dtype)),-1)
        return query, previous, token, gate, aux

    def row_projections(self, h, tokens, starts, precise=False):
        query, previous, token, gate, aux = self.project(h, precise)
        prior = jnp.pad(previous[:, :-1], ((0, 0), (1, 0), (0, 0)))
        prior = jnp.where((jnp.arange(tokens.shape[1]) > starts)[..., None], prior, 0)
        keys = unit(prior.astype(jnp.float32) + 0.6 * token).astype(previous.dtype)
        return query, keys, gate, aux

    def affinity(self, q, k, aux, importance, query_pos, key_pos, starts, cq, ck):
        # A memory at j can also be identified by the contexts at j+1
        # and j+4 once those positions have been observed. These are views
        # into the same key cache; the two extra queries are transient.
        dot=lambda a,b:jnp.matmul(a,b.astype(jnp.float32).swapaxes(-1,-2),precision=jax.lax.Precision.HIGHEST)
        dots=dot(q[...,:64],k)
        dist = query_pos[..., None] - key_pos
        for hidx,lag in enumerate((1,4)):
            if k.shape[1]>=lag:
                later=dot(q[...,64+32*hidx:96+32*hidx],k[...,32*hidx:32+32*hidx])
                aligned=jnp.pad(later[...,lag:],((0,0),(0,0),(0,lag)))
                dots=dots+jnp.where(dist>=lag,aligned,0.)
        span = key_pos - starts[..., None]
        scores = dots + importance[:, None, :] - aux[..., 7:8] * jnp.log1p(jnp.maximum(dist, 0).astype(jnp.float32))
        q0,q1=cq[...,0,None],cq[...,1,None]
        k0,k1=ck[:,None,:,0],ck[:,None,:,1]
        m0 = ((q0 & 65535) == (k0 & 65535)) & (span >= 1)
        m1 = ((q0 >> 16) == (k0 >> 16)) & (span >= 2)
        m2 = ((q1 & 65535) == (k1 & 65535)) & (span >= 3)
        matches=(m0,m1,m2,m0 & m1,m0 & m1 & m2,m0 & m1 & (q1 == k1) & (span >= 4))
        for f,match in enumerate(matches,1):
            scores = scores + jnp.where(match, aux[..., f:f+1], 0.)
        if aux.shape[-1] == 12:
            for f,match in enumerate(induction.longer(cq,ck,span),8):
                scores = scores + match*aux[...,f:f+1]
        return jnp.where((dist >= 0) & (span >= 0), jnp.exp(scores), 0.)

    def training_masses(self, h, tokens, labels):
        starts = document_starts(tokens)
        q, k, gate, aux = self.row_projections(h, tokens, starts)
        shifted=[jnp.pad(k[:,lag:,i*32:i*32+32],((0,0),(0,lag),(0,0))) for i,lag in enumerate((1,4))]
        k=jnp.concatenate([k,*shifted],axis=-1)
        pos=jnp.arange(tokens.shape[1])
        # The current document includes its end marker. Masking the logits
        # still determines membership; these endpoints just skip empty tiles.
        ends=jax.lax.associative_scan(jnp.minimum,jnp.where(tokens==1,pos,tokens.shape[1]-1),axis=1,reverse=True)
        kernel = induction if aux.shape[-1] == 12 else induction_short
        mass = kernel.log_masses(q,k,aux,tokens,labels,kernel.contexts(tokens),starts,ends)
        factor=gate - jnp.log((pos - starts + 1).astype(jnp.float32))
        return mass + factor[...,None]

    def row_logits(self, h, tokens, logits, pattern_gain=0., pattern_keep=1.):
        starts = document_starts(tokens)
        q, k, gate, aux = self.row_projections(h, tokens, starts, precise=True)
        positions = jnp.arange(tokens.shape[1])
        ctx = (induction if aux.shape[-1] == 12 else induction_short).contexts(tokens)
        a = self.affinity(q,k,aux,aux[...,0].astype(jnp.float16).astype(jnp.float32),positions,positions,starts,ctx[:,1:],ctx[:,:-1])
        if pattern_gain:
            a = pattern.reweight(a,tokens,positions,starts,pattern_gain,pattern_keep)
        values = jax.nn.one_hot(tokens, logits.shape[-1], dtype=jnp.bfloat16)
        # The indicator matrix is exact in BF16. Two BF16 products accumulate
        # each FP32 affinity with its residual at tensor-core throughput.
        high = a.astype(jnp.bfloat16)
        low = (a - high.astype(jnp.float32)).astype(jnp.bfloat16)
        mass = jnp.matmul(high, values, preferred_element_type=jnp.float32)
        mass += jnp.matmul(low, values, preferred_element_type=jnp.float32)
        factor = gate - jnp.log((positions - starts + 1).astype(jnp.float32))
        return combine(logits, mass, factor)

    def one(self, h, history, pos, previous, keys, logits, pattern_gain=0., pattern_keep=1.):
        positions = jnp.arange(history.shape[1])
        starts = jnp.max(jnp.where((history == 1) & (positions < pos), positions + 1, 0), axis=1)
        q, next_previous, token, gate, aux = self.project(h, precise=True)
        prior = jnp.where((pos > starts)[:, None], previous, 0)
        k = unit(prior.astype(jnp.float32) + 0.6 * token).astype(keys.dtype)
        keys = keys.at[:, pos].set(jnp.concatenate((k, aux[:, :1].astype(keys.dtype)), axis=-1))
        ctx = (induction if aux.shape[-1] == 12 else induction_short).contexts(history)
        a = self.affinity(q[:,None],keys[...,:RANK],aux[:,None],keys[...,RANK].astype(jnp.float32),
                          pos[None],positions,starts[:,None],jax.lax.dynamic_slice_in_dim(ctx,pos+1,1,axis=1),
                          ctx[:,:-1])[:,0]
        if pattern_gain:
            a = pattern.reweight(a[:,None,:],history,pos[None],starts[:,None],pattern_gain,pattern_keep)[:,0]
        def sum_values(ids, weights):
            return jnp.zeros(logits.shape[-1], jnp.float32).at[ids.astype(jnp.int32)].add(weights.astype(jnp.float32))
        mass = jax.vmap(sum_values)(history, a)
        factor = gate - jnp.log((pos - starts + 1).astype(jnp.float32))
        return combine(logits, mass, factor), next_previous, keys


def combine(logits, mass, factor):
    base = jax.nn.log_softmax(logits.astype(jnp.float32))
    copy = jnp.where(mass > 0, jnp.log(jnp.maximum(mass, 1e-30)) + factor[..., None], -jnp.inf)
    return jnp.logaddexp(base, copy)


def training_masses(pointer, hidden, tokens, labels):
    rows = P(("replica_dcn", "data", "expert"))
    fn = jax.shard_map(lambda model, h, t, y: model.training_masses(h, t, y),
                       mesh=get_abstract_mesh(), in_specs=(P(), rows, rows, rows), out_specs=rows, check_vma=False)
    return fn(jax.tree.map(lambda p: reshard(p, P()), pointer), reshard(hidden, rows),
              reshard(tokens, rows), reshard(labels, rows))
