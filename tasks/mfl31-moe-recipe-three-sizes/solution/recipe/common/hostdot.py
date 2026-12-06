"""Host reference for a sorted expert bank: operate on one expert tile at a time."""
import jax
import jax.numpy as jnp


def grouped(x, w, counts):
    m,k=x.shape
    e,_,n=w.shape
    # The tiny case is incremental inference. Larger calls amortize a weight
    # gather over consecutive assignments and never replicate a bank by token.
    bm=1 if m<=64 else 32
    cap=min(m, (m+bm-1)//bm+e)
    sizes=counts.astype(jnp.int32)
    starts=jnp.cumulative_sum(sizes,include_initial=True)
    tiles=jnp.cumulative_sum((sizes+bm-1)//bm,include_initial=True)
    ids=jnp.searchsorted(tiles[1:],jnp.arange(cap,dtype=jnp.int32),side='right',method='scan_unrolled')
    xp=jnp.pad(x,((0,bm),(0,0)))
    z=jnp.zeros((m+bm,n),jnp.float32)
    def body(i,acc):
        g=ids[i]
        def emit(out):
            row=starts[g]+(i-tiles[g])*bm
            block=jax.lax.dynamic_slice_in_dim(xp,row,bm,axis=0)
            with jax.enable_x64():
                val=jnp.matmul(block.astype(jnp.float64),w[g].astype(jnp.float64),
                               precision=jax.lax.Precision.HIGHEST).astype(jnp.float32)
            return jax.lax.dynamic_update_slice_in_dim(out,val,row,axis=0)
        # Adjacent groups overwrite each preceding tile's unused tail.
        return jax.lax.cond(g<e,emit,lambda out:out,acc)
    return jax.lax.fori_loop(0,cap,body,z)[:m]
