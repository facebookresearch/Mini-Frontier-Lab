"""Hopper forward attention with sparse tiles for packed document and window bounds."""
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P,get_abstract_mesh,reshard
from levanter.cutlass_kernel_cache import cutlass_call,cute_launcher_factory
from levanter.grug.attention import _fa4_cute_backend as api
from levanter.grug.attention import _fa4_cute_kernels as kernels
from levanter.grug.attention._fa4_cute_config import flash4_cute_kernel_config


@cute_launcher_factory
def _launcher(modules, *, dim, ratio):
    from flash_attn.cute.flash_fwd_sm90 import FlashAttentionForwardSm90
    from flash_attn.cute.block_sparsity import BlockSparseTensors
    from flash_attn.cute.utils import AuxData
    deps=kernels._import_cute_dependencies(modules)
    cutlass,cute,cuda=deps.cutlass,deps.cute,deps.cuda
    kernels._patch_jax_array_list_tvm_ffi_converter()
    share=kernels._native_broadcast_heads(modules)
    mask=kernels._native_segment_mask_mod(modules)
    kernel=FlashAttentionForwardSm90(cutlass.BFloat16,dim,dim,ratio,
                    is_causal=False,is_local=False,pack_gqa=False,tile_m=128,tile_n=128,
                    num_stages=2,num_threads=128,Q_in_regs=False,intra_wg_overlap=True,mma_pv_is_rs=True,
                    mask_mod=mask,score_mod=None,has_aux_tensors=True,q_subtile_factor=1)

    @cute.jit
    def run(stream:cuda.CUstream,q:cute.Tensor,k:cute.Tensor,v:cute.Tensor,
            lower:cute.Tensor,valid:cute.Tensor,offset:cute.Tensor,
            pc:cute.Tensor,pi:cute.Tensor,fc:cute.Tensor,fi:cute.Tensor,out:cute.Tensor,lse:cute.Tensor,
            *,softmax_scale:cutlass.Float32):
        qq=cute.make_tensor(q.iterator,cute.select(q.layout,mode=(3,0,2,1)))
        kk=cute.make_tensor(k.iterator,cute.select(k.layout,mode=(3,0,2,1)))
        vv=cute.make_tensor(v.iterator,cute.select(v.layout,mode=(3,0,2,1)))
        oo=cute.make_tensor(out.iterator,cute.select(out.layout,mode=(3,0,2,1)))
        h=qq.shape[2]
        sparse=BlockSparseTensors(share(pc,h),share(pi,h),share(fc,h),share(fi,h))
        kernel(qq,kk,vv,oo,lse,softmax_scale,blocksparse_tensors=sparse,aux_data=AuxData(tensors=(lower,valid,offset)),stream=stream)
    return run


def raw(q,k,v,lower,valid):
    modules=api._import_cutlass_cute()
    offset=jnp.zeros((1,),jnp.int32)
    sparse=api._packed_segment_forward_block_sparse_indices_with_full(lower,valid,key_sequence_length=k.shape[1],
                                                     q_offset=offset,tile_m=128,tile_n=128)
    inp,out=api._cutlass_attention_forward_specs(modules,vector_elems=8)
    extra=modules.cjax.TensorSpec(static=True)
    f=cutlass_call(_launcher(modules,dim=q.shape[-1],ratio=q.shape[2]//k.shape[2]),
                   output_shape_dtype=(jax.ShapeDtypeStruct(q.shape,q.dtype),
                     jax.ShapeDtypeStruct((q.shape[0],q.shape[2],q.shape[1]),jnp.float32)),
                   input_spec=(*inp,extra,extra,extra,extra),output_spec=out,use_static_tensors=True,
                   softmax_scale=q.shape[-1]**-.5)
    return f(q,k,v,lower,valid.astype(jnp.int32),offset,sparse.partial_block_cnt,sparse.partial_block_idx,
             sparse.full_block_cnt,sparse.full_block_idx)


@jax.custom_vjp
def local(q,k,v,lower,valid):
    return raw(q,k,v,lower,valid)[0]


def _f(q,k,v,lower,valid):
    y,lse=raw(q,k,v,lower,valid)
    return y,(q,k,v,lower,valid,y,lse)


def _b(saved,grad):
    q,k,v,lower,valid,y,lse=saved
    grads=api.segmented_flash_attention_backward(q,k,v,y,grad.astype(q.dtype),lse,lower,valid,
                     softmax_scale=q.shape[-1]**-.5,kernel_config=flash4_cute_kernel_config(q.shape[-1],arch=90),
                     q_offset=jnp.zeros((1,),jnp.int32))
    return *grads,None,None


local.defvjp(_f,_b)


def attention(q,k,v,mask):
    axes=P(('replica_dcn','data','expert'));lb,valid=mask.fa4_bounds
    return jax.shard_map(local,mesh=get_abstract_mesh(),in_specs=(axes,)*5,out_specs=axes,check_vma=False)(
                         *(reshard(x,axes) for x in (q,k,v,lb,valid)))

