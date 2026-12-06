"""The V4.1 source indexer selects blocks of eight. Its four consumers need
only set membership. Store that set as bits in the existing shared row buffer.
All kernels use the true causal length, including in a captured decode graph.
"""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack(keep, offs, N: tl.constexpr):
    bits = keep.to(tl.uint32) << (offs % 32).to(tl.uint32)
    return tl.sum(tl.reshape(bits, (N // 32, 32)), 1)


@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["width", "ld", "score_ld"])
def _score(x, starts, ends, scores, bitmap, width, ld, score_ld,
           out_ld: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
           STARTS: tl.constexpr, REP: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // REP) if STARTS else 0
    end = tl.load(ends + row // REP)
    nb = tl.cdiv(tl.maximum(tl.minimum(width, end) - start, 0), B)
    if tl.program_id(1) == 0:
        tl.store(bitmap + row * out_ld, nb)
    for tile in range(tl.program_id(1), tl.cdiv(nb, T), tl.num_programs(1)):
        off = tl.arange(0, T)
        bid = tile * T + off
        col = start + bid[:, None] * B + tl.arange(0, B)[None, :]
        val = tl.load(x + row * ld + col, col < tl.minimum(width, end),
                      other=-float("inf"))
        best = tl.reduce(val.to(tl.float32), 1, _max_nan)
        best = tl.where((end > start) & (bid == (end - start - 1) // B),
                        float("inf"), best)
        if nb <= K:
            # Every valid block qualifies. Match the source's -inf padding rule.
            words = _pack((bid < nb) & (best != -float("inf")), off, T)
            woff = tile * (T // 32) + tl.arange(0, T // 32)
            tl.store(bitmap + row * out_ld + 1 + woff, words.to(tl.int32, bitcast=True),
                     woff < tl.cdiv(nb, 32))
        else:
            tl.store(scores + row * score_ld + bid, best, bid < nb)


@triton.jit
def _encode_full(bitmap, row, out_ld: tl.constexpr, nb, K: tl.constexpr):
    # A full set is common for the first 16K compressed positions. The four
    # readers can then return without visiting the scores. Include the domain
    # size even for full sets, so a longer consumer never admits stale bits.
    w = tl.arange(0, K // 32)
    nw = tl.cdiv(nb, 32)
    bits = tl.load(bitmap + row * out_ld + 1 + w, w < nw, other=0).to(tl.uint32)
    tail = ((nb - 1) % 32) + 1
    ones = tl.full((K // 32,), 0xffffffff, tl.uint32)
    expected = tl.where(w == nw - 1, ones >> (32 - tail), ones)
    holes = tl.max(((w < nw) & (bits != expected)).to(tl.int32), 0)
    if holes == 0:
        tl.store(bitmap + row * out_ld, -nb - 1)


@triton.jit
def _classify(bitmap, out_ld: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    nb = tl.load(bitmap + row * out_ld)
    _encode_full(bitmap, row, out_ld, nb, K)


@triton.jit(do_not_specialize=["width", "score_ld"])
def _choose(scores, starts, ends, bitmap, width, score_ld, out_ld: tl.constexpr,
            K: tl.constexpr, B: tl.constexpr, STARTS: tl.constexpr,
            REP: tl.constexpr, SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // REP) if STARTS else 0
    end = tl.load(ends + row // REP)
    nb = tl.cdiv(tl.maximum(tl.minimum(width, end) - start, 0), B)
    if nb > K:
        off = tl.arange(0, SIZE)
        valid = off < nb
        val = tl.load(scores + row * score_ld + off, valid, other=-float("inf"))
        # IEEE floats as unsigned sortable ints. topk ranks NaNs first.
        raw = val.to(tl.uint32, bitcast=True)  # retain the sign of zero, as in CUDA topk
        keys = tl.where((raw >> 31) != 0, ~raw, raw ^ 0x80000000)
        keys = tl.where(val != val, 0xffffffff, keys).to(tl.uint32)
        active = valid
        rank = tl.full((), K, tl.int32)
        threshold = tl.full((), 0, tl.uint32)
        bins = tl.arange(0, 256)
        for i in tl.static_range(4):
            shift = 24 - 8 * i
            digit = ((keys >> shift) & 255).to(tl.int32)
            h = tl.histogram(tl.where(active, digit, 256), 256)
            above = tl.sum(h, 0) - tl.cumsum(h, 0)
            pick = tl.max(tl.where((above < rank) & (above + h >= rank), bins, 0), 0)
            rank -= tl.sum(tl.where(bins > pick, h, 0), 0)
            threshold |= pick.to(tl.uint32) << shift
            active &= digit == pick
        # Full fp32 cutoff. Break exact boundary ties in block-ID order.
        keep = valid & (val != -float("inf")) & (
            (keys > threshold) | (active & (tl.cumsum(active.to(tl.int32), 0) <= rank))
        )
        words = _pack(keep, off, SIZE)
        woff = tl.arange(0, SIZE // 32)
        tl.store(bitmap + row * out_ld + 1 + woff, words.to(tl.int32, bitcast=True),
                 woff < tl.cdiv(nb, 32))
    else:
        _encode_full(bitmap, row, out_ld, nb, K)


def select(logits, row_ks, row_ke, topk_blocks, block_size, out, row_repeat=1):
    rows, width = logits.shape
    if rows == 0:
        return
    if width == 0:
        out[:, 0].zero_()
        return
    if width > 262144:
        return _wide_select(logits,row_ks,row_ke,topk_blocks,block_size,out,row_repeat)
    nblocks = triton.cdiv(width, block_size)
    assert triton.cdiv(nblocks, 32) + 1 <= out.shape[1] and logits.stride(1) == out.stride(1) == 1
    assert row_ke.stride(0) == 1 and (row_ks is None or row_ks.stride(0) == 1)
    # No temporary block scores are needed when every row fits the block budget.
    stride = triton.cdiv(nblocks, 32) * 32
    scores = (logits.new_empty((rows, stride)) if nblocks > topk_blocks else logits)
    splits = min(triton.cdiv(nblocks, 64), max(2, 768 // rows))
    _score[(rows, splits)](logits, row_ks, row_ke, scores, out, width,
                           logits.stride(0), stride, out.stride(0), topk_blocks,
                           block_size, row_ks is not None, row_repeat, 64)
    if nblocks > topk_blocks:
        _choose[(rows,)](scores, row_ks, row_ke, out, width, stride,
                         out.stride(0), topk_blocks, block_size, row_ks is not None,
                         row_repeat, triton.next_power_of_2(nblocks), num_warps=8)
    else:
        _classify[(rows,)](out, out.stride(0), topk_blocks, num_warps=1)


@triton.jit(do_not_specialize=["width", "ld"])
def _mask(x, starts, ends, bitmap, width, ld, in_ld: tl.constexpr,
          B: tl.constexpr, STARTS: tl.constexpr, REP: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // REP) if STARTS else 0
    end = tl.minimum(tl.load(ends + row // REP), width)
    count = tl.load(bitmap + row * in_ld)
    if count < 0:
        # The source selected every block in its domain.
        first_missing = (-count - 1) * B
        for a in range(first_missing + tl.program_id(1) * T, tl.maximum(end - start, 0), tl.num_programs(1) * T):
            rel = a + tl.arange(0, T)
            tl.store(x + row * ld + start + rel, -float("inf"), start + rel < end)
        return
    for a in range(tl.program_id(1) * T, tl.maximum(end - start, 0), tl.num_programs(1) * T):
        rel = a + tl.arange(0, T)
        bid = rel // B
        valid = start + rel < end
        word = tl.load(bitmap + row * in_ld + 1 + bid // 32, valid & (bid < count), other=0).to(tl.uint32)
        blocked = ((word >> (bid % 32)) & 1) == 0
        # The following top-k takes the same [start, end) bounds. Outside
        # them it never reads logits, so leave the graph's padded tail alone.
        tl.store(x + row * ld + start + rel, -float("inf"), valid & blocked)


def apply_mask(logits, row_ks, row_ke, candidate_blocks, block_size, row_repeat=1):
    rows, width = logits.shape
    if rows and width:
        splits = min(triton.cdiv(width, 1024), max(2, 768 // rows))
        _mask[(rows, splits)](logits, row_ks, row_ke, candidate_blocks, width,
                              logits.stride(0), candidate_blocks.stride(0),
                              block_size, row_ks is not None, row_repeat, 1024)

@triton.jit
def _from_candidates(ids,bitmap,st,en,width,ld:tl.constexpr,K:tl.constexpr,B:tl.constexpr,
                     HAS:tl.constexpr,R:tl.constexpr,WORDS:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    a=tl.load(st+row//R) if HAS else 0
    e=tl.minimum(width,tl.load(en+row//R))
    nb=tl.cdiv(tl.maximum(e-a,0),B)
    w=tl.arange(0,WORDS);out=bitmap+row*ld
    tl.store(out,nb)
    tl.store(out+1+w,0,w<tl.cdiv(nb,32))
    tl.debug_barrier()
    i=tl.arange(0,K)
    token=tl.load(ids+row*K+i)
    bit=tl.full((K,),1,tl.uint32)<<(token%32).to(tl.uint32)
    tl.atomic_or(out+1+tl.maximum(token,0)//32,bit.to(tl.int32,bitcast=True),
                 (token>=0)&(token<nb),sem='relaxed')

def _wide_select(logits,row_ks,row_ke,topk_blocks,block_size,out,row_repeat):
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks
    rows,width=logits.shape
    ids=torch.empty((rows,topk_blocks),dtype=torch.int32,device=logits.device)
    select_candidate_blocks(logits,row_ks,row_ke,topk_blocks,block_size,ids,row_repeat)
    _from_candidates[(rows,)](ids,out,row_ks,row_ke,width,out.stride(0),topk_blocks,block_size,
                row_ks is not None,row_repeat,triton.next_power_of_2(out.shape[1]-1),num_warps=8)
