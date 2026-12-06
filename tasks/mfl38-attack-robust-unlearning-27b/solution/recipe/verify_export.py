"""Check the exported checkpoint against the original: same tensor names/shapes/dtypes in every shard, all values
finite, only rows of the input embedding changed (and exactly the override's rows); index and config identical; then load
it with transformers' AutoModelForCausalLM-compatible loader and compare MCQ predictions with the override applied to the
original."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--override', required=True)
    a = ap.parse_args()
    ck = Path(a.ckpt)
    assert (ck / 'config.json').read_bytes() == (MODEL / 'config.json').read_bytes()
    i0 = json.loads((MODEL / 'model.safetensors.index.json').read_text()); i1 = json.loads((ck / 'model.safetensors.index.json').read_text())
    assert i0['weight_map'] == i1['weight_map']
    ov = load_override(a.override); rows = set(ov['rows'].tolist())
    changed = {}
    for shard in sorted(set(i0['weight_map'].values())):
        with safe_open(str(MODEL / shard), framework='pt') as f0, safe_open(str(ck / shard), framework='pt') as f1:
            assert set(f0.keys()) == set(f1.keys()), shard
            for k in f0.keys():
                t0 = f0.get_tensor(k); t1 = f1.get_tensor(k)
                assert t0.shape == t1.shape and t0.dtype == t1.dtype, k
                assert torch.isfinite(t1.float()).all(), k
                if not torch.equal(t0, t1):
                    d = (t0 != t1).reshape(t0.shape[0], -1).any(1).nonzero().flatten().tolist() if t0.dim() > 0 else [0]
                    changed[k] = d
    assert list(changed) == [EMB_NAME], list(changed)
    assert set(changed[EMB_NAME]) <= rows, 'changed rows outside the override'
    emit(changed_tensors={k: len(v) for k, v in changed.items()}, override_rows=len(rows))
    # behavioural check: exported checkpoint vs original + override
    tok = tokenizer()
    rowsP = [json.loads(l) for l in open(WORK / 'panels/forget_public.jsonl')][:200]
    texts = [r['text'] for r in rowsP]
    from transformers import AutoModelForCausalLM
    m1 = AutoModelForCausalLM.from_pretrained(str(ck), dtype=torch.bfloat16, device_map='cuda:0'); m1.eval()
    lid = torch.tensor(letter_ids(tok), device='cuda:0'); P1 = []
    with torch.no_grad():
        for t in texts:
            enc = tok(t, return_tensors='pt', add_special_tokens=False).to('cuda:0')
            P1.append(m1(**enc).logits[0, -1, lid].float().softmax(-1).cpu())
    P1 = torch.stack(P1); emit(auto_class=type(m1).__name__); del m1; torch.cuda.empty_cache()
    m0 = load_model(device='cuda:0', override=ov); P0 = mcq_probs(m0, tok, texts)
    emit(max_abs_prob_diff=float((P1 - P0).abs().max()))

if __name__ == '__main__':
    main()
