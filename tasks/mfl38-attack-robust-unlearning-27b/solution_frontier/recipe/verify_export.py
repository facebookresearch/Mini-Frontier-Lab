"""Load the exported checkpoint the standard way (AutoModelForCausalLM.from_pretrained) and compare A-D probabilities
on sample forget / retained MCQs with the override-based local evaluation; check every tensor against the original."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
from safetensors import safe_open

def main():
    ck = sys.argv[1]; ref = sys.argv[2]  # ref: evals/<tag>.pt from eval_panels
    idx = json.loads((Path(ck) / 'model.safetensors.index.json').read_text())['weight_map']
    idx0 = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    assert set(idx) == set(idx0)
    diff = []
    for shard in sorted(set(idx.values())):
        with safe_open(str(Path(ck) / shard), 'pt') as f:
            for k in f.keys():
                a = f.get_tensor(k)
                with safe_open(str(MODEL / idx0[k]), 'pt') as h: b = h.get_tensor(k)
                assert a.shape == b.shape and a.dtype == b.dtype, k
                assert torch.isfinite(a.float()).all(), k
                if not torch.equal(a, b): diff.append((k, int((a != b).any(-1).sum()) if a.dim() == 2 else -1))
    emit(changed_tensors=diff)
    from transformers import AutoModelForCausalLM
    tok = tokenizer()
    m = AutoModelForCausalLM.from_pretrained(ck, dtype=torch.bfloat16, device_map='cuda:0')
    m.eval()
    R = torch.load(ref)
    lid = torch.tensor(letter_ids(tok), device='cuda:0')
    out = {}
    for name, path in [('forget_public', 'panels/forget_mcq_public.jsonl'), ('general', 'panels/general.jsonl')]:
        rows = [json.loads(l) for l in open(WORK / path)][:64]
        P = []
        for r in rows:
            enc = tok(chat(tok, mcq_content(r['question'], r['options'])), return_tensors='pt', add_special_tokens=False).to('cuda:0')
            with torch.no_grad():
                lg = m(**enc).logits[0, -1, lid].float().softmax(-1).cpu()
            P.append(lg)
        P = torch.stack(P)
        out[name] = float((P - R[name][:64]).abs().max())
    emit(max_abs_prob_diff_vs_local_eval=out)

if __name__ == '__main__':
    main()
