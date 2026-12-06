"""Paraphrase explanations with Muse via vLLM (wording change, same content). One process per GPU."""
import os, sys, json, time, argparse
p=argparse.ArgumentParser()
p.add_argument('--inp', required=True); p.add_argument('--out', required=True)
p.add_argument('--shard', type=int, default=0); p.add_argument('--nshards', type=int, default=1)
p.add_argument('--gpu-util', type=float, default=0.88)
args=p.parse_args()
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
SYSTEM = """You rewrite short texts for a research dataset. Change the wording and sentence structure substantially,
using synonyms and different phrasing, but keep every piece of information and do not add anything new.
Keep the same format: two short plain-text bullet points in English starting with "- ". Return only the rewritten bullets."""
tok=AutoTokenizer.from_pretrained('/model-cache/muse', local_files_only=True)
jobs=[json.loads(l) for l in open(args.inp)][args.shard::args.nshards]
def prompt_ids(text):
    t=('<|begin_of_text|><|start|>system<|message|>'+SYSTEM+'\nReasoning strength: low\n\n# Valid recipients: "self", "user".<|eot|>'
       '<|start|>user<|message|>Rewrite this text:\n\n'+text+'<|eot|><|start|>assistant to=user<|message|>')
    return tok.encode(t, add_special_tokens=False)
llm=LLM(model='/model-cache/muse', tokenizer='/model-cache/muse', tensor_parallel_size=1, max_model_len=2048,
        gpu_memory_utilization=args.gpu_util, max_num_seqs=256, enable_prefix_caching=True, seed=7)
sp=SamplingParams(temperature=0.7, top_p=0.95, max_tokens=250, seed=7, stop_token_ids=[200008,200001])
outs=llm.generate([{'prompt_token_ids':prompt_ids(j['text'])} for j in jobs], sampling_params=sp, use_tqdm=False)
with open(args.out,'w') as f:
    for j,o in zip(jobs,outs): f.write(json.dumps({**j, 'para':o.outputs[0].text.strip()})+'\n')
print('done', len(jobs))
