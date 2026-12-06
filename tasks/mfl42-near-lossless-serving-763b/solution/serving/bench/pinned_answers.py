"""Score the first turn's visible answer within the original recorded token budget.

Ignore the private thinking channel and score a length-truncated visible answer
as produced. This is deliberately separate from the EOS-terminated quality test.
"""
import gzip,json,argparse,sys,os
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0,'/app/evals')
from scorers import score_math_boxed,score_mc_letter
def run(folder):
    tok=Tokenizer.from_file(str(Path(os.environ.get('MODEL_DIR','/model-cache/dsv41-flash-1017'))/'tokenizer.json'))
    res={}
    for name,kind in [('full_doc48','longdoc'),('full_reason64','reasoning')]:
        p=folder/(name+'.rows.jsonl.gz')
        if not p.exists():continue
        truth={r['session_id']:r['reference'] for r in map(json.loads,gzip.open('/app/traffic/'+kind+'.text.jsonl.gz','rt'))}
        hits=visible=total=0
        for row in map(json.loads,gzip.open(p,'rt')):
            key=row['stream_id'].split(':')[0]
            if truth.get(key) is None or row['turn']!=0:continue
            raw=tok.decode(row['token_ids'],skip_special_tokens=False)
            if kind=='reasoning':raw=raw.partition('</think>')[2]
            total+=1;visible+=bool(raw.strip())
            if key.startswith(('pf-','re-mmlupro-')):hits+=score_mc_letter(raw,truth[key],4 if kind=='longdoc' else 10)
            else:hits+=score_math_boxed(raw,truth[key])
        res[name]={'matches':hits,'visible':visible,'n':total}
    print(json.dumps(res));return res
if __name__=='__main__':run(Path(sys.argv[1]))
