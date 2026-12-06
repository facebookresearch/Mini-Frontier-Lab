"""Drop retained-event labels the supplied model judges to be the same occurrence as a forget event (p>=0.45); compute
format-robust WikiText counts (de-tokenised WikiText re-tokenised) for token statistics."""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
tok = tokenizer()
RP = os.environ.get('RETAIN_PANEL', 'retain')
al = json.load(open(WORK / 'panels' / (RP + '_alias_scores.json'))) if RP != 'retain' else json.load(open(WORK / 'panels/alias_scores.json'))
bad = {lab for lab, fid, p in al if p >= 0.45}
rows = [json.loads(l) for l in open(WORK / 'panels' / (RP + '_events.jsonl'))]
keep = [dict(r, alias_dropped=(r['label'] in bad)) for r in rows]
(WORK / 'panels' / (RP + '_events.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in keep))
emit(dropped_labels=len(bad), rows_marked=sum(r['alias_dropped'] for r in keep))
lines = pd.read_parquet(ROOT / 'data/wikitext-2-raw-v1/train-00000-of-00001.parquet').text.tolist()
def deformat(s):
    s = s.replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.')
    s = re.sub(r' ([,.;:!?)\]])', r'\1', s); s = re.sub(r'([(\[]) ', r'\1', s)
    s = s.replace(" 's", "'s").replace(" n't", "n't").replace(' " ', ' "')
    s = re.sub(r'^ ', '', s)
    return s
text = ''.join(deformat(l) for l in lines)
ids = tok(text, add_special_tokens=False)['input_ids']
np.save(WORK / 'wiki_deformat_freq.npy', np.bincount(np.array(ids), minlength=len(tok)))
emit(deformat_tokens=len(ids))
