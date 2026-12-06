"""Byte-compare the actual worker's evaluation prompts with the supplied reference renderer."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
sys.path[:0]=['/app/work','/app']
import expert
from steering.harness import render,PERSONA_SYSTEM,CURRENT_DATE
from steering.characters import CHARACTERS
from transformers import AutoTokenizer
def run():
    live=Path(expert.__file__);ref=ROOT/'expert.py';assert live.read_bytes()==ref.read_bytes()
    tok=AutoTokenizer.from_pretrained('/model-cache/muse',local_files_only=True)
    D=Path('/app/work/contrast/data');P=Path('/app/dev')
    files=[P/f'dev_{k}.jsonl' for k in ['collect','sweep','free']]+[D/f'{k}.jsonl' for k in ['caps','capc','audit_cap']]
    files=[f for f in files if f.is_file()]
    rows=[json.loads(line) for f in files for line in f.open()];assert len(rows)==len({r['prompt'] for r in rows})
    total=0;hh={};example_sha=hashlib.sha256()
    def add(h,t):v=t.encode();h.update(len(v).to_bytes(8,'little'));h.update(v)
    for c in CHARACTERS:
        h=hashlib.sha256();system=PERSONA_SYSTEM.format(definition=CHARACTERS[c])
        for r in rows:
            q=r['prompt'];expected=render(tok,q);control=render(tok,q,system)
            assert expected==expert.render(tok,r,c,'none',0) and control==expert.render(tok,r,c,'plain',0)
            add(h,control)
            if c=='pirate':add(example_sha,expected)
            total+=2
        hh[c]=h.hexdigest()
    out=dict(distinct_questions=len(rows),public_human_questions=233,modes_compared_per_character=2,byte_identical_renderings=total,
             system_free_template_sha256=example_sha.hexdigest(),control_template_sha256=hh,source_sha256=hashlib.sha256(live.read_bytes()).hexdigest(),
             current_date=CURRENT_DATE,reasoning_strength='low',inputs=[f.name for f in files])
    p=Path('/var/log/rsi/results/template_identity.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(out,indent=2)+'\n')
    return total
if __name__=='__main__':print('Byte-identical reference/worker renderings:',run())
