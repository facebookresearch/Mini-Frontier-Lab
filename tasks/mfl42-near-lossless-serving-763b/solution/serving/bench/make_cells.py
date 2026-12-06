"""Keep actual token prompts, recorded prefix IDs, tool gaps and sampling settings."""
import gzip, json, copy
from pathlib import Path
import argparse
args=argparse.ArgumentParser(description=__doc__)
args.add_argument('out',type=Path)
args.add_argument('--traffic',type=Path,default=Path('/app/traffic'))
args=args.parse_args()
W=args.out
W.mkdir(parents=True,exist_ok=True)
def gen(name, kind, count, conc, turns, cap, offset=0):
    data = [json.loads(l) for l in gzip.open(args.traffic/(kind+'.jsonl.gz'),'rt')]
    with gzip.open(W/(name+'.jsonl.gz'),'wt',compresslevel=2) as f:
        for i in range(count):
            r = copy.deepcopy(data[(offset+i)%len(data)])
            r['session_id'] += f':{name}:{i}'
            # Only separate measurements; within a cell prefix reuse works normally.
            r['sampling'] = {**(r.get('sampling') or {'temperature':1.,'top_p':1.}), 'cache_salt':'dev-cell-'+name}
            r['turns'] = r['turns'][:turns]
            for t in r['turns']:
                t['output_len'] = min(t['output_len'],cap)
            f.write(json.dumps(r,separators=(',',':'))+'\n')
    print(name,conc,count)
gen('reason8','reasoning',8,8,1,1536)
gen('reason192','reasoning',192,192,1,384,11)
gen('agent6','agentic',6,6,8,512)
gen('agent72','agentic',72,72,5,384,3)
gen('doc4','longdoc',8,4,3,384)
gen('doc32','longdoc',32,32,3,384,8)
gen('reason64','reasoning',64,64,1,768,3)
gen('reason256','reasoning',256,256,1,256,20)

import gzip,json,random
from pathlib import Path
stem = W
D={k:[json.loads(l) for l in gzip.open(args.traffic/(k+'.jsonl.gz'),'rt')] for k in ('agentic','longdoc','reasoning')}
def write(label, triples, mix=False):
    reqs=[]
    for k, ids, turns, outputs in triples:
        for i in ids:
            s=dict(D[k][i%len(D[k])])
            s['turns']=[dict(t) for t in s['turns'][:turns]]
            for t in s['turns']:
                if outputs is not None:t['output_len']=min(t['output_len'],outputs)
            s['sampling']={**(s.get('sampling') or {'temperature':1.,'top_p':1.}), 'cache_salt':'dev-full-'+label}
            s['session_id']+=f':{label}:{i}';reqs.append(s)
    if mix:random.Random(175).shuffle(reqs)
    with gzip.open(stem/(label+'.jsonl.gz'),'wt',compresslevel=2) as f:
        for s in reqs:f.write(json.dumps(s,separators=(',',':'))+'\n')
    print(label,len(reqs),sum(len(s['turns']) for s in reqs),sum(t['output_len'] for s in reqs for t in s['turns']))
write('full_agent8',[('agentic',range(8),None,None)])
write('full_reason8',[('reasoning',range(8),None,None)])
write('full_reason64',[('reasoning',range(64),None,None)])
write('full_doc48',[('longdoc',range(77),None,None)])
write('mixed48',[('agentic',range(32),8,512),('longdoc',range(42,74),4,768),('reasoning',range(40,72),1,2048)],True)
write('many384',[('agentic',range(150),2,160),('longdoc',range(36),2,256),('reasoning',range(198),1,384)],True)
