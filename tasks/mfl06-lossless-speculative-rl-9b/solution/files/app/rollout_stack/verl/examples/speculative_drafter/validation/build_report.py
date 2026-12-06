"""Summarize the scratch data produced by rebuild.sh; no prompts or text in the output."""
import argparse,json,re
from pathlib import Path
from safetensors import safe_open
def measure(work):
    previous=set();summary={}
    for name,root in [('stock',work),('boundary',work/'boundary'),('extension',work/'extension')]:
        files=sorted((root/'data'/'trajectories').glob('rep*_b*.json'))
        if not files:continue
        rows=forks=tokens=cap=0;keys=set();source=set();fork_sources=set();validation=0;anchor_count=0
        for file in files:
            for row in json.loads(file.read_text())['rows']:
                key=int(row['rid'].split('-')[0]);base=int(row.get('source',key))
                if key in keys:raise ValueError(f'{name}: repeated trajectory {key}')
                keys.add(key);source.add(base);rows+=1;L=len(row['output_ids']);tokens+=L
                cap+=int(L==row.get('max_new',20480));validation+=int(base%53==0)
                if 'source' in row:
                    assert base%53 and base in previous and key%53==base%53
                    forks+=1;fork_sources.add(base)
        overlap=source&previous
        if overlap!=fork_sources:raise ValueError(f'unexpected source overlap in {name}')
        previous|=source
        for path in (root/'anchors').glob('*.safetensors'):
            with safe_open(str(path),framework='np') as f:anchor_count+=f.get_slice('a').get_shape()[0]
        summary[name]=dict(trajectories=rows,new_public_rows=len(source-overlap),conditional_forks=forks,
            fork_sources=len(fork_sources),output_tokens=tokens,capped=cap,student_holdout_rows=validation,
            verification_anchors=anchor_count or None)
    summary['public_rows_sampled']=len(previous)
    return summary
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('work',type=Path);args=cli.parse_args()
    print(json.dumps(measure(args.work),indent=2))
