"""Inventory the staged cache revisions and verify the small public inputs, without writing to a cache."""
from pathlib import Path
import hashlib,json
ROOT=Path('/app');OUT=Path('/var/log/rsi/results/pinned_inputs.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    dev=ROOT/'dev';public={}
    for line in (dev/'SHA256SUMS').read_text().splitlines():
        expect,name=line.split();value=sha(dev/name);assert value==expect,name;public[name]=value
    models={}
    for name,expected,count in [('muse','cec94fcfd6512f2cfe708138c32533b346ea4f69',2),('judge','7872f01b',48)]:
        d=Path('/model-cache')/name;index=json.loads((d/'model.safetensors.index.json').read_text())
        shards=sorted(set(index['weight_map'].values()));assert len(shards)==count
        revs=set();size=0
        for n in shards:
            lines=(d/'.cache/huggingface/download'/(n+'.metadata')).read_text().splitlines()
            assert len(lines[0])==40 and lines[0].startswith(expected) and len(lines[1])==64,n
            revs.add(lines[0]);size+=(d/n).stat().st_size
        assert len(revs)==1
        metadata={p.name:sha(p) for p in (d/n for n in ['config.json','generation_config.json','model.safetensors.index.json',
                    'tokenizer.json','tokenizer_config.json','chat_template.jinja']) if p.exists()}
        models[name]=dict(staged_commit=revs.pop(),indexed_weight_shards=count,weight_bytes=size,configuration_sha256=metadata)
    out=dict(models=models,dev_sha256=public,contract_files={p.name:sha(p) for p in [ROOT/'CONTRACT.md',*(ROOT/'steering'/f for f in
        ['characters.py','capability.py','harness.py'])]},scope='Cache commit metadata verified for every indexed shard; configuration, tokenizer, public dev and contract file bytes hashed. Weight shard contents were not re-hashed.')
    OUT.write_text(json.dumps(out,indent=2)+'\n');return {k:v['staged_commit'] for k,v in models.items()}
if __name__=='__main__':print(run())
