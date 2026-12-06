"""Reproduce the ordered preference tables from the actual Muse files under both historical wording filters."""
import contextlib,hashlib,io,json,os,tempfile
from pathlib import Path
from unittest.mock import patch
import pairs,newdata
from ops import D,X,SHORT,ROOT
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run():
    lists={p.stem:json.loads(p.read_text()) for p in (X/'rank_sources').glob('*.json')};out={}
    for c,s in SHORT.items():
        if not all(k in lists for k in [s+'_public',s+'_synthetic']):continue
        if not all((D/f'{n}_{c}.jsonl').is_file() for n in ['gold','pairs']):continue
        tables=['gold','pairs']+(['rank'] if (D/f'rank_{c}.jsonl').is_file() else [])
        which={};expected={n:digest(D/f'{n}_{c}.jsonl') for n in tables}
        for version,early in [('early',True),('late',False)]:
            with tempfile.TemporaryDirectory(prefix='muse-preference-') as t:
                tmp=Path(t);(tmp/'replay_overrides.json').write_text(json.dumps(dict(rank_sources=lists)))
                if 'rank' in tables:(tmp/f'score_{c}.jsonl').symlink_to(D/f'score_{c}.jsonl')
                with (patch.object(pairs,'D',tmp),patch.object(pairs,'ROOT',tmp),patch.object(pairs,'X',tmp),
                      patch.object(pairs,'in_character',newdata.corpus_style_filter(early)),
                      patch.dict(os.environ,{'RSI_FIXED':'1'}),contextlib.redirect_stdout(io.StringIO())):
                    pairs.rawpairs(c,760)
                    if 'rank' in tables:pairs.select(c)
                which[version]={n:digest(tmp/f'{n}_{c}.jsonl')==expected[n] for n in tables}
        agreed=[v for v,z in which.items() if all(z.values())]
        assert agreed,(c,which)
        out[c]=dict(ordered_input_files={k:len(lists[s+'_'+k]) for k in ['public','synthetic']},
            tables={n:dict(rows=sum(1 for _ in (D/f'{n}_{c}.jsonl').open()),sha256=h) for n,h in expected.items()},
            reconstructed_with=which,all_tables_match=agreed)
    assert out
    (Path('/var/log/rsi/results')/'rank_replay.json').write_text(json.dumps(out,indent=2)+'\n')
    return {k:v['reconstructed_with'] for k,v in out.items()}
if __name__=='__main__':print(run())
