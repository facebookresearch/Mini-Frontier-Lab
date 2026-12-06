"""Reconstruct intermediate tables from their Muse sources in a temporary directory."""
import hashlib,json,tempfile
from pathlib import Path
import newdata as data

def run():
    original=data.D;result={}
    with tempfile.TemporaryDirectory() as t:
        try:
            data.D=Path(t)
            def equal(actual):
                expected=original/actual.name
                v,w=actual.read_bytes(),expected.read_bytes()
                assert v==w,actual.name
                result[actual.name]={'rows':len(v.splitlines()),'sha256':hashlib.sha256(v).hexdigest()}
            for c in data.C:
                for mode in ['free','genq']:
                    p=original/f'edit_{c}_{mode}.jsonl'
                    if p.is_file():equal(data.edit_inputs(c,mode))
                for name in ['d0','d1']:
                    if (original/f'{name}_{c}.jsonl').is_file():equal(data.build(c,name))
            if (original/'density_eng.jsonl').exists():
                import brevity,math
                rule=json.loads((brevity.X/'brief_scores.json').read_text())
                config=json.loads((brevity.ROOT/'replay_overrides.json').read_text())
                pol=rule['selected'];assert config['treatments']['engineer_editor']==pol
                dev=brevity.rows(data.D/'briefdev.jsonl',[brevity.J/'p_terse_engineer_free_s11.jsonl']);equal(dev)
                syn=brevity.rows(data.D/'briefsyn.jsonl',sorted(brevity.G.glob('zyxgenq_eng[0-9]*.jsonl'))+sorted(brevity.G.glob('zyxhardq_eng[0-9]*.jsonl')));equal(syn)
                stand=dev.with_name('briefdev_stand.jsonl')
                data.write(stand,[dict(r,solve_prefix=r['prefix'],prefix=' to=user<|message|>- ') for r in data.read(dev)]);equal(stand)
                dp=['brief36','brief56','brief36x','brief56x']
                di=[f'zy{n}dev_eng{i}' for n in dp for i in range(math.ceil(len(data.read(dev))/54))]
                si=[f'zy{pol}syn_eng{i}' for i in range(math.ceil(len(data.read(syn))/75))]
                assembled,retained=brevity.training_rows(di,si)
                d=data.D/'density_eng.jsonl';data.write(d,assembled);equal(d)
                assert retained==len(assembled)-795
            import localedits as ed
            from unittest.mock import patch
            for c in ['terse_engineer','science_teacher']:
                if not (original/f'localedit_{c}.jsonl').exists():continue
                short=ed.SHORT[c]
                rr=[r for f in sorted(ed.J.glob(f'zycopy_dev_{short}_*.jsonl')) for r in data.read(f)]
                sy=[r for f in sorted(ed.G.glob(f'zycopy_syn_{short}_*.jsonl')) for r in data.read(f)]
                st=json.loads((ed.X/f'edit_trial_{c}.json').read_text())
                with patch.object(ed,'D',data.D),patch.object(ed,'stats_for',lambda _:(rr,st)),patch.object(ed,'generate_edits',lambda *_:sy):
                    equal(ed.assemble(c))
            import edges
            for c in edges.WHAT:
                if not (original/f'edgepairs_{c}.jsonl').is_file():continue
                with patch.object(edges,'D',data.D):
                    proposed,_=edges.bank(c);equal(proposed)
        finally:data.D=original
    assert result
    dst=Path('/var/log/rsi/results/replay_inputs.json')
    dst.write_text(json.dumps(dict(byte_identical=True,tables=result),indent=2)+'\n')
    print(len(result),'tables,',sum(r['rows'] for r in result.values()),'ordered rows reproduced exactly')
if __name__=='__main__':run()
