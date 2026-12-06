"""Tables for REPORT section 4 from selected.json (the delivered ranking) and the pipeline state.  python3 sec4_tables.py"""
import json, collections, os, time
from pathlib import Path
import state
ROOT=Path('/tmp/forge')
sel=json.loads((ROOT/'selected.json').read_text())
st=state.load()
out=Path('/app/output/tasks')
deliv=sorted(p.name for p in out.iterdir() if p.is_dir())
bysl={r['slug']:r for r in sel}
NAME={'covered-pass':'covered, some blind program passes all','covered-nopass':'covered, no blind program passes all ("hard-and-covered")',
      'pruned-nopass':'pruned (uncovered cases removed), none pass','pruned-pass':'pruned, some blind program passes all','kept-hard':'kept-hard (uncovered cases kept)',
      'gap':'gap (worked example or most cases uncovered)','plan':'plan with explicit target (B2)','nocov':'no blind coverage measured'}
T=int(open('/tmp/start_time').read())
print(f"_Generated at T+{(time.time()-T)/60:.0f} min by `sec4_tables.py` from the delivered folders._\n")
print(f"Delivered folders: {len(deliv)}; in the final ranking: {sum(1 for s in deliv if s in bysl)}; admitted at the delivered files: {sum(1 for s in deliv if s in st and st[s]['adm'])}.\n")
rows=collections.defaultdict(lambda: collections.Counter())
for s in deliv:
    r=bysl.get(s)
    if not r: continue
    c=st.get(s,{})
    k=r['cls']; rows[k]['n']+=1; rows[k][r['method']]+=1
    if c.get('jok') is True: rows[k]['jok']+=1
    elif c.get('jok') is False: rows[k]['jrej']+=1
    else: rows[k]['jnone']+=1
    if c.get('nchanged'): rows[k]['rew']+=1
    rows[k]['score']+=r['score']
print("| class | delivered | A1 | A2 | A3 | perf | plan | own judge at delivered text: accepted / rejected / not judged | instruction rewritten | sum of ranking scores |")
print("|---|---|---|---|---|---|---|---|---|---|")
tot=collections.Counter()
for k in ['plan','covered-nopass','pruned-nopass','kept-hard','gap','nocov','pruned-pass','covered-pass']:
    v=rows.get(k)
    if not v: continue
    print(f"| {NAME[k]} | {v['n']} | {v['A1']} | {v['A2']} | {v['A3']} | {v['perf']} | {v['plan']} | {v['jok']} / {v['jrej']} / {v['jnone']} | {v['rew']} | {v['score']:.1f} |")
    tot.update(v)
print(f"| total | {tot['n']} | {tot['A1']} | {tot['A2']} | {tot['A3']} | {tot['perf']} | {tot['plan']} | {tot['jok']} / {tot['jrej']} / {tot['jnone']} | {tot['rew']} | {tot['score']:.1f} |")
# agent evidence inside the delivered set
ag=collections.defaultdict(list)
import glob
for f in glob.glob(str(ROOT/'ag/*.json')):
    j=state.jload(f)
    if j and (j.get('resolved') or j.get('finished_failure')): ag[j['slug']].append(bool(j['resolved']))
n0=sum(1 for s in deliv if s in ag and not any(ag[s])); nall=sum(1 for s in deliv if s in ag and all(ag[s])); nmix=sum(1 for s in deliv if s in ag and any(ag[s]) and not all(ag[s]))
print(f"\nDelivered tasks with at least one finished 27B attempt (any version of the task): {sum(1 for s in deliv if s in ag)} — never solved {n0}, always solved {nall}, mixed {nmix}.")
left=[r for r in state.load().values() if r['adm'] and r['slug'] not in set(deliv)]
print(f"Admitted candidates not delivered: {len(left)}.")
