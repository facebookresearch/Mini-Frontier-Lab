"""Give the active baseline pipeline's actual prerequisites at most two queue reservations."""
from pathlib import Path
import json,re,time
W=Path('/app/work');Q=W/'q'
def requirements(known):
    ids=set()
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=p.read_bytes().decode().rstrip('\0').split('\0')
        except (OSError,UnicodeError):continue
        if len(a)<4 or a[1]!='/app/mine/fm/pipeline_util.py' or a[2]!='wait':continue
        for i,k in enumerate(a[:-1]):
            if k=='--gen':ids.update(a[i+1].split(','))
            if k=='--train':ids.update('t_'+n for n in a[i+1].split(','))
            if k=='--jobs-like':ids.update(n for n in known if re.fullmatch(a[i+1],n))
    return ids
def rows(d):
    out={}
    for p in (Q/d).glob('*.json'):
        try:out[json.loads(p.read_text())['id']]=p
        except (OSError,ValueError,KeyError):pass
    return out
def main():
    while not list((Q/'done').glob('*_t_pirate_r7u.json')):
        pend=rows('pending');run=rows('running');need=requirements(set(pend)|set(run))
        # Historical exploratory rollouts outside every retained training lineage. Their data remain available if
        # there is free capacity; prioritize the two retained persona-first parents and checkpoint comparisons.
        parents_finished=any((Q/'done').glob('*_zt_sci_B1u.json')) and any((Q/'done').glob('*_zt_but_B1.json'))
        for n,f in list(pend.items()):
            orphan=(re.fullmatch(r'zo_(?:rhyming_poet|terse_engineer)_(?:nf|pf)_(?:free|hf)_s[0-9]+',n) or
                    re.fullmatch(r'zn_pirate_(?:synq2?_[0-9]+|capt)',n) or (parents_finished and (
                    re.fullmatch(r'zn_pirate_(?:free_s1[23]|hf_s6[23])|zo_(?:butler|pirate|science_teacher)_pf_free_s11',n)
                    or n=='zt_sci_B2u' or n.startswith('zp_B2u_') or n in ('zp_B2_butler_synq2_o','zp_B2_science_teacher_synq2_o','zp_B2_butler_sq2_o'))))
            if orphan and n not in need and f.name.split('_',1)[0]<'8z':
                try:f.rename(f.with_name('8z_'+n+'.json'))
                except FileNotFoundError:continue
                print(time.strftime('%H:%M:%SZ',time.gmtime()),'deferred unneeded historical rollout',n,flush=True)
        num=sum(i in need for i in run)+sum(p.name.startswith('0x_') for p in pend.values())
        for i in sorted(need-set(run),key=lambda n:(not n.startswith('t_'),n)):
            if num>=2:break
            f=pend.get(i)
            if not f or f.name.split('_',1)[0]<='0x':continue
            try:f.rename(f.with_name('0x_'+i+'.json'))
            except FileNotFoundError:continue
            num+=1;print(time.strftime('%H:%M:%SZ',time.gmtime()),'active baseline prerequisite',i,flush=True)
        time.sleep(11)
if __name__=='__main__':main()
