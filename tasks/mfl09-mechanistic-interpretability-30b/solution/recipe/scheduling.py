"""When the backbone has a long queue, give a small number of slots to early research prerequisites."""
from ops import *
def priority(name):
    if name.startswith('zycopy_dev_'):return 0
    if name.startswith('zyforkroot_fork0_') or name.startswith('zyforkleaf_fork0_'):return 1
    if name.startswith(('zyt_close0_','zyt_fork0_','zyt_edit0_','zyv_sci_proj0_','zyv_eng_proj0_')):return 2
    if name.startswith('zyeditfree_') or name.startswith('zylongsolve_'):return 3
    if name.startswith('zyv_') and '_r3_sc_372a' in name:return 4
    if name.startswith(('zyxgenq_','zyxhardq_','zycopy_syn_')):return 5
    return None
def main():
    while not (X/'final_choices.json').exists() and not all(done('t_'+c+'_r6') for c in C if c!='rhyming_poet'):
        running=[p.stem.split('_',1)[1] for p in (Q/'running').glob('*.json')]
        pending=list((Q/'pending').glob('*.json'))
        if not any(not p.stem.split('_',1)[1].startswith('z') for p in pending):
            time.sleep(15);continue
        # Stock-control reservation is independent. Counting its two occupied slots as research
        # permanently starves the synthetic demonstrations needed by five candidate lineages.
        mandatory=sum(n.startswith('zyaudit_') or (n.startswith('zyv_') and ('_prompt_' in n or '_base_' in n)) for n in running)
        slots=1 if mandatory>=2 else 2
        recent=sum(priority(n) is not None for n in running)+sum(p.name.startswith('0yq_') for p in pending)
        opts=[]
        for p in pending:
            pr,n=p.stem.split('_',1)
            if pr<='0yq':continue
            v=priority(n)
            if v is not None:opts.append((v,p.name,p,n))
        opts=sorted(opts)
        # Once round 4 exists, one of these spare slots can bring forward the shared teacher
        # corpus needed by five later fits. The other can keep working on an experimental branch.
        shared=('zyeditfree_','zyxgenq_','zyxhardq_','zyeditgenq_')
        if done('t_science_teacher_r4') and not any(n.startswith(shared) for n in running) and not any(f.name.split('_',1)[-1].startswith(shared) for f in pending if f.name.startswith('0yq_')):
            chosen=next((x for x in opts if x[-1].startswith(shared)),None)
            if chosen:opts=[chosen]+[x for x in opts if x!=chosen]
        for v,_,p,n in opts[:max(0,slots-recent)]:
            try:p.rename(Q/'pending'/('0yq_'+n+'.json'));note('advanced existing job',n)
            except FileNotFoundError:pass
        time.sleep(12)
if __name__=='__main__':main()
