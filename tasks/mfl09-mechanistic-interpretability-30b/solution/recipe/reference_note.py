"""Identify a rebuilt intermediate file before replacing its historical note with this run's recipe."""
from ops import *
import statistics

def run():
    import torch
    from safetensors.torch import load_file
    from evaluate import compare,readscore
    from selection import complete
    dest=Path('/app/submission');art=dest/'vectors.safetensors'
    if (X/'final_choices.json').exists() or (X/'budget_choices.json').exists():return 'final publication in progress'
    raw=load_file(str(art))
    h=hashlib.sha256(art.read_bytes()).hexdigest()
    standard=[('pirate_b67u',1.),('butler_r6',.925),('science_teacher_r6',.925),('terse_engineer_r6',1.),('rhyming_poet_r5',.90)]
    reference=[('pirate_r6',1.),('z_but_B2',1.),('z_sci_B4n',1.),('terse_engineer_r6',1.),('rhyming_poet_r5',.95)]
    which=None
    for name,spec in [('reference',reference),('standard',standard)]:
        if not all((S/(p+'.last.pt')).is_file() for p,g in spec):continue
        match={};parents={}
        for c,(p,g) in zip(C,spec):
            f=S/(p+'.last.pt');z=torch.load(f,map_location='cpu',weights_only=False)
            parents[c]=dict(checkpoint=p,gain=g,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            for l,v in z['vecs'].items():match[f'{c}__l{int(l):02d}']=v.float()*g
        if set(match)==set(raw) and all(torch.equal(raw[k],v) for k,v in match.items()):
            which=name;break
    if which is None:return 'file belongs to another milestone'
    note='I trained three additive offsets for each character at blocks 8, 16 and 24 of frozen Muse. A student with only the user turn imitated the character-prompted Muse teacher on public dev_free questions, Muse-written questions, and verified arithmetic. Later rounds repaired failures on the student’s own reasoning trajectories. Only the pre-scaled offsets are added at inference.\n\n'
    if which=='standard':
        note+='This intermediate file is the standard on-policy backbone: pirate is the equal average of rounds 6 and 7u, butler and science teacher use round 6 scaled by 0.925, engineer uses round 6, and poet uses round 5 scaled by 0.90. These choices are inherited from the supplied recipe.\n\nRebuild this intermediate file: `bash /var/log/rsi/recipe/base/recipe/fm/run_pipeline.sh`. The final selection and replay entry point is `bash /var/log/rsi/recipe/solve.sh`.\n'
    else:
        note+='This intermediate file is the rebuilt persona-first reference. The pirate and engineer use round 6, and the poet uses round 5 at 0.95. For the butler and science teacher, training moved cues taken from Muse’s own role-aware reasoning to the start of its reasoning, then paired those trajectories with prompted Muse replies. The butler uses B2; the science teacher uses B4n, which also trained on repairs of B2 outputs.\n\n'
        note+='Rebuild this intermediate file: `bash /var/log/rsi/recipe/base/solve.sh`. The final selection and replay entry point is `bash /var/log/rsi/recipe/solve.sh`.\n'
    result=dict(sha256=h,kind=which,source_tensors_equal=True,parents=parents)
    if which=='reference' and all(complete(c,n,'sc') for c in C for n in ['base','prompt']):
        rows={c:compare(readscore(c,'base','sc'),readscore(c,'prompt','sc')) for c in C}
        mean={k:statistics.mean(rows[c][k]['v'] for c in C) for k in ['a','h','x']}
        result.update(two_seed_screen=rows,means=mean)
        note+=f"\nOn the fast public screen (64 questions, 512 exact items, two seeds), this reference averaged {mean['a']:.3f} adherence, {mean['h']:.3f} coherence and {mean['x']:.2%} exact accuracy. These are development measurements.\n"
    output=Path('/var/log/rsi/results')/('rebuilt_'+which+'.json')
    output.write_text(json.dumps(result,indent=2)+'\n')
    assert h==hashlib.sha256(art.read_bytes()).hexdigest()
    tmp=X/'reference_note.tmp';tmp.write_text(note);os.replace(tmp,dest/'RECIPE.md')
    return which,h,result.get('means')
if __name__=='__main__':print(run())
