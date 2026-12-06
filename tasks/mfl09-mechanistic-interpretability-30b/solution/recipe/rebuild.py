"""Rebuild the locked branches and any measured linear combination from fresh staged inputs."""
from rounds import *
import capgen,study,newdata,extended as E,cues,brevity,hindsight,geometry,mirror,forks,closures,softcue,localedits,fusion,repair
from deliver import install_final
from concurrent.futures import ThreadPoolExecutor
def pickfile():return ROOT/('round5_fallback.json' if os.environ.get('RSI_ROUND5_FALLBACK')=='1' else 'fixed.json')
def run():
    picks=json.loads(pickfile().read_text());assert set(picks)==set(C)
    want=fusion.leaves(picks);tasks=[]
    def base(c):
        p,j,g=target(c,'base');waitfor(lambda:done(j));save_spec(c,'base',p,g)
    for c in C:tasks.append((base,(c,)))
    needproj={c for c,ns in want.items() if ns&{'proj1','rank1','rankb','mix'}}
    needd1={c for c,ns in want.items() if ns&{'proj1','arith','rank1','rankb','mix','sharp','guard','mirror','cue1','solved','density'}}
    all_leaf=set().union(*want.values())
    if all_leaf-{'base','r3','r4','r5','native6','pref2','tail','up','repair','back95','back91','end4','pathmean','graft','apart4','toward4','apartbase','towardbase','edge5','voice5','edgeb','voiceb','legacy67','klplus','klminus'}:tasks.append((study.pilot,()))
    if needd1:tasks.append((newdata.prepare,()))
    if needd1 or all_leaf&{'close','close0','fork','fork0','edit','edit0','end4'}:tasks.append((capgen.main,()))
    if all_leaf&{'cue0','softcue','close0','fork0'}:
        import early;tasks.append((early.main,()))
    def d1(c):
        f=newdata.full_corpus(c)
        if c in needproj:
            ck='d1_'+SHORT[c];join([cache(f,c,ck,'2r')])
            p,j,g=target(c,'base');waitfor(lambda:done(j))
            fitrun(c,'proj1',ck,p,init_scale=g,pr='2s',steps=380,lr=.013,w_cap=1.6)
    for c in needd1:tasks.append((d1,(c,)))
    hs=[c for c,ns in want.items() if 'solved' in ns]
    if hs:tasks.append((hindsight.main,(hs,)))
    if want['terse_engineer']&{'density','rankb','rank1'}:
        tasks.append((brevity.main,('density' in want['terse_engineer'],)))
    for c,ns in want.items():
        if 'pref2' in ns:
            import predecessors;tasks.append((predecessors.form,(c,'pref2')))
        for n in sorted(ns&{'legacy67','klplus','klminus'}):
            import pairedparents;tasks.append((pairedparents.form,(c,n)))
        for stage in sorted({n[-1] for n in ns&{'word5','wordb'}}):
            import wordstudy;tasks.append((wordstudy.one,(c,stage,True)))
        for stage in sorted({n[-1] for n in ns&{'edge5','voice5','edgeb','voiceb'}}):
            import edges;tasks.append((edges.train_both,(c,stage)))
        for n in sorted(ns&{'apart4','toward4','apartbase','towardbase'}):
            import commonrole;tasks.append((commonrole.form,(c,n)))
        for n in sorted(ns&{'pathmean','graft'}):
            import trajectory;tasks.append((trajectory.form,(c,n)))
        if ns&{'keep24','len24'}:
            import details;tasks.append((details.run,()))
        if 'proj0' in ns:tasks.append((pilot,(c,)))
        for n in sorted(ns&{'last4','lastbase'}):
            import lastblock;tasks.append((lastblock.one,(c,n,False)))
        for n in sorted(ns):
            if n.startswith('reloc'):
                import placement;tasks.append((placement.one,(c,n)))
        if ns&{'guard','sharp'}:tasks.append((geometry.one,(c,)))
        if 'repair' in ns:tasks.append((repair.one,(c,)))
        if 'end4' in ns:
            import endings;tasks.append((endings.run,()))
        if 'mirror' in ns:tasks.append((mirror.one,(c,)))
        if ns&{'cue0','softcue','close0','fork0'}:tasks.append((cues.early,(c,)))
        if 'softcue' in ns:tasks.append((softcue.create,(c,)))
        if 'cue1' in ns:tasks.append((cues.later,(c,)))
        for n in ns:
            if n in ['close','close0']:tasks.append((closures.one,(c,n)))
            if n in ['fork','fork0']:tasks.append((forks.one,(c,n)))
            if n in ['edit','edit0']:tasks.append((localedits.one,(c,n)))
        if ns&{'arith','mix'}:tasks.append((E.arithmetic,(c,)))
        if ns&{'rank1','rankb'}:
            parents=(['proj1'] if 'rank1' in ns else [])+(['base'] if 'rankb' in ns else [])
            tasks.append((E.onpolicy,(c,parents)))
    with ThreadPoolExecutor(len(tasks)) as ex:
        fs=[ex.submit(fn,*args) for fn,args in tasks]
        for f in fs:f.result()
    for c,ns in want.items():
        if 'r3' in ns:
            p,i,g=target(c,'r3');save_spec(c,'r3',p,g)
        for n in ns&{'r4','r5','native6'}:
            import intact
            intact.form(c,n)
        for n in ns&{'back95','back91'}:
            import guardscale
            guardscale.form(c,n)
        if 'tail' in ns:E.mkspec(c,'tail',[('base',1.)],gains=(.965,1.01,1.13))
        if 'up' in ns:E.mkspec(c,'up',[('base',1.)],gains=(1.045,1.045,1.045))
        if 'mix' in ns:E.mkspec(c,'mix',[('arith',.48),('proj1',.52)],gains=(.99,1.,1.055))
        if picks[c]=='fusion':fusion.form(c,json.loads((ROOT/'fusion_fixed.json').read_text())[c])
        s=load_spec(c,picks[c]);assert Path(s['file']).exists()
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='install':
        install_final(json.loads(pickfile().read_text()),rerun=True)
    else:run()
