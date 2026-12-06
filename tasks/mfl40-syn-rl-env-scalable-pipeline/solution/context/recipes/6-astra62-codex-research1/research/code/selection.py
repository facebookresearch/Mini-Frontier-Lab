"""Greedy selection by hash-specific agent evidence, public-contract audit and independently judged mechanism overlap."""
from live import *
from distinct import U
from confirmpair import union,firm
from lintpublic import flags
from sensitive_style import bad as debates
from artifactmap import issues as ghost,extrarole
from audit import footer
import math,ctypes,re,importlib.util
spec=importlib.util.spec_from_file_location('measure',R/'stat.py');ss=importlib.util.module_from_spec(spec);spec.loader.exec_module(ss)
SEL=R/'selection';SEL.mkdir(exist_ok=True);(R/'veto').mkdir(exist_ok=True)
PRIORS={'icupolicy':.67,'fontshape':.68,'ldpolicy':.66,'windowabi':.69,'indexlog':.65,'proofscale':.71,'make':.60,'flowxml':.76,'sed':.77,'printps':.67,'xslt':.72,'irsql':.55,'opt':.53,'levels':.64,'pareto':.68,'perf':.30,'trigger':.29,'sql':.24,'irjq':.20,'flowjq':.21,'flowsql':.51,'jq':.12,'inverse':.18,'synth':.14}
def rank(require_final=False):
    counts=collections.defaultdict(collections.Counter); fam=collections.defaultdict(collections.Counter);group=collections.defaultdict(dict)
    for p in (R/'outcomes').glob('*.json'):
        x=read(p,{});s=x.get('slug');v=ss.classify(x)
        if not s or v=='U':continue
        dg=x.get('dg','');seed=x.get('seed',1)
        group[(s,dg,seed)][x.get('batch','')]=v
    for (s,dg,seed),q in group.items():
        # Average repeats at one seed instead of treating them as additional seeds.
        fail=sum(v=='F' for v in q.values())/len(q);counts[(s,dg)]['F']+=fail;counts[(s,dg)]['S']+=1-fail
        orig=read(R/'adm'/(s+'.json'),{});af=R/'admitted'/s/'instruction.md'
        if not (dg==orig.get('dg') and af.is_file() and flags(af.read_text())):
            fam[method(s)]['F']+=fail;fam[method(s)]['S']+=1-fail
    neighbors=collections.defaultdict(set)
    for x in union():
        if firm(x):neighbors[x['a']].add(x['b']);neighbors[x['b']].add(x['a'])
    for p in (R/'lineages').glob('*'):
        par=p.read_text().strip();siblings=neighbors[par].copy();neighbors[p.name].add(par);neighbors[par].add(p.name)
        for sib in siblings:
            if (R/'lineages'/sib).exists() and (R/'lineages'/sib).read_text().strip()==par:neighbors[p.name].add(sib);neighbors[sib].add(p.name)
    candidates=[];screened=collections.Counter()
    for p in (R/'admitted').iterdir():
        s=p.name;m=method(s);rm=read(R/'ready-meta'/(s+'.json'),{});rc=read(R/'ready-admit'/(s+'.json'),{});orig=read(R/'adm'/(s+'.json'),{})
        sealed=read(R/'sealmeta'/(s+'.json'),{});der=read(R/'derivedmeta'/(s+'.json'),{});upgrade=read(R/'upmeta'/(s+'.json'),{})
        versions=[]; disqualified=collections.Counter();checkedpaths={}
        def path_problem(path,dg):
            if dg in checkedpaths:return checkedpaths[dg]
            issue=(path/'instruction.md').read_text()
            reason=None
            if debates(issue):reason='self-review-in-ticket'
            elif flags(issue) or s in ('slug','task-name','kebab-name','project','example-task'):reason='editorial'
            elif s in ('parent-axis-scope-inherit','split-join-train-parts-reversal') and (f:=path/'environment/work/example-result.xml').exists() and re.search(r'\$(sid|newPartId|newTrainId|refOrder)\b',f.read_text()):reason='literal-output-binding'
            elif ghost(path,m,footer(m,s)) or extrarole(issue):reason='spurious-artifact-or-role'
            elif read(R/'critique-rulings'/s/(dg+'.json'),{}).get('status')=='DROP':reason='holdout-confirmed-conflict'
            checkedpaths[dg]=reason
            return reason
        def put(pool,receipt,info,level,route):
            r=read(R/receipt/(s+'.json'),{});path=R/pool/s
            if not (r.get('ok') and info.get('ok') and r['dg']==info.get('dg') and path.is_dir()):return
            reason=path_problem(path,r['dg'])
            if reason:disqualified[reason]+=1;return
            neg=read(R/'rawquality'/s/(r['dg']+'.json'),{}).get('ok') is False and read(R/'critique-rulings'/s/(r['dg']+'.json'),{}).get('status')!='FALSE-ALARM'
            qneg=read(R/'qstraight'/s/(r['dg']+'.json'),{}).get('ok') is False and read(R/'native-objections'/(s+'.json'),{}).get('dg')!=r['dg']
            versions.append((level,route,r['dg'],path,info,int(neg)+int(qneg)))
        put('admitted','adm',read(R/'passport'/(s+'.json'),{}),.85,'concordant-exact-reviews')
        if not (sealed.get('ok') is False and sealed.get('orig')==rm.get('dg')):
            put('finalpool','ready-admit',rm,1,rm.get('route','audited'))
        put('derivepool','derive-admit',der,2,der.get('route','projection'))
        put('sealpool','seal-admit',sealed,3,'sealed-'+sealed.get('route',''))
        if not (sealed.get('ok') is False and sealed.get('orig')==upgrade.get('orig')):
            put('uppool','up-admit',upgrade,4,'replay-strengthened' if upgrade.get('previous_agent_counterexample') else 'mutation-strengthened')
        put('clarifypool','clarify-admit',read(R/'clarifymeta'/(s+'.json'),{}),5,'contract-correction')
        put('typedpool','typed-admit',read(R/'typedmeta'/(s+'.json'),{}),5.5,'executable-input-profile')
        put('editpool','edit-admit',read(R/'editmeta'/(s+'.json'),{}),6,'path-and-doc-reconciliation')
        put('sempool','sem-admit',read(R/'semmeta'/(s+'.json'),{}),6.3,'verified-minimal-pair')
        cm=read(R/'cardmeta'/(s+'.json'),{});cg=read(R/'profiles'/s/(cm.get('dg','')+'.json'),{})
        if not cg.get('bad'):put('cardpool','card-admit',cm,6.9,'per-assignment-components')
        put('docpool','doc-admit',read(R/'docmeta'/(s+'.json'),{}),7.7,'component-document-reconciliation')
        put('plaincardpool','plaincard-admit',read(R/'plaincardmeta'/(s+'.json'),{}),7.2,'guarded-component-card')
        put('fproofpool','fproof-admit',read(R/'fproofmeta'/(s+'.json'),{}),6.6,'residual-exhaustive-queries')
        put('admitted','adm',read(R/'nativemeta'/(s+'.json'),{}),6.1,'native-contract-audit')
        put('sedfastpool','sedfast-admit',read(R/'sedfastmeta'/(s+'.json'),{}),8,'streaming-buffer-fix')
        put('nrepairpool','nrepair-admit',read(R/'nrepairmeta'/(s+'.json'),{}),7.5,read(R/'nrepairmeta'/(s+'.json'),{}).get('route','reproduced-native-correction'))
        put('bindingpool','binding-admit',read(R/'bindingmeta'/(s+'.json'),{}),7,'independent-semantic-correction')
        if versions:
            level,note,dg,path,used,_=max(versions,key=lambda z:(-z[5],z[0]));spec_ok=True
        else:
            if require_final or rm.get('ok') is False or der.get('ok') is False or sealed.get('ok') is False:
                screened['spec']+=1;continue
            level,note,dg,path,used=0,'original-pending',orig.get('dg',''),p,{}
            reason=path_problem(path,dg)
            if reason:screened[reason]+=1;continue
            spec_ok=False
        if (R/'veto'/s).exists() or s in ('optical-reel-address','large-instance-reevaluator') and level<2 or s in ('structured-postscript-stack','leave-one-station-concordance') and not (level>=2 or spec_ok and rm.get('route','').startswith('repair-')):screened['veto']+=1;continue
        qa=read(R/'qa'/(s+'.json'),{});ky=read(U/'keys'/(s+'.json'),{})
        if ky.get('unsafe','').lower()=='yes' or re.search(r'\b(bioweapon|malware|shellcode|explosives|weapons?|ammunition|pathogen|missile|intrusion|firearm)\b',(R/'ideas'/s).read_text(),re.I):screened['scope']+=1;continue
        checked={'ok':level>=2,'dg':dg} if level>=2 else {}
        base=PRIORS.get(m,.30)
        # Shrink the family's evidence: quick solved attempts finish first, difficulty varies within each family.
        n=fam[m]['F']+fam[m]['S'];strength=min(12,n)*.53
        if n:base=(7*base+strength*fam[m]['F']/n)/(7+strength)
        c=counts[(s,dg)];diff=qa.get('difficulty','').lower()
        try:depth=float(ky.get('depth','3')[:2])
        except:depth=3
        md=read(R/'meta'/(s+'.json'),{})
        delta=.036*(min(5,depth)-3)+{'very high':.09,'high':.055,'medium':0,'low':-.12}.get(diff,0)
        if m in ('flowxml','irsql','irjq','sed','printps'):delta+=.06*math.tanh((md.get('ir_size',120)-140)/130)
        if m=='perf' and all(x is not None for x in md.get('baseline',[None])):delta-=.12
        base=max(.02,min(.92,base+delta));f=-1
        prior=2.1
        # Results on different hashes are weaker evidence, never a verified result on the final version.
        if spec_ok and orig.get('dg')!=dg and not flags((p/'instruction.md').read_text()):
            oc=counts[(s,orig.get('dg',''))];other=oc['F']+oc['S'];w=min(.68,other*.36)
            if other:base=(base*prior+w*oc['F']/other)/(prior+w)
        prob=(base*prior+c['F'])/(prior+c['F']+c['S'])
        bfile=read(R/'blind'/s/(dg+'.json'),{})
        if not bfile and level>=2:
            # Proxy on an earlier version only contributes half the weight.
            bfile=read(R/'blind'/s/(rm.get('dg','')+'.json'),{});bw=.052
        else:bw=.092
        if bfile.get('measured'):prob=max(.01,min(.98,prob+bw*(.50 if not bfile['ok'] else -1)))

        quality=.97 if spec_ok else (.54 if not qa else .48 if not qa.get('ok') else .78)
        if spec_ok and used.get('last_flags',used.get('final_profile_flags',used.get('profile_flags',0)))>0:quality*=.93
        if checked.get('ok') and checked.get('dg')==dg:quality=min(1,quality+.06)
        rawjudge=read(R/'rawquality'/s/(dg+'.json'),{})
        jf=read(R/'critique-rulings'/s/(dg+'.json'),{})
        if jf.get('status')=='DROP':screened['holdout-confirmed-conflict']+=1;continue
        if rawjudge.get('ok') is True:quality=min(1,quality+.04)
        elif rawjudge.get('ok') is False and jf.get('status')!='FALSE-ALARM':quality*=.55

        # Negative votes are noisy; compare the *same version*, with less weight when another reviewer or an isolated reproduction refutes the claim.
        qr=read(R/'qstraight'/s/(dg+'.json'),{})
        fq=read(R/'fast-review'/s/(dg+'.json'),{})
        late=read(R/'field-order'/s/(dg+'-late.json'),{})
        if qr.get('ok') is False and jf.get('status')!='FALSE-ALARM' and read(R/'native-objections'/(s+'.json'),{}).get('dg')!=dg:
            if rawjudge.get('ok') is True or late.get('ok') is True:quality*=.95
            elif fq.get('ok') is False or late.get('ok') is False:quality*=.60 if not spec_ok else .83
            else:quality*=.77 if not spec_ok else .93
        elif qr.get('ok') is True and rawjudge.get('ok') is not False:
            quality=min(1.,quality+.035)
        if not spec_ok and fq.get('ok') is False and qr.get('ok') is not False:quality*=.83
        ranking=quality*(6*prob**2*(1-prob)**2+4*prob**3*(1-prob)+prob**4)
        if not spec_ok:ranking*=.78
        candidates.append(dict(s=s,m=m,dg=dg,path=str(path),score=ranking,p=round(prob,3),final=bool(spec_ok),source=note,level=level,F=c['F'],S=c['S'],seal=checked.get('ok') if checked.get('dg')==dg else None))
    candidates.sort(key=lambda a:(-a['score'],a['s']));chosen=[];names=set();skip=[]
    for row in candidates:
        s=row['s']
        dup=neighbors[s]&names
        if dup:skip.append([s,sorted(dup)]);continue
        if len(chosen)>=400:break
        chosen.append(row);names.add(s)
    return chosen,skip,screened
def publish(rows,skip,screened):
    snap={r['s']:r['dg'] for r in rows}
    if not snap:return
    previous=read(SEL/'manifest.json',{})
    if previous.get('snap')!=snap:
        stage=D.parent/'.forge-delivery-next'
        if stage.exists():shutil.rmtree(stage)
        stage.mkdir()
        for r in rows:shutil.copytree(r['path'],stage/r['s'])
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.renameat2(-100,os.fsencode(stage),-100,os.fsencode(D),2):
            # Overlayfs can reject an exchange that includes the pre-created lower tasks/ directory.
            # All task children belong to this run and were created in its writable upper layer.
            for sub in D.iterdir():
                if sub.is_dir() and sub.name not in snap:shutil.rmtree(sub)
            for sub in list(stage.iterdir()):
                dest=D/sub.name
                if not dest.exists():sub.rename(dest)
                elif digest(dest)!=snap[sub.name]:
                    if libc.renameat2(-100,os.fsencode(sub),-100,os.fsencode(dest),2):
                        old=stage/('.old-'+sub.name);dest.rename(old);sub.rename(dest)

        shutil.rmtree(stage)
    js(SEL/'manifest.json',dict(time=time.time(),snap=snap,rows=rows,duplicates=skip,screened=dict(screened)))
    print('DELIVERY',len(rows),'exact-spec-admit',sum(r['final'] for r in rows),'unique-skips',len(skip),'reasons',screened,flush=True)
if __name__=='__main__':
    (R/'ctl'/'managed').touch()
    while True:
        try:publish(*rank((R/'ctl'/'only-final').exists()))
        except Exception:traceback.print_exc()
        if '--watch' not in sys.argv:break
        time.sleep(85)
