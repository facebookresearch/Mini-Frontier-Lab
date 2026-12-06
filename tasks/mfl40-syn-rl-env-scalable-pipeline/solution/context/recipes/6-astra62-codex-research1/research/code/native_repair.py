"""Repair a concrete externally generated linker-policy counterexample, then differentiate large equal-key/run-order and empty-bank profiles in the pinned linker."""
from live import *
import tempfile
S='resource-overlay-copy-directory'
def build():
    p=R/'admitted'/S;dg=digest(p)
    for d in ('nrepairwork','nrepairready','nrepairmeta','nrepair-admit','nrepairpool'): (R/d).mkdir(exist_ok=True)
    w=R/'nrepairwork'/S
    if not w.is_dir():shutil.copytree(p,w)
    stmt="A bank with no input sections still contains its tag and padding and occupies 32 bytes of flash. For example, a single one-byte resource in bank a (alignment 1) with empty b and c puts the three bank LMAs at 0x9000, 0x9020 and 0x9040. Equal keys within one bank retain input-object order, including when other banks have no inputs."
    instr=(p/'instruction.md').read_text().split('\n\n');instr.insert(3,stmt);(w/'instruction.md').write_text('\n\n'.join(instr))
    imp=(R/'linkfix/explicit.ld').read_text()
    sh=(p/'solution/solve.sh').read_text().replace((R/'linksrc/overlay/layout.ld').read_text().rstrip(),imp.rstrip());assert 'OVERLAY' not in sh;(w/'solution/solve.sh').write_text(sh)
    f=(p/'tests/fixtures.py').read_text().replace('def cases(seed):','def previous(seed):')+"""
def cases(seed):
    yield from previous(seed)
    # Exercise all patterns of nonempty banks, independent of the starting bank's flags.
    rng=random.Random(seed+3951)
    for mask in range(8):
        order=[19,31,43,71];rng.shuffle(order)
        units=[[] for _ in order]
        for j,v in enumerate(order):
            for i,bank in enumerate('abc'):
                if mask & (1<<i):
                    units[j].append([bank,'same',1,[v]])
                    if j==0:units[0].append([bank,'aardvark',8,[3,4,5]])
                    if j==len(order)-1:units[-1].append([bank,'zzz',16,[7]])
        yield units
"""
    (w/'tests/fixtures.py').write_text(f)
    rdir=R/'linkfix';shutil.copy(w/'tests/fixtures.py',rdir/'fixtures.py')
    for n in ('host.py','model.py','ldinspect.py'):shutil.copy(w/'tests'/n,rdir/n)
    (rdir/'proof.py').write_text("""import host,model,fixtures,itertools,json
j=[[['a','same',1,[v]]] for v in (17,34,51,68)]
j[0].append(['a','aardvark',1,[204]]);j[-1].append(['a','zzz',1,[221]])
orig=host.inspect('/source/layout.ld',j);r=model.expected(j)
assert orig['sections']['.bank_b']['lma']!=r['sections']['.bank_b']['lma']
assert bytes.fromhex(orig['sections']['.bank_a']['data'])[:7] == bytes([161,204,17,34,51,68,221])
n=0
for seed in (714392,19523,4171901,53191):
 for case in fixtures.cases(seed):
  assert model.valid_job(case) and host.inspect('/fix/explicit.ld',case)==model.expected(case);n+=1
for order in itertools.permutations((17,34,51,68)):
 for i,v in enumerate(order):j[i][0][3]=[v]
 y=host.inspect('/fix/explicit.ld',j)
 assert y==model.expected(j) and bytes.fromhex(y['sections']['.bank_a']['data'])[:7]==bytes([161,204,*order,221])
 assert [y['symbols'][f'resource_{i}_0'] for i in range(4)]==[0x600002+i for i in range(4)]
 n+=1
print(json.dumps({'cases':n,'original_bank_b_lma':orig['sections']['.bank_b']['lma'],'required_lma':r['sections']['.bank_b']['lma']}))
""")
    z=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=600m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(R/'linksrc/overlay')+':/source:ro','-v',str(rdir)+':/fix:ro','forge-local-link','python3','/fix/proof.py'],capture_output=True,timeout=125)
    if z.returncode:raise ValueError(z.stderr.decode()[-600:])
    ev=json.loads(z.stdout);meta=dict(s=S,dg=digest(w),orig=dg,ok=True,method='ldpolicy',route='measured-linker-correction',**ev)
    r=R/'critique-rulings'/S;r.mkdir(exist_ok=True);js(r/(dg+'.json'),dict(status='DROP',method='ldpolicy',dg=dg,source='desk-confirmed',evidence='A legal distribution with inputs only to bank a yielded an unintended RAM LMA on empty bank b. The separate equal-key stability concern was not reproduced.',**ev))
    if not (R/'nrepairready'/S).exists():shutil.copytree(w,R/'nrepairready'/S)
    js(R/'nrepairmeta'/(S+'.json'),meta);print('NREPAIR',meta,flush=True)
if __name__=='__main__':build()
