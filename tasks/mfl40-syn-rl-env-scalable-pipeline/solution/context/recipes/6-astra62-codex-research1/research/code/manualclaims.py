"""Small reproducible desk adjudications on claims raised in the first blind holdout pass."""
from ruling import locate,C,O
from live import *
from checklib import bag,normdb,sqlout
import importlib.util
def grade(s,quote,evidence):
    for f in (O/s).glob('*.json'):
        v=read(f,{})
        if v.get('ok') is not False:continue
        p=locate(s,f.stem)
        if not p:continue
        q,e=quote(p),evidence(p)
        if not q or not e:continue
        d=C/s;d.mkdir(exist_ok=True);js(d/f.name,dict(status='DROP',method=method(s),dg=f.stem,allegation=v['verdicts'][0]['reason'],quote=q,evidence=e,source='desk-confirmed',kind='ARTIFACT/CONTRACT',checked=1,violations=1));print(s,e[:160])
def find(p,t):return next((l.strip() for l in (p/'instruction.md').read_text().splitlines() if t in l),'')
def table(p):
    mod=p/'tests/model.py';sp=importlib.util.spec_from_file_location('benchreport',mod);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    s=(p/'tests/schema.sql').read_text();sql=(p/'solution/solve.sh').read_text().split("<<'FORGE_CODE_EOF'\n",1)[1].split('\nFORGE_CODE_EOF')[0];data={'legacy_assets':[],'legacy_inspections':[[7,999,'2024-01-01']]}
    got=sqlout(s,sql,data,m.COLUMNS);want=bag(m.report(normdb(s,data)))
    if got!=want:return 'Executed the actual SQL against an empty asset table and inspection (7,999,2024-01-01), permitted by the source DDL. The public function returns '+repr(want)+' but the view returns '+repr(got)+'. The issue does not explicitly promise referential integrity; the reference inner join drops this input row.'
if __name__=='__main__':
    grade('combinatorial-partition-enumerator',lambda p:find(p,'/work/program.py'),lambda p:'The only solution-created implementation is /usr/local/lib/combinatorial-partition-enumerator/impl.py, installed behind the requested public command. It never creates the separately required /work/program.py.' if '/work/program.py' not in (p/'solution/solve.sh').read_text() else '')
    grade('svn-mergeinfo-algebra',lambda p:find(p,'/work/scenarios.py'),lambda p:'The ticket explicitly asks the solver to furnish /work/scenarios.py with 14+ scenarios. No such file is shipped or installed by solve.sh. The actual verifier owns fixtures.py; the executable is the intended artifact.' if '/work/scenarios.py' not in (p/'solution/solve.sh').read_text() else '')
    grade('bounded-bend-routing-through-obstacles',lambda p:find(p,'may overlap'),lambda p:'The public model docstring promises non-overlapping rectangles and start/end not inside. The issue explicitly allows overlap and interior endpoints. Both claims cannot define the same profile.' if 'non-overlapping' in (p/'environment/work/model.py').read_text() else '')
    grade('table-swap-migration',lambda p:find(p,'one row per original row'),table)
