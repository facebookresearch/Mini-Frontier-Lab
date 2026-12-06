python3 - <<'PY'
from pathlib import Path
p=Path('scope_probe.py');s=p.read_text().replace("   target='twin'", "   if f=='synth':shutil.copy2(p/'tests/spec/profiles.py',q/'profiles.py')\n   target='twin'");p.write_text(s)
p=Path('scope_in.py');s=p.read_text().replace("  assert qs and isinstance(c,list)","  assert isinstance(c,list) and 0<len(lo)<=96 and 0<len(qs)<=256 and all(isinstance(v,list) and len(v)<=1024 and all(type(i) is int and abs(i)<=2**40 for i in v) for v in [lo,hi,x,c,*qs])");p.write_text(s)
PY
cat > synth_scope.py <<'PY'
"""Scope is the feasible bounded forward law; the synthetic input producer is in the verifier, not in the worker image."""
from pathlib import Path
from pack import R
from sample import read
from scope_probe import check
from concurrent.futures import ThreadPoolExecutor
if __name__=='__main__':
 rows=[(z.stem,read(z)) for z in (R/'stats').glob('*.json') if read(z).get('fam')=='synth' and read(R/'scope'/z.name).get('hash')!=read(z).get('hash')];rows.sort(key=lambda q:(not(Path('/app/output/tasks')/q[0]).is_dir(),q[0]))
 with ThreadPoolExecutor(5) as ex:list(ex.map(lambda args:check(*args),rows))
PY
python3 -u synth_scope.py > logs/raw-device-scope 2>&1