"""Scope is the feasible bounded forward law; the synthetic input producer is in the verifier, not in the worker image."""
from pathlib import Path
from pack import R
from sample import read
from scope_probe import check
from concurrent.futures import ThreadPoolExecutor
if __name__=='__main__':
 rows=[(z.stem,read(z)) for z in (R/'stats').glob('*.json') if read(z).get('fam')=='synth' and read(R/'scope'/z.name).get('hash')!=read(z).get('hash')];rows.sort(key=lambda q:(not(Path('/app/output/tasks')/q[0]).is_dir(),q[0]))
 with ThreadPoolExecutor(5) as ex:list(ex.map(lambda args:check(*args),rows))
