from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,time,traceback
from pathlib import Path
from api import ROOT
from selection import flags_for
from sharedhash import digest
from workbench import work

NOPS="""The official harness shows the entire untouched starter already earns full reward. Both the untouched and the reference checkout passed on both trials. First identify the actual application entrypoint used in test/scenarios.py and check whether the private consumer truly observes the public implementation. If its tests missed a real difference between the flawed starter and the fixed result, add distinguishing black-box cases at that real interface for the clearly documented behavior. If both public and reference already implement the same feature and there is a substantive tested capability, design a believable **earlier, functional product version** which supports its normal historical operations and genuinely lacks that substantial capability on new inputs. Put that version only in project/ and keep the general correct source in fixed/. If you alter any file which fixed/ does not already replace, keep its correct general version under fixed/ and list the new path in include-new.txt. The ticket must accurately describe what the trainee needs to implement or repair, including what existing callers still expect. A one-line error, arbitrary crash, deleted entrypoint, Build/Makefile sabotage, artificial permission problem, private-harness fix or exposed copy of the correct answer is not acceptable. Preserve normal operation for meaningful legacy inputs. Check that the public older version builds and runs. Use independent varied probes and the actual consumer. Compare 'preview-task start' and 'preview-task ref'. A sound new task needs a real functional distinction and the unchanged reference must continue to compute from arbitrary valid inputs."""
def main():
    base=ROOT/'post-repairs';base.mkdir(exist_ok=True)
    live={};seen=set()
    with ThreadPoolExecutor(max_workers=27) as pool:
        while True:
            try:
                todo=[]
                rows=json.loads((ROOT/'selection/rows.json').read_text());eligible={r['name'] for r in rows if not r['flags']}
                for f in (ROOT/'checkbooks').glob('*.json'):
                    r=json.loads(f.read_text());n,k=r['slug'],r['hash'];t=ROOT/'reviewed'/n
                    if n in eligible or k in seen or (ROOT/'improvelocks'/n).exists() or (base/n/k).exists() or not t.is_dir() or digest(t)!=k:continue
                    j=ROOT/'upgrades'/n/k;hist=len(list((ROOT/'upgrades'/n).glob('*/finished')))
                    if not r['success']:
                        receipt=ROOT/'admissions'/r['batch']/'check_results'/n/'task.json'
                        if not receipt.exists():continue
                        v=json.loads(receipt.read_text());nop=v.get('nop')==[1,1] and v.get('oracle')==[1,1]
                        log=(ROOT/'checkbooks'/(n+'.failure')).read_text()[-3400:] if (ROOT/'checkbooks'/(n+'.failure')).exists() else ''
                        detail=NOPS if nop else 'The actual official verifier failed on the reference or disagreed across runs. Identify nondeterminism, path assumptions, mistaken comparison or actual incorrect computation. Preserve all substantive features and distinguish the real untouched implementation. Official diagnosis:\n'+log
                        todo.append((0 if nop else 1,n,k,detail))
                    elif j.joinpath('exhausted').exists() or hist>=3:
                        qa=ROOT/'qa'/n/(k+'.json');q=json.loads(qa.read_text()) if qa.exists() else {}
                        if q.get('decision')!='repair':continue
                        todo.append((2,n,k,'Independent review found the following documented/core semantic discrepancies. Check the observations against the actual rules, align the public ticket, general implementation and distinguishing fixtures. Correct all valid issues without dropping core requirements.\n'+'\n'.join(q['issues'])))
                for _,n,k,msg in sorted(todo):
                    if len(live)>=27:break
                    seen.add(k);live[pool.submit(work,n,{'key':k,'detail':msg})]=n
                for f in list(live):
                    if f.done():f.result();del live[f]
            except Exception:print(traceback.format_exc()[-900:],flush=True)
            time.sleep(10)
if __name__=='__main__':main()
