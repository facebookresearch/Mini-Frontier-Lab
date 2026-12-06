"""Wait without importing any training code; load the current delivery or audit implementation only at dispatch."""
from pathlib import Path
import sys,json,time,os
W=Path('/app/work/contrast');R=Path('/var/log/rsi/recipe');L=Path('/var/log/rsi')
CH='pirate butler science_teacher terse_engineer rhyming_poet'.split()
def valid(p):
    try:return bool(json.loads(p.read_text()))
    except (OSError,ValueError):return False
def ready(mode):
    if mode=='audit':return valid(W/'final_choices.json')
    if not all(valid(W/f'selected_{c}.json') for c in CH):return False
    # The inherited publisher precedes ours. Its final report is written after its last file copy.
    return valid(L/'muse9_fablepush51_replay/report.json')
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('deliver','audit')
    while not ready(mode):time.sleep(4)
    os.execv('/opt/grader/bin/python',['/opt/grader/bin/python',str(R/(mode+'.py'))])
