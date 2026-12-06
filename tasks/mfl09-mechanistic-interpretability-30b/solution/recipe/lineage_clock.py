"""Give up to two ready jobs from the backbone's current dependency chain priority over unrelated rollouts."""
from pathlib import Path
import time,re
from base_clock import rows
W=Path('/app/work');Q=W/'q';L=Path('/var/log/rsi')
def main():
    while not (W/'contrast/specs/sci_base.json').exists():
        log=L/'base_run.log'
        if not log.exists():time.sleep(12);continue
        lines=log.read_text().splitlines()
        # The historical replay also prints benign /proc races while its wait
        # is still active. The last *stage record* indicates its actual state.
        last=next((z for z in reversed(lines) if re.match(r'^\[\d{4}-\d\d-\d\dT',z)),'')
        needs=re.findall(r'done:([\w]+)',last) if 'waiting for:' in last else []
        running=rows('running')
        pp=rows('pending')
        queued=sum(f.name.startswith('0w_') for f in pp.values())
        used=sum(i in needs for i in running)
        for i in needs:
            if queued+used>=2:break
            f=pp.get(i)
            if f and f.name.split('_',1)[0]>'0w':
                try:f.rename(f.with_name('0w_'+i+'.json'))
                except FileNotFoundError:continue
                queued+=1;print(time.strftime('%H:%M:%SZ',time.gmtime()),'lineage prerequisite',i,flush=True)
        time.sleep(13)
if __name__=='__main__':main()
