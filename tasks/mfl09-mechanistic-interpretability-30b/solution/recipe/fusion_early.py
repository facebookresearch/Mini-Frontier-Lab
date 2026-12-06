"""Make the planned single combination measurable before a character's research cutoff."""
from selection import C,SHORT,X,deadline,complete,waitfor,ThreadPoolExecutor,note
from fusion import ALLOW,experiment
from intact import nominate
import time
def one(c):
    # These are schedule cutoffs only. Neither the fixed 65/35 decision nor the
    # required two full screening seeds is changed. Stock data are never read.
    end=deadline(c)
    while time.time()<end-32*60 and not (X/f'locked_{c}.json').exists():
        if all(complete(c,n,'sc') for n in ['base','prompt']):
            parents=sorted(n for n in ALLOW if complete(c,n,'sc'))
            if len(parents)>=2 and (len(parents)>=4 or time.time()>=end-88*60):
                measured=experiment(c,parents+['base'])
                if measured:
                    nominate(c,measured);note('one measured blend registered',c,len(parents));return
        time.sleep(31)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,C))
