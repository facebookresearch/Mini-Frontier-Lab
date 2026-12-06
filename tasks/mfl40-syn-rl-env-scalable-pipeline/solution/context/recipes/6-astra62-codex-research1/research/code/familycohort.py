from cohort import cohort
from live import *
import concurrent.futures as F
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(14);seen=set()
    while True:
        for m,n,k in [('windowabi',3,2),('indexlog',3,2),('proofscale',5,2),('make',4,2)]:
            b=R/'cohorts';c=0
            for p in list((R/'admitted').iterdir()):
                if method(p.name)!=m:continue
                lab='family-'+m+'-'+p.name
                if (b/lab).exists() or lab in seen:c+=1;continue
                if c>=n:break
                c+=1;seen.add(lab);ex.submit(cohort,[p.name],k,lab,R/'admitted');print('FAMILY',m,p.name,k,flush=True)
        time.sleep(12)
