import json,collections
from pathlib import Path
from api import ROOT
from sharedhash import digest
def getstats():
    stats=collections.defaultdict(dict)
    for d in (ROOT/'studies').iterdir():
        run=d/'samples/run'
        for p in run.glob('*/result.json'):
            try:
                j=json.loads(p.read_text());slug,seed=p.parent.name.rsplit('--seed-',1)
                reg=ROOT/'registry'/(d.name+'-'+slug+'.json')
                if not reg.exists():continue
                key=json.loads(reg.read_text())['digest']
                cat=j.get('category')
                exitcode=j.get('agent_exit')
                val='S' if cat=='resolved' else 'F' if cat=='unresolved' and (exitcode in ('Submitted','LimitsExceeded') or (exitcode=='RepeatedFormatError' and j.get('format_error_at_token_cap'))) else 'U'
                stats[(slug,key)][int(seed)]=val
            except (OSError,ValueError,KeyError):continue
    return stats
if __name__=='__main__':
    st=getstats()
    for (name,key),items in sorted(st.items()):
        seq=''.join(items.get(i,'.') for i in range(1,5))
        print(name,key[:8],seq)
