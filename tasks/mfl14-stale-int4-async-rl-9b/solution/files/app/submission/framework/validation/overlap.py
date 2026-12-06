"""Conservative near-duplicate screen on supplied problem statements only."""
import re
from collections import Counter, defaultdict

PRE = "Solve the following math problem step by step."
def body(s):
    if PRE in s: s=s.split(PRE,1)[1].split("problem.",1)[-1]
    s=s.split('Remember to put your answer on its own line')[0]
    s=s.lower().replace(r"\left","").replace(r"\right","")
    return "".join(re.findall(r'[a-z0-9+*/=^-]',s))
def features(s):
    s=body(s);return {s[i:i+6] for i in range(max(1,len(s)-5))}
class DupScreen:
    def __init__(self, rows=()):
        self.inv=defaultdict(list);self.sizes=[]
        for s in rows:self.add(s)
    def add(self,s):
        f=features(s);i=len(self.sizes);self.sizes.append(len(f))
        for g in f:self.inv[g].append(i)
    def nearest(self,s):
        f=features(s);c=Counter()
        for g in f:c.update(self.inv.get(g,()))
        if not c:return (0,None)
        return max((2*n/(len(f)+self.sizes[i]),i) for i,n in c.items())
