"""Detect authoring instructions and absent domain content in public issue text."""
from pathlib import Path
import re
R=Path(__file__).parent
BOILER=set()
for p in list(R.glob('*.prompt'))+list(R.glob('*_prompt')):
    BOILER.update(' '.join(a.lower().split()) for a in p.read_text().splitlines() if len(a.strip())>68)
BAD=re.compile(r'(?i)write the domain-specific part|the packager will|return (?:exactly )?(?:sections? )?TICKET[, /]|in the final answer|(?:output|return) only (?:the |one )?(?:module|sections).*no (?:markdown|fences)|you are (?:authoring|generating) a|\bSCENARIOS sections?\b|use the exact named section markers|\[insert (?:description|task|code)\]|\bFORGE_CODE_EOF\b|do not (?:mention|reference) (?:grader|the grader|benchmark)')
def flags(txt):
    ff=[]
    for l in txt.splitlines():
        n=' '.join(l.lower().split())
        if BAD.search(l) or n in BOILER:ff.append(l.strip()[:170])
    return ff
def clean(t):
    ls=[line for line in t.splitlines() if not flags(line)]
    while ls and (not ls[0].strip() or ls[0].strip() in ('---','## TICKET','TICKET','=== TICKET ===')):ls.pop(0)
    return '\n'.join(ls).strip()
