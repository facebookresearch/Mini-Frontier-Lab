"""Account for captured specialized source without counting the same slug twice when a generated draft also exists."""
from api import ROOT as R
GENERATED=['raw','algebra/raw','transpile/raw','flow/raw','factors/raw','tapes/raw','press/raw','mk/raw','makeplain/raw','amend/raw','amendpy/raw','proof/raw','index/raw','window/raw']
def generic(s):
    return any((R/d/(s+('.txt' if d=='raw' else '.py'))).is_file() for d in GENERATED)
def specialist_slugs():
    return {p.stem for d in ('specialists','specialindex','windowdesign') for p in (R/d).glob('*.py')} | {p.name for d in ('linkstage','fontstage','icustage') for p in (R/d).glob('*') if (p/'issue').is_file()} | ({'rotary-probe-window'} if (R/'window_rotary.py').is_file() else set())
def written(s):return generic(s) or s in specialist_slugs()
