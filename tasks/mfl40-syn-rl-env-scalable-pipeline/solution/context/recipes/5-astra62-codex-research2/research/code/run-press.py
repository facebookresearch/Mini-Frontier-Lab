"""Exercise the print engine's array ABI. Usage: python3 run-press.py INPUT.json FILTER.ps"""
import json,subprocess,sys
from pathlib import Path
def literal(x):
    if type(x) is int:return str(x)
    if type(x) is list:return '['+' '.join(literal(y) for y in x)+']'
    raise TypeError('the press accepts nested integer arrays')
# A private dictionary keeps serialization helpers separate from the filter's dictionary.
PRINT=r"""
10 dict begin
/emit {
  dup type /arraytype eq 1 index type /packedarraytype eq or
  { ([) print true exch { exch { } { (,) print } ifelse emit false } forall pop (]) print }
  { dup type /integertype ne { (result must contain integers) = quit } if =only } ifelse
} bind def
emit (\n) print flush
end
"""
if __name__=='__main__':
    data=literal(json.loads(Path(sys.argv[1]).read_bytes()))+' pressfilter\n'+PRINT
    p=subprocess.run(['gs','-q','-dSAFER','-dNODISPLAY','-dBATCH','-dNOPAUSE','-f',str(Path(sys.argv[2]).resolve()),'-f','-'],input=data.encode('ascii'))
    raise SystemExit(p.returncode)
