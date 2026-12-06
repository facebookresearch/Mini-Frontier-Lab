from makecompile import compile_make
from makecheck import check
from pathlib import Path
src=repr('Expand per-unit public interfaces; emit each first included dependency group in the selected stable order and append reverse diagnostics for leftover units. '*2)+'''
PLAN=[
 ["set","units",["cfg","units"]],["set","seen",["words"]],["set","tail","$units"],
 ["while",["any","$tail"],[
  ["set","u",["head","$tail"]],["set","tail",["tail","$tail"]],["set","vs",["cfg",["cat","deps_","$u"]]],
  ["put","saved","$u","$vs"],["set","fresh",["without","$vs","$seen"]],["add","seen","$fresh"],
  ["if",["ne","$vs","$fresh"],[["emit",["cat","repeat-","$u"]]]],["emit",["prefix","lib/","$fresh"]]]],
 ["for","v",["reverse","$units"],[["if",["shorter",["map","saved","$v"],"$units"],[["emit","$v"]]]]],
 ["emit",["uniq","$seen"]]]
def cases(seed):yield {}
'''
_,p,m,_,_=compile_make(src);ns={};exec(p,ns)
path=Path('/tmp/smoke-policy.mk');path.write_text(m)
for d in [{'units':['a','b','c'],'deps_a':['x','y'],'deps_b':['x','z'],'deps_c':[]},{},{'units':['z'],'deps_z':['a','a']}]:
 w=ns['evaluate'](d);check(str(path),d,w);print(w)
