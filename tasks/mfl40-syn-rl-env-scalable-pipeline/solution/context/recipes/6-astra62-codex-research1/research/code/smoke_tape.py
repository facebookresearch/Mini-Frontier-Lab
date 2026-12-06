from sedcompile import compile_tape
from tapecheck import native
from pathlib import Path
src=repr('Group pending file references by their most recent parent. Records use literal colons, and repeated assignments replace the corresponding prior group name. '*2)+'''
START=[["set","name",""],["push","buf","start"]]
LINE=[["set","a",["before","$line",":"]],["set","b",["after","$line",":"]],["if",["eq","$a","def"],[["put","tab",["before","$b","="],["after","$b","="]],["next"]]],["if",["has","tab","$a"],[["push","buf",["cat",["lookup","tab","$a"],":",["upper",["trim","$b"]]]],["drop","tab","$a"]],[["unshift","buf",["replace","$line",":","#"]]]],["if",["starts","$a","!"],[["emit",["back","buf"]]]]]
END=[["while",["nonempty","buf"],[["shift","buf","item"],["emit","$item"]]],["set","done","end"]]
def cases(seed):yield []
'''
_,py,sed,_,_=compile_tape(src);ns={};exec(py,ns)
p=Path('/tmp/smoke-filter.sed');p.write_text(sed)
for s in ['def:hi=x\nhi:   abc De  \nhi:again\n!foo:3\n','def:hi=x\ndef:hi=new\nhi:\n','a\n','\n','','def:a=b\\c\na:~&\n']:
    a=ns['rewrite'](s);b=native(str(p),s);assert a==b,(s,a,b)
print('native sed smoke passed')
