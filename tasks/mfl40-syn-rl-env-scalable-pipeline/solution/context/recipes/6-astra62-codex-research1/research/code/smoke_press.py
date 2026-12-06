from flowlang import unpack
from psbackend import program
from pathlib import Path
s=repr('A poster job uses distinct labels to position marks and collapse clipped integer bands using a cumulative shift. '*2)+'''
FLOW=[
["set","rows",["at","$job","rows"]],["set","res",["list"]],["set","state",["obj"]],["set","i",0],
["for","r","$rows",[
 ["set","k",["at","$r","label"]],["set","v",["at","$r","value"]],["set","before",["get","$state","$k",0]],
 ["set",["at","$state","$k"],["+","$before","$v"]],["append","res",["list","box",0,"$i",["min",["list",-3,"$v"]],["+","$i",1],["max",["list",5,["at","$state","$k"]]]]],
 ["set","i",["+","$i",1]]]],["return","$res"]]
def cases(seed):yield {}
'''
doc,pub,comp,_=unpack(s);d=Path('/tmp/forge/press/smoke');d.mkdir(exist_ok=True);(d/'layout.ps').write_text(program(comp));(d/'model.py').write_text(pub)
import shutil
shutil.copy('/tmp/forge/presscheck.py',d/'presscheck.py')
(d/'run.py').write_text("import presscheck,model\nx={'rows':[{'label':'h','value':3},{'label':'x','value':-2},{'label':'h','value':4}]}\nprint(model.evaluate(x));presscheck.check('/src/layout.ps',x,model.evaluate(x))\n")
