"""Ship the source of the reproducible XSLT compiler as the solution instead of a giant unrolled stylesheet."""
from pathlib import Path
R=Path(__file__).parent
def compact():
    front=(R/'ircompiler.py').read_text().split('def Q(s):')[0]
    back=(R/'xbackend.py').read_text().replace('from ircompiler import J,Unsupported','def J(v): return json.dumps(v,ensure_ascii=True,separators=(",",":"),allow_nan=False)')
    back=back.replace("(Path(__file__).parent/'xruntime.frag').read_text()",'RUNTIME')
    frag=(R/'xruntime.frag').read_text()
    foot="""
# Translate the exact deployed prototype into native templates. No Python is used when the stylesheet runs.
class ValueCopy(ast.NodeTransformer):
    def visit_Call(self,n):
        if isinstance(n.func,ast.Name) and n.func.id=='clone':return self.visit(n.args[0])
        return self.generic_visit(n)
tree=ast.parse(Path('/work/model.py').read_text())
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
function=ValueCopy().visit(function)
compiled=Compiler(function)
Path('/work/migrate.xsl').write_text(stylesheet(compiled))
"""
    return "#!/bin/sh\nset -eu\npython3 - <<'BUILD_STYLESHEET'\n"+front+'\nRUNTIME=r\'\'\'\n'+frag+"'''\n"+back+'\n'+foot+'BUILD_STYLESHEET\n'
