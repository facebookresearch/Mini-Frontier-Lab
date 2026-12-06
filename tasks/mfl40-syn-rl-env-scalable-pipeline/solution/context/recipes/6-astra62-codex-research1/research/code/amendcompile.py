import ast,types,json,re
from ircompiler import Compiler
from flowlang import ClearClone,lines
from pathlib import Path
R=Path(__file__).parent
def fcomp(n):return Compiler(ast.fix_missing_locations(ClearClone().visit(n)))
def join(cs):
    # Distinct private register files, explicit return continuations; normal target branches stay phase-local.
    joined=[];labs={}
    def emit(*args):joined.append(tuple(args))
    for i,c in enumerate(cs):
        pre='stage'+str(i)+'_'
        def r(k):return pre+k
        def operand(a):return ('reg',r(a[1])) if a[0]=='reg' else a
        labs[pre+'begin']=len(joined)
        if i==0:emit('mov',r('job'),('reg','job'))
        if i==1:emit('mov',r('job'),('reg','stage0_source'))
        if i==2:
            for k,absolute in [('source','stage0_source'),('rules','stage0_rules'),('prior','packed_prior')]:emit('mov',r(k),('reg',absolute))
        for j,ins in enumerate(c.i):
            labs[pre+str(j)]=len(joined);op,*a=ins
            if op=='jump':emit(op,pre+str(c.labs[a[0]]))
            elif op=='branch':emit(op,operand(a[0]),pre+str(c.labs[a[1]]),a[2])
            elif op=='mov':emit(op,r(a[0]),operand(a[1]))
            elif op=='calc':emit(op,r(a[0]),a[1],tuple(operand(v) for v in a[2]))
            elif op=='write':emit(op,a[0],r(a[1]),tuple(operand(v) for v in a[2]),operand(a[3]))
            elif op=='return':
                if i==2:emit(op,operand(a[0]))
                else:
                    if i==1:emit('mov','packed_prior',operand(a[0]))
                    emit('jump','stage'+str(i+1)+'_begin')
            else:raise ValueError(op)
    return types.SimpleNamespace(i=joined,labs=labs)
def compact(c):
    back=(R/'xbackend.py').read_text().replace('from ircompiler import J,Unsupported','import json\nUnsupported=ValueError\ndef J(v):return json.dumps(v,separators=(",",":"),ensure_ascii=True)')
    back=back.replace("(Path(__file__).parent/'xruntime.frag').read_text()",'RUNTIME')
    frag=(R/'xruntime.frag').read_text()
    return "#!/bin/sh\nset -eu\npython3 - <<'ASSEMBLE_MIGRATION'\n"+'RUNTIME=r\'\'\'\n'+frag+"'''\n"+back+"\nfrom types import SimpleNamespace\n# Specialized instruction sequence for the three-stage migration.\nops = [\n"+''.join('    '+repr(v)+',\n' for v in c.i)+']\nlabels = '+repr(c.labs)+"\nPath('/work/migrate.xsl').write_text(stylesheet(SimpleNamespace(i=ops,labs=labels)))\nASSEMBLE_MIGRATION\n"
def source(base,code):
    mainsrc=(base/'environment/work/model.py').read_text();bt=ast.parse(mainsrc);legacy=next(n for n in bt.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    t=ast.parse(code);doc=ast.get_docstring(t) or '';assert len(doc)>220
    direct=next((n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='reconcile'),None)
    if not direct:policy=next(ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and any(getattr(z,'id','') in ('POLICY','FLOW') for z in n.targets))
    rules=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='policies')
    head="def prepare(job):\n    source = clone(job['children'][0]['children'][0])\n    rules = clone(job['children'][1])\n    return source\n"
    post=ast.get_source_segment(code,direct)+'\n' if direct else 'def reconcile(prior,rules,source):\n'+'\n'.join(lines(policy))+'\n';pt=ast.parse(post).body[0]
    if [v.arg for v in pt.args.args]!=['prior','rules','source']:raise ValueError('reconcile(prior,rules,source) required')
    if direct:
        from irext import Extended
        last=Extended(ast.fix_missing_locations(ClearClone().visit(pt)))
    else:last=fcomp(pt)
    cs=[fcomp(ast.parse(head).body[0]),fcomp(ast.parse(ast.get_source_segment(mainsrc,legacy)).body[0]),last]
    if len(cs[2].i)<65:raise ValueError('new policy layer has too little computation')
    c=join(cs)
    if len(c.i)>1250:raise ValueError('oversized state machine')
    pub=repr(doc)+'\nfrom copy import deepcopy as clone\n\n'+ast.get_source_segment(mainsrc,legacy).replace('def evaluate(','def legacy(',1)+'\n\n'+post+"\ndef evaluate(job):\n    source = clone(job['children'][0]['children'][0])\n    rules = clone(job['children'][1])\n    return reconcile(legacy(source),rules,source)\n"
    fx=(base/'tests/fixtures.py').read_text().replace('def cases(','def _base_inputs(')
    im='\n'.join(ast.unparse(n) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom)) and '__future__' not in ast.unparse(n))
    fx+='\n'+im+'\n'+ast.get_source_segment(code,rules)+"""
import itertools
import xml.etree.ElementTree as _ET
def cases(seed):
    for n,primary in enumerate(itertools.islice(_base_inputs(seed),10)):
        xs=list(itertools.islice(policies(seed+n,primary),2))
        if len(xs)!=2:raise ValueError('two valid policy alternatives required')
        for policy in xs:
            wrapper=_ET.Element('handoff')
            cargo=_ET.SubElement(wrapper,'source')
            cargo.append(_ET.fromstring(primary))
            directives=_ET.fromstring(policy) if isinstance(policy,str) else _ET.fromstring(xml_text(policy))
            if directives.tag!='rules':raise ValueError('policy root must be rules')
            wrapper.append(directives)
            yield _ET.tostring(wrapper,encoding='unicode')
"""
    return doc,pub,c,fx
