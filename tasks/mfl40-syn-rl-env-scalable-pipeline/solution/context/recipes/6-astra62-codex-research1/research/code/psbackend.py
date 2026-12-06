import json
from pathlib import Path
def val(x):
    if x is None:return 'null'
    if isinstance(x,bool):return 'true' if x else 'false'
    if isinstance(x,int) and abs(x)<2**31:return str(x)
    if isinstance(x,str):return '<'+x.encode('ascii').hex()+'>'
    if isinstance(x,list):return '[ '+' '.join(val(o) for o in x)+' ]'
    if isinstance(x,dict):return '<< '+' '.join(val(k)+' '+val(v) for k,v in x.items())+' >>'
    raise ValueError('unsupported PostScript value '+repr(x)[:85])
def reg(name):return 'v_'+name.encode('ascii').hex()
def opval(a):return reg(a[1]) if a[0]=='reg' else val(a[1])
def calc(op,aa):
    a=[opval(i) for i in aa];z=' '.join(a)
    if op=='array':return '[ '+z+' ]'
    if op=='dict':return a[0] if len(a)==1 else '<< '+z+' >>'
    if op=='get':return z+(' null' if len(a)==2 else '')+' f_get'
    names={'index':'f_idx','Add':'f_add','Sub':'sub','Mult':'f_seqmul','BitAnd':'and','BitOr':'or','BitXor':'xor','LShift':'bitshift','RShift':'neg bitshift','FloorDiv':'f_floordiv','Mod':'f_mod','USub':'neg','Invert':'not','UAdd':'','copy':'','Eq':'f_equal','NotEq':'f_equal not','Is':'f_equal','IsNot':'f_equal not','Lt':'f_less','Gt':'exch f_less','LtE':'exch f_less not','GtE':'f_less not','In':'f_in','NotIn':'f_in not','Not':'f_truth not','bool':'f_truth','len':'length','sorted':'f_sort','str':'32 string cvs','int':'cvi','keys':'f_keys','values':'f_vals','sum':'0 exch {add} forall','abs':'abs','iteritem':'f_item'}
    if op=='slice':return z+' f_slice'
    if op=='insert':return z+' f_insert'
    if op=='unique':return z+' f_unique'
    if op=='reversed':return z+' f_rev'
    if op=='round':return z+' round cvi'
    if op=='ord':return z+' 0 get'
    if op=='chr':return '1 string dup 0 '+z+' put'
    if op=='any':return 'false '+z+' {f_truth or} forall'
    if op=='all':return 'true '+z+' {f_truth and} forall'
    if op.startswith('type_'):
        return z+' type /'+{'int':'integertype','list':'arraytype','dict':'dicttype','str':'stringtype','bool':'booleantype','tuple':'arraytype'}[op[5:]]+' eq'
    if op=='items':return '[ '+a[0]+' f_keys {dup '+a[0]+' exch get 2 array astore} forall ]'
    if op in ('method_startswith','method_endswith'):
        return a[1]+' length '+a[0]+' length gt {false} {'+a[0]+' '+('0' if op.endswith('startswith') else a[0]+' length '+a[1]+' length sub')+' '+a[1]+' length getinterval '+a[1]+' eq} ifelse'
    if op=='method_join':return z+' f_join'
    if op=='method_split':return z+' f_split' if len(a)==2 else z+' ( ) f_split'
    if op in names:return z+' '+names[op]
    if op in ('min','max'):return (a[0] if len(a)==1 else '[ '+z+' ]')+' f_'+op
    if op=='list':return a[0] if a else '[]'
    if op=='iterok':return a[0]+' '+a[1]+' length lt'
    if op=='rangeok':return a[0]+' '+a[1]+' '+a[2]+' 0 gt {lt} {gt} ifelse'
    raise ValueError('unimplemented PS op '+op)
def program(comp):
    body=[]
    for op,*n in comp.i:
        if op=='jump':cmd='/pc '+str(comp.labs[n[0]])+' def'
        elif op=='branch':
            x,l,y=n;cmd=opval(x)+' f_truth '+('' if y else 'not ')+'{/pc '+str(comp.labs[l])+' def} if'
        elif op=='return':cmd='/ret '+opval(n[0])+' def /pc -1 def'
        elif op=='mov':cmd='/'+reg(n[0])+' '+opval(n[1])+' def'
        elif op=='calc':cmd='/'+reg(n[0])+' '+calc(n[1],n[2])+' def'
        elif op=='write':
            how,name,keys,x=n;r=reg(name);v=opval(x)
            expr=v if how=='set' and not keys else r+' [ '+' '.join(map(opval,keys))+' ] '+v+' /'+how+' f_patch'
            cmd='/'+r+' '+expr+' def'
        else:raise ValueError(op)
        body.append('{ '+cmd+' }')
    lib=Path(__file__).with_name('psruntime.frag').read_text()
    return '%!PS-Adobe-3.0 Resource-ProcSet\n/layoutPrivate 128 dict def\nlayoutPrivate begin\n'+lib+'\n/steps [\n'+'\n'.join(body)+'\n] def\nend\n/layoutJob {\n layoutPrivate begin 1100 dict begin\n /'+reg('job')+' exch def /pc 0 def\n {steps pc get /pc pc 1 add def exec pc 0 lt {exit} if} loop\n ret end end\n} bind def\n'
