import re,ast
from pathlib import Path
def atom(t):
    if not isinstance(t,str) or t and not re.fullmatch(r'[a-zA-Z0-9_./@+:=~|\-]+',t):raise ValueError('not an atomic Make word: '+repr(t)[:100])
    return t
def ident(n):
    if not isinstance(n,str) or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',n):raise ValueError('bad identifier '+str(n)[:75])
    return n
def call(n,*a):return '$(call .mp.'+n+(','+','.join(a) if a else '')+')'
def mf(n,*a):return '$('+n+' '+','.join(a)+')'
def ref(n):return '$('+n+')'
class Gen:
    def __init__(self):
        self.mac=[];self.vars=set();self.maps=set();self.k=0;self.n=0
    def label(self,k='b'):self.k+=1;return k+str(self.k)
    def v(self,k):
        k=ident(k.lstrip('$'));self.vars.add(k);return '.mp.s.'+k,'v_'+k
    def m(self,k):k=ident(k.lstrip('$'));self.maps.add(k);return '.mp.m.'+k+'.','m_'+k
    def exp(self,e):
        if isinstance(e,str):
            if e.startswith('$'):k,p=self.v(e[1:]);return ref(k),p
            return atom(e),repr([e] if e else [])
        if e==[]:return '', '[]'
        if not isinstance(e,list) or not e:raise ValueError('bad expr '+str(e))
        op,*a=e
        if isinstance(op,list) or isinstance(op,str) and op.startswith('$'):return self.exp(['words',*e])
        if op in ('list','concat_words','add'):op='words'
        if op in ('eq','ne','shorter','member','any','not','and','or','starts','ends'):
            x,p=self.cond(e);return mf('if',x,'1',''),'(["1"] if '+p+' else [])'
        if op in ('words','cat'):
            xs=[self.exp(v) for v in a];mk=' '.join(i[0] for i in xs);py=' + '.join(i[1] for i in xs) or '[]'
            return (call('one',mk),'_word("".join('+py+'))') if op=='cat' else (mf('strip',mk),'('+py+')')
        if op in ('cfg','map'):
            key,p=self.exp(a[-1]);mm,py=('CFG_','job') if op=='cfg' else self.m(a[0])
            return ref(mm+(call('one',key) if op=='cfg' else call('key',key))),py+'.get("".join('+p+'), [])'
        if op in ('head','last','tail','init','uniq','reverse','sort','count'):
            x,p=self.exp(a[0])
            if op=='tail':return call('tail',x),'('+p+')[1:]'
            if op=='init':return call('init',x),'('+p+')[:-1]'
            if op=='uniq':return call('uniq',x),'list(dict.fromkeys('+p+'))'
            if op=='reverse':return call('rev',x),'list(reversed('+p+'))'
            if op=='count':return mf('words',x),'[str(len('+p+'))]'
            if op=='sort':return mf('sort',x),'sorted(set('+p+'))'
            return mf('firstword' if op=='head' else 'lastword',x),'('+p+')['+(':1' if op=='head' else '-1:')+']'
        if op in ('only','without','prefix','suffix'):
            x,p=self.exp(a[0]);y,q=self.exp(a[1])
            if op in ('only','without'):return mf('filter' if op=='only' else 'filter-out',y,x),'_filter('+p+', '+q+', '+str(op=='only')+')'
            return mf('addprefix' if op=='prefix' else 'addsuffix',call('one',x),y),'_affix('+p+', '+q+', '+str(op=='prefix')+')'
        if op=='subst':
            old,new=atom(a[0]),atom(a[1]);assert old;x,p=self.exp(a[2]);return mf('strip',mf('subst',old,new,x)),'_subst('+repr(old)+', '+repr(new)+', '+p+')'
        if op=='ifelse':
            c,p=self.cond(a[0]);u,v=self.exp(a[1]);y,z=self.exp(a[2]);return mf('if',c,u,y),'('+v+' if '+p+' else '+z+')'
        if all(isinstance(z,str) and not z.startswith('$') for z in e):
            vals=[atom(z) for z in e if z];return ' '.join(vals), repr(vals)
        raise ValueError('unrecognized Make expr '+str(e)[:135])
    def cond(self,c):
        op,*a=c
        if op in ('eq','ne','shorter','member'):
            x,p=self.exp(a[0]);y,q=self.exp(a[1])
            if op in ('eq','ne'):
                z=call('eq',x,y);return (z if op=='eq' else mf('if',z,'','1')),'('+p+(' == ' if op=='eq' else ' != ')+q+')'
            if op=='shorter':return mf('word',mf('words','x '+x),y),'(len('+p+') < len('+q+'))'
            return mf('filter',call('one',x),y),'("".join('+p+') in '+q+')'
        if op=='any':x,p=self.exp(a[0]);return mf('strip',x),'bool('+p+')'
        if op=='not':x,p=self.cond(a[0]);return mf('if',x,'','1'),'(not '+p+')'
        if op in ('and','or'):
            xs=[self.cond(v) for v in a];return mf(op,*(x[0] for x in xs)),'('+(' '+op+' ').join(x[1] for x in xs)+')'
        if op in ('starts','ends'):
            x,p=self.exp(a[0]);frag,q=self.exp(a[1]);pat=call('one',frag);k=pat+'%' if op=='starts' else '%'+pat
            # An empty word has both the empty prefix and suffix. Empty patterns match by definition.
            return mf('if',pat,mf('filter',k,call('one',x)),'1'),'("".join('+p+')).'+op+'with("".join('+q+'))'
        if op in ('cfg','map','head','last','tail','init','uniq','reverse','sort','count','only','without','prefix','suffix','words','cat'):
            x,p=self.exp(c);return mf('strip',x),'bool('+p+')'
        raise ValueError('unrecognized condition '+str(c)[:95])
    def block(self,stmts,d=1):
        if stmts and isinstance(stmts[0],str):stmts=[stmts]
        py=[];mk=[];label=self.label();pad='    '*d
        for st in stmts:
            self.n+=1;op,*a=st
            if op in ('set','add'):
                k,p=self.v(a[0]);x,q=self.exp(a[1]);mk.append(mf('eval',k+' '+(':=' if op=='set' else '+=')+' '+mf('strip',x)));py.append(pad+p+' = '+('' if op=='set' else p+' + ')+q)
            elif op=='put':
                mm,m=self.m(a[0]);k,p=self.exp(a[1]);x,q=self.exp(a[2]);mk.append(mf('eval',mm+call('key',k)+' := '+mf('strip',x)));py.append(pad+m+'["".join('+p+')] = '+q)
            elif op=='emit':
                x,p=self.exp(a[0]);mk.append(mf('eval','.mp.plan += '+mf('strip',x)));py.append(pad+'result.extend('+p+')')
            elif op in ('if','while'):
                x,p=self.cond(a[0]);child,ps=self.block(a[1],d+1);py.append(pad+op+' '+p+':');py+=ps
                if op=='if':
                    if len(a)>2:
                        alt,ps=self.block(a[2],d+1);py.append(pad+'else:');py+=ps
                    else:alt=None
                    mk.append(mf('if',x,call(child),call(alt) if alt else ''))
                else:
                    lp=self.label('again');self.mac.append('.mp.'+lp+' = '+mf('if',x,call(child)+call(lp),'')+'\n');mk.append(call(lp))
            elif op=='for':
                k,p=self.v(a[0]);x,q=self.exp(a[1]);sub,ps=self.block(a[2],d+1);it='.mp.'+self.label('it')
                mk.append(mf('foreach',it,x,mf('eval',k+' := '+ref(it))+call(sub)));py.append(pad+'for _word_iter'+str(self.k)+' in list('+q+'):');py.append(pad+'    '+p+' = [_word_iter'+str(self.k)+']');py+=ps
            else:raise ValueError('unknown Make statement '+str(st)[:100])
        if not py:py=[pad+'pass']
        self.mac.append('.mp.'+label+' = '+''.join(mk)+'\n');return label,py
MK=r""".mp.empty :=
.mp.space := $(.mp.empty) $(.mp.empty)
.mp.one = $(subst $(.mp.space),,$(strip $(1)))
.mp.key = $(subst :,!C!,$(subst =,!E!,$(call .mp.one,$(1))))
.mp.eq = $(filter A$(subst $(.mp.space),!,$(strip $(1))),A$(subst $(.mp.space),!,$(strip $(2))))
.mp.tail = $(wordlist 2,$(words $(1)),$(1))
.mp.init = $(wordlist 1,$(words $(call .mp.tail,$(1))),$(1))
.mp.rev = $(if $(strip $(1)),$(call .mp.rev,$(call .mp.tail,$(1))) $(firstword $(1)))
.mp.uniq = $(if $(strip $(1)),$(firstword $(1)) $(call .mp.uniq,$(filter-out $(firstword $(1)),$(1))))
"""
PYLIB="""
def _word(x):return [x] if x else []
def _filter(v,w,keep):
    allowed=set(w)
    return [x for x in v if (x in allowed)==keep]
def _affix(prefix,words,left):
    fragment=''.join(prefix)
    return [fragment+x if left else x+fragment for x in words]
def _subst(before,after,words):
    return [v for x in words if (v:=x.replace(before,after))]
"""
def compile_make(src):
    t=ast.parse(src);doc=ast.get_docstring(t) or '';assert len(doc)>140
    plan=next(ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and any(getattr(z,'id','')=='PLAN' for z in n.targets))
    c=Gen();root,py=c.block(plan)
    if c.n<16:raise ValueError('too simple')
    init=''.join('    v_'+k+' = []\n' for k in sorted(c.vars))+''.join('    m_'+k+' = {}\n' for k in sorted(c.maps))
    pub=repr(doc)+'\n'+PYLIB+'\ndef evaluate(job):\n    result = []\n'+init+'\n'.join(py)+'\n    return result\n';compile(pub,'model.py','exec')
    native=MK+''.join('.mp.s.'+k+' :=\n' for k in sorted(c.vars))+''.join(c.mac)+'.mp.plan :=\n.mp.run := '+call(root)+'\nPLAN := $(strip $(.mp.plan))\n'
    cf=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='cases')
    im='\n'.join(ast.unparse(n) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom)))
    return doc,pub,native,im+'\n'+ast.get_source_segment(src,cf)+'\n',c.n
