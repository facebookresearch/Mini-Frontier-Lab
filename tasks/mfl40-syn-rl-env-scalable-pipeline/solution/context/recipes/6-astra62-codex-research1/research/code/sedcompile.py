"""Dual code generator for stateful ASCII text filters: ordinary Python and standalone GNU sed."""
import ast,re
SEP=r'\x1e';TAG=r'\x1f';EN=r'\x1a';KV=r'\x1b';EL=r'\x1d';CUT=r'\x1c'
CH=r'[^\x1e]*'
def literal(s):
    if not isinstance(s,str) or any(not(c=='\t' or 32<=ord(c)<=126) for c in s):raise ValueError('expected one ASCII literal: '+repr(s)[:55])
    return s
def esc(s):return ''.join('\\'+c if c in r'\.^$*+?()[]{}|~' else c for c in literal(s))
def rep(s):return ''.join('\\'+c if c in r'\&~' else c for c in literal(s))
class Code:
    def __init__(self):
        self.sl=[];self.py=[];self.keys=set();self.c=0;self.ir=0;self.phase='';self.stor('s','line')
    def name(self,p):
        self.c+=1;return p+str(self.c)
    def stor(self,tag,k):
        if isinstance(k,str):k=k.lstrip('$')
        if not isinstance(k,str) or not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*',k):raise ValueError('bad register '+str(k))
        k=tag+'_'+k;self.keys.add(k);return k
    def tmp(self):return self.stor('t',self.name('scratch'))
    def add(self,*xs):self.sl.extend(xs)
    def put(self,d,txt):self.py.append('    '*d+txt)
    def sub(self,a,b):self.add('s~'+a+'~'+b+'~')
    def addr(self,a,yes):self.add('\\~'+a+'~b '+yes)
    def mark(self,k):return SEP+k+TAG
    def load(self,k):self.sub('^('+CH+')('+SEP+'.*'+self.mark(k)+')('+CH+')',r'\3\2\3')
    def save(self,k):self.sub('^('+CH+')('+SEP+'.*'+self.mark(k)+')'+CH,r'\1\2\1')
    def append(self,k):self.sub('^('+CH+')('+SEP+'.*'+self.mark(k)+')('+CH+')',r'\1\3\2\3')
    def iso(self,*cmd):self.add('h','s~'+SEP+'.*~~',*cmd,'G',r's~\n[^\x1e]*~~')
    def expr(self,e):
        if isinstance(e,str):
            if e.startswith('$'):
                k=self.stor('s',e[1:]);self.load(k);return k
            self.sub('^'+CH,rep(e));return repr(e)
        if not isinstance(e,list) or not e:raise ValueError('bad expression '+str(e)[:90])
        op,*a=e
        if op=='lit':
            s=literal(a[0]);self.sub('^'+CH,rep(s));return repr(s)
        if op=='cat':
            ts=[];ps=[]
            for x in a:
                p=self.expr(x);t=self.tmp();self.save(t);ts.append(t);ps.append(p)
            self.sub('^'+CH,'')
            for t in ts:self.append(t)
            return '('+' + '.join(ps)+')' if ps else "''"
        if op in ('before','after','rbefore','rafter'):
            p=self.expr(a[0]);delim=literal(a[1]);assert delim and len(a)==2
            islast=op.startswith('r');left=op.endswith('before');q='s~'+('^(.*)' if islast else '')+esc(delim)+'~'+(r'\1' if islast else '')+CUT+'~'
            self.iso(q,*(['s~'+CUT+'.*~~'] if left else [r'/\x1c/!s~.*~~','s~^[^'+CUT+']*'+CUT+'~~']))
            return '_part('+p+', '+repr(delim)+', '+repr(islast)+', '+repr(left)+')'
        if op in ('lower','upper','trim','replace'):
            p=self.expr(a[0])
            if op=='trim':self.iso('s~^[ \t]*~~','s~[ \t]*$~~');return '('+p+").strip(' \\t')"
            if op=='replace':
                assert len(a)==3 and a[1];self.iso('s~'+esc(a[1])+'~'+rep(a[2])+'~g');return '('+p+').replace('+repr(a[1])+', '+repr(a[2])+')'
            self.iso('s~.*~'+(r'\L&' if op=='lower' else r'\U&')+'~');return '('+p+').'+op+'()'
        if op in ('front','back'):
            k=self.stor('q',a[0]);self.load(k)
            if op=='front':self.iso('s~^'+EL+'~~','s~'+EL+'.*~~')
            else:self.iso('s~^.*'+EL+'~~')
            return '('+k+('[-1]' if op=='back' else '[0]')+' if '+k+" else '')"
        if op=='lookup':
            k=self.stor('m',a[0]);v=self.expr(a[1]);ok=self.name('found');end=self.name('loaded')
            rg='^('+CH+')('+SEP+'.*'+self.mark(k)+CH+')'+EN+r'\1'+KV+'([^'+EN+SEP+']*)'
            self.addr(rg,ok);self.sub('^'+CH,'');self.add('b '+end,':'+ok);self.sub(rg,r'\3\2'+EN+r'\1'+KV+r'\3');self.add(':'+end)
            return k+'.get('+v+", '')"
        if op=='ifelse':
            yes=self.name('yes');no=self.name('no');end=self.name('merge')
            pp=self.cond(a[0],yes,no);self.add(':'+yes);y=self.expr(a[1]);self.add('b '+end,':'+no);n=self.expr(a[2]);self.add(':'+end);return '('+y+' if '+pp+' else '+n+')'
        raise ValueError('unknown expr '+str(e)[:160])
    def cond(self,co,yes,no):
        op,*a=co
        if op=='not':return '(not '+self.cond(a[0],no,yes)+')'
        if op in ('and','or'):
            ps=[]
            for i,x in enumerate(a):
                nex=self.name('test') if i+1<len(a) else (yes if op=='and' else no)
                ps.append(self.cond(x,nex if op=='and' else yes,no if op=='and' else nex))
                if i+1<len(a):self.add(':'+nex)
            if not a:raise ValueError('empty logical connective')
            return '('+(' '+op+' ').join(ps)+')'
        if op in ('eq','ne'):
            p=self.expr(a[0]);t=self.tmp();self.save(t);q=self.expr(a[1]);rg='^('+CH+')'+SEP+'.*'+self.mark(t)+r'\1'+SEP;self.addr(rg,yes if op=='eq' else no);self.add('b '+(no if op=='eq' else yes));return '('+p+(' == ' if op=='eq' else ' != ')+q+')'
        if op in ('starts','ends','contains'):
            p=self.expr(a[0]);v=esc(a[1]);rg='^'+('' if op=='starts' else CH)+v+(SEP if op=='ends' else '')
            self.addr(rg,yes);self.add('b '+no)
            return '('+p+').'+op+'with('+repr(a[1])+')' if op!='contains' else '('+repr(a[1])+' in '+p+')'
        if op=='has':
            k=self.stor('m',a[0]);p=self.expr(a[1]);self.addr('^('+CH+')'+SEP+'.*'+self.mark(k)+CH+EN+r'\1'+KV,yes);self.add('b '+no);return '('+p+' in '+k+')'
        if op=='nonempty':
            k=self.stor('q',a[0]);self.addr(self.mark(k)+EL,yes);self.add('b '+no);return 'bool('+k+')'
        raise ValueError('unknown condition '+str(co)[:130])
    def block(self,stmts,d):
        if stmts and isinstance(stmts[0],str):stmts=[stmts]
        if not stmts:self.put(d,'pass')
        for st in stmts:
            op,*a=st;self.ir+=1
            if op=='set':
                k=self.stor('s',a[0]);v=self.expr(a[1]);self.save(k);self.put(d,k+' = '+v)
            elif op=='emit':
                v=self.expr(a[0]);self.add('h','s~'+SEP+'.*~~','p','g');self.put(d,'out.append('+v+')')
            elif op in ('put','drop'):
                k=self.stor('m',a[0]);p=self.expr(a[1]);t=self.tmp();self.save(t)
                if op=='put':v=self.expr(a[2]);u=self.tmp();self.save(u)
                self.load(t);self.sub('^('+CH+')('+SEP+'.*'+self.mark(k)+CH+')'+EN+r'\1'+KV+'[^'+EN+SEP+']*',r'\1\2')
                if op=='drop':self.put(d,k+'.pop('+p+', None)')
                else:
                    self.sub('^('+CH+')',EN+r'\1'+KV);self.append(u);self.sub('^('+CH+')('+SEP+'.*'+self.mark(k)+')',r'\1\2\1');self.put(d,k+'['+p+'] = '+v)
            elif op in ('push','unshift'):
                k=self.stor('q',a[0]);v=self.expr(a[1]);self.sub('^('+CH+')('+SEP+'.*'+self.mark(k)+')('+CH+')',r'\1\2'+(r'\3'+EL+r'\1' if op=='push' else EL+r'\1\3'));self.put(d,k+('.append(' if op=='push' else '.appendleft(')+v+')')
            elif op in ('pop','shift'):
                k=self.stor('q',a[0]);t=self.stor('s',a[1]);self.expr(['back' if op=='pop' else 'front',a[0]]);self.save(t);self.load(k);self.iso(('s~'+EL+'[^'+EL+']*$~~') if op=='pop' else ('s~^'+EL+'[^'+EL+']*~~'));self.save(k);self.put(d,t+' = '+k+('.pop()' if op=='pop' else '.popleft()')+' if '+k+" else ''")
            elif op in ('clearq','clearm'):
                k=self.stor('q' if op=='clearq' else 'm',a[0]);self.sub('^'+CH,'');self.save(k);self.put(d,k+'.clear()')
            elif op in ('if','while'):
                yes=self.name('body');no=self.name('other');end=self.name('done');top=self.name('again');self.add(':'+top)
                p=self.cond(a[0],yes,no);self.add(':'+yes);self.put(d,op+' '+p+':');self.block(a[1],d+1)
                self.add('b '+(top if op=='while' else end),':'+no)
                if len(a)>2:
                    assert op=='if';self.put(d,'else:');self.block(a[2],d+1)
                self.add(':'+end)
            elif op=='next' and self.phase=='LINE':self.add('b recordend');self.put(d,'raise _NextLine')
            else:raise ValueError('unknown or misplaced statement '+str(st)[:110])
def compile_tape(src):
    tree=ast.parse(src);doc=ast.get_docstring(tree) or '';assert len(doc)>140
    blocks={t.id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name) and t.id in ('START','LINE','END')}
    x=Code();parts={};py={}
    for phase,ind in [('START',3),('LINE',3),('END',1)]:
        x.sl=[];x.py=[];x.phase=phase;x.block(blocks.get(phase,[]),ind);parts[phase]=x.sl;py[phase]=x.py
    if x.ir<14 or not blocks.get('LINE'):raise ValueError('too trivial or missing LINE')
    fields=SEP+'INIT'+TAG+''.join(x.mark(k) for k in sorted(x.keys))+SEP+'ZZZ'
    sed=['1 {','x','s~^$~'+fields+'~','x','}','G',r's~^([^\n]*)\n(.*'+x.mark('s_line')+')'+CH+r'~\2\1~','1 {',*parts['START'],'}',*parts['LINE'],':recordend','$ {',*parts['END'],'}','s~^'+CH+'~~','h','d']
    pub=repr(doc)+"\nfrom collections import deque\n\nclass _NextLine(Exception): pass\n\ndef _part(s, delimiter, last, left):\n    values = s.rpartition(delimiter) if last else s.partition(delimiter)\n    if not values[1]: return s if left else ''\n    return values[0] if left else values[2]\n\ndef rewrite(text):\n    if not text: return ''\n    out = []\n"
    pub+=''.join('    '+k+' = '+('{}' if k.startswith('m_') else 'deque()' if k.startswith('q_') else "''")+'\n' for k in sorted(x.keys) if not k.startswith('t_'))
    pub+="    for index, s_line in enumerate(text[:-1].split('\\n')):\n        if index == 0:\n"+'\n'.join(py['START'])+'\n        try:\n'+'\n'.join(py['LINE'])+'\n        except _NextLine:\n            pass\n'+'\n'.join(py['END'])+"\n    return ''.join(line + '\\n' for line in out)\n";compile(pub,'model.py','exec')
    case=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cases')
    imports='\n'.join(ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
    fixtures=imports+'\n'+ast.get_source_segment(src,case).replace('def cases(','def _documents(',1)+"\n\ndef cases(seed):\n    for lines in _documents(seed):\n        if isinstance(lines,str): yield lines if not lines or lines.endswith('\\n') else lines + '\\n'\n        else: yield ''.join(line + '\\n' for line in lines)\n"
    return doc,pub,'\n'.join(sed)+'\n',fixtures,x.ir
