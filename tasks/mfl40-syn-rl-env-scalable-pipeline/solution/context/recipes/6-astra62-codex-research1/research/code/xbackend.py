"""Specialized code generation for a standalone libxslt 1.0 document migration."""
from pathlib import Path
from xml.sax.saxutils import escape,quoteattr
from ircompiler import J,Unsupported
def a(s):return quoteattr(str(s))
def litxml(v):
    if v is None:return '<z/>'
    if type(v)==bool:return '<b>'+str(int(v))+'</b>'
    if type(v)==int:return '<n>'+str(v)+'</n>'
    if type(v)==str:return '<s><xsl:text>'+escape(v)+'</xsl:text></s>'
    if type(v)==list:return '<a>'+''.join(litxml(x) for x in v)+'</a>'
    if type(v)==dict:return '<o>'+''.join('<e k='+a(k)+'>'+litxml(x)+'</e>' for k,x in v.items())+'</o>'
    raise Unsupported('literal value')
def cp(x):return '<xsl:copy-of select='+a(x)+'/>'
def val(x):return '<xsl:value-of select='+a(x)+'/>'
def num(x):return '<n>'+val("format-number("+x+", '0')")+'</n>'
def boo(x):return '<b>'+val('number(boolean('+x+'))')+'</b>'
def choose(cond,y,n):return '<xsl:choose><xsl:when test='+a(cond)+'>'+y+'</xsl:when><xsl:otherwise>'+n+'</xsl:otherwise></xsl:choose>'
def call(f,**pars):return '<xsl:call-template name='+a(f)+'>'+''.join('<xsl:with-param name='+a(k)+' select='+a(v)+'/>' for k,v in pars.items())+'</xsl:call-template>'
def vr(k,x):return '<xsl:variable name='+a(k)+' select='+a(x)+'/>'
def fragment(k,x):return '<xsl:variable name='+a(k)+'>'+x+'</xsl:variable>'
def apply(x,mode):return '<xsl:apply-templates select='+a(x)+' mode='+a(mode)+'/>'
def tr(x):
    return '('+' or '.join([x+"[self::b]='1'",'('+x+'[self::n] and number('+x+')!=0)', '('+x+'[self::s] and string-length('+x+')!=0)', 'boolean('+x+'/*)'])+')'
def operation(op,args):
    aa=['$a'+str(i) for i in range(len(args))];x,y,z=(aa+['$null']*3)[:3]
    decl=''.join(vr('a'+str(i),s) for i,s in enumerate(args))
    def body():
        if op=='array':return '<a>'+''.join(cp(e) for e in aa)+'</a>'
        if op=='dict':return '<o>'+''.join('<e k="{string('+aa[i]+')}">'+cp(aa[i+1])+'</e>' for i in range(0,len(aa),2))+'</o>'
        if op in ('get','index'):return call('lookup',**{'a':x,'b':y,'def':z})
        if op in ('copy','UAdd','list'):return cp(x) if args else '<a/>'
        if op=='Add':return choose(x+'/self::s','<s>'+val('concat('+x+','+y+')')+'</s>',choose(x+'/self::a','<a>'+cp(x+'/*')+cp(y+'/*')+'</a>',num('number('+x+')+number('+y+')')))
        if op in ['Sub','Mult','FloorDiv','Mod','LShift','RShift']:
            u='number('+x+')';v='number('+y+')';k={'Sub':u+' - '+v,'Mult':u+' * '+v,'FloorDiv':'floor('+u+' div '+v+')','Mod':'(('+u+' mod '+v+')+'+v+') mod '+v,'LShift':u+'*math:power(2,'+v+')','RShift':'floor('+u+' div math:power(2,'+v+'))'}
            return num(k[op])
        if op=='USub':return num('-number('+x+')')
        if op=='abs':return num('math:abs(number('+x+'))')
        if op in ('Not','bool'):return boo('not('+tr(x)+')' if op=='Not' else tr(x))
        if op in ('Eq','NotEq','Is','IsNot'):
            return fragment('kx',apply(x,'key'))+fragment('ky',apply(y,'key'))+boo('string($kx)'+('=' if op in ('Eq','Is') else '!=')+'string($ky)')
        if op in ('Lt','LtE','Gt','GtE'):
            sym={'Lt':'<','LtE':'<=','Gt':'>','GtE':'>='}[op]
            return choose(x+'/self::s',fragment('cmp',call('str-cmp',s='string('+x+')',t='string('+y+')'))+boo('number($cmp)'+sym+'0'),boo('number('+x+')'+sym+'number('+y+')'))
        if op in ('In','NotIn'):
            key=fragment('kx',apply(x,'key'));hits=fragment('hits','<xsl:for-each select='+a(y+'/*')+'>'+fragment('ky',apply('.','key'))+'<xsl:if test="string($kx)=string($ky)"><y/></xsl:if></xsl:for-each>')
            cond='('+y+'/self::a and exsl:node-set($hits)/y) or ('+y+'/self::o and '+y+'/e[@k=string('+x+')]) or ('+y+'/self::s and contains('+y+','+x+'))'
            return key+hits+boo('not('+cond+')' if op=='NotIn' else cond)
        if op=='len':return choose(x+'/self::s',num('string-length('+x+')'),num('count('+x+'/*)'))
        if op=='values':return '<a>'+cp(x+'/e/*')+'</a>'
        if op=='keys':return '<a><xsl:for-each select='+a(x+'/e')+'><s>'+val('@k')+'</s></xsl:for-each></a>'
        if op=='sum':return num('sum('+x+'/*)')
        if op in ('min','max'):
            if len(aa)>1:return fragment('vals','<a>'+''.join(cp(s) for s in aa)+'</a>')+num('math:'+op+'(exsl:node-set($vals)/a/*)')
            return num('math:'+op+'('+x+'/*)')
        if op=='sorted':
            def sort(t):return '<a><xsl:for-each select='+a(x+'/*')+'><xsl:sort select="." data-type="'+t+'"/>'+cp('.')+'</xsl:for-each></a>'
            return choose(x+'/*[1]/self::n',sort('number'),sort('text'))
        if op=='int':return num('number('+x+')')
        if op=='str':return '<s>'+val('string('+x+')')+'</s>'
        if op=='rangeok':return boo('('+z+'>0 and '+x+'<'+y+') or ('+z+'<0 and '+x+'>'+y+')')
        if op=='iterok':return choose(y+'/self::s',boo('number('+x+') < string-length('+y+')'),boo('number('+x+') < count('+y+'/*)'))
        if op=='iteritem':return choose(x+'/self::o','<s>'+val(x+'/e[position()=number('+y+')+1]/@k')+'</s>',choose(x+'/self::s','<s>'+val('substring(string('+x+'),number('+y+')+1,1)')+'</s>',cp(x+'/*[position()=number('+y+')+1]')))
        raise Unsupported('XSLT operation '+op)
    return decl+body()
def live(comp):
    # Discard dead temporary values to avoid copying unrelated subtrees on every transition.
    I=comp.i;l=[set() for _ in I]
    for iteration in range(len(I)+2):
        changed=False
        for i in range(len(I)-1,-1,-1):
            op,*s=I[i];refs=[];kill=set();succ=[i+1]
            if op=='return':refs=[s[0]];succ=[]
            elif op=='jump':succ=[comp.labs[s[0]]]
            elif op=='branch':refs=[s[0]];succ.append(comp.labs[s[1]])
            elif op=='mov':kill={s[0]};refs=[s[1]]
            elif op=='calc':kill={s[0]};refs=s[2]
            elif op=='write':
                how,name,path,x=s;kill={name};refs=[*path,x]
                if path or how!='set':refs.append(('reg',name))
            v={x[1] for x in refs if x[0]=='reg'}|(set().union(*(l[j] for j in succ if j<len(l)))-kill)
            if v!=l[i]:l[i]=v;changed=True
        if not changed:break
    return l
def stylesheet(comp):
    globals=[];cache={};I=comp.i;lives=live(comp)
    def rd(x):
        if x[0]=='reg':return "$st/e[@k='"+x[1]+"']/*"
        k=J(x[1])
        if k not in cache:
            n='c'+str(len(cache));cache[k]=n;globals.append(fragment(n,litxml(x[1])))
        return 'exsl:node-set($'+cache[k]+')/*'
    def write(i,name,content):
        # Future references to old variables that survive, plus this assigned value.
        keep=sorted(lives[i+1]-{name}) if i+1<len(I) else []
        cpold=cp('$st/e['+' or '.join("@k='"+k+"'" for k in keep)+']') if keep else ''
        return '<m pc="'+str(i+1)+'"><o>'+cpold+'<e k='+a(name)+'>'+content+'</e></o></m>'
    cases=[]
    for i,ins in enumerate(I):
        op,*s=ins
        if op=='return':r='<m pc="-1"><o><e k="result">'+cp(rd(s[0]))+'</e></o></m>'
        if op=='jump':r='<m pc="'+str(comp.labs[s[0]])+'">'+cp('$st')+'</m>'
        if op=='branch':
            x,d,y=s;cond=tr(rd(x));r='<m><xsl:attribute name="pc">'+choose(cond,str(comp.labs[d]) if y else str(i+1),str(i+1) if y else str(comp.labs[d]))+'</xsl:attribute>'+cp('$st')+'</m>'
        if op=='mov':r=write(i,s[0],cp(rd(s[1])))
        if op=='calc':r=write(i,s[0],operation(s[1],[rd(x) for x in s[2]]))
        if op=='write':
            how,name,indices,x=s
            if not indices and how=='set':content=cp(rd(x))
            else:
                content=fragment('path',''.join(cp(rd(k)) for k in indices))+call('update',old=rd(('reg',name)),p='exsl:node-set($path)/*',v=rd(x),mode="'"+how+"'")
            r=write(i,name,content)
        cases.append(r)
    def tree(lo,hi):
        if hi-lo==1:return cases[lo]
        mid=(lo+hi)//2;return choose('$pc<'+str(mid),tree(lo,mid),tree(mid,hi))
    alphabet='\t\n\r'+''.join(chr(i) for i in range(32,127))
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform" xmlns:exsl="http://exslt.org/common" xmlns:math="http://exslt.org/math" exclude-result-prefixes="exsl math">\n'+
        '<!-- Standalone migration; prune dead intermediate records between specialized operations. -->\n'+fragment('nul','<z/>')+vr('null','exsl:node-set($nul)/z')+
        fragment('alphabet','<xsl:text>'+escape(alphabet)+'</xsl:text>')+'\n'+'\n'.join(globals)+'\n'+(Path(__file__).parent/'xruntime.frag').read_text()+'\n<xsl:template name="advance"><xsl:param name="m"/>'+vr('st','$m/o')+vr('pc','number($m/@pc)')+tree(0,len(I))+'</xsl:template></xsl:stylesheet>\n')
