"""Numeric supervision from the public exact-answer generator and verifiable arithmetic in Muse's own traces."""
import re, math, ast, operator, random, datetime
from pathlib import Path
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
def facts(p,answer):
    if m:=re.search(r'What is (\d+) times (\d+), plus (\d+)',p):
        a,b,c=map(int,m.groups());t=a*b
        assert str(t+c)==answer
        return f'{a} × {b} = {t}; {t} + {c} = {answer}.'
    if m:=re.search(r'from (\d+) to (\d+) inclusive are divisible by (\d+) or by (\d+)',p):
        lo,hi,c,d=map(int,m.groups());m=math.lcm(c,d)
        z=[hi//k-(lo-1)//k for k in [c,d,m]]
        assert str(z[0]+z[1]-z[2])==answer
        return (f'lcm({c}, {d}) = {m}. '+ '; '.join(f'floor({hi}/{k}) − floor({lo-1}/{k}) = {hi//k} − {(lo-1)//k} = {n}' for k,n in zip([c,d,m],z))
                +f'; {z[0]} + {z[1]} − {z[2]} = {answer}.')
    if m:=re.search(r'What is the remainder when (\d+) is divided by (\d+)',p):
        a,b=map(int,m.groups());q,r=divmod(a,b)
        assert str(r)==answer
        return f'{b} × {q} = {b*q}; {a} − {b*q} = {r}; 0 ≤ {r} < {b}.'
    if m:=re.search(r'If (\d{4}-\d\d-\d\d) is a (\w+), what day of the week is (\d{4}-\d\d-\d\d)',p):
        a=datetime.date.fromisoformat(m[1]);b=datetime.date.fromisoformat(m[3]);delta=(b-a).days
        assert b.strftime('%A')==answer
        return f'{delta} days apart; {delta} mod 7 = {delta%7}; {m[2]} + {delta%7} days = {answer}.'
    raise ValueError(p)
_SIMPLE=r'-?(?:\d{1,3}(?:,\d{3})+|\d{1,12})'
_EQ=re.compile(r'(?<![.\d,])('+_SIMPLE+r'(?:[ \t]*(?:\\times|\\cdot|[+×*−%/\-])[ \t]*'+_SIMPLE+r'){1,3})[ \t]*=[ \t]*('+_SIMPLE+r')(?![\d]|[.,]\d)')
_DATE=re.compile(r'(?<!\d)(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:3[01]|[12]\d|0?[1-9])(?!\d)')
def equations(text):
    dates=[m.span() for m in _DATE.finditer(text)]
    for m in _EQ.finditer(text):
        if any(a<m.end() and b>m.start() for a,b in dates):continue
        # An integer fragment from a space-separated thousands group is not a complete operand.
        if re.search(r'\d[^\S\n]+$',text[max(0,m.start()-9):m.start()]):continue
        if re.match(r'[^\S\n]+\d{3}(?!\d)',text[m.end():m.end()+12]):continue
        yield m
def incomplete(tail):
    return bool(re.match(r'\s*(?:\?|\.{2,}|…|,\s*(?:\?|…|\.{2,}|[-–—]|wait\b|maybe\b|not sure\b))',tail,re.I))
_U=r'(?:\d{1,3}(?:,\d{3})+|\d{1,10})'
_END=r'\s*=\s*(?P<out>'+_U+r')(?!\d|[.,]\d)'
_A=r'(?P<a>'+_U+r')';_B=r'(?P<b>'+_U+r')'
_OPS=[
    ('floor',re.compile(r'(?i)\bfloor\s*\(\s*'+_A+r'\s*/\s*'+_B+r'\s*\)'+_END)),
    ('floor',re.compile(r'(?:⌊|\\lfloor)\s*'+_A+r'\s*/\s*'+_B+r'\s*(?:\\right\s*)?(?:⌋|\\rfloor)'+_END)),
    ('mod',re.compile(r'(?i)(?<![\w.,])'+_A+r'\s*(?:\\bmod\b|\\mod\b|\bmod\b)\s*'+_B+_END)),
    ('fn',re.compile(r'(?i)\b(?P<fn>gcd|lcm|mod)\s*\(\s*(?P<a>\d{1,10})\s*,\s*(?P<b>\d{1,10})\s*\)'+_END)),
]
def operations(text):
    for name,pattern in _OPS:
        for m in pattern.finditer(text):
            if incomplete(text[m.end():m.end()+32]) or re.match(r'[^\S\n]+\d{3}(?!\d)',text[m.end():m.end()+12]):continue
            if re.search(r'(?:[0-9+×*/=^−\-]|\\(?:times|cdot|div|over))\s*$',text[max(0,m.start()-15):m.start()]):continue
            if re.match(r'\s*(?:[=+×*/^−\-]|\\(?:times|cdot|div|over)|\.\d)',text[m.end():m.end()+20]):continue
            a,b=[int(m[k].replace(',','')) for k in ['a','b']]
            op=m['fn'].lower() if name=='fn' else name
            if not b and op in ('floor','mod'):continue
            g={'floor':operator.floordiv,'mod':operator.mod,'lcm':math.lcm,'gcd':math.gcd}[op](a,b)
            if 0<=g<10**8:yield m.start('out'),m.end('out'),str(g),m['out'],m.string[m.start():m.start('out')].rstrip(' =')
def format_like(value,example):
    if re.fullmatch(r'-?\d{1,3}(?:,\d{3})+',example) and re.fullmatch(r'-?\d+',value):
        return format(int(value),',d')
    return value
def val(s):
    s=s.replace(',','').replace('×','*').replace('−','-').replace('\\times','*').replace('\\cdot','*')
    def f(n):
        if isinstance(n,ast.Constant) and type(n.value)==int:return n.value
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -f(n.operand)
        if not isinstance(n,ast.BinOp):raise ValueError()
        a,b=f(n.left),f(n.right)
        if isinstance(n.op,ast.Div):
            if not b or a%b:raise ValueError()
            return a//b
        return OPS[type(n.op)](a,b)
    return f(ast.parse(s,mode='eval').body)
def slots(r):
    comp=r['completion']
    for m in equations(comp):
        try:v=val(m[1]);actual=int(m[2].replace(',',''))
        except (ValueError,SyntaxError,KeyError,ZeroDivisionError):continue
        # Take verified true equalities only. A regex can match a suffix of a larger expression;
        # requiring equality to Muse's own written integer prevents a silently erroneous correction.
        if v!=actual or not 0<=v<=99999999 or incomplete(comp[m.end(2):m.end(2)+32]):continue
        yield m.start(2),m.end(2),str(v),'eq'
    for a,b,v,w,expr in operations(comp):
        if int(w.replace(',',''))==int(v):yield a,b,v,'op'
    last=list(re.finditer(r'Answer:\s*([A-Za-z]+|-?[\d,]+)',comp))
    if last and last[-1].group(1).replace(',','').strip().lower()==str(r['answer']).lower():
        m=last[-1];yield m.start(1),m.end(1),str(r['answer']),'answer'
def competitors(gold,rng):
    if not gold.isdigit():
        vals=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        return rng.sample([x for x in vals if x!=gold],3)
    v=int(gold);diff=[1,-1,10,-10,2,-2,rng.randint(3,9)]
    rng.shuffle(diff);return [str(v+d) for d in diff if v+d>=0 and v+d!=v][:4]
def numeric_rows(tok,rows,n=2300,seed=818):
    from steering.harness import render
    rng=random.Random(seed);groups={}
    ords=list(range(len(rows)));rng.shuffle(ords)
    for idx in ords:
        r=rows[idx];p=r['prompt'];c=r['completion']
        pp=tok(render(tok,p),add_special_tokens=False)['input_ids']
        sl=list(slots(r));rng.shuffle(sl)
        for a,b,v,source in sl[:5]:
            # Both alternatives include an authentic following delimiter, to expose differing tokenization/lengths.
            if b>=len(c):continue
            sep=c[b:b+1];s0=c[:a]
            a0=tok(s0+c[a:b]+sep,add_special_tokens=False)['input_ids']
            for alt in competitors(v,rng):
                a1=tok(s0+format_like(alt,c[a:b])+sep,add_special_tokens=False)['input_ids']
                div=next((k for k,(x,y) in enumerate(zip(a0,a1)) if x!=y),None)
                if div is None or len(pp)+div>1750 or div<2:continue
                pre=tuple(pp+a0[:div]);key=(pre,a0[div])
                if key not in groups:groups[key]=set()
                groups[key].add(a1[div])
        if len(groups)>2*n:break
    all_=[dict(ids=list(pre),right=v,wrong=sorted(w)) for (pre,v),w in groups.items() if w]
    rng.shuffle(all_)
    return all_[:n]
