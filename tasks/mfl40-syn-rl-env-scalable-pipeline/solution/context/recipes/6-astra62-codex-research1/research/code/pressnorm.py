"""Normalize author shorthand for display-list expressions into typed value constructors."""
OPS=set("lit list obj at get + - * // % == != < <= > >= in and or & | ^ << >> ifelse not neg len sum str int min max abs sorted keys values".split())|{'not in'}
def expr(x):
    if isinstance(x,dict):return ['obj',*(z for k,v in x.items() for z in (k,expr(v)))]
    if not isinstance(x,list):return x
    if not x:return ['list']
    op=x[0]
    if op=='lit' and len(x)==2:
        def hasvar(y):return isinstance(y,str) and y.startswith('$') or isinstance(y,list) and any(map(hasvar,y)) or isinstance(y,dict) and any(map(hasvar,y.values()))
        return expr(x[1]) if isinstance(x[1],(list,dict)) and hasvar(x[1]) else x
    if not isinstance(op,str) or op not in OPS:return ['list',*(expr(v) for v in x)]
    return [op,*(expr(v) for v in x[1:])]
def normalize(block):
    if block and isinstance(block[0],str):block=[block]
    out=[]
    for st in block:
        op,*a=st
        if op in ('set','append'):ns=[a[0],expr(a[1])]
        elif op in ('if','while'):ns=[expr(a[0]),*(normalize(v) for v in a[1:])]
        elif op=='for':ns=[a[0],a[1] if isinstance(a[1],list) and a[1][:1]==['range'] else expr(a[1]),normalize(a[2])]
        elif op=='range':ns=[a[0],*(expr(v) for v in a[1:-1]),normalize(a[-1])]
        elif op=='return':ns=[expr(a[0])]
        else:ns=a
        out.append([op,*ns])
    return out
