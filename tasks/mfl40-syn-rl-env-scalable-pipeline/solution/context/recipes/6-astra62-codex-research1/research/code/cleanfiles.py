import ast,re
def python(s,need=None):
    lines=s.strip().splitlines();opts=[s]
    opts+=re.findall(r'(?ms)^[ \t]*```(?:python3?|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*(?=\n|$)',s)
    starts=[i for i,l in enumerate(lines[:22]) if re.match(r'^(?:\#|from |import |def |class |[A-Z][A-Z_]*\s*=|\"\"\"|\x27\x27\x27)',l)]
    stops=sorted(set([len(lines)]+[i for i,l in enumerate(lines) if l.strip() in ('```','---','~~~')][-5:]),reverse=True)
    for i in starts[:6]:
        for j in stops:
            if j>i:opts.append('\n'.join(lines[i:j]))
    for c in opts:
        try:
            t=ast.parse(c.strip())
            if need and not any(isinstance(n,ast.FunctionDef) and n.name==need for n in t.body):continue
            if not t.body:continue
            return c.strip()+'\n'
        except (SyntaxError,ValueError):pass
    return s
