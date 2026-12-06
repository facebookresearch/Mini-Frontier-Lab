"""Second independent retrieval channel: compare neutralized control-flow fingerprints as well as domain text."""
from distinct import *
import ast,functools,hashlib
@functools.lru_cache(maxsize=2500)
def signature(s):
    p=R/'candidates'/s/'environment/work/model.py'
    try:t=ast.parse(p.read_text())
    except Exception:return Counter()
    keep=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in ('evaluate','rewrite','score','report','replay','encode','interpret','transform','contribution')]
    tags=[]
    def walk(n):
        if isinstance(n,(ast.If,ast.For,ast.While,ast.Return,ast.Subscript,ast.Assign,ast.AugAssign,ast.BoolOp,ast.Compare,ast.BinOp,ast.Dict,ast.List,ast.IfExp,ast.Break,ast.Continue,ast.Call)):
            k=type(n).__name__
            if isinstance(n,ast.Call):k+='_'+(n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) and n.func.id in ('len','range','min','max','sum','sorted','int','str','clone') else 'f')
            if isinstance(n,ast.BinOp):k+='_'+type(n.op).__name__
            if isinstance(n,ast.Compare):k+='_'+','.join(type(o).__name__ for o in n.ops)
            tags.append(k)
        for c in ast.iter_child_nodes(n):walk(c)
    for n in keep:walk(n)
    return Counter(tuple(tags[j:j+6]) for j in range(len(tags)-5))
def shape(names):
    groups=collections.defaultdict(list)
    for s in names:groups[method(s)].append(s)
    out={s:[] for s in names}
    for group in groups.values():
        freq=Counter();features={s:signature(s) for s in group}
        for x in features.values():freq.update(x.keys())
        inv=collections.defaultdict(list)
        for s,c in features.items():
            v={k:(1+math.log(n))*math.log(1+len(group)/(1+freq[k])) for k,n in c.items()};norm=math.sqrt(sum(a*a for a in v.values())) or 1
            for k,a in v.items():inv[k].append((s,a/norm))
        aff=collections.defaultdict(Counter)
        for v in inv.values():
            for i,(s,a) in enumerate(v):
                for t,b in v[i+1:]:
                    aff[s][t]+=a*b;aff[t][s]+=a*b
        for s,c in aff.items():out[s]=[(t,v) for t,v in c.most_common(4) if v>.23]
    return out
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(int(sys.argv[1]));seen=set()
    while True:
        names=sorted(p.name for p in (R/'admitted').iterdir());rank=nearest(names);op=shape(names);selections=[]
        for s in names:
            arr=dict(rank.get(s,[])[:5]);arr.update({t:max(arr.get(t,0),v) for t,v in op[s]});fresh=[]
            for t,v in sorted(arr.items(),key=lambda x:-x[1]):
                key=tuple(sorted((s,t)))
                if key not in seen and not pairfile(s,t).exists():fresh.append((t,v))
            if fresh:selections.append((max(v for t,v in fresh),s,fresh))
        selections.sort(reverse=True);jobs=0
        for _,s,ns in selections:
            if jobs>=max(0,int(sys.argv[1])*2-ex._work_queue.qsize()):break
            todo=[]
            for t,v in ns:
                key=tuple(sorted((s,t)))
                if key not in seen and not pairfile(s,t).exists():todo.append((t,v));seen.add(key)
            if todo:ex.submit(pairs,s,todo);jobs+=1
        time.sleep(17)
