cat > algebra_pairs.py <<'PY'
"""Look for the same algorithm after renaming variables and fields; ignore deployment boilerplate. Measure before grouping."""
from pathlib import Path
import ast,re,json,collections,hashlib
from pack import R,write
from sample import read
D=R/'structural-cores';D.mkdir(exist_ok=True)
keep=set('range len int float bool str ord chr abs min max sorted sort reverse enumerate tuple list set dict sum zip round all any map print isinstance reversed items keys values get pop update append extend index count join split startswith endswith add discard popleft deepcopy copy sqrt log exp floor ceil lib measurement transition slot store_slot bounded_length plus minus times frem fdivi smaller larger magnitude lshiftw rshiftw for if else while word start finish stride return const signed unsigned sizeof settings n_settings config n_config probe n_probe state input n_input action n_state'.split())
def source(p,f):
 w=p/'environment/work';c=w/('twin.c' if f.startswith('campaign') else 'readback.c');
 if f in ('synth','scan','coupled','campaign','campaign-long') and c.exists():
  text=c.read_text();mark='word measurement(' if 'word measurement(' in text else 'word transition(';body=text.split(mark,1)[-1];return 'plant' if f.startswith('campaign') else 'readback',body,'c'
 for name in ['semantics.py','runtime.py']:
  z=w/name
  if z.is_file():
   a=ast.parse(z.read_text());a.body=[n for n in a.body if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.Assign,ast.Import,ast.ImportFrom))]
   for v in ast.walk(a):
    if isinstance(v,(ast.FunctionDef,ast.ClassDef)):
     v.body=[u for u in v.body if not(isinstance(u,ast.Expr) and isinstance(u.value,ast.Constant) and isinstance(u.value.value,str))]
   return {'sqlvm':'report','ps':'transform','xslt':'transform','jq':'stream','sql':'report'}.get(f,f.removeprefix('field-')),ast.unparse(a),'py'
 return '',None,None
def form(txt,lang,neutral=False):
 import io,tokenize
 var={};strings={};numbers={};parts=[]
 def role(d,z):
  if z not in d:d[z]=str(len(d))
  return d[z]
 if lang=='c':
  txt=re.sub(r'/\*.*?\*/|//[^\n]*',' ',txt,flags=re.S);tok=re.findall(r'[A-Za-z_]\w*|\d+|>>|<<|>=|<=|==|!=|\+\+|--|\S',txt)
  for t in tok:
   if re.match(r'[A-Za-z_]',t):parts.append(t if t in keep else 'v'+role(var,t))
   elif t.isdigit() and neutral and t not in ('0','1'):parts.append('c'+role(numbers,t))
   else:parts.append(t)
 else:
  import keyword
  for t,s,*_ in tokenize.generate_tokens(io.StringIO(txt).readline):
   if t in (tokenize.NAME,):parts.append(s if keyword.iskeyword(s) or s in keep else 'v'+role(var,s))
   elif t==tokenize.STRING:parts.append('f'+role(strings,s) if neutral else s)
   elif t==tokenize.NUMBER:parts.append('c'+role(numbers,s) if neutral and s not in ('0','1') else s)
   elif t in (tokenize.INDENT,tokenize.DEDENT,tokenize.OP):parts.append(str(t) if t!=tokenize.OP else s)
 if len(parts)<50:return None
 return hashlib.sha256(' '.join(parts).encode()).hexdigest()
def main():
 groups=collections.defaultdict(list);seen=set();cnt=collections.Counter()
 for z in sorted((R/'stats').glob('*.json')):
  s=read(z);n=z.stem;c=s.get('core',n);f=s.get('fam','');p=R/'cand'/n
  if (c,f) in seen or not p.exists():continue
  try:t,src,lang=source(p,f)
  except:continue
  if not src:continue
  seen.add((c,f));cnt[t]+=1
  for neutral in (False,True):
   try:sig=form(src,lang,neutral)
   except:continue
   if sig:groups[t,neutral,sig].append((n,c))
 raw=[]
 for (t,neutral,sig),xs in groups.items():
  by={c:n for n,c in xs};keys=sorted(by)
  if len(keys)>1:raw.append(dict(mechanism=t,parameterized=neutral,normalized_digest=sig,cores=keys,tasks=[by[c] for c in keys]))
 write(D/'findings.json',json.dumps(dict(counts=cnt,clusters=raw)));print('alpha normalization',dict(cnt),[(x['mechanism'],x['parameterized'],x['cores']) for x in raw][:30])
if __name__=='__main__':main()
PY
python3 -u algebra_pairs.py > logs/algebra-pairs 2>&1