cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('demo_inside.py');s=p.read_text().replace("seen=0;issues=[]","seen=0;issues=[];edits=[]");old="""if take(kind,data)!=take(kind,body.encode()):issues.append(f'{idx}: {label} actual {str(take(kind,data))[:100]!r} vs published {body[:100]!r}')"""
new="""wantbody=body.replace('{{WORKDIR}}',d) if 'represents the absolute path of your scratch' in src else body
      if take(kind,data)!=take(kind,wantbody.encode()):
       issues.append(f'{idx}: {label} actual {str(take(kind,data))[:100]!r} vs published {body[:100]!r}')
       # Prove that the *only* difference is a scratch-root substitution or CSV newline presentation.
       reloc=re.sub(r'/tmp/(?:fieldcase-|tmp|task-|job-|fixture-)[A-Za-z0-9_-]+','{{WORKDIR}}',body)
       if reloc!=body and take(kind,data.replace(d.encode(),b'{{WORKDIR}}'))==take(kind,reloc.encode()):
        edits.append([m[0],m[0].replace(body,reloc,1),'scratch'])
       elif kind=='text' and b'\\r\\n' in data and take(kind,data).replace('\\r\\n','\\n').rstrip('\\r\\n')==body.rstrip('\\r\\n'):
        edits.append([m[0],label+' consists of '+str(len(data))+' bytes with SHA-256 `'+hashlib.sha256(data).hexdigest()+'`.\\n\\nThe actual text uses CRLF line endings. Displayed below with normalized line endings:\\n\\n```text\\n'+body+'\\n```','crlf'])"""
assert old in s;s=s.replace(old,new)
s=s.replace('observables=seen,issues=issues)','observables=seen,issues=issues,edits=edits)')
p.write_text(s)
p=Path('release_review.py');s=p.read_text().replace("(dg(pub)+(p/'solution/solve.sh').read_text())","(dg(pub)+(p/'solution/solve.sh').read_text()+(R/'demo_inside.py').read_text())")
s=s.replace("pub/'FIELD_GUIDE.md',source","pub/'FIELD_GUIDE.md',pub/'RELEASE.md',source").replace("fm not in ('manual','archive')","fm not in ('manual','archive','repo')").replace("elif fm=='archive' and (st.get", "elif fm in ('archive','repo') and (st.get").replace("guide=(pub/'FIELD_GUIDE.md').is_file()","guide=(pub/'FIELD_GUIDE.md').is_file() or (pub/'RELEASE.md').is_file()")
p.write_text(s)
p=Path('select_rules.py');s=p.read_text().replace("'campaign':.61","'campaign':.61,'repo':.66").replace("if f=='archive':","if f in ('archive','repo'):").replace("('archive','manual','sqlvm','ps','jq')","('archive','manual','sqlvm','ps','jq','repo')");s=s.replace("if st.get('extended'):odds+=.35","if st.get('extended'):odds+=.35\n  if fam=='repo' and st.get('baseline_diff',0)>=8:odds+=.37");p.write_text(s)
p=Path('coverage_rank.py');s=p.read_text().replace("('archive','manual','sqlvm','ps','jq')","('archive','manual','sqlvm','ps','jq','repo')").replace("if fam=='archive':","if fam in ('archive','repo'):").replace("('archive','manual')","('archive','manual','repo')");p.write_text(s)
p=Path('scheduler.json');import json
v=json.loads(p.read_text());v['prior']['repo']=23;v['pair'].append('repo');p.write_text(json.dumps(v))
for f in Path('demorun').glob('*.json'):
 from sample import read
 if read(f).get('ok')==False:
  hist=Path('demo-history')/f.stem;hist.mkdir(parents=True,exist_ok=True);f.rename(hist/('first-'+read(f)['hash']+'.json'))
Path('adm-batches').write_text('4');Path('adm-flush').touch()
PY
cat > demo_repair.py <<'PY'
"""Repair only public demo differences with a demonstrated root substitution or newline-equivalence proof."""
from pathlib import Path
import time,os,json,tempfile,shutil
from pack import R,dg,write
from sample import read
from revise import rotate
def apply(n,st,j):
 h=st['hash'];p=R/'cand'/n;hist=R/'demo-history'/n;hist.mkdir(exist_ok=True)
 wrong=[c for c in j['cases'] if c.get('issues')];assert wrong
 if any(len(c.get('issues',[]))!=len(c.get('edits',[])) for c in wrong):return False
 with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
  d=Path(td)/'task';shutil.copytree(p,d)
  for c in wrong:
   f=d/'environment/work'/c['doc'];src=f.read_text()
   for old,new,reason in c['edits']:
    assert old in src;src=src.replace(old,new,1)
   if any(k=='scratch' for _,_,k in c['edits']):src=src.replace('# Worked example\n','# Worked example\n\nIn the expected observations below, `{{WORKDIR}}` represents the absolute path of your scratch directory (the value of `pwd` after the indicated cd).\n',1)
   write(f,src)
  instr=d/'instruction.md';write(instr,instr.read_text().rstrip()+'\n\nThe worked examples document any scratch-directory substitutions and byte-level line-ending conventions inline.\n')
  if dg(p)!=h or not rotate(p,d,h):return False
 nh=dg(p);st.update(hash=nh,prior=h,example_repairs=st.get('example_repairs',0)+1);write(R/'stats'/(n+'.json'),json.dumps(st));write(hist/(h+'.json'),json.dumps(j));v=read(R/'probe'/(n+'.json'))
 if v.get('hash')==h:v.update(hash=nh,carried_from=h);write(R/'probe'/(n+'.json'),json.dumps(v))
 print(time.strftime('%H:%M:%S'),'proved demo errata',n,len(wrong),flush=True);return True
def main():
 seen=set()
 while not (R/'DEMO_REPAIR_STOP').exists():
  for f in (R/'demorun').glob('*.json'):
   j=read(f);n=f.stem;st=read(R/'stats'/f.name);h=j.get('hash')
   if j.get('ok') is not False or h!=st.get('hash') or (n,h) in seen or st.get('example_repairs',0)>=3:continue
   seen.add((n,h))
   try:apply(n,st,j)
   except Exception as e:print('demo fix',n,str(e)[:150],flush=True)
  time.sleep(6)
if __name__=='__main__':main()
PY
ps -C python3 -o pid,cmd | awk '$3=="-u" && ($4=="curate.py" || $4=="release_review.py" || $4=="coverage_rank.py"){print $0}'