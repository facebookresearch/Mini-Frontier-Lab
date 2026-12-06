import json,collections,time,sys,hashlib,statistics,os
from pathlib import Path
from sample import stats,read
from pack import dg
R=Path('/tmp/lab');log=Path('/var/log/rsi/research')
def take():
 z=collections.defaultdict(collections.Counter);names={}
 for f in (R/'work').glob('*.info'):
  info=read(f);nm=f.stem;fam=info.get('fam','?');names[nm]=fam;row=z[fam]
  row['draft']+=int((R/'raw'/f'{nm}.txt').is_file() or fam in ('bank','mathbank','manual','sqlvm','bridge','synth','archive','archive-draft','releng','scan','stress') or fam.startswith('field-'))
  if (R/'cand'/nm).is_dir():row['pack']+=1
  st=read(R/'stats'/f'{nm}.json');h=st.get('hash')
  for dir,key in [('adm','admit'),('qa','qa'),('probe','fuzz')]:
   rec=read(R/dir/f'{nm}.json')
   if h and rec.get('hash')==h:
    row[key+'Yes' if rec.get('ok') else key+'No']+=1
  a,q,v=[read(R/dr/f'{nm}.json') for dr in ['adm','qa','probe']]
  if h and all(t.get('hash')==h and t.get('ok') for t in (a,q,v)):row['joint']+=1
  if (Path('/app/output/tasks')/nm).is_dir():row['out']+=1
 versions=stats()
 for (nm,h),rs in versions.items():
  fam=names.get(nm,'?');z[fam].update(b for _,b in rs)
  k=len([1 for _,b in rs if b in ('S','F')]);z[fam]['sampled']+=1
  if k:z[fam]['finishedTasks']+=1
  if sum(b=='F' for _,b in rs)>=2:z[fam]['twoF']+=1
 return {k:dict(v) for k,v in z.items()}
def table(data):
 hdr='| family | drafts | packaged | admitted / checked | judge pass / checked | fresh-input pass / checked | pass all three | Qwen solved / finished | open / other | delivered |'
 rows=[hdr,'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for k,r in sorted(data.items()):
  r=collections.Counter(r);rows.append('| '+' | '.join([k,str(r['draft']),str(r['pack']),f"{r['admitYes']} / {r['admitYes']+r['admitNo']}",f"{r['qaYes']} / {r['qaYes']+r['qaNo']}",f"{r['fuzzYes']} / {r['fuzzYes']+r['fuzzNo']}",str(r['joint']),f"{r['S']} / {r['S']+r['F']}",f"{r['O']} / {r['U']}",str(r['out'])])+' |')
 return '\n'.join(rows)
def main():
 while True:
  z=take();now=time.strftime('%H:%M:%S',time.gmtime());rec=dict(utc=now,methods=z)
  with (log/'measurements.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  tmp=log/'MEASUREMENTS.tmp';tmp.write_text(f'# Local measurements at {now} UTC\n\n'+table(z)+'\n\nDrafts are completed, untrusted author responses. Packaged means the reference passed the original cases during container capture. Admission is the official harness. Judge is an independent local specification verdict on the current files, not the external grade. Fresh-input checks use a separate seed set; see REPORT.md for limits. Open or infrastructure/other endings never count as finished failures. The Qwen column includes all sampled versions; exact delivered versions are reported separately at the end.\n');tmp.replace(log/'MEASUREMENTS.md')
  if 'once' in sys.argv:break
  time.sleep(55)
if __name__=='__main__':main()
