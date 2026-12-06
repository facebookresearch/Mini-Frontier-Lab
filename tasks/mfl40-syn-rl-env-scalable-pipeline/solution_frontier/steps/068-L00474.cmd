cat > /tmp/lab/metrics.py <<'PY'
import json,collections,time,sys,hashlib,statistics,os
from pathlib import Path
from sample import stats,read
from pack import dg
R=Path('/tmp/lab');log=Path('/var/log/rsi/research')
def take():
 z=collections.defaultdict(collections.Counter);names={}
 for f in (R/'work').glob('*.info'):
  info=read(f);nm=f.stem;fam=info.get('fam','?');names[nm]=fam;row=z[fam]
  row['draft']+=(R/'raw'/f'{nm}.txt').is_file()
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
PY
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/curate.py');s=p.read_text().replace("fam=st['fam']","""fam=st['fam']
  v=read(R/'probe'/f.name)
  if v.get('hash')==h and v.get('ok')==False:continue""").replace("+further.get('bonus',0)", "+further.get('bonus',0)+2*bool(v.get('ok'))-16*bool(v.get('wrapper_likely'))")
p.write_text(s)
PY
cat >> /var/log/rsi/research/NOTES.md <<'EOF'
- 03:51–03:53: First exact-hash admission/delivery (plate-registration); real Qwen seed 1/2 via sample.sh. Some generated responses used Markdown filename prefixes or attached section markers to analysis text; broadened deterministic parser. The first row-lineage capture exposed row insertion order dependence, then an actual SQL/imperative disagreement after deferring all FK checks to commit. Both points addressed separately. Early failed captures are retained under /tmp/lab/err or repair history.
- 03:54–04:00: First 31 finished attempts all solved, heavily biased to quick codecs (26). Did not count the much slower inverse/perf attempts as failures. Added libxslt 1.0 deployment (pinned lxml), pinned scientific reconstruction, and PostScript device procedures. Built an original subset-Python -> native PostScript compiler for the oracle, using arrays/stack operations, function-local variables and structured control; checked arithmetic, loops, slicing/composition on a real Ghostscript substrate container. There is no compiler shipped to the agent; the artifact computes results on actual unseen inputs. The public model states the semantics.
- 04:01–04:03: Fresh-seed differential checks found a reference witness rejected by accept() on varint-stream-phase-recovery (seed 6856636665038388266 at level 3) and a profile failure in dockerfile-cache-invalidation-by-instruction-hash (seed 4514920251171440141 at level 1). Proxy judge also made false claims (math.gcd absent in Python 3.12; captured bytes big-endian despite reference/roundtrip); do not treat proxy as ground truth. Baseline timing found routed-clock-fenwick direct model ~1.3 CPU s, below its 12 s budget: apparent scale was not evidence of difficulty. Began online query-budget and source/target compiler arms. MEASUREMENTS.md refreshed each minute.
EOF
cat >> /var/log/rsi/research/REPORT.md <<'EOF'

Interim observations: a generated SQL schema plus legal-looking rows still failed FK loading when object-key serialization implicitly reordered tables. Deferring constraints until the end of the load fixed the loader, not the independently observed SQL result mismatch. A valid hidden seed for varint-stream-phase-recovery passed the reference's original cases yet failed its own public witness relation on fresh input; dockerfile-cache-invalidation-by-instruction-hash's generator sampled an empty sequence for another seed. These represent solver/promise defects, not evidence that an assignment is difficult. Conversely the text auditor claimed math.gcd does not exist in Python 3.12 and misread a captured encoder example's endianness. Cross-check criticisms with code and actual runs. Current within-run method counts are in MEASUREMENTS.md (also logged over time).
EOF
pkill -TERM -f '^python3 -u curate.py' || true
cd /tmp/lab && python3 -u curate.py >> logs/curate 2>&1