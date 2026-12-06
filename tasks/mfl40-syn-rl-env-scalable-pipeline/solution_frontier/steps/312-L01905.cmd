cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import json
f=Path('author.py');s=f.read_text().replace('weapon|malware','rowhammer|spectre|meltdown|phishing|side[- ]channel|privilege[- ]escalation|buffer[- ]overflow[- ]exploit|firearm|artillery|warhead|bioweapon|weapon|malware').replace('and not deny.search(x[-1])','and not deny.search(x[1]+" "+x[-1])')
f.write_text(s)
f=Path('curate.py');s=f.read_text().replace('from pack import dg','from pack import dg\nfrom author import deny').replace('if r[1] in excl:continue','if r[1] in excl or deny.search(r[1]+" "+r[4]+" "+str(read(R/"work"/(r[1]+".info")).get("idea",""))):continue')
f.write_text(s)
f=Path('scheduler.json');d=json.loads(f.read_text());d['cap']=237;d['batch']=6;d['prior'].update(scan=25,stress=25,campaign=27,archive=17,synth=14,sqlvm=12);d['pair']+=['campaign'];f.write_text(json.dumps(d))
f=Path('rank_sample.py');s=f.read_text().replace("'sheet','qualify'", "'sheet','qualify','scan','stress','campaign'").replace("'archive':12,","'scan':17,'stress':19,'campaign':20,'archive':12,");f.write_text(s)
f=Path('sched.py');s=f.read_text().replace('if F>=2 and len(used)>=2:continue','if F>=3:continue').replace('weight=prior+3*F','weight=prior+5*F+2.6*bool(st.get("archive_docs"))+1.9*bool(st.get("extended"))')
f.write_text(s)
f=Path('exclude.txt');v=set(f.read_text().split()) if f.exists() else set();v.add('rowhammer-row-group-reconstruction');f.write_text('\n'.join(sorted(v))+'\n')
for x in ['raw/rowhammer-row-group-reconstruction.txt','work/rowhammer-row-group-reconstruction.info']:
 Path(x).unlink(missing_ok=True)
PY
true
python3 -u curate.py > logs/select-2 2>&1