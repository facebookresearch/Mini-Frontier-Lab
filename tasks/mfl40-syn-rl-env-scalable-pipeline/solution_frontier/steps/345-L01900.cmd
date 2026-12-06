cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
f=Path('select_rules.py');s=f.read_text()
s=s.replace("b=geth('audit2',n,h)","b=geth('audit2',n,h);port=geth('portqa',n,h);demo=geth('demorun',n,h)\n if demo.get('ok') is False:return False,q,demo")
s=s.replace("[('spec2',deep),('audit2',b)]","[('spec2',deep),('audit2',b),('portqa',port)]").replace("if cf.get('ok') or deep.get", "if port.get('ok') or cf.get('ok') or deep.get").replace("('spec2','audit2'))","('spec2','audit2','portqa'))").replace("(deep or b or cf)","(port or deep or b or cf)")
f.write_text(s)
f=Path('resolve_v2.py');s=f.read_text().replace("for which in ('spec2','audit2'):","for which in ('spec2','audit2','portqa'):").replace("s=material(p);evidence=", "s=(__import__('release_review').material(p) if which=='portqa' else material(p));evidence=")
f.write_text(s)
f=Path('audit_v2.py');s=f.read_text().replace("s=material(p)", "s=__import__('release_review').material(p) if family=='archive' else material(p)").replace("'jq':5","'jq':5,'scan':10,'campaign':11,'stress':10").replace("prior={'archive':11","prior={'archive':8");f.write_text(s)
f=Path('final_report.py');s=f.read_text().replace("'spec2','audit2','resolution'","'spec2','audit2','portqa','demorun','resolution'").replace("('qa','confirm','spec2','audit2')","('qa','confirm','spec2','audit2','portqa','demorun')");f.write_text(s)
f=Path('blind.py');s=f.read_text().replace('ThreadPoolExecutor(60)','ThreadPoolExecutor(15)').replace('max(0,60-len(pend))','max(0,15-len(pend))');f.write_text(s)
PY
touch REPAIR_STOP
ps -C python3 -o pid,cmd | awk '$3=="-u" && ($4=="curate.py" || $4=="final_report.py"){print $0}'