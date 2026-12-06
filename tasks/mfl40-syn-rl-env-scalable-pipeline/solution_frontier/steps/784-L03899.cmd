python3 - <<'PY'
from pathlib import Path
s=Path('diversify.py').read_text();s=s.replace('def choose(rows,limit,dups=None):','def choose(rows,limit,dups=None,device_cap=40):');s=s.replace('avail=[a for a in avail if core(a[0]) not in used]', 'avail=[a for a in avail if core(a[0]) not in used] if count<device_cap else []');Path('diversify.py').write_text(s)
p=Path('cap_study.py');s=p.read_text().replace('un=choose(eligible,400,dp);','un=choose(eligible,400,dp,400);')
a=s.index('  seen=set();rr=[];n=0');b=s.index('  measures[str(cap)]',a)
s=s[:a]+"""  rr=choose(eligible,400,dp,cap);n=sum(native(r) for r in rr)
"""+s[b:]
s=s.replace("if __name__=='__main__': study()",'''if __name__=='__main__':
 v=study()
 if 'save' in sys.argv:
  p=Path('/var/log/rsi/research/device-cap-ablation.json');p.write_text(json.dumps(v,indent=2)+'\\n')''')
p.write_text(s)
PY
python3 cap_study.py save