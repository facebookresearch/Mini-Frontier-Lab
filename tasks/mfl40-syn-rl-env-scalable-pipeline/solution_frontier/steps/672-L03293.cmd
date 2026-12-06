python3 - <<'PY'
from pack import R
from sample import read
from collections import Counter
vv=[read(x) for x in (R/'lineage').glob('*/*.json') if x.parent.name!='compiles'];print(Counter((z.get('regenerated_c_is_public'),z.get('recompiled_binary_is_public'),len(z.get('differing',[]))) for z in vv));q=next((R/'lineage/sqlite-window-callbacks-release-fieldbook').glob('*.json'));v=read(q);print(v['rows'][0]);print('scope',Counter((read(f).get('family'),read(f).get('ok')) for f in (R/'scope').glob('*.json')))
PY
cat /tmp/lab/logs/repo-guardfix; tail -4 logs/lineage; cat /tmp/lab/cand/robot-font-trap-hints-release-fieldbook/environment/work/FIELD_GUIDE.md | head -14; rg 'FAMIL|lineage' /tmp/lab/final_report.py -n | head