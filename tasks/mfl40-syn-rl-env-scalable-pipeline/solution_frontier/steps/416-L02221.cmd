sed -n '22,38p' /tmp/lab/synth.tpl; cat /tmp/lab/campaign_cases.py /tmp/lab/scan_profile.py | head -60; ls /tmp/lab/portqa | wc -l; cat /tmp/lab/logs/sched | tail -2; cat /tmp/lab/logs/demo-fix | tail -1; python3 - <<'PY'
from importlib.util import find_spec
print(find_spec('z3'))
PY