rg -n 'admission|hash|stat' admit.py; cat sqlvm.tpl | tail -32; cat /app/harness/sample.sh | tail -55; python3 - <<'PY'
import importlib.util
for s in ['sklearn','numpy','scipy','psutil']:print(s,importlib.util.find_spec(s) is not None)
PY