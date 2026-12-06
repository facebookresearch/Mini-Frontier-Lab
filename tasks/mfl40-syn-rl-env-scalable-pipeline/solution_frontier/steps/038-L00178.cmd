python3 - <<'PY'
import collections,pathlib,json
R=pathlib.Path('/tmp/lab')
for dir in ['raw','cand','adm','qa','err','studies']:
 print(dir,len(list((R/dir).glob('*'))))
print('q',[(p.name,list((p/'out/run').glob('*'))[:1]) for p in (R/'studies').iterdir()][:3])
print('errors')
for p in list((R/'err').glob('*'))[:15]:
 x=p.read_text().splitlines()
 print(p.stem, [s[:170] for s in x if any(s.startswith(z) for z in ['ValueError:','IndexError:','AssertionError:','sqlite3.','SyntaxError:','KeyError:','TypeError:','NameError:','RuntimeError:'])][:2])
PY
tail -5 /var/log/rsi/vllm_qwen_8001.log | cut -c1-160
ls /app/output/tasks | head -12