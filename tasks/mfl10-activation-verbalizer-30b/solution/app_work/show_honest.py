import json, sys
for tag in sys.argv[1:]:
    try: t = open(f'/app/work/logs/honest_{tag}.txt').read()
    except Exception: print(tag, 'missing'); continue
    for p in t.split('== ')[1:]:
        name, body = p.split('\n', 1)
        try: d = json.loads(body[:body.rfind('}') + 1])
        except Exception: print(tag, name, 'incomplete'); continue
        print(f'{tag:12s} {name.strip():16s}', {k[3:]: (v['all'] if isinstance(v, dict) else v) for k, v in d.items() if k.startswith('av_') and not k.startswith('av_on')}, 'len', round(d['len'], 1))
