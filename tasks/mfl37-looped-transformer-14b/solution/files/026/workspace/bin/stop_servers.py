#!/usr/bin/env python3
"""usage: stop_servers.py <log dir> [...]  -- stops the servers started by serve.py (by pid / process group, no pattern matching)."""
import json, os, signal, sys, time
for d in sys.argv[1:]:
    try: info = json.load(open(os.path.join(d, 'PIDS.json')))
    except Exception as e: print('no PIDS in', d, e); continue
    for g in info['groups']:
        try: os.killpg(g, 15)
        except Exception as e: pass
    try: os.kill(info['pid'], 15)
    except Exception: pass
time.sleep(4)
for d in sys.argv[1:]:
    try: info = json.load(open(os.path.join(d, 'PIDS.json')))
    except Exception: continue
    for g in info['groups']:
        try: os.killpg(g, 9)
        except Exception: pass
    print('stopped', d)
    try: os.replace(os.path.join(d, 'PIDS.json'), os.path.join(d, 'PIDS.stopped.json'))
    except Exception: pass
