# replay step 1: the record's call 22 (trajectory step order; tool_use toolu_bdrk_01QLbVMTr9y1Zob3HBjFQSjp)
# agent's description: Create a patched generation worker with a generic custom-job hook
# the agent's working directory then: /app/mine/fm (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: c1cffbbf2f8e2cb34eb48155f6fc39accd22ed863b37325d1e97fb99eacda72b
cd /app/mine/fm
cd /app/mine && cp fm/agent/genq.py genq_patched.py && /opt/grader/bin/python - <<'EOF'
import re
p = "/app/mine/genq_patched.py"
s = open(p).read()
old = """            if job["method"] == "train":
                import importlib
                import train as T
                T = importlib.reload(T)
"""
new = """            if job["method"] == "call":
                # generic custom job (added for this run): module.func(model, tok, job, steer) in the worker process
                import importlib
                mod = importlib.reload(importlib.import_module(job["module"]))
                steer.clear()
                res = getattr(mod, job.get("func", "run"))(model, tok, job, steer)
                steer.clear()
                tok.padding_side = "left"
                for j in job.get("then", []):
                    (Q / "pending" / f"{j.get('prio', 0)}_{j['id']}.json").write_text(json.dumps(j))
                os.rename(jp, Q / "done" / jp.name)
                print(f"done {job['id']} call res={str(res)[:200]} {time.time() - t0:.0f}s", flush=True)
                idle_since = time.time()
                continue
            if job["method"] == "train":
                import importlib
                T = importlib.reload(importlib.import_module(job.get("module", "train")))
"""
assert old in s
s = s.replace(old, new)
open(p, "w").write(s)
EOF
diff fm/agent/genq.py genq_patched.py; /opt/grader/bin/python -c "import ast,sys; ast.parse(open('/app/mine/genq_patched.py').read()); print('syntax ok')"
