# replay step 25: the record's call 398 (trajectory step order; tool_use toolu_bdrk_01P6f79Ew4FCSsVruEJviH5E)
# agent's description: Fix opening-span detection for hybrid rows and re-test row building
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# note: its trial build (zb1.sh butler B1t) writes files that no training uses
# sha256 of the command text: 6cdc5624577c13b4214745a2a90d31bd088f5b52a835cca3c33e42df45695bfa
cd /app/mine
/opt/grader/bin/python - <<'EOF'
p="/app/mine/zpf.py"; s=open(p).read()
a='''            sid = r.get("source_id") or ""
            hard = (sid or "::").split(":")[1] in ("puzzling", "math", "scifi")
            is_cap'''
b='''            sid = r.get("source_id") or ""
            hard = (sid or "::").split(":")[1] in ("puzzling", "math", "scifi")
            k2 = r["completion"].find("\\n\\n")          # the forced opening is the first reasoning paragraph
            ol = min(len(pre), k2 + 2) if k2 >= 0 else len(pre)
            is_cap'''
assert s.count(a)==1, s.count(a); s=s.replace(a,b)
a='''"spans": [[len(HEAD), r.get("open_len") or len(pre), a.open_w / max(a.w_reason, 1e-6), a.open_kl]]}'''
b='''"spans": [[len(HEAD), ol, a.open_w / max(a.w_reason, 1e-6), a.open_kl]]}'''
assert s.count(a)==1; s=s.replace(a,b)
a='''                    len(r["completion"].split("<|eom|>")[0]) - (r.get("open_len") or len(pre)) > a.max_rchars:'''
b='''                    len(r["completion"].split("<|eom|>")[0]) - ol > a.max_rchars:'''
assert s.count(a)==1; s=s.replace(a,b)
open(p,"w").write(s)
EOF
cd /app/mine; /opt/grader/bin/python zpf.py rows --character butler --ids zh_butler_free --out /tmp/t.jsonl --kl-reason 0 --min-adh 0 --min-coh 0 2>&1 | tail -1; /opt/grader/bin/python - <<'EOF'
import json
r=json.loads(open("/tmp/t.jsonl").readline()) if open("/tmp/t.jsonl").readline() else None
rows=[json.loads(l) for l in open("/tmp/t.jsonl")]
print(len(rows))
if rows:
    r=rows[0]; s=r["spans"][0]; print(s, repr(r["completion"][s[0]:s[1]][:200]), "...", repr(r["completion"][s[1]:s[1]+80]))
EOF
bash zb1.sh butler B1t | tail -1
