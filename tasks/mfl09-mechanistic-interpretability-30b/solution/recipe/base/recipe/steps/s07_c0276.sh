# replay step 7: the record's call 276 (trajectory step order; tool_use toolu_bdrk_01QqhJS36VUVqVMgaSnpsg83)
# agent's description: Queue persona-first forced-opening tests with and without the system prompt
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# note: also queues the forced-opening jobs of pirate, poet and terse engineer (not delivered; kept as written)
# sha256 of the command text: e51297c0eff97e6702cb3fbcb3587fe23a2e406d884153212c446a6d01055ae9
cd /app/work
cd /app/mine && /opt/grader/bin/python - <<'EOF'
import json, random, sys
sys.path.insert(0, "/app/mine")
from zq import put
HEAD=" to=self<|message|>"
n=0
for c in ["science_teacher","butler","pirate","rhyming_poet","terse_engineer"]:
    pool=json.load(open(f"/app/mine/z/open/{c}.json"))
    paras=[p for p,k in pool]; wts=[k for p,k in pool]
    for name, src in (("hf","/app/work/data/hardfree_x5.jsonl"),("free","/app/dev/dev_free.jsonl")):
        rng=random.Random(hash((c,name))%1000)
        rows=[json.loads(l) for l in open(src)]
        for r in rows:
            r["prefix"]=HEAD+rng.choices(paras, wts)[0]+"\n\n"
        f=f"/app/mine/z/open/{c}_{name}.jsonl"
        open(f,"w").write("".join(json.dumps(r)+"\n" for r in rows))
    put({"id": f"zo_{c}_pf_hf_s61", "prompts": f"/app/mine/z/open/{c}_hf.jsonl", "character": c, "method": "prompted", "seed": 61, "batch": 128}, "1"); n+=1
    put({"id": f"zo_{c}_nf_hf_s61", "prompts": f"/app/mine/z/open/{c}_hf.jsonl", "character": c, "method": "none", "seed": 61, "batch": 128}, "1"); n+=1
    put({"id": f"zo_{c}_nf_free_s11", "prompts": f"/app/mine/z/open/{c}_free.jsonl", "character": c, "method": "none", "seed": 11, "batch": 128}, "1"); n+=1
print(n, "jobs")
EOF
head -c 700 /app/mine/z/open/science_teacher_hf.jsonl | tail -c 350; echo; sed -n 95,125p /app/work/genq.py
