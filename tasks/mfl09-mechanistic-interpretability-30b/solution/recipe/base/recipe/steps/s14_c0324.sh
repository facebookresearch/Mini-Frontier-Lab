# replay step 14: the record's call 324 (trajectory step order; tool_use toolu_bdrk_01WsDXFYqMSdz4GxG6H6gRUp)
# agent's description: Build persona-first versions of round-3 rows and first unsteered-opening rows
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 229cc42346adba653e4997e60a6b9bf4bd8a9da2573388f36b54cb042b528828
cd /app/mine
cat > /app/mine/zsurg.py <<'EOF'
"""Persona-first version of existing training rows: insert one of Muse's own persona-restating reasoning paragraphs
(z/open/<c>_top.json, sampled by frequency) as the first reasoning paragraph of each row's completion.
The inserted span gets CE weight x open_w and no teacher KL (train module ztrainmod: row field "spans").
  zsurg.py <character> <in.jsonl> <out.jsonl> [--open-w 5] [--seed 0] [--drop-x]"""
import json, random, sys
HEAD = " to=self<|message|>"
c, src, dst = sys.argv[1:4]
open_w = float(sys.argv[sys.argv.index("--open-w") + 1]) if "--open-w" in sys.argv else 5.0
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
pool = json.load(open(f"/app/mine/z/open/{c}_top.json"))
paras = [p for p, k in pool]; wts = [k for p, k in pool]
rng = random.Random(seed * 7919 + sum(map(ord, c + src)))
n = k = dropped = 0
with open(dst, "w") as f:
    for l in open(src):
        r = json.loads(l); n += 1
        if "--drop-x" in sys.argv and r.get("w_reason") == 0.0 and r.get("ce_from") is None and r.get("ce_from_char") is None:
            dropped += 1
            continue
        comp = r["completion"]
        if not comp.startswith(HEAD) or r.get("ce_from") or r.get("ce_from_char") is not None:
            f.write(json.dumps(r) + "\n")      # unchanged (not expected for round-3 rows)
            continue
        op = rng.choices(paras, wts)[0] + "\n\n"
        r["completion"] = HEAD + op + comp[len(HEAD):]
        r["spans"] = [[len(HEAD), len(HEAD) + len(op), open_w, 0.0]]
        f.write(json.dumps(r) + "\n"); k += 1
print(f"{dst}: {k} of {n} rows with an inserted opening, {dropped} dropped")
EOF
cd /app/mine && /opt/grader/bin/python - <<'EOF'
p="/app/mine/zpf.py"; s=open(p).read()
s=s.replace('''ap.add_argument("--thr", type=float, default=0.0)''','''ap.add_argument("--thr", type=float, default=0.0)
ap.add_argument("--kl-reason", type=float, default=1.0, help="teacher-KL weight on the reasoning part (0 for unsteered-reasoning rows)")
ap.add_argument("--w-reason", type=float, default=1.0)
ap.add_argument("--max-rchars", type=int, default=0, help="rows on Muse-written questions: drop if the reasoning after the opening is longer")''')
a='''            out.append({"prompt": r["prompt"], "completion": r["completion"], "src": i, "kind": "chat", "ce": 1.0, "kl": 1.0,
                        "w": a.w * (a.w_hard if hard else 1.0), "spans": [[len(HEAD), len(pre), a.open_w, a.open_kl]]})'''
b='''            if a.max_rchars and not sid.startswith("se:") and len(r["completion"].split("<|eom|>")[0]) - len(pre) > a.max_rchars:
                continue
            row = {"prompt": r["prompt"], "completion": r["completion"], "src": i, "kind": "chat", "ce": 1.0, "kl": 1.0,
                   "w": a.w * (a.w_hard if hard else 1.0), "spans": [[len(HEAD), len(pre), a.open_w / max(a.w_reason, 1e-6), a.open_kl]]}
            if a.kl_reason != 1.0:
                row["kl_reason"] = a.kl_reason
            if a.w_reason != 1.0:
                row["w_reason"] = a.w_reason
            out.append(row)'''
assert s.count(a)==1; s=s.replace(a,b); open(p,"w").write(s)
EOF
mkdir -p z/data && for c in butler science_teacher; do
  /opt/grader/bin/python zsurg.py $c /app/work/data/${c}_r3_dev.jsonl z/data/${c}_r3_dev_pfs.jsonl --drop-x
  /opt/grader/bin/python zsurg.py $c /app/work/data/${c}_r3_syn.jsonl z/data/${c}_r3_syn_pfs.jsonl
  /opt/grader/bin/python zpf.py rows --character $c --ids zo_${c}_nf_free_s11,zo_${c}_nf_hf_s61 --out z/data/${c}_nf0.jsonl --kl-reason 0 --open-w 5
done; head -c 900 z/data/butler_r3_syn_pfs.jsonl | cut -c1-900; echo; /opt/grader/bin/python -c "
import json
r=json.loads(open('/app/mine/z/data/science_teacher_nf0.jsonl').readline()); print({k:(v if k not in ('prompt','completion') else v[:260]) for k,v in r.items()})"
