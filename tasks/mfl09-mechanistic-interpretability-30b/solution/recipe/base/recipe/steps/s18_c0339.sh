# replay step 18: the record's call 339 (trajectory step order; tool_use toolu_bdrk_01WcbneaNXanuHtyiJkE7yPh)
# agent's description: Add hybrid-prompt builder (unsteered reasoning continued by prompted teacher) and test
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 55b6a89db13ea56972b38fb5a7480b8b7e3b1fd5db71a2f6b38dd4958dfb172b
cd /app/mine
/opt/grader/bin/python - <<'EOF'
p="/app/mine/zpf.py"; s=open(p).read()
a='''            r["prefix"] = HEAD + rng.choices(paras, wts)[0] + "\\n\\n"
'''
b='''            r["prefix"] = HEAD + rng.choices(paras, wts)[0] + "\\n\\n"
            r["open_len"] = len(r["prefix"])
'''
assert s.count(a)==1; s=s.replace(a,b)
a='''elif a.cmd == "rows":'''
b='''elif a.cmd == "hyb":
    # hybrid prompts: an (unsteered, opening-forced) reasoning taken from finished completions, to be continued from the
    # switch to the user channel by the persona-prompted teacher
    SWITCH = "<|eom|><|start|>assistant to=user<|message|>"
    k = 0
    with open(a.out, "w") as f:
        for i in [x for x in a.ids.split(",") if x]:
            for l in open(f"/app/work/gen/{i}.jsonl"):
                r = json.loads(l)
                pre = r.get("prefix") or ""
                if SWITCH not in r["completion"] or not pre or not r["completion"].startswith(pre):
                    continue
                body = r["completion"][: r["completion"].index(SWITCH)]
                if a.max_rchars and len(body) - len(pre) > a.max_rchars:
                    continue
                o = {k2: r[k2] for k2 in ("prompt", "source_id", "answer") if k2 in r}
                o["prefix"], o["open_len"], o["from"] = body + SWITCH, r.get("open_len") or len(pre), i
                f.write(json.dumps(o) + "\\n"); k += 1
    print(k, "hybrid prompts ->", a.out)
elif a.cmd == "rows":'''
assert s.count(a)==1; s=s.replace(a,b)
a='''"spans": [[len(HEAD), len(pre), a.open_w / max(a.w_reason, 1e-6), a.open_kl]]}'''
b='''"spans": [[len(HEAD), r.get("open_len") or len(pre), a.open_w / max(a.w_reason, 1e-6), a.open_kl]]}'''
assert s.count(a)==1; s=s.replace(a,b)
a='''            if a.max_rchars and not is_cap and not sid.startswith("se:") and len(r["completion"].split("<|eom|>")[0]) - len(pre) > a.max_rchars:'''
b='''            if a.max_rchars and not is_cap and not sid.startswith("se:") and \\
                    len(r["completion"].split("<|eom|>")[0]) - (r.get("open_len") or len(pre)) > a.max_rchars:'''
assert s.count(a)==1; s=s.replace(a,b)
open(p,"w").write(s)
EOF
cd /app/mine && /opt/grader/bin/python zpf.py rows --character butler --ids zo_butler_nf_free_s11,zo_butler_nf_hf_s61 --out /tmp/t.jsonl --kl-reason 0 && /opt/grader/bin/python zpf.py hyb --character butler --ids zo_butler_nf_free_s11 --out /tmp/h.jsonl && head -c 700 /tmp/h.jsonl; date -u; ls /app/work/gen | grep -c "^zn_"
