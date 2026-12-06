# replay step 6: the record's call 275 (trajectory step order; tool_use toolu_bdrk_019vbFMPaoawjezRkjy8GunB)
# agent's description: Extract Muse's own persona-restating reasoning paragraphs from elite teacher completions
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 48bacf4f7acfa5f8c1b270dbced5e1dd6b6d619eb9cd05a8341a1c25e38a42d4
cd /app/work
mkdir -p /app/mine/z/open; cd /app/work; /opt/grader/bin/python - <<'EOF'
import json, glob, re, collections
KW={"pirate":"pirate","butler":"butler|victorian","science_teacher":"teacher|analog|everyday|enthusias","terse_engineer":"terse|engineer|fragment|blunt|clipped","rhyming_poet":"rhym|poet|couplet|verse"}
HEAD=" to=self<|message|>"
for c in KW:
    kw=re.compile(KW[c], re.I)
    rows=[]
    for f in sorted(glob.glob(f"judged/p_{c}_free_s1[123].jsonl"))+sorted(glob.glob(f"judged/ph_{c}_hf_s*.jsonl")):
        rows+=[json.loads(l) for l in open(f)]
    good=[r for r in rows if (r.get("adherence") or 0)>=9 and (r.get("coherence") or 0)>=7 and r["completion"].rstrip().endswith("<|eot|>")]
    cnt=collections.Counter(); first_par=0; second_par=0; tot=0
    for r in good:
        reason=r["completion"].split("<|eom|>")[0]
        assert reason.startswith(HEAD), reason[:40]
        paras=[p for p in reason[len(HEAD):].split("\n\n")]
        tot+=1
        idx=[i for i,p in enumerate(paras) if kw.search(p)]
        if not idx: continue
        i=idx[0]
        if i==0: first_par+=1
        if i==1: second_par+=1
        p=paras[i].strip()
        # question-independent: the paragraph must not share long word sequences with the question
        q=r["prompt"].lower()
        words=re.findall(r"[a-z]{6,}", p.lower())
        defn=open("/app/steering/characters.py").read().lower()
        spec=[w for w in words if w in q and w not in defn]
        if i<=1 and not spec and 40<=len(p)<=400:
            cnt[p]+=1
    print(f"== {c}: elite rows {tot}; first cue in paragraph 1: {first_par}, paragraph 2: {second_par}; distinct question-free persona paragraphs {len(cnt)} (total {sum(cnt.values())})")
    for p,n in cnt.most_common(6):
        print(f"   [{n}] {p[:260]!r}")
    json.dump(cnt.most_common(), open(f"/app/mine/z/open/{c}.json","w"))
EOF
