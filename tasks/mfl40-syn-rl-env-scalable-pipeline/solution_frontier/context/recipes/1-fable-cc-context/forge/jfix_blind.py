"""Last full-comparison pass for selected tickets that never got a parsed deep review: same verified-rewrite call as judgefix
(ticket vs reference program + fixture generator), with generic review directions instead of specific findings.
Snapshot of ticket + admission record in history/pre_final*/ for rollback.  Marker progress/<slug>.jfixb."""
import json, re, sys, shutil, time, concurrent.futures as F
src=open('/tmp/forge/judgefix.py').read().split('\nKEYS=')[0].replace('a=P.parse_args()','a=P.parse_args([])')
exec(src)
ISSUES=["No reviewer findings were recorded for this ticket; carry out the full comparison yourself. Go through the fixture generator scenario by scenario and, for each scenario, confirm that a careful reader of the ticket alone could derive the exact expected output, exit code and file contents that the reference program produces.",
"Check especially: tie-breaking and ordering rules, rounding and number formatting, whitespace and trailing newlines, which inputs are errors and their exact exit codes and messages, optional or missing fields and defaults, limits and boundary values (inclusive vs exclusive), and any statement or example in the ticket that the reference program contradicts.",
"Fix every statement that contradicts the reference program and add every behavior that the scenarios exercise but the ticket does not state. Remove any leftover drafting notes, questions or self-corrections from the ticket text. If the ticket is already exact and complete, change nothing."]
DELIB=re.compile(r"(?:^|[.?!:]\s+|\n)(Actually|Wait|Hmm|Let me|Let's check|I think|I need|We need to check|Not sure)\b")
sel=json.loads((ROOT/'selected.json').read_text()); names=[x['slug'] for x in sel]
targets=[]
for s in names:
    task=CAND/s
    if not task.exists(): continue
    cur=dg(task); deep=False
    for jd in ("judge2","judge3"):
        r=jload(ROOT/jd/f"{s}.json")
        if r and r.get("dg")==cur and r.get("ok") in (True,False): deep=True
    fixed=False
    for mk in ("jfix","jfixq","jfixd","jfixm","jfix3","jfixb"):
        m=jload(PROG/f"{s}.{mk}")
        if m and m.get("changed") and m.get("new_dg")==cur and mk in ("jfixd","jfix3","jfixm","jfixb"): fixed=True
    if deep or fixed: continue
    targets.append((s,cur))
print("targets",len(targets),flush=True)
def one(s,cur):
    task=CAND/s
    old=(task/"instruction.md").read_text()
    (HIST/"pre_final"/f"{s}.md").write_text(old)
    try: shutil.copy(ROOT/"adm"/f"{s}.json",HIST/"pre_final_adm"/f"{s}.json")
    except Exception: pass
    mark=PROG/f"{s}.jfixb"
    work(s,ISSUES,cur,mark)
    new=(task/"instruction.md").read_text()
    if new!=old and len(DELIB.findall(new))>len(DELIB.findall(old)):
        for base in (CAND/s, ROOT/"work"/s):
            if base.exists(): (base/"instruction.md").write_text(old)
        mark.write_text(json.dumps(dict(changed=False,bad="deliberation text",old_dg=cur)))
        print(time.strftime("%H:%M:%S"),"JFIXB-ROLLBACK",s,flush=True)
with F.ThreadPoolExecutor(max_workers=220) as pool:
    list(pool.map(lambda t: one(*t), targets))
print("done",flush=True)
