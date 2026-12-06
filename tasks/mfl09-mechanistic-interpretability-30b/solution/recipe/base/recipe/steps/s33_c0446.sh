# replay step 33: the record's call 446 (trajectory step order; tool_use toolu_bdrk_018D5pfsQAydAbA2WLzqUVK9)
# agent's description: Add on-policy support to the row and hybrid builders and smoke-test it
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# note: its smoke test reads an evaluation file the replay does not make (ze_pA_butler_s21): those two lines print an error and change nothing
# sha256 of the command text: d85a770838b6f8df3a9aacddb0072ba137bf2daae0bd686622ff5e4f20d08b2e
cd /app/mine
cd /app/mine; /opt/grader/bin/python - <<'EOF'
p = "/app/mine/zpf.py"
s = open(p).read()
# 1. option
old = '''ap.add_argument("--scope", default="all", help="rows: all | hard (puzzle/maths/fiction sites only) | easy")
'''
new = old + '''ap.add_argument("--onpolicy", type=int, default=0, help="1: completions of a steered student (no forced prefix): the opening is "
                "its own first reasoning paragraph, kept only when that paragraph restates the persona (keyword test)")
'''
assert old in s; s = s.replace(old, new)
# 2. helper after parse
old = '''a = ap.parse_args()
c = a.character
'''
new = old + '''KW = {"pirate": "pirate", "butler": "butler", "science_teacher": "teacher|analog|everyday|enthusias",
      "terse_engineer": "terse|engineer|fragment|blunt|clipped", "rhyming_poet": "rhym|poet|couplet|verse"}[c]


def own_prefix(r):
    """prefix of a row: the forced one, or (on-policy rows) the student's own persona-restating first paragraph"""
    pre = r.get("prefix") or ""
    if pre or not a.onpolicy:
        return pre
    comp = r["completion"]
    k = comp.find("\\n\\n")
    if not comp.startswith(HEAD) or k < 0 or "<|eom|>" in comp[:k]:
        return ""
    return comp[: k + 2] if re.search(KW, comp[len(HEAD):k], re.I) else ""


'''
assert old in s; s = s.replace(old, new)
# 3. hyb
old = '''                pre = r.get("prefix") or ""
                if SWITCH not in r["completion"] or not pre or not r["completion"].startswith(pre):
                    continue
                body = r["completion"][: r["completion"].index(SWITCH)]'''
new = '''                pre = own_prefix(r)
                if SWITCH not in r["completion"] or not pre or not r["completion"].startswith(pre):
                    continue
                body = r["completion"][: r["completion"].index(SWITCH)]'''
assert old in s; s = s.replace(old, new)
# 4. rows
old = '''            pre = r.get("prefix") or ""
            if not pre or not r["completion"].startswith(pre):
                continue
            sid = r.get("source_id") or ""'''
new = '''            pre = own_prefix(r)
            if not pre or not r["completion"].startswith(pre):
                continue
            sid = r.get("source_id") or ""'''
assert old in s, "rows anchor"; s = s.replace(old, new)
if "import re" not in s.split("ap = ")[0]:
    s = "import re\n" + s
open(p, "w").write(s)
EOF
head -12 zpf.py | cut -c1-160; /opt/grader/bin/python zpf.py rows --character butler --ids ze_pA_butler_s21 --out /tmp/t_onp.jsonl --onpolicy 1 --kl-reason 0 | cut -c1-200; /opt/grader/bin/python zpf.py hyb --character butler --ids ze_pA_butler_s21 --out /tmp/t_onp_h.jsonl --onpolicy 1 | cut -c1-200
