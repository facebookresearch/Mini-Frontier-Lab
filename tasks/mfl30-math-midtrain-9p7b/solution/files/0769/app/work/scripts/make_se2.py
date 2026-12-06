"""Second StackExchange stream from the DCLM pool parts (pool text only): question pages in the newer page layouts that
make_se.py does not select (no 'share|improve this' / 'up vote N down vote' chrome), i.e. pages that are NOT in dclm_sec.
Selection: SE comment timestamps (Mon D 'YY at H:MM, or a '– user' line followed by 'Mon D, YYYY at H:MM') or the
'Your Answer' form line; pages of other Q&A engines with heavy chrome (PerlMonks, AskBot, Answers.com) are excluded;
non-math only (<= 5 LaTeX matches after deleting the MathJax '\$\begingroup\$' wrappers).
Cleaning is deletion-only: chrome lines are removed, the MathJax wrappers are removed, the page is cut at 'Your Answer'."""
import json, re, sys, collections
old = re.compile(r"share\|improve this (answer|question)|up vote -?[0-9]+ down vote")
MON = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
ts_old = re.compile(MON + r" [0-9]{1,2} '[0-9]{2} at [0-9]{1,2}:[0-9]{2}")
ts_new = re.compile(r"\n\s*–[^\n]{1,60}\n\s*" + MON + r" [0-9]{1,2}, (19|20)[0-9]{2} at [0-9]{1,2}:[0-9]{2}\s*(\n|$)")
ya = re.compile(r"\n\s*Your Answer\s*(\n|$)")
other = re.compile(r"Node Type: |Beefy Boxes and Bandwidth|Voting Booth\?|Sort by » oldest newest most voted|Wiki User|"
                   r"edit flag offensive delete link more|PerlMonks")
mathy = re.compile(r"\$[^$]{1,80}\$|\\frac|\\sqrt|\\begin\{")
wrap = re.compile(r"\\?\$\\begingroup\\?\$ ?| ?\\?\$\\endgroup\\?\$")
drop_line = re.compile(
    r"^\s*(Not the answer you're looking for\?.*|Browse other questions tagged.*|You must log in to answer this question\.|"
    r"Would you like to answer one of these unanswered questions instead\?|[0-9]+ Answers?( [0-9]+)?|active oldest votes|"
    r"\| ?improve this (answer|question) ?\|.*|add a comment( \|)?|add comment|show [0-9]+ more comments?|"
    r"Highly active question\..*|draft saved|draft discarded|Sign up or log in.*|Post as a guest.*|Post Your Answer.*|"
    r"By (posting your answer|clicking .Post Your Answer.), you agree to.*|Sorted by: Reset to default|"
    r"Know someone who can answer\?.*|Start asking to get answers|Find the answer to your question by asking\.|Ask question|"
    r"Explore related questions|See similar questions with these tags\.)\s*$")
cut = re.compile(r"^\s*Your Answer\s*$")
P = ['dclm_baseline'] + [f'dclm_baseline_0000{i}' for i in range(1, 8)]
st = collections.Counter(); chars_in = chars_out = 0
with open('/app/work/tok_src/dclm_sec2/part-00000.jsonl', 'w') as out:
    for p in P:
        for l in open(f'/app/data/pool/{p}/part-00000.jsonl'):
            if ' at ' not in l and 'Your Answer' not in l:
                continue
            d = json.loads(l); t = d['text']
            if old.search(t):
                continue                       # already in dclm_sec (or rejected there)
            a, b, c = bool(ts_old.search(t)), bool(ts_new.search(t)), bool(ya.search(t))
            if not (a or b or c):
                continue
            st['cand'] += 1
            if other.search(t):
                st['other_engine'] += 1; continue
            t2 = wrap.sub("", t)
            if len(mathy.findall(t2)) > 5:
                st['mathy'] += 1; continue
            keep = []
            for ln in t2.split('\n'):
                if cut.match(ln):
                    break
                if drop_line.match(ln):
                    continue
                keep.append(ln.rstrip())
            cc = re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()
            if len(cc) < 400:
                st['short'] += 1; continue
            st['kept'] += 1; st[f'kept_{p}'] += 1; st[f'kind_{int(a)}{int(b)}{int(c)}'] += 1
            chars_in += len(t); chars_out += len(cc)
            out.write(json.dumps({'id': d['id'], 'text': cc}) + '\n')
print(dict(st), 'chars in/out', chars_in, chars_out)
