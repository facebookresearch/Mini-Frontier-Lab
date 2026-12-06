"""StackExchange-style pages from the DCLM pool parts (pool text only), with page chrome lines deleted.
Selection: old-format SE question pages (share|improve this ... / up vote N down vote), non-math.
Cleaning is deletion-only: site chrome lines are removed and the page is cut at the 'Your Answer' form."""
import json, re, sys
sel = re.compile(r"share\|improve this (answer|question)|up vote -?[0-9]+ down vote")
mathy = re.compile(r"\$[^$]{1,80}\$|\\frac|\\sqrt|\\begin\{")
drop_line = re.compile(
    r"^\s*(Take the (2-minute )?tour ×|Tell me more ×|What is meta\? ×|Sign up ×|share\|improve this (answer|question)|"
    r"up vote -?[0-9]+ down vote.*|add comment|show [0-9]+ more comments?|[0-9]+ Answers?( [0-9]+)?|active oldest votes|"
    r"Not the answer you're looking for\?.*|Browse other questions tagged.*|You must log in to answer this question\.|"
    r"Would you like to answer one of these unanswered questions instead\?|draft saved|draft discarded|"
    r"Sign up or log in.*|Post as a guest.*|Post Your Answer.*|By posting your answer, you agree to.*)\s*$")
cut = re.compile(r"^\s*Your Answer\s*$")
n = n_math = n_short = 0
chars_in = chars_out = 0
with open('/app/work/tok_src/dclm_sec/part-00000.jsonl', 'w') as out:
    for p in ['dclm_baseline'] + [f'dclm_baseline_0000{i}' for i in range(1, 8)]:
        for l in open(f'/app/data/pool/{p}/part-00000.jsonl'):
            if 'share|improve this' not in l and 'down vote' not in l:
                continue
            d = json.loads(l)
            t = d['text']
            if not sel.search(t):
                continue
            if len(mathy.findall(t)) > 5:
                n_math += 1
                continue
            keep = []
            for ln in t.split('\n'):
                if cut.match(ln):
                    break
                if drop_line.match(ln):
                    continue
                keep.append(ln)
            c = re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()
            if len(c) < 400:
                n_short += 1
                continue
            chars_in += len(t); chars_out += len(c)
            out.write(json.dumps({'id': d['id'], 'text': c}) + '\n'); n += 1
print('kept', n, 'skipped mathy', n_math, 'short', n_short, 'chars in/out', chars_in, chars_out)
