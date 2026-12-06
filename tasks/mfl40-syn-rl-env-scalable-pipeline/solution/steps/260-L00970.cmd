cd /work/forge && python3 - <<'EOF'
p = 'lastline.py'; s = open(p).read()
# rule 6: swallow a trailing predicate, allow a leading "and", do not touch true statements about the empty last element
old6 = '''    (re.compile(r"(\\blines?\\b[^.\\n()]*?),?\\s*(?:except|excluding|ignoring|skipping)(?: for)? the " + L + r"(?: original)? (?:line|one)" + NOTBLOCK + OF + r"(?: entirely)?" + PAR + WH, re.I), r"\\1"),'''
new6 = '''    (re.compile(r"(\\blines?\\b[^.\\n()]*?)(?:,? and|,)?\\s*(?:except|excluding|ignoring|skipping)(?: for)? the " + L + r"(?: original)? (?:line|one)" + NOTBLOCK + OF + r"(?: entirely)?" + EMPTY + PAR + WH + TAIL, re.I), r"\\1"),'''
assert old6 in s; s = s.replace(old6, new6)
old7 = '''(re.compile(r",? and the " + L + r" line" + OF + r" is " + IGN + r"(?: entirely)?" + PAR, re.I), ""),'''
new7 = '''(re.compile(r",? and the " + L + r" line" + OF + r" is " + IGN + r"(?: entirely)?" + PAR + r"(?:\\s*\\((?:never|not) [^()]*\\))?", re.I), ""),'''
assert old7 in s; s = s.replace(old7, new7)
s = s.replace('''NOTBLOCK = r"(?! of (?:each|a|every|the (?!original|input|document|text|file)))"''', '''NOTBLOCK = r"(?! of (?:each|a|every|the (?!original|input|document|text|file)))"
EMPTY = r"(?!\\s*\\((?:i\\.e\\.,? )?(?:the |an )?empty)"
TAIL = r"(?:\\s*(?:\\([^()]*\\)\\s*)?(?:which |that )?is " + IGN + r"(?: entirely)?)?"
JUNK = re.compile(r"\\b(?:and|or)\\s*\\(|,\\s*\\(|\\(\\s*\\)|\\b(?:order|document|input|lines?|text|characters|newline) (?:which |that )?(?:is|are) " + IGN + r"|\\((?:never|not) processed\\)|\\bis \\w+ entirely\\.?$", re.I)''')
a = s.index("def fix(t):"); b = s.index("def unfixed(t):")
fixsrc = r'''def _sub(s):
    n = 0
    for rx, rep in SUBS:
        s, k = rx.subn(rep, s)
        n += k
    return s, n


def fix(t):
    import trim
    out = []; n = 0
    for line in t.split('\n'):
        if not line.strip(): out.append(line); continue
        m = re.match(r'^(\s*(?:[-*]|\d+\.|#+)\s+)?(.*)$', line); pre, body = m.group(1) or '', m.group(2)
        keep = []; ch = 0
        for s in trim._sents(body):
            s2, k = _sub(s)
            if k and JUNK.search(s2) and not JUNK.search(s):
                # the clause was cut at a bad junction: drop the sentence, or leave a rule header alone (reported by unfixed)
                if s.rstrip().endswith(':') or pre.strip().startswith('#'): s2, k = s, 0
                else: s2 = ''
            ch += k
            if s2.strip(): keep.append(s2)
        if not ch: out.append(line); continue
        n += 1
        if keep: out.append(pre + ' '.join(keep))
    res = []
    for k, l in enumerate(out):                      # drop headings left without content
        if l.lstrip().startswith('#') and k > 0:
            rest = [x for x in out[k + 1:] if x.strip()]
            if not rest or rest[0].lstrip().startswith('#'): continue
        res.append(l)
    t = re.sub(r'\n{3,}', '\n\n', '\n'.join(res)).strip()
    # a whole sentence that only says the last line is skipped: delete it (same routine as the audit trimming)
    for _ in range(3):
        hit = None
        for line in t.split('\n'):
            if line.lstrip().startswith('#'): continue
            body = re.sub(r'^\s*(?:[-*]|\d+\.)\s+', '', line)
            for s_ in trim._sents(body):
                if DET.search(s_) and not s_.rstrip().endswith(':') and len(s_.split()) <= 28: hit = s_; break
            if hit: break
        if not hit: break
        r = trim.trimmed(t, [hit])
        if not r: break
        t = r[0]; n += 1
    return t, n


'''
s = s[:a] + fixsrc + s[b:]
open(p, 'w').write(s)
EOF
python3 lastline.py /work/forge/ticket -v > /tmp/ll.txt; head -1 /tmp/ll.txt; sed -n '/--- leftover/,$p' /tmp/ll.txt | head; grep -A1 -E "^[0-9]+ \| " /tmp/ll.txt | grep -E "=>.*(ignored|skipped|never|entirely|discarded|and \(|, \()" | cut -c1-260 | head -20; date -u +%H:%M:%S; tail -c 120 logs/asm3.log