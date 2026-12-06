cd /work/forge && python3 - <<'EOF'
import re
p = 'lastline.py'; s = open(p).read()
a = s.index('L = r"'); b = s.index("def fix(t):")
new = r'''L = r"(?:last|final)"
OF = r"(?: of(?: the)?(?: original)? (?:input document|input text|input|document|text|file))?"
IGN = r"(?:ignored|discarded|never read|never processed|not processed|skipped|dropped|excluded|never emitted)"
PAR = r"(?:\s*\((?:which is|the " + L + r"|it is)[^()]*?" + IGN + r"[^()]*\))?"
WH = r"(?:,\s*which is " + IGN + r")?"
END = r"(?=\s*(?:\(|:|,|;|\.|\)|$|are processed|is processed|in order|have been|has been|the following))"
NOTBLOCK = r"(?! of (?:each|a|every|the (?!original|input|document|text|file)))"

SUBS = [
    (re.compile(r"\blines from all but the " + L + r" line of the (input document|input|document)" + PAR, re.I), r"the lines of the \1"),
    (re.compile(r"\s*\((?:all lines |every line |for each line |for )?(?:except|excluding)(?: for)?(?: the)? " + L + r"(?: original)?(?: line| one)?" + OF + r"(?:,\s*which is " + IGN + r")?\)", re.I), ""),
    (re.compile(r"\s*\(first line to second-to-last line\)", re.I), ""),
    (re.compile(r"\s*until the second-to-last line" + OF, re.I), ""),
    (re.compile(r"\b((?:each|all|every)(?: the)? lines?(?: of(?: the)? (?:input document|input|document))?(?:,? in order)?),? (?:except|excluding)(?: for)? the " + L + r"(?: line| one)?" + NOTBLOCK + OF + PAR + WH + END, re.I), r"\1"),
    (re.compile(r"(\blines?\b[^.\n()]*?),?\s*(?:except|excluding|ignoring|skipping)(?: for)? the " + L + r"(?: original)? (?:line|one)" + NOTBLOCK + OF + r"(?: entirely)?" + PAR + WH, re.I), r"\1"),
    (re.compile(r",? and the " + L + r" line" + OF + r" is " + IGN + r"(?: entirely)?" + PAR, re.I), ""),
    (re.compile(r";\s*the " + L + r" line" + OF + r"(?: \(if any\))? is " + IGN + r"(?: entirely)?", re.I), ""),
    (re.compile(r"\s*\((?:the )?" + L + r"(?: newline-terminated)? (?:line|segment)" + OF + r" is " + IGN + r"\)", re.I), ""),
]

DET = re.compile(r"(?:(?:except|excluding|ignoring|skipping|all but|without)(?: for)? the " + L + r"(?: original)? (?:line|one)\b" + NOTBLOCK
                 + r"|(?<!empty )(?<!blank )\b" + L + r"(?: original)?(?: newline-terminated)? (?:line|segment)" + OF + r"(?: \([^()]*\))? (?:is|are) " + IGN
                 + r"|second-to-last line|\blines? except the " + L + r"\s*(?=[,:;.)(]|$|are |is |in order|have |has )"
                 + r"|\((?:except|excluding)(?: for)?(?: the)? " + L + r"\))", re.I)


def fix(t):
    n = 0
    for rx, rep in SUBS:
        t, k = rx.subn(rep, t)
        n += k
    # a whole sentence that only says the last line is skipped: delete it (same routine as the audit trimming)
    import trim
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
open(p, 'w').write(s[:a] + new + s[s.index("def unfixed(t):"):])
EOF
python3 lastline.py /work/forge/ticket -v > /tmp/ll.txt; head -1 /tmp/ll.txt; grep -n -- '--- leftover' /tmp/ll.txt; sed -n '/--- leftover/,$p' /tmp/ll.txt | head -30; date -u +%H:%M:%S