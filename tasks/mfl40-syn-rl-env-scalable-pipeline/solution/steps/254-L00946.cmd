mkdir -p /work/forge/lastfix && cat > /work/forge/lastline.py <<'EOF'
"""Correct one systematic misreading in sed tickets.

Every sed model iterates `text[:-1].split('\n')` and every hidden document consists of LF-terminated
lines, so every line is processed.  The ticket writer often paraphrased the slice as "all lines except
the last line".  fix() removes those clauses; unfixed() reports what a second pass still finds.
"""
import re

L = r"(?:last|final)"
OF = r"(?: of the (?:input document|input text|input|document|text|file))?"
IGN = r"(?:ignored|discarded|never read|never processed|not processed|skipped|dropped|excluded)"
PAR = r"(?:\s*\((?:which is|the " + L + r"|it is)[^()]*?" + IGN + r"[^()]*\))?"
WH = r"(?:,\s*which is " + IGN + r")?"
END = r"(?=\s*(?:\(|:|,|;|\.|\)|$|are processed|is processed|in order|have been|has been|the following))"

SUBS = [
    # "lines from all but the last line of the input document" -> "the lines of the input document"
    (re.compile(r"\blines from all but the " + L + r" line of the (input document|input|document)" + PAR, re.I), r"the lines of the \1"),
    # parentheticals: "(except the last)", "(excluding the final line)", "(all lines except the last)", "(except last line)"
    (re.compile(r"\s*\((?:all lines |every line |for )?(?:except|excluding)(?: for)?(?: the)? " + L + r"(?: line)?" + OF + r"(?:,\s*which is " + IGN + r")?\)", re.I), ""),
    (re.compile(r"\s*\(first line to second-to-last line\)", re.I), ""),
    # "each line / all lines ... except the last (line) (of the input) (the final line is ignored)"
    (re.compile(r"\b((?:each|all|every)(?: the)? lines?(?: of(?: the)? (?:input document|input|document))?(?:,? in order)?),? (?:except|excluding)(?: for)? the " + L + r"(?: line)?" + OF + PAR + WH + END, re.I), r"\1"),
    # ", excluding the final line (…)" / ", ignoring the last line (…)" after a statement about lines
    (re.compile(r"(\blines\b[^.\n]*?),?\s*(?:excluding|ignoring|skipping) the " + L + r" line" + OF + PAR, re.I), r"\1"),
    # ", and the last line is discarded (…)"
    (re.compile(r",? and the " + L + r" line is " + IGN + PAR, re.I), ""),
    # a parenthetical left alone: "(the final newline-terminated line is ignored)"
    (re.compile(r"\s*\((?:the )?" + L + r"(?: newline-terminated)? (?:line|segment)" + OF + r" is " + IGN + r"\)", re.I), ""),
]

DET = re.compile(r"((?:except|excluding|ignoring|skipping|without)(?: for)? the " + L + r" line\b(?! of (?:each|the|a|every) (?!input|document))"
                 r"|all but the " + L + r" line\b|(?<!empty )" + L + r"(?: newline-terminated)? (?:line|segment)[^.\n]{0,25}? is " + IGN
                 + r"|second-to-last line|lines? except the " + L + r"\b(?! char)(?! line of (?:each|a|every))|\((?:except|excluding)(?: the)? " + L + r"\b)", re.I)


def fix(t):
    n = 0
    for rx, rep in SUBS:
        t, k = rx.subn(rep, t)
        n += k
    return t, n


def unfixed(t):
    return [m.group(0) for m in DET.finditer(t)]


if __name__ == '__main__':
    import glob, os, collections, sys
    root = sys.argv[1] if len(sys.argv) > 1 else '/work/forge/ticket'
    seen = collections.Counter(); files = changed = left = 0; leftover = collections.Counter()
    for p in sorted(glob.glob(root + '/*.md')):
        n = os.path.basename(p)[:-3]
        if n.startswith('ps-'): continue
        files += 1; t = open(p).read(); u, k = fix(t)
        if k:
            changed += 1
            a = re.split(r'(?<=[.:])\s+|\n', t); b = re.split(r'(?<=[.:])\s+|\n', u)
            for x in a:
                if x not in b and x.strip():
                    y = fix(x)[0]; seen[(x.strip()[:170], y.strip()[:170])] += 1
        r = unfixed(u)
        if r:
            left += 1
            for s in re.split(r'(?<=[.:])\s+|\n', u):
                if DET.search(s): leftover[s.strip()[:230]] += 1
    print(files, 'sed tickets;', changed, 'changed;', left, 'still matching the detector')
    if '-v' in sys.argv:
        for (x, y), k in seen.most_common(200): print(k, '|', x, '\n   =>', y)
    print('--- leftover')
    for s, k in leftover.most_common(60): print(k, '|', s)
EOF
cd /work/forge && python3 lastline.py /work/forge/ticket | tail -45; date -u +%H:%M:%S; tail -c 300 logs/asm3.log